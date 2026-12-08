"""Targets in other languages for the multilingual top-up of the final model, made by the model itself.

The final adapter only writes English by default. Here it translates Chinese training windows into other languages
with the Chinese language name in the prompt (the form that works best for it), and only the answers that pass the
checks below are kept (rejection sampling). The checks:

* same number of paragraphs as the source;
* the language detected on the whole answer is the requested one (kana for Japanese, hangul for Korean);
* no English line or English function words, no Chinese characters (a long run of kanji without kana for Japanese);
* no repetition loop;
* the LaBSE similarity between the Chinese source and the answer is not low;
* if the source has quotation marks, the answer has some quote mark or dash.

Two modes:
* pilot (--per-lang N): the same N windows for every language, greedy decoding plus --retries sampled attempts for the
  windows that fail; measures the yield of the checks.
* collect (--target-per-lang N): keeps drawing windows, greedy only, until every language has N accepted answers split
  by novel (SHARES), so the answers do not come only from the novel where the model obeys most easily. Resumable:
  languages already complete in --out are skipped and accepted answers are kept.

Usage:
  python build_multilang.py --per-lang 100 --out work_blocks/multilang_pilot --adapter ft_final
  python build_multilang.py --target-per-lang 200 --out work_blocks/multilang_full --adapter ft_final
Output (in --out): candidates.jsonl (every attempt with its verdict), accepted.jsonl (one target per window and language),
summary.json (yield per language, reasons for rejection).
"""
import argparse
import collections
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch
from langdetect import DetectorFactory, detect, detect_langs
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import eval_blocks as eb

from webnovel_mt import config, glossary

DetectorFactory.seed = 0
LANGS = {
    "fr": ("法语", "French"), "pt": ("葡萄牙语", "Portuguese"), "es": ("西班牙语", "Spanish"),
    "id": ("印尼语", "Indonesian"), "ja": ("日语", "Japanese"), "ko": ("韩语", "Korean"),
}
SHARES = {"gu": 0.45, "awe": 0.25, "condor": 0.30}
# yield measured in the pilot (greedy), used only to size the first batches
YIELD0 = {"gu": 0.30, "awe": 0.35, "condor": 0.80}
HAN = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
KANJI_RUN = re.compile(r"[\u4e00-\u9fff]{7,}")
EN_WORDS = re.compile(r"\b(the|was|were|with|that|which|his|her|had|would|could|from|into)\b")
QUOTE_SRC = re.compile(r"[“「『\"]")
QUOTE_OUT = re.compile(r"[“”\"«»「」『』‘’—–]")
SIM_MIN = 0.72
STYLES = {
    "plain": "将以下文本翻译为{L}，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}",
    "strong1": "将以下文本翻译为{L}，注意只需要输出翻译后的结果，不要额外解释。必须使用{L}输出，不要使用英语。\n\n{src}",
    "strong2": "请把下面的中文小说片段翻译成{L}，不是英语。译文必须全部使用{L}，不要输出英文，也不要额外解释：\n\n{src}",
}


def prompt(zh_name, src, style="plain", lang=None, use_glossary=False):
    if use_glossary and lang and style == "plain":
        mg = glossary.load_multilang_glossary(lang)
        ents = glossary.entries_for(src, glossary=mg)
        if ents:
            return glossary.build_prompt(src, ents, target_lang=zh_name)
    return STYLES[style].format(L=zh_name, src=src)


def load_train_rows():
    with open(config.WORK / "dataset_final" / "final_train.jsonl", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def pick_windows(n, seed):
    rows = load_train_rows()
    rng = random.Random(seed)
    out = []
    for novel, s in SHARES.items():
        pool = [r for r in rows if r["novel"] == novel and len(r["zh_clean"]) >= 60]
        out += [{"novel": novel, "chapter": r["chapter"], "zh": r["zh_clean"]} for r in rng.sample(pool, round(n * s))]
    rng.shuffle(out)
    return out


def repeats(text, lang):
    if lang in ("ja", "ko"):
        grams = collections.Counter(text[i:i + 16] for i in range(len(text) - 16))
    else:
        words = text.split()
        grams = collections.Counter(tuple(words[i:i + 6]) for i in range(len(words) - 6))
    return bool(grams) and max(grams.values()) >= 3


def line_is_english(line):
    if len(re.sub(r"\W", "", line)) < 25:
        return False
    try:
        return detect_langs(line)[0].lang == "en"
    except Exception:  # noqa: BLE001 - langdetect raises on text without letters
        return False


def check(lang, zh, out, sim):
    why = []
    src_lines = [x for x in zh.split("\n") if x.strip()]
    lines = [x for x in out.split("\n") if x.strip()]
    if len(lines) != len(src_lines):
        why.append("paragraphs")
    if lang == "ja":
        if not KANA.search(out) or any(len(x) >= 8 and not KANA.search(x) for x in lines):
            why.append("language")
        if KANJI_RUN.search(out):
            why.append("chinese")
    elif lang == "ko":
        if not HANGUL.search(out):
            why.append("language")
        if HAN.search(out):
            why.append("chinese")
    else:
        try:
            if detect(out) != lang:
                why.append("language")
        except Exception:  # noqa: BLE001
            why.append("language")
        if HAN.search(out):
            why.append("chinese")
        if EN_WORDS.search(out) or any(line_is_english(x) for x in lines):
            why.append("english")
    if repeats(out, lang):
        why.append("repetition")
    if sim < SIM_MIN:
        why.append("similarity")
    if QUOTE_SRC.search(zh) and not QUOTE_OUT.search(out):
        why.append("quotes")
    return why


def make_runner(tok, lm, batch=12):
    def run(prompts, sample=False):
        out = {}
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": prompts[i]}], add_generation_prompt=True,
                                             tokenize=False) for i in idx]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
            kw = {"do_sample": True, "temperature": 0.7, "top_p": 0.9} if sample else {"do_sample": False}
            with torch.no_grad():
                gen = lm.generate(**enc, max_new_tokens=min(1400, int(enc["input_ids"].shape[1] * 1.7) + 40), **kw)
            for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
                out[i] = tok.decode(g, skip_special_tokens=True).strip()
        return [out[i] for i in range(len(prompts))]

    return run


def load_tools(adapter, batch=12):
    """The translating model and LaBSE; returns run(prompts, sample) and embed(texts)."""
    tok, lm = eb.load_model("tencent/Hy-MT2-1.8B", adapter or None)
    ltok = AutoTokenizer.from_pretrained("setu4993/LaBSE")
    labse = AutoModel.from_pretrained("setu4993/LaBSE").to(lm.device).eval()

    def embed(texts):
        vecs = []
        for i in range(0, len(texts), 32):
            enc = ltok(texts[i:i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(lm.device)
            with torch.no_grad():
                vecs.append(torch.nn.functional.normalize(labse(**enc).pooler_output, dim=-1).float().cpu())
        return torch.cat(vecs)

    return make_runner(tok, lm, batch=batch), embed


def save(out_dir, cand, accepted, summary):
    (out_dir / "candidates.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cand), encoding="utf-8")
    (out_dir / "accepted.jsonl").write_text("\n".join(json.dumps(a, ensure_ascii=False) for a in accepted), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def pilot(args, run, embed, out_dir):
    wins = pick_windows(args.per_lang, args.seed)
    zh_vec = embed([w["zh"] for w in wins])
    cand, accepted, summary = [], [], {}
    t0 = time.time()
    for lang in args.langs.split(","):
        zh_name, _ = LANGS[lang]
        left = list(range(len(wins)))
        got = {}
        stats = {"attempts": [], "reasons": collections.Counter(), "sim_accepted": []}
        for attempt in range(args.retries + 1):
            if not left:
                break
            outs = run([prompt(zh_name, wins[i]["zh"], args.prompt_style, lang=lang, use_glossary=args.use_glossary)
                        for i in left], sample=attempt > 0)
            vec = embed(outs)
            still = []
            for k, i in enumerate(left):
                sim = float(zh_vec[i] @ vec[k])
                why = check(lang, wins[i]["zh"], outs[k], sim)
                cand.append({"lang": lang, "window": i, "attempt": attempt, "text": outs[k], "sim": round(sim, 3), "why": why})
                if why:
                    if attempt == 0:
                        stats["reasons"].update(why)
                    still.append(i)
                else:
                    got[i] = (outs[k], attempt, sim)
            stats["attempts"].append({"tried": len(left), "accepted_now": len(left) - len(still), "accepted_total": len(got)})
            left = still
            print(f"{lang} attempt {attempt}: total accepted {len(got)}/{len(wins)} ({time.time() - t0:.0f}s)", flush=True)
        for i, (text, attempt, sim) in got.items():
            accepted.append({"lang": lang, "novel": wins[i]["novel"], "chapter": wins[i]["chapter"], "zh": wins[i]["zh"],
                             "target": text, "attempt": attempt, "sim": round(sim, 3)})
            stats["sim_accepted"].append(sim)
        stats["sim_mean"] = round(statistics.mean(stats["sim_accepted"]), 3) if got else None
        del stats["sim_accepted"]
        stats["reasons"] = dict(stats["reasons"])
        summary[lang] = stats
        save(out_dir, cand, accepted, summary)


def collect(args, run, embed, out_dir):
    rows = load_train_rows()
    pools = {n: [r for r in rows if r["novel"] == n and len(r["zh_clean"]) >= 60] for n in SHARES}
    quota = {n: round(args.target_per_lang * s) for n, s in SHARES.items()}
    accepted = []
    if (out_dir / "accepted.jsonl").exists():
        with open(out_dir / "accepted.jsonl", encoding="utf-8") as f:
            accepted = [json.loads(x) for x in f if x.strip()]
    cand, summary = [], {}
    if (out_dir / "candidates.jsonl").exists():
        with open(out_dir / "candidates.jsonl", encoding="utf-8") as f:
            cand = [json.loads(x) for x in f if x.strip()]
    if (out_dir / "summary.json").exists():
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    t0 = time.time()
    for lang in args.langs.split(","):
        zh_name, _ = LANGS[lang]
        got = collections.Counter(a["novel"] for a in accepted if a["lang"] == lang)
        if all(got[n] >= quota[n] for n in quota):
            print(f"{lang}: already complete {dict(got)}", flush=True)
            continue
        rng = random.Random(f"{args.seed}-{lang}")
        order = {n: rng.sample(range(len(pools[n])), len(pools[n])) for n in pools}
        done = {a["zh"] for a in accepted if a["lang"] == lang}
        ptr = dict.fromkeys(pools, 0)
        tried, ok = dict.fromkeys(pools, 0), dict.fromkeys(pools, 0)
        prev = summary.get(lang, {})  # a resumed run goes on after the windows already tried (the order is fixed)
        for n in pools:
            ptr[n] = prev.get("ptr", {}).get(n, 0)
            tried[n] = prev.get("tried", {}).get(n, 0)
            ok[n] = got[n]
        reasons = collections.Counter(prev.get("reasons", {}))
        base = 0.95 if lang == "ja" else None
        for _ in range(12):
            need = {n: quota[n] - got[n] for n in quota}
            if all(v <= 0 for v in need.values()):
                break
            batch = []
            for n, v in need.items():
                room = math.ceil(args.max_tries_factor * quota[n]) - tried[n]
                if v <= 0 or room <= 0:
                    continue
                est = base or (ok[n] + 1) / (tried[n] + 1 / YIELD0[n])  # shrinks to the pilot yield with few trials
                want = min(math.ceil(v / max(est, 0.1) * 1.15), room)
                while want > 0 and ptr[n] < len(order[n]):
                    w = pools[n][order[n][ptr[n]]]
                    ptr[n] += 1
                    if w["zh_clean"] not in done:
                        batch.append((n, w))
                        want -= 1
            if not batch:
                break
            outs = run([prompt(zh_name, w["zh_clean"], args.prompt_style, lang=lang, use_glossary=args.use_glossary)
                        for _, w in batch])
            ov, zv = embed(outs), embed([w["zh_clean"] for _, w in batch])
            for k, ((n, w), text) in enumerate(zip(batch, outs, strict=True)):
                sim = float(zv[k] @ ov[k])
                why = check(lang, w["zh_clean"], text, sim)
                tried[n] += 1
                reasons.update(why)
                cand.append({"lang": lang, "novel": n, "chapter": w["chapter"], "text": text, "sim": round(sim, 3), "why": why})
                if not why:
                    ok[n] += 1
                    if got[n] < quota[n]:
                        got[n] += 1
                        accepted.append({"lang": lang, "novel": n, "chapter": w["chapter"], "zh": w["zh_clean"],
                                         "target": text, "attempt": 0, "sim": round(sim, 3)})
            summary[lang] = {"accepted": dict(got), "tried": dict(tried), "ptr": dict(ptr), "reasons": dict(reasons)}
            save(out_dir, cand, accepted, summary)
            print(f"{lang}: accepted {dict(got)} of quota {quota}, tried {dict(tried)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=100, help="pilot mode: windows per language")
    ap.add_argument("--target-per-lang", type=int, default=0, help="collect mode: accepted answers per language")
    ap.add_argument("--retries", type=int, default=2, help="pilot mode: sampled attempts after the greedy one")
    ap.add_argument("--max-tries-factor", type=float, default=6.0,
                    help="collect mode: stop drawing windows of a novel after this many times its quota "
                    "(a language the model almost never writes for that novel is left short, not endless)")
    ap.add_argument("--prompt-style", choices=list(STYLES), default="plain")
    ap.add_argument("--use-glossary", action="store_true",
                    help="inject matching entries from glossary_multilang.json into Stage 2 prompts")
    ap.add_argument("--adapter", default="ft_final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run, embed = load_tools(args.adapter, batch=args.batch)
    (collect if args.target_per_lang else pilot)(args, run, embed, out_dir)
    print("done", flush=True)


if __name__ == "__main__":
    main()
