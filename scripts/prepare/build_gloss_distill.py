"""Build context-distillation dataset (work/gloss_distill.jsonl) from BWB train books (id <= 300)
using feishengmt v1.2 GGUF + v2 glossary as teacher.

Strict anti-leakage: drops any window sharing a 20-char ZH shingle with results/term_eval_v2.json
or data/test/**/*.chs.txt.
"""
import argparse
import collections
import json
import os
import pathlib
import random
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from webnovel_mt import config, glossary, perturb, windows

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
GENRE_MARKERS = (
    "修为", "灵气", "灵石", "丹田", "真元", "元婴", "金丹", "筑基", "炼气",
    "神识", "法宝", "阵法", "丹药", "秘境", "储物", "宗门", "长老", "掌门",
    "师兄", "师弟", "前辈", "晚辈", "道友", "武功", "内力", "江湖", "玄气",
)
FP_TERMS = ("雪松", "逆流", "狐仙", "仙鹤", "王庭", "长毛")
DISTRACTORS = [
    ("青云剑", "Azure Cloud Sword"),
    ("玄冥宗", "Mystic Nether Sect"),
    ("赤炎诀", "Crimson Flame Art"),
    ("天机阁", "Heavenly Secret Pavilion"),
    ("紫霄殿", "Purple Cloud Hall"),
]
LANGS = {
    "fr": ("法语", "French"),
    "pt": ("葡萄牙语", "Portuguese"),
    "es": ("西班牙语", "Spanish"),
    "id": ("印尼语", "Indonesian"),
    "ja": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
}
OVERRIDE_SPECS = [
    ("师兄", "Martial Brother"),
    ("师兄", "Shixiong"),
    ("师弟", "Shidi"),
    ("师弟", "Younger Martial Brother"),
    ("师姐", "Elder Sister"),
    ("师姐", "Shijie"),
    ("师妹", "Shimei"),
    ("师叔", "Sect Uncle"),
    ("金丹", "Gold Core"),
    ("金丹", "Aurous Core"),
    ("储物袋", "bag of holding"),
    ("真元", "primeval essence"),
    ("灵石", "spirit crystals"),
    ("秘境", "secret realm"),
    ("修为", "cultivation"),
    ("筑基", "Foundation Building"),
    ("元婴", "Nascent Divinity"),
    ("前辈", "Elder"),
    ("道友", "Daoist Friend"),
    ("宗主", "Sect Leader"),
    ("掌门", "Sect Master"),
]


def norm(s):
    return re.sub(r"\s+", "", s)


def build_leak_guard():
    eval_sh = set()
    eval_texts = []
    tv2 = pathlib.Path("results/term_eval_v2.json")
    if tv2.exists():
        for it in json.loads(tv2.read_text(encoding="utf-8"))["items"]:
            eval_texts.append(it["zh"])
    for p in pathlib.Path("data/test").rglob("*.chs.txt"):
        eval_texts.extend(ln for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
    for txt in eval_texts:
        t = norm(txt)
        for i in range(0, max(0, len(t) - 19)):
            eval_sh.add(hash(t[i:i + 20]))
    return eval_sh


def leaks(zh, eval_sh):
    t = norm(zh)
    return any(hash(t[i:i + 20]) in eval_sh for i in range(0, max(0, len(t) - 19)))


def start_server(gguf, port=8099, parallel=4):
    os.environ.setdefault(
        "LLAMA_CPP_BIN",
        r"C:\Users\Usuario\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe",
    )
    srv = subprocess.Popen(
        [
            config.llama_bin("llama-server"),
            "-m", gguf, "-ngl", "99", "-c", "16384", "-np", str(parallel),
            "--port", str(port), "--jinja", "--no-webui",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    for _ in range(150):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            break
        except OSError:
            time.sleep(1.5)
    else:
        srv.kill()
        raise RuntimeError("llama-server failed to start")

    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

    def one(prompt):
        body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 700}).encode()
        req = urllib.request.Request(endpoint, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            print(f"  [warn] llama-server request failed: {exc}", flush=True)
            return ""

    def run(prompts):
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            return list(pool.map(one, prompts))

    return run, srv.kill


def make_windows_from_book(chs_path, max_wins=140):
    lines = chs_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    wins = []
    for cl in lines:
        paras = [perturb.clean_zh(s) for s in cl.split("<sep>") if s.strip()]
        # Skip chapter header lines
        paras = [p for p in paras if len(p) >= 12 and not re.match(r"^第[零一二三四五六七八九十百千万0-9]+[章卷回节]", p)]
        i = 0
        while i < len(paras):
            buf = [paras[i]]
            tot = len(paras[i])
            j = i + 1
            while j < len(paras) and len(buf) < 3 and tot + len(paras[j]) <= 340:
                buf.append(paras[j])
                tot += len(paras[j])
                j += 1
            src = "\n".join(buf)
            if 25 <= len(src) <= 360:
                wins.append((src, len(buf)))
            i = j
            if len(wins) >= max_wins:
                return wins
    return wins


def extract_novel_entities(chs_path, enu_path, core_keys):
    """Extract clean 2-4 char ZH -> 2-word TitleCase EN entity pairs from one book."""
    cl = chs_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    el = enu_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    en_name_re = re.compile(r"\b([A-Z][a-z]{1,12} [A-Z][a-z]{1,12})\b")
    zh_cand_re = re.compile(r"[\u4e00-\u9fff]{2,4}")
    pairs = []
    for c_l, e_l in zip(cl[:120], el[:120]):
        zs = [s.strip() for s in c_l.split("<sep>") if s.strip()]
        es = [s.strip() for s in e_l.split("<sep>") if s.strip()]
        if len(zs) != len(es):
            continue
        for z, e in zip(zs, es):
            if 15 <= len(z) <= 200 and en_name_re.search(e):
                pairs.append((z, e))
    if len(pairs) < 20:
        return {}
    en_df = collections.Counter()
    zh_df = collections.Counter()
    co = collections.defaultdict(collections.Counter)
    for z, e in pairs:
        ens = set(en_name_re.findall(e))
        zhs = {w for w in set(zh_cand_re.findall(z)) if w not in core_keys}
        for en in ens:
            en_df[en] += 1
        for zh in zhs:
            zh_df[zh] += 1
            for en in ens:
                co[zh][en] += 1
    out = {}
    for zh, cnt in zh_df.items():
        if cnt < 5:
            continue
        en, v = co[zh].most_common(1)[0]
        if v >= 5 and v / cnt >= 0.70 and v / max(1, en_df[en]) >= 0.65:
            # Skip generic English phrases
            if en.split()[0] in {"The", "This", "That", "When", "After", "Before", "However", "Although", "Because"}:
                continue
            out[zh] = en
    return out


def multilang_valid(lang, src, n_lines, out):
    lines = [x for x in out.split("\n") if x.strip()]
    if len(lines) != n_lines or len(out) > 7 * len(src) + 40:
        return False
    if lang != "ja" and CJK.search(out):
        return False
    if lang == "ja" and not KANA.search(out):
        return False
    if lang == "ko" and not HANGUL.search(out):
        return False
    if lang in ("fr", "pt", "es", "id"):
        low = " " + out.lower() + " "
        if sum(w in low for w in (" the ", " and ", " with ", " that ", " was ")) >= 2:
            return False
    words = out.split()
    grams = {}
    for i in range(len(words) - 5):
        g = tuple(words[i:i + 6])
        grams[g] = grams.get(g, 0) + 1
    return not grams or max(grams.values()) < 4


def term_present(en_target, out):
    low = out.lower()
    t = en_target.lower()
    if t in low:
        return True
    # Allow plural 's' or minor hyphen/space
    if t.rstrip("s") in low:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="dist/gguf/feishengmt-Q4_K_M.gguf")
    ap.add_argument("--out", default="work/gloss_distill.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    eval_sh = build_leak_guard()
    core = glossary.load_glossary("core")

    td = pathlib.Path("data/train/train")
    genre_books = []
    modern_books = []
    for p in sorted(td.glob("*.chs")):
        if not p.stem.isdigit() or int(p.stem) > 300:
            continue
        sample = "\n".join(p.read_text(encoding="utf-8", errors="ignore").splitlines()[:15])
        hits = sum(1 for m in GENRE_MARKERS if m in sample)
        if hits >= 5:
            genre_books.append(p)
        elif hits == 0 and not any(m in sample for m in ("修炼", "功法", "灵力", "妖兽", "丹药")):
            modern_books.append(p)

    print(f"Books id<=300: {len(genre_books)} genre, {len(modern_books)} modern", flush=True)

    genre_wins = []
    for p in genre_books:
        for z, nl in make_windows_from_book(p, max_wins=140):
            if not leaks(z, eval_sh):
                genre_wins.append((p.stem, z, nl))
    modern_wins = []
    for p in modern_books[:60]:
        for z, nl in make_windows_from_book(p, max_wins=40):
            if not leaks(z, eval_sh):
                modern_wins.append((p.stem, z, nl))

    rng.shuffle(genre_wins)
    rng.shuffle(modern_wins)
    print(f"Leak-free pool: {len(genre_wins)} genre windows, {len(modern_wins)} modern windows", flush=True)

    used_zh = set()
    jobs = []  # (block, student_prompt_fn_or_str, teacher_prompt, zh, n_lines, check_en, lang)

    # ---- Block A: Distill v2_core + time_units (~2100 target -> queue ~2500) ----
    # Index genre windows by term (longest first)
    time_pats = [
        ("半个时辰", "an hour"), ("一两个时辰", "two to four hours"), ("两三个时辰", "four to six hours"),
        ("数个时辰", "several hours"), ("几个时辰", "several hours"),
        ("半炷香", "half an incense stick"), ("一炷香", "incense stick"),
        ("一盏茶", "cup of tea"), ("一刻钟", "quarter of an hour"),
        ("个时辰", "hours"),
    ]
    for pat, expect in time_pats:
        cap = 45 if pat == "个时辰" else 30
        cands = [(bk, z, nl) for bk, z, nl in genre_wins if pat in z and z not in used_zh]
        for bk, z, nl in cands[:cap]:
            used_zh.add(z)
            ents = glossary.entries_for(z)
            t_prompt = glossary.build_prompt(z, ents)
            z_stu = perturb.to_quote_style(z, "corner") if rng.random() < 0.20 else z
            s_prompt = glossary.PLAIN.format(src=z_stu)
            jobs.append(("distill_time", s_prompt, t_prompt, z, nl, expect, "en"))

    # Stratified over all 175 core terms (sorted longest first so rare multi-char terms get slots first)
    for term in sorted(core, key=len, reverse=True):
        en_target = core[term]
        cands = [(bk, z, nl) for bk, z, nl in genre_wins if term in z and z not in used_zh]
        # Prefer windows where term isn't masked out by a longer term
        picked = 0
        for bk, z, nl in cands:
            ents = glossary.entries_for(z)
            if not any(k == term for k, _ in ents):
                continue
            used_zh.add(z)
            t_prompt = glossary.build_prompt(z, ents)
            z_stu = perturb.to_quote_style(z, "corner") if rng.random() < 0.20 else z
            s_prompt = glossary.PLAIN.format(src=z_stu)
            jobs.append(("distill_core", s_prompt, t_prompt, z, nl, en_target, "en"))
            picked += 1
            if picked >= 14:
                break

    print(f"Queued Block A (distill): {len(jobs)}", flush=True)

    # ---- Block B1: Convention overrides (~420 queued -> ~350 accepted) ----
    n_b1 = 0
    for term, forced_en in OVERRIDE_SPECS:
        cands = [(bk, z, nl) for bk, z, nl in genre_wins if term in z and z not in used_zh]
        for bk, z, nl in cands[:20]:
            used_zh.add(z)
            ents = glossary.entries_for(z, extra={term: forced_en})
            t_prompt = glossary.build_prompt(z, ents)
            stu_ents = list(ents)
            if rng.random() < 0.20 and len(stu_ents) < glossary.MAX_ENTRIES:
                dist = rng.choice(DISTRACTORS)
                if dist[0] not in z and dist not in stu_ents:
                    stu_ents.append(dist)
                    rng.shuffle(stu_ents)
            s_prompt = glossary.build_prompt(z, stu_ents)
            jobs.append(("override", s_prompt, t_prompt, z, nl, forced_en, "en"))
            n_b1 += 1
    print(f"Queued Block B1 (override): {n_b1}", flush=True)

    # ---- Block B2: Novel entities (~380 queued) ----
    n_b2 = 0
    core_keys = set(core.keys())
    rng.shuffle(genre_books)
    for p in genre_books[:35]:
        if n_b2 >= 380:
            break
        enu = p.with_suffix(".enu")
        if not enu.exists():
            continue
        ents_map = extract_novel_entities(p, enu, core_keys)
        if not ents_map:
            continue
        bk_wins = [(z, nl) for bk, z, nl in genre_wins if bk == p.stem and z not in used_zh]
        per_bk = 0
        for z, nl in bk_wins:
            matched = {k: v for k, v in ents_map.items() if k in z}
            if not matched:
                continue
            used_zh.add(z)
            first_k, first_v = next(iter(matched.items()))
            ents = glossary.entries_for(z, extra=matched)
            t_prompt = glossary.build_prompt(z, ents)
            s_prompt = glossary.build_prompt(z, ents)
            jobs.append(("novel_entity", s_prompt, t_prompt, z, nl, first_v, "en"))
            n_b2 += 1
            per_bk += 1
            if per_bk >= 16 or n_b2 >= 380:
                break
    print(f"Queued Block B2 (novel_entity): {n_b2}", flush=True)

    # ---- Block C1: Replay modern + FP traps (~320 queued) ----
    n_c1 = 0
    fp_pool = [(bk, z, nl) for bk, z, nl in (modern_wins + genre_wins)
               if any(t in z for t in FP_TERMS) and "蛊" not in z and z not in used_zh]
    for bk, z, nl in fp_pool[:130]:
        used_zh.add(z)
        p_plain = glossary.PLAIN.format(src=z)
        jobs.append(("replay_fp", p_plain, p_plain, z, nl, None, "en"))
        n_c1 += 1
    for bk, z, nl in modern_wins:
        if n_c1 >= 320:
            break
        if z in used_zh:
            continue
        used_zh.add(z)
        p_plain = glossary.PLAIN.format(src=z)
        jobs.append(("replay_modern", p_plain, p_plain, z, nl, None, "en"))
        n_c1 += 1
    print(f"Queued Block C1 (replay EN/FP): {n_c1}", flush=True)

    # ---- Block C2: Multilingual replay (~240 queued -> ~180 accepted) ----
    n_c2 = 0
    lang_keys = list(LANGS.keys())
    mix_pool = [(bk, z, nl) for bk, z, nl in (modern_wins + genre_wins) if z not in used_zh]
    rng.shuffle(mix_pool)
    for bk, z, nl in mix_pool:
        if n_c2 >= 240:
            break
        used_zh.add(z)
        lg = lang_keys[n_c2 % len(lang_keys)]
        lname = LANGS[lg][n_c2 % 2]
        mp = f"将以下文本翻译为{lname}，注意只需要输出翻译后的结果，不要额外解释：\n\n{z}"
        jobs.append((f"replay_{lg}", mp, mp, z, nl, None, lg))
        n_c2 += 1
    print(f"Queued Block C2 (multilang): {n_c2} | Total jobs: {len(jobs)}", flush=True)

    # Run teacher llama-server with incremental disk cache
    cache_path = pathlib.Path("work/gloss_distill_raw_cache.jsonl")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    raw_cache = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                raw_cache[row["p"]] = row["o"]
        print(f"Loaded {len(raw_cache)} cached teacher outputs", flush=True)

    run, stop = start_server(args.gguf, port=args.port, parallel=4)
    try:
        t0 = time.time()
        missing = []
        seen_m = set()
        for j in jobs:
            tp = j[2]
            if tp not in raw_cache and tp not in seen_m:
                seen_m.add(tp)
                missing.append(tp)
        print(f"Need to generate {len(missing)}/{len(jobs)} teacher prompts", flush=True)
        with cache_path.open("a", encoding="utf-8") as cf:
            for s in range(0, len(missing), 64):
                batch_p = missing[s:s + 64]
                batch_o = run(batch_p)
                for tp, out in zip(batch_p, batch_o):
                    raw_cache[tp] = out
                    if out:
                        cf.write(json.dumps({"p": tp, "o": out}, ensure_ascii=False) + "\n")
                cf.flush()
                done = min(s + 64, len(missing))
                if done % 512 == 0 or done >= len(missing):
                    print(f"  Teacher generated {done}/{len(missing)} in {time.time() - t0:.1f}s", flush=True)
        outs = [raw_cache.get(j[2], "") for j in jobs]
    finally:
        stop()

    kept = []
    counts = collections.Counter()
    dropped = collections.Counter()
    for (blk, s_prompt, _, z, nl, check_en, lang), out in zip(jobs, outs):
        if lang == "en":
            if not windows.valid(z, nl, out):
                dropped[f"{blk}:valid"] += 1
                continue
            if check_en and not term_present(check_en, out):
                dropped[f"{blk}:term"] += 1
                continue
        else:
            if not multilang_valid(lang, z, nl, out):
                dropped[f"{blk}:ml_valid"] += 1
                continue
        kept.append({"block": blk, "prompt": s_prompt, "target": out})
        counts[blk] += 1

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
    print(f"Saved {len(kept)}/{len(jobs)} examples to {out_path}")
    print("Kept by block:", dict(counts))
    print("Dropped:", dict(dropped))


if __name__ == "__main__":
    main()
