"""Chapter-level translation test. Usage: python chapter_eval.py <tag> [adapter_dir|none]
Modes: whole = whole chapter in one generation; windowed = ~250-char windows translated independently and joined."""
import json
import os
import re
import sys
import time

import sacrebleu
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import glossary
from webnovel_mt import config  # noqa: E402

MODES = os.environ.get("MODES", "both")  # both | windowed | whole
USE_GLOSS = bool(os.environ.get("GLOSS"))

tag = sys.argv[1]
adapter = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "none" else None
repo = "tencent/Hy-MT2-1.8B"
PROMPT = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
chapters = json.load(open(f"{config.WORK.as_posix()}/eval_chapters.json", encoding="utf-8"))

tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()
if adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()


def gen(srcs, max_new):
    def content(s):
        return glossary.build_prompt(s, glossary.entries_for(s)) if USE_GLOSS else PROMPT.format(src=s)
    prompts = [tok.apply_chat_template([{"role": "user", "content": content(s)}], add_generation_prompt=True,
                                       tokenize=False) for s in srcs]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
    res = []
    for o in out[:, enc["input_ids"].shape[1]:]:
        n = int((o != tok.pad_token_id).sum())
        res.append((tok.decode(o, skip_special_tokens=True).strip(), n))
    return res


def windows(zh, size=250):
    segs = [s for s in re.split(r"(?<=[。！？!?”」])\s*|\s+", zh) if s.strip()]
    out, cur = [], ""
    for s in segs:
        if cur and len(cur) + len(s) > size:
            out.append(cur)
            cur = ""
        cur += s
    if cur:
        out.append(cur)
    return out


def loops(text):
    w = text.split()
    grams = {}
    for i in range(len(w) - 7):
        g = " ".join(w[i:i + 8])
        grams[g] = grams.get(g, 0) + 1
    return max(grams.values()) if grams else 0


res = {"whole": {}, "windowed": {}}
stats = {"whole": {"sec": 0.0, "hit_max": 0}, "windowed": {"sec": 0.0}}
for ch in chapters:
    if MODES in ("both", "whole"):
        t0 = time.time()
        (h, n), = gen([ch["zh"]], 4800)
        stats["whole"]["sec"] += time.time() - t0
        stats["whole"]["hit_max"] += int(n >= 4800)
        res["whole"][ch["id"]] = h
    if MODES in ("both", "windowed"):
        t0 = time.time()
        outs = []
        if os.environ.get("QUOTES"):
            from webnovel_mt import docmt
            ps = docmt.pieces(ch["zh"])
            order = sorted(range(len(ps)), key=lambda i: len(ps[i][0]))
            tr = {}
            for b in range(0, len(order), 16):
                idx = order[b:b + 16]
                for i, (t, _) in zip(idx, gen([ps[i][0] for i in idx], 500)):
                    tr[i] = t
            stats["windowed"]["sec"] += time.time() - t0
            res["windowed"][ch["id"]] = docmt.assemble(ps, [tr[i] for i in range(len(ps))])
        else:
            ws = windows(ch["zh"])
            for b in range(0, len(ws), 8):
                outs += [t for t, _ in gen(ws[b:b + 8], 500)]
            stats["windowed"]["sec"] += time.time() - t0
            res["windowed"][ch["id"]] = " ".join(outs)
    print(ch["id"], "done", flush=True)

summary = {}
for mode in res:
    if not res[mode]:
        continue
    hyp = [res[mode][c["id"]] for c in chapters]
    ref = [[c["en"] for c in chapters]]
    summary[mode] = dict(BLEU=round(sacrebleu.corpus_bleu(hyp, ref).score, 1), chrF=round(sacrebleu.corpus_chrf(hyp, ref).score, 1),
                         len_ratio=round(sum(len(h.split()) for h in hyp) / sum(len(c["en"].split()) for c in chapters), 2),
                         max_8gram_repeat=max(loops(h) for h in hyp),
                         cjk_chars=sum(1 for h in hyp for ch_ in h if "\u4e00" <= ch_ <= "\u9fff"),
                         sec=round(stats[mode]["sec"]))
if "whole" in summary:
    summary["whole"]["hit_max_tokens"] = stats["whole"]["hit_max"]
print(json.dumps(summary))
json.dump({"summary": summary, "hyp": res}, open(f"{config.WORK.as_posix()}/out_chap_{tag}.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
