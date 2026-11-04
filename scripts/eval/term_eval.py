"""Honorific/term hit rate for one adapter, plain vs glossary prompt, on term_eval.json items.
Usage: python term_eval.py <adapter_dir> <tag>   -> term3_<tag>.json"""
import json
import re
import sys

import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import glossary
from webnovel_mt import config  # noqa: E402

adapter, tag = sys.argv[1], sys.argv[2]
repo = "tencent/Hy-MT2-1.8B"
items = json.load(open(f"{config.WORK.as_posix()}/term_eval.json", encoding="utf-8"))["items"]
CANON = {"前辈": r"[Ss]enior", "晚辈": r"[Jj]unior", "道友": r"Fellow Daoist", "魔道": r"[Dd]emonic", "蛊师": r"Gu Master",
         "蛊仙": r"Gu Immortal", "师兄": r"Senior Brother", "师弟": r"Junior Brother", "师姐": r"Senior Sister",
         "贤侄": r"Junior"}
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()
if adapter != "none":
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()


def translate(srcs, gloss):
    out = {}
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    for b in range(0, len(order), 16):
        idx = order[b:b + 16]
        ps = [tok.apply_chat_template([{"role": "user", "content": glossary.build_prompt(srcs[i], glossary.entries_for(srcs[i]))
                                        if gloss else glossary.PLAIN.format(src=srcs[i])}],
                                      add_generation_prompt=True, tokenize=False) for i in idx]
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=200, do_sample=False)
        for i, o in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            out[i] = tok.decode(o, skip_special_tokens=True).strip()
    return [out[i] for i in range(len(srcs))]


res = {"plain": translate([i["zh"] for i in items], False), "gloss": translate([i["zh"] for i in items], True)}
rows = {}
for t, pat in CANON.items():
    idx = [k for k, i in enumerate(items) if i["term"] == t]
    rows[t] = {"n": len(idx), **{k: round(100 * sum(bool(re.search(pat, v[j])) for j in idx) / len(idx)) for k, v in res.items()}}
chrf = {k: round(sacrebleu.corpus_chrf(v, [[i["en"] for i in items]]).score, 1) for k, v in res.items()}
print(json.dumps({"rows": rows, "chrF": chrf}, ensure_ascii=False))
json.dump({"hyp": res, "rows": rows, "chrf": chrf}, open(f"{config.WORK.as_posix()}/term3_{tag}.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
