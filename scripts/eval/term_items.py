"""Terminology check: for test segments containing a source term, how often does each model output the English
rendering that the reference uses? Usage: python term_eval.py   (compares base, ft_hy (5k+1k), ft_s20k (20k+1k))"""
import json
import random
import re
import time

import pyarrow as pa
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import config  # noqa: E402

R = str(config.corpus_root())
repo = "tencent/Hy-MT2-1.8B"
PROMPT = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
TERMS = {  # source term -> regex of the English rendering expected when the reference uses it
    "前辈": r"[Ss]enior", "晚辈": r"[Jj]unior", "道友": r"Fellow Daoist", "魔道": r"[Dd]emonic",
    "蛊师": r"Gu Master", "蛊仙": r"Gu Immortal", "师兄": r"Brother|Senior", "师弟": r"Junior|Brother",
    "师姐": r"Sister|Senior", "贤侄": r"Junior|[Nn]ephew", "时辰": r"hour|double",
}
test = pa.ipc.open_stream(pa.memory_map(f"{R}/wuxia_selected_100000_v2/test/data-00000-of-00001.arrow")).read_all().to_pylist()
rng = random.Random(3)
items = []
for t, pat in TERMS.items():
    rows = [r for r in test if t in r["zh"] and re.search(pat, r["en"]) and len(r["zh"]) <= 150]
    for r in rng.sample(rows, min(30, len(rows))):
        items.append({"term": t, "zh": r["zh"], "en": r["en"]})
print("segments per term:", {t: sum(i["term"] == t for i in items) for t in TERMS}, flush=True)

tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
tok.padding_side = "left"


def translate(model, srcs):
    out = {}
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    for b in range(0, len(order), 16):
        idx = order[b:b + 16]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(src=srcs[i])}],
                                           add_generation_prompt=True, tokenize=False) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=200, do_sample=False)
        for i, o in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            out[i] = tok.decode(o, skip_special_tokens=True).strip()
    return [out[i] for i in range(len(srcs))]


res = {}
for name, adapter in [("base", None), ("5k+1k", "ft_hy"), ("20k+1k", "ft_s20k")]:
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()
    if adapter:
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()
    t0 = time.time()
    res[name] = translate(m, [i["zh"] for i in items])
    print(name, "done in", round(time.time() - t0), "s", flush=True)
    del m
    torch.cuda.empty_cache()

summary = {}
for t, pat in TERMS.items():
    idx = [k for k, i in enumerate(items) if i["term"] == t]
    summary[t] = {"n": len(idx), **{n: round(100 * sum(bool(re.search(pat, res[n][k])) for k in idx) / len(idx)) for n in res}}
print(json.dumps(summary, ensure_ascii=False, indent=1))
json.dump({"items": items, "hyp": res, "summary": summary}, open(f"{config.WORK.as_posix()}/term_eval.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
