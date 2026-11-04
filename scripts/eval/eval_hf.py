"""Zero-shot ZH->EN translation with one model on sample.json. Greedy decoding, thinking disabled.

Usage: python eval_hf.py {qwen,gemma,hy,index}
Output: out_<key>.json with per-item hypotheses plus timing and VRAM stats.
"""
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import config  # noqa: E402

EN_PROMPT = "Translate the following Chinese text into English. Output only the translation, without explanation.\n\n{src}"
CONFIGS = {
    "qwen": dict(repo="Qwen/Qwen3.5-2B", prompt=EN_PROMPT, think=False),
    "gemma": dict(repo="google/gemma-4-E2B-it", prompt=EN_PROMPT, think=None),
    "hy": dict(repo="tencent/Hy-MT2-1.8B", think=None,
               prompt="将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"),
    "index": dict(repo="IndexTeam/Index-Translate-2B", think=False,
                  prompt="请将以下文本翻译为英语，直接输出翻译结果，不要进行任何解释。\n\n{src}"),
}

key = sys.argv[1]
cfg = CONFIGS[key]
BATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 8
items = json.load(open(f"{config.WORK.as_posix()}/sample.json", encoding="utf-8"))

tok = AutoTokenizer.from_pretrained(cfg["repo"], trust_remote_code=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

t0 = time.time()
kwargs = dict(dtype=torch.bfloat16, trust_remote_code=True)
if key == "gemma":
    # 10 GB of weights (mostly per-layer embeddings): keep the rest of the 12 GB card free for the desktop
    kwargs.update(device_map="auto", max_memory={0: "6GiB", "cpu": "24GiB"})
else:
    kwargs.update(device_map={"": 0})
model = AutoModelForCausalLM.from_pretrained(cfg["repo"], **kwargs).eval()
ADAPTER = sys.argv[3] if len(sys.argv) > 3 else None
if ADAPTER:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()
load_s = time.time() - t0
print(f"loaded {cfg['repo']} in {load_s:.0f}s, vram {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)


def build(src):
    if os.environ.get("GLOSS"):
        from webnovel_mt import glossary
        content = glossary.build_prompt(src, glossary.entries_for(src))
    else:
        content = cfg["prompt"].format(src=src)
    msgs = [{"role": "user", "content": content}]
    kw = dict(add_generation_prompt=True, tokenize=False)
    if cfg["think"] is False:
        kw["enable_thinking"] = False
    return tok.apply_chat_template(msgs, **kw)


results = {}
torch.cuda.reset_peak_memory_stats()
t_gen = time.time()
n_tok = 0
order = sorted(range(len(items)), key=lambda i: len(items[i]["zh"]))
for b in range(0, len(order), BATCH):
    idx = order[b:b + BATCH]
    prompts = [build(items[i]["zh"]) for i in idx]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    max_new = 700 if items[idx[-1]]["kind"] == "paragraph" else 200
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
    gen = out[:, enc["input_ids"].shape[1]:]
    for i, g in zip(idx, gen):
        text = tok.decode(g, skip_special_tokens=True).strip()
        n_tok += int((g != tok.pad_token_id).sum())
        results[items[i]["id"]] = text
    print(f"{b + len(idx)}/{len(items)}  {time.time() - t_gen:.0f}s", flush=True)

gen_s = time.time() - t_gen
stats = dict(model=cfg["repo"], load_s=round(load_s), gen_s=round(gen_s, 1), gen_tokens=n_tok,
             tok_per_s_batched=round(n_tok / gen_s, 1), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
print(stats)
SUFFIX = ("_" + (sys.argv[4] if len(sys.argv) > 4 else "ft")) if ADAPTER else ""
json.dump({"stats": stats, "hyp": results}, open(config.WORK / f"out_{key}{SUFFIX}.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
