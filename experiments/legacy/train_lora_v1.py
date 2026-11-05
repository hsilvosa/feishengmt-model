# LEGACY (first LoRA script, used for the 2k/5k/10k/20k data-curve runs before the leakage guard and glossary were added; superseded by scripts/train/train_lora.py). Kept as the record of an earlier iteration; paths come from WEBNOVEL_WORK / WUXIA_CORPUS_ROOT.
# Renamed scripts in the repo: see docs/ITERATIONS.md.
"""Minimal LoRA fine-tuning loop for ZH->EN translation (no trl). Trains on train splits only.

Usage: python train_lora.py {index,hy} --n_sent 5000 --n_para 1000 [--steps N] [--out DIR]
--steps N stops after N optimizer steps (benchmark mode, nothing is saved unless --out is given).
"""
import os
import argparse
import json
import random
import time

import pyarrow as pa
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.environ["WUXIA_CORPUS_ROOT"]
CONFIGS = {
    "hy": dict(repo="tencent/Hy-MT2-1.8B", think=None,
               prompt="将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"),
    "index": dict(repo="IndexTeam/Index-Translate-2B", think=False,
                  prompt="请将以下文本翻译为英语，直接输出翻译结果，不要进行任何解释。\n\n{src}"),
}

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--n_sent", type=int, default=5000)
ap.add_argument("--n_para", type=int, default=1000)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--tok_budget", type=int, default=3072, help="max padded tokens per micro-batch")
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--out", default="")
args = ap.parse_args()
cfg = CONFIGS[args.model]
rng = random.Random(0)


def read(p):
    return pa.ipc.open_stream(pa.memory_map(p)).read_all().to_pylist()


sent = [r for r in read(f"{ROOT}/wuxia_selected_100000_v2/train/data-00000-of-00001.arrow")
        if 10 <= len(r["zh"]) <= 150 and r["en"].strip()]
para = [r for r in read(f"{ROOT}/chunk_data/train/data-00000-of-00001.arrow")
        if 150 <= len(r["zh"]) <= 400 and r["en"].strip()]
import re


def norm(s):
    return re.sub(r"\s+", "", s)


# Leakage guard: drop any training example that contains a sentence from the evaluation sample
_ev = json.load(open(os.environ.get("WEBNOVEL_WORK", "work") + "/sample.json", encoding="utf-8"))
eval_sents = set()
for it in _ev:
    eval_sents.add(norm(it["zh"]))
    eval_sents.update(norm(s) for s in re.split(r"[.。]\s*", it["zh"]) if len(s) >= 8)


def leaks(zh):
    return norm(zh) in eval_sents or any(norm(s) in eval_sents for s in re.split(r"[.。]\s*", zh) if len(s) >= 8)


n0, m0 = len(sent), len(para)
sent = [r for r in sent if not leaks(r["zh"])]
para = [r for r in para if not leaks(r["zh"])]
print(f"leakage filter removed {n0 - len(sent)} sentences and {m0 - len(para)} paragraphs", flush=True)
data = rng.sample(sent, args.n_sent) + rng.sample(para, args.n_para)
print(f"train pairs: {args.n_sent} sentences + {args.n_para} paragraphs", flush=True)

tok = AutoTokenizer.from_pretrained(cfg["repo"], trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(cfg["repo"], dtype=torch.bfloat16, device_map={"": 0},
                                             trust_remote_code=True)
eos = model.generation_config.eos_token_id
eos = eos[0] if isinstance(eos, list) else eos
print("eos id", eos, repr(tok.decode([eos])), flush=True)

model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()


def encode(r):
    kw = dict(add_generation_prompt=True, tokenize=False)
    if cfg["think"] is False:
        kw["enable_thinking"] = False
    prompt = tok.apply_chat_template([{"role": "user", "content": cfg["prompt"].format(src=r["zh"])}], **kw)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(r["en"].strip(), add_special_tokens=False)["input_ids"] + [eos]
    ids = (p + a)[:1024]
    labels = ([-100] * len(p) + a)[:1024]
    return ids, labels


enc = [encode(r) for r in data]
print("mean tokens/example:", sum(len(i) for i, _ in enc) / len(enc), "total:", sum(len(i) for i, _ in enc), flush=True)


def batches():
    idx = list(range(len(enc)))
    rng.shuffle(idx)
    # length-grouped micro-batches under a padded-token budget
    chunks = [sorted(idx[i:i + 256], key=lambda j: len(enc[j][0])) for i in range(0, len(idx), 256)]
    out = []
    for ch in chunks:
        cur = []
        for j in ch:
            if cur and (len(cur) + 1) * len(enc[j][0]) > args.tok_budget:
                out.append(cur)
                cur = []
            cur.append(j)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def collate(b):
    L = max(len(enc[j][0]) for j in b)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    ids = torch.full((len(b), L), pad)
    lab = torch.full((len(b), L), -100)
    att = torch.zeros((len(b), L), dtype=torch.long)
    for k, j in enumerate(b):
        i, l = enc[j]
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids.cuda(), lab.cuda(), att.cuda()


params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
all_mb = [mb for _ in range(args.epochs) for mb in batches()]
n_steps = len(all_mb) // args.accum
if args.steps:
    n_steps = min(n_steps, args.steps)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * n_steps))) * max(0.0, 1 - s / max(1, n_steps)) ** 1)
print(f"micro-batches: {len(all_mb)}, optimizer steps planned: {n_steps}", flush=True)

model.train()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
real_tok = pad_tok = 0
for step in range(n_steps):
    mbs = all_mb[step * args.accum:(step + 1) * args.accum]
    n_lab = sum(sum(1 for x in enc[j][1] if x != -100) for mb in mbs for j in mb)
    loss_sum = 0.0
    for mb in mbs:
        ids, lab, att = collate(mb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=att).logits
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
            ignore_index=-100, reduction="sum") / n_lab
        loss.backward()
        loss_sum += loss.item()
        real_tok += int(att.sum())
        pad_tok += ids.numel()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    el = time.time() - t0
    print(f"step {step + 1}/{n_steps} loss {loss_sum:.3f} elapsed {el:.0f}s "
          f"real {real_tok / el:.0f} tok/s padded {pad_tok / el:.0f} tok/s peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
          flush=True)

el = time.time() - t0
print(json.dumps(dict(model=args.model, steps=n_steps, seconds=round(el), real_tok_per_s=round(real_tok / el),
                      padded_tok_per_s=round(pad_tok / el), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))))
if args.out:
    model.save_pretrained(args.out)
    print("saved adapter to", args.out)
