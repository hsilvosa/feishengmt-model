"""DPO preference tuning on COMET-scored translation pairs, continuing from the Stage 2 multilingual LoRA adapter.

Loss per pair: -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))) + nll_weight * NLL(chosen) per token
(the NLL term, as in RPO, keeps the model from drifting away from good translations while pushing rejected ones down).
The reference model is the starting adapter: its log-probs are computed once before training and cached
(<out>_ref_logps.pt), so only one model sits in memory. Resumable: checkpoints every --ckpt_every_min minutes and
when a PAUSE file appears in the working directory (exit 3); rerun the same command to continue.

Usage:
  python scripts/train/train_dpo.py --prefs work/prefs.jsonl --init work/ft_bwb_multi --out work/ft_bwb_dpo
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from webnovel_mt import config

MT = config.WORK
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--base", default="tencent/Hy-MT2-1.8B")
ap.add_argument("--prefs", default=str(MT / "prefs.jsonl"))
ap.add_argument("--init", default=str(MT / "ft_bwb_multi"))
ap.add_argument("--out", default=str(MT / "ft_bwb_dpo"))
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--nll_weight", type=float, default=0.2)
ap.add_argument("--lr", type=float, default=5e-6)
ap.add_argument("--accum", type=int, default=16, help="pairs per optimizer step")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--ckpt_every_min", type=float, default=30)
ap.add_argument("--dry_run", action="store_true")
ap.add_argument("--max_minutes", type=float, default=0, help="checkpoint and stop after this many minutes (exit 3)")
args = ap.parse_args()

rng = random.Random(0)
PAUSE = Path(args.out).resolve().parent / "PAUSE"

pairs = [json.loads(line) for line in open(args.prefs, encoding="utf-8")]
if args.dry_run:
    pairs = pairs[:4]
tok = AutoTokenizer.from_pretrained(args.base)
model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
eos = model.generation_config.eos_token_id
eos = eos[0] if isinstance(eos, list) else eos
pad = tok.pad_token_id if tok.pad_token_id is not None else eos
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = PeftModel.from_pretrained(model, args.init, is_trainable=True)
causal = model.base_model.model


def encode(prompt, answer):
    p = tok(tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False),
            add_special_tokens=False)["input_ids"]
    a = tok(answer.strip(), add_special_tokens=False)["input_ids"] + [eos]
    return (p + a)[:2048], ([-100] * len(p) + a)[:2048]


enc = [(encode(x["prompt"], x["chosen"]), encode(x["prompt"], x["rejected"])) for x in pairs]
print(f"pairs {len(enc)}, mean tokens per sequence {sum(len(c[0]) + len(r[0]) for c, r in enc) / (2 * len(enc)):.0f}", flush=True)


def collate(seqs):
    L = max(len(i) for i, _ in seqs)
    ids = torch.full((len(seqs), L), pad)
    lab = torch.full((len(seqs), L), -100)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for k, (i, l) in enumerate(seqs):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids.cuda(), lab.cuda(), att.cuda()


def _tok_logp(h, y):
    return torch.log_softmax(causal.lm_head(h).float(), -1).gather(-1, y[:, None])[:, 0]


def seq_logps(seqs):
    """Sum of answer-token log-probs per sequence, and answer lengths."""
    ids, lab, att = collate(seqs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hid = causal.model(input_ids=ids, attention_mask=att).last_hidden_state
    out, lens = [], []
    for b in range(ids.size(0)):
        m = lab[b, 1:] != -100
        h, y = hid[b, :-1][m], lab[b, 1:][m]
        tot = 0.0
        for s in range(0, h.size(0), 512):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot = tot + checkpoint(_tok_logp, h[s:s + 512], y[s:s + 512], use_reentrant=False).sum()
        out.append(tot)
        lens.append(int(m.sum()))
    return torch.stack(out), lens


# ---- reference log-probs (starting adapter), cached -----------------------------------------------------------
ref_path = Path(args.out + "_ref_logps.pt")
if ref_path.exists() and not args.dry_run:
    ref = torch.load(ref_path)
else:
    model.eval()
    ref, t = [], time.time()
    with torch.no_grad():
        for k, (c, r) in enumerate(enc):
            ref.append(seq_logps([c, r])[0].float().cpu())
            if k % 500 == 0:
                print(f"  reference log-probs {k}/{len(enc)} {time.time() - t:.0f}s", flush=True)
    ref = torch.stack(ref)
    if not args.dry_run:
        torch.save(ref, ref_path)
print("reference log-probs ready", tuple(ref.shape), flush=True)

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
order = [i for _ in range(args.epochs) for i in rng.sample(range(len(enc)), len(enc))]
n_steps = max(1, len(order) // args.accum)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * n_steps))) * max(0.0, 1 - s / n_steps))
ckpt = args.out + "_ckpt"
start = 0
if os.path.exists(f"{ckpt}/state.pt") and not args.dry_run:
    st = torch.load(f"{ckpt}/state.pt", weights_only=False)
    set_peft_model_state_dict(model, load_file(f"{ckpt}/adapter_model.safetensors"))
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    start = st["step"]
    torch.set_rng_state(st["rng"])
    torch.cuda.set_rng_state(st["cuda_rng"])
    print(f"resumed at step {start}/{n_steps}", flush=True)


def save_ckpt(step):
    model.save_pretrained(ckpt)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state()}, f"{ckpt}/state.tmp")
    os.replace(f"{ckpt}/state.tmp", f"{ckpt}/state.pt")
    print(f"checkpoint saved at step {step}", flush=True)


model.train()
torch.cuda.reset_peak_memory_stats()
t0 = last = time.time()
print(f"optimizer steps planned: {n_steps}", flush=True)
for step in range(start, n_steps):
    if args.max_minutes and time.time() - t0 > 60 * args.max_minutes and not args.dry_run:
        save_ckpt(step)
        print("time budget reached; rerun the same command to continue", flush=True)
        sys.exit(3)
    if PAUSE.exists() and not args.dry_run:
        save_ckpt(step)
        print("PAUSED; rerun the same command to resume", flush=True)
        sys.exit(3)
    acc = {"loss": 0.0, "margin": 0.0, "win": 0}
    for i in order[step * args.accum:(step + 1) * args.accum]:
        c, r = enc[i]
        lp, lens = seq_logps([c, r])
        logits = args.beta * ((lp[0] - ref[i][0].cuda()) - (lp[1] - ref[i][1].cuda()))
        loss = -torch.nn.functional.logsigmoid(logits) + args.nll_weight * (-lp[0] / lens[0])
        (loss / args.accum).backward()
        acc["loss"] += loss.item() / args.accum
        acc["margin"] += logits.item() / args.beta / args.accum
        acc["win"] += int(logits.item() > 0)
    if args.dry_run:
        print(f"dry run: loss {acc['loss']:.3f}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
              f"{time.time() - t0:.1f}s for {min(args.accum, len(enc))} pairs; no update, nothing saved", flush=True)
        sys.exit(0)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    if step % 5 == 0 or step == n_steps - 1:
        print(f"step {step + 1}/{n_steps} loss {acc['loss']:.3f} logp-margin {acc['margin']:.2f} "
              f"chosen-preferred {acc['win']}/{args.accum} elapsed {time.time() - t0:.0f}s "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    if time.time() - last > 60 * args.ckpt_every_min and step < n_steps - 1:
        save_ckpt(step + 1)
        last = time.time()
model.save_pretrained(args.out)
print("saved adapter to", args.out, json.dumps({"steps": n_steps, "seconds": round(time.time() - t0)}), flush=True)
