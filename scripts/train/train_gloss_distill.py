"""Lightweight LoRA context-distillation SFT on top of merged feishengmt v1.2 (dist/model).

Trains on pre-formatted {prompt, target} pairs in work/gloss_distill.jsonl using
answer-token-only chunked cross-entropy + SDPA attention + gradient checkpointing.
"""
import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="dist/model")
    ap.add_argument("--data", default="work/gloss_distill.jsonl")
    ap.add_argument("--out", default="work/ft_v12_gloss_baked")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--tok_budget", type=int, default=2048)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = [json.loads(ln) for ln in open(args.data, encoding="utf-8") if ln.strip()]
    print(f"Loaded {len(rows)} distillation examples from {args.data}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True, attn_implementation="sdpa"
    )
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()
    causal = model.base_model.model

    enc = []
    for r in rows:
        p_txt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, tokenize=False)
        p = tok(p_txt, add_special_tokens=False)["input_ids"]
        a = tok(r["target"].strip(), add_special_tokens=False)["input_ids"] + [eos]
        enc.append(((p + a)[:2048], ([-100] * len(p) + a)[:2048]))

    print(f"Encoded {len(enc)} examples, mean tokens={round(sum(len(i) for i, _ in enc) / len(enc))}, "
          f"total tokens={sum(len(i) for i, _ in enc)}", flush=True)

    def batches():
        idx = list(range(len(enc)))
        rng.shuffle(idx)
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
        ids = torch.full((len(b), L), pad)
        lab = torch.full((len(b), L), -100)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for k, j in enumerate(b):
            i, l = enc[j]
            ids[k, :len(i)] = torch.tensor(i)
            lab[k, :len(l)] = torch.tensor(l)
            att[k, :len(i)] = 1
        return ids.cuda(), lab.cuda(), att.cuda()

    def ce_chunk(h, y):
        return torch.nn.functional.cross_entropy(causal.lm_head(h).float(), y, reduction="sum")

    def loss_sum(ids, lab, att):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hid = causal.model(input_ids=ids, attention_mask=att).last_hidden_state
        m = lab[:, 1:] != -100
        h, y = hid[:, :-1][m], lab[:, 1:][m]
        tot = 0.0
        for s in range(0, h.size(0), 1024):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot = tot + checkpoint(ce_chunk, h[s:s + 1024], y[s:s + 1024], use_reentrant=False)
        return tot

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    all_mb = [mb for _ in range(args.epochs) for mb in batches()]
    n_steps = max(1, len(all_mb) // args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.10 * n_steps))) * max(0.0, 1 - s / max(1, n_steps))
    )
    print(f"Micro-batches: {len(all_mb)}, optimizer steps: {n_steps}", flush=True)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    real_tok = 0
    for step in range(n_steps):
        mbs = all_mb[step * args.accum:(step + 1) * args.accum]
        n_lab = sum(sum(1 for x in enc[j][1] if x != -100) for mb in mbs for j in mb)
        tot = 0.0
        for mb in mbs:
            ids, lab, att = collate(mb)
            loss = loss_sum(ids, lab, att) / n_lab
            loss.backward()
            tot += loss.item()
            real_tok += int(att.sum())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        el = time.time() - t0
        if step % 10 == 0 or step == n_steps - 1:
            print(f"step {step + 1}/{n_steps} loss {tot:.3f} elapsed {el:.0f}s "
                  f"real {real_tok / el:.0f} tok/s peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)

    model.save_pretrained(args.out)
    print(f"Saved adapter to {args.out} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
