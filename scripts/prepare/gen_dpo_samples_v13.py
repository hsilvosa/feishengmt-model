"""Generate 8 candidates per pool window (1 greedy + 7 sampled) with Stage 2 HF adapter for v1.3 DPO.

Resumable part-by-part (200 windows/part -> part_NNNN.jsonl written atomically).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from webnovel_mt import glossary

PART = 200
N_SAMPLED = 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--novel-gloss", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    novel_gloss = (
        json.loads(Path(args.novel_gloss).read_text(encoding="utf-8"))
        if args.novel_gloss and Path(args.novel_gloss).exists()
        else {}
    )
    rows = [json.loads(ln) for ln in open(args.pool, encoding="utf-8") if ln.strip()]
    if args.limit:
        rows = rows[:args.limit]
    parts = [rows[i:i + PART] for i in range(0, len(rows), PART)]
    todo = [(k, p) for k, p in enumerate(parts) if not (out / f"part_{k:04d}.jsonl").exists()]
    print(f"{len(rows)} windows, {len(parts)} parts, {len(todo)} to do", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained("tencent/Hy-MT2-1.8B", trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        "tencent/Hy-MT2-1.8B", dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="sdpa",
    )
    lm = PeftModel.from_pretrained(lm, args.adapter).merge_and_unload().eval()

    t_start, n_done, n_tok = time.time(), 0, 0
    total_todo = sum(len(p) for _, p in todo)
    for k, part in todo:
        if args.max_minutes and time.time() - t_start > 60 * args.max_minutes:
            print(f"time budget reached after {n_done} windows; rerun to continue", flush=True)
            sys.exit(3)
        torch.manual_seed(1000 + k)
        recs = []
        part_sorted = sorted(enumerate(part), key=lambda x: len(x[1]["zh"]))
        for b in range(0, len(part_sorted), args.batch):
            chunk = [x[1] for x in part_sorted[b:b + args.batch]]
            prompts, ents_list = [], []
            for r in chunk:
                zh_clean = r.get("zh_clean", r["zh"])
                extra_raw = novel_gloss.get(r.get("novel", ""), {})
                extra = {
                    zk: ev for zk, ev in extra_raw.items()
                    if zk in zh_clean and ev.lower() in r["en"].lower()
                }
                ents = glossary.entries_for(zh_clean, extra=extra or None)
                ents_list.append(ents)
                prompts.append(glossary.build_prompt(r["zh"], ents))
            texts = [
                tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
                for p in prompts
            ]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            L = enc["input_ids"].shape[1]
            max_new = min(1000, int(L * 1.7) + 40)
            with torch.no_grad():
                g = lm.generate(**enc, max_new_tokens=max_new, do_sample=False)
                s = lm.generate(
                    **enc, max_new_tokens=max_new, do_sample=True,
                    temperature=0.9, top_p=0.95, num_return_sequences=N_SAMPLED,
                )
            greedy = [tok.decode(x[L:], skip_special_tokens=True).strip() for x in g]
            sampled = [tok.decode(x[L:], skip_special_tokens=True).strip() for x in s]
            n_tok += int((g[:, L:] != tok.pad_token_id).sum() + (s[:, L:] != tok.pad_token_id).sum())
            for i, (r, ents, p) in enumerate(zip(chunk, ents_list, prompts)):
                recs.append({
                    "id": r.get("id", f"part{k}_{i}"),
                    "zh": r["zh"],
                    "zh_clean": r.get("zh_clean", r["zh"]),
                    "en": r["en"],
                    "ents": ents,
                    "prompt": p,
                    "cands": [greedy[i]] + sampled[i * N_SAMPLED:(i + 1) * N_SAMPLED],
                })
        tmp = out / f"part_{k:04d}.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        tmp.replace(out / f"part_{k:04d}.jsonl")
        n_done += len(part)
        el = time.time() - t_start
        left = total_todo - n_done
        print(
            f"part {k}: {n_done}/{total_todo} windows in {el:.0f}s "
            f"({el / n_done:.2f} s/win, {n_tok / max(el, 1):.0f} tok/s), "
            f"ETA {left * el / n_done / 60:.1f}m",
            flush=True,
        )


if __name__ == "__main__":
    main()
