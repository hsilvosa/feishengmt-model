"""Evaluate a model on paragraph windows from scripts/prepare/build_dataset.py (valid_in.jsonl, eval_<novel>.jsonl).

Three ways to run the same windows:
  direct    the whole window (several paragraphs) is one prompt; the model must write the quotes and keep the paragraphs
  windows   the paragraph-window pipeline of webnovel_mt.windows end to end (quote carry-over, validation, retries)
  pipeline  today's site behaviour: split at quotation marks with docmt, translate pieces, re-insert quotes

Besides chrF/BLEU per variant (clean, traditional, corner quotes, both, split quote) it reports structure: balanced
quotes, same number of quotes as the reference, same number of paragraphs, Chinese left in the output, runaway output.
The gap between a variant and `clean` is the robustness to that form of the source.

Usage: python eval_blocks.py DATA.jsonl [DATA2.jsonl ...] --name NAME [--model DIR_OR_REPO] [--adapter DIR]
                             [--mode direct|pipeline] [--limit N] [--batch 12]
Output: $WEBNOVEL_WORK/blocks_eval_<NAME>.json
"""
import argparse
import json
import re
import time
from collections import defaultdict

import sacrebleu
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from webnovel_mt import config, docmt, glossary, perturb, windows

CJK = re.compile(r"[\u4e00-\u9fff]")


def load_model(model, adapter):
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if adapter:
        from peft import PeftModel

        lm = PeftModel.from_pretrained(lm, adapter).merge_and_unload()
    return tok, lm.eval()


def make_runner(tok, lm, batch):
    def run(prompts):
        out = {}
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": prompts[i]}], add_generation_prompt=True,
                                             tokenize=False) for i in idx]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
            max_new = min(1400, int(enc["input_ids"].shape[1] * 1.7) + 40)
            with torch.no_grad():
                gen = lm.generate(**enc, max_new_tokens=max_new, do_sample=False)
            for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
                out[i] = tok.decode(g, skip_special_tokens=True).strip()
            print(f"  {min(b + batch, len(order))}/{len(order)}", flush=True)
        return [out[i] for i in range(len(prompts))]

    return run


def start_gguf_runner(gguf, port=8098, parallel=4):
    """Serve a GGUF with llama-server (greedy) and return (run, stop) with the same `run(prompts)` interface."""
    import subprocess
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    srv = subprocess.Popen([config.llama_bin("llama-server"), "-m", gguf, "-ngl", "99", "-c", "16384", "-np", str(parallel),
                            "--port", str(port), "--jinja", "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(150):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            break
        except OSError:  # URLError is an OSError: the server is still loading
            time.sleep(2)
    else:
        srv.kill()
        raise RuntimeError("llama-server did not start")

    def one(prompt):
        body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 1400}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["message"]["content"].strip()

    def run(prompts):
        with ThreadPoolExecutor(parallel) as pool:
            return list(pool.map(one, prompts))

    return run, srv.kill


def translate_direct(rows, run):
    prompts = [glossary.build_prompt(r["zh"], glossary.entries_for(r["zh_clean"])) for r in rows]
    return run(prompts)


def translate_pipeline(rows, run):
    """Same as webnovel_mt.translate.translate_document, batched across all windows."""
    plans = [[docmt.pieces(line) if line.strip() else [] for line in r["zh"].split("\n")] for r in rows]
    srcs = [p[0] for plan in plans for line in plan for p in line]
    outs = iter(run([glossary.build_prompt(s, glossary.entries_for(s)) for s in srcs]))
    hyps = []
    for r, plan in zip(rows, plans):
        lines = [docmt.assemble(line, [next(outs) for _ in line]) if line else "" for line in plan]
        hyps.append("\n".join(lines))
    return hyps


def translate_windows_mode(rows, run):
    """The paragraph-window pipeline end to end (quote carry-over, validation, retries), one window as one document, all batched together."""
    return windows.translate_documents_windows([r["zh"] for r in rows], run)


def runaway(hyp, ref):
    words = hyp.split()
    grams = defaultdict(int)
    for i in range(len(words) - 5):
        grams[tuple(words[i:i + 6])] += 1
    return len(hyp) > 2.5 * len(ref) + 40 or (grams and max(grams.values()) >= 4)


def score(rows, hyps):
    by = defaultdict(list)
    for r, h in zip(rows, hyps):
        by[r["variant"]].append((h, r["en"]))
    table = {}
    for v, pairs in by.items():
        hs = [perturb.smart_quotes(h) for h, _ in pairs]
        refs = [e for _, e in pairs]
        n = len(pairs)
        table[v] = {
            "n": n,
            "chrF": round(sacrebleu.corpus_chrf(hs, [refs]).score, 1),
            "BLEU": round(sacrebleu.corpus_bleu(hs, [refs]).score, 1),
            "quotes_balanced": round(sum(h.count("“") == h.count("”") for h in hs) / n, 3),
            "quotes_as_reference": round(sum(h.count("“") == r.count("“") and h.count("”") == r.count("”")
                                             for h, r in zip(hs, refs)) / n, 3),
            "paragraphs_as_reference": round(sum(h.strip().count("\n") == r.count("\n") for h, r in zip(hs, refs)) / n, 3),
            "chinese_left": round(sum(bool(CJK.search(h)) for h in hs) / n, 3),
            "runaway": round(sum(bool(runaway(h, r)) for h, r in zip(hs, refs)) / n, 3),
        }
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="tencent/Hy-MT2-1.8B")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--mode", choices=["direct", "pipeline", "windows"], default="direct")
    ap.add_argument("--limit", type=int, default=0, help="windows per variant (quick test)")
    ap.add_argument("--novel", default="", help="only windows of this novel")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--gguf", default="", help="evaluate this GGUF with llama-server instead of the HF model")
    args = ap.parse_args()

    if args.gguf:
        run, stop = start_gguf_runner(args.gguf)
    else:
        run, stop = make_runner(*load_model(args.model, args.adapter or None), args.batch), (lambda: None)
    result = {"name": args.name, "model": args.model, "adapter": args.adapter, "mode": args.mode, "sets": {}}
    for path in args.data:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if args.novel:
            rows = [r for r in rows if r["novel"] == args.novel]
        if args.limit:
            seen, keep = defaultdict(int), []
            for r in rows:
                seen[r["variant"]] += 1
                if seen[r["variant"]] <= args.limit:
                    keep.append(r)
            rows = keep
        t0 = time.time()
        hyps = {"direct": translate_direct, "pipeline": translate_pipeline, "windows": translate_windows_mode}[args.mode](rows, run)
        table = score(rows, hyps)
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        result["sets"][name] = {"seconds": round(time.time() - t0), "metrics": table,
                                "hyps": [{"id": r["id"], "variant": r["variant"], "hyp": h} for r, h in zip(rows, hyps)]}
        print(f"\n== {args.name} / {name} ({args.mode}, {time.time() - t0:.0f}s)")
        for v, m in sorted(table.items()):
            print(f"  {v:12} " + "  ".join(f"{k}={x}" for k, x in m.items()))
    stop()
    out = config.WORK / f"blocks_eval_{args.name}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
