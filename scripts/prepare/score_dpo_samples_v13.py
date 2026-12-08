"""Score DPO candidate parts (part_*.jsonl -> scored_*.jsonl) using Unbabel/wmt22-comet-da.

Run in a separate COMET venv (transformers<5). Exits with code 3 after --parts-per-proc parts
if more remain, so a wrapper loop can restart cleanly without GPU memory slowdown.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from comet import download_model, load_from_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--parts-per-proc", type=int, default=10)
    args = ap.parse_args()

    d = Path(args.dir)
    todo = [p for p in sorted(d.glob("part_*.jsonl")) if not (d / p.name.replace("part_", "scored_")).exists()]
    print(len(todo), "parts to score", flush=True)
    if not todo:
        return

    model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    done_now = 0
    for p in todo:
        if args.parts_per_proc and done_now >= args.parts_per_proc:
            print(f"{done_now} parts scored in this process; rerun to continue", flush=True)
            sys.exit(3)
        t0 = time.time()
        recs = [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]
        data = [{"src": r["zh"], "mt": c, "ref": r["en"]} for r in recs for c in r["cands"]]
        sc = model.predict(data, batch_size=args.batch_size, gpus=1, num_workers=0, progress_bar=False).scores
        it = iter(sc)
        for r in recs:
            r["comet"] = [round(float(next(it)), 4) for _ in r["cands"]]
        tmp = d / (p.name.replace("part_", "scored_") + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        tmp.replace(d / p.name.replace("part_", "scored_"))
        torch.cuda.empty_cache()
        done_now += 1
        print(f"{p.name}: {len(data)} candidates in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
