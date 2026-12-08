"""Filter data/distilled/multilang_distill.jsonl to the top 85% per language using local Unbabel/wmt20-comet-qe-da ($0.00).

Downloads multilang_distill.jsonl from private WORK_REPO (hsilvosa/feishengmt-v2-work),
scores all rows locally on RTX 3060, writes work/v2/multilang_distill_qe85.jsonl and
results/multilang_qe85_stats.json, and uploads multilang_distill_qe85.jsonl back to WORK_REPO.
"""
import collections
import json
import os
import pathlib
import statistics
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from comet import download_model, load_from_checkpoint
from huggingface_hub import HfApi, hf_hub_download

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "v2"
RESULTS = ROOT / "results"
WORK_REPO = os.environ.get("WORK_REPO", "hsilvosa/feishengmt-v2-work")


def load_hf_token() -> str:
    env_p = ROOT / ".env"
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln.startswith("HF_TOKEN="):
                tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                if tok:
                    return tok
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN not found in .env or environment")
    return tok


def main():
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    token = load_hf_token()
    api = HfApi(token=token)

    dl_path = hf_hub_download(WORK_REPO, "data/distilled/multilang_distill.jsonl", repo_type="dataset", token=token)
    local_in = WORK / "multilang_distill.jsonl"
    local_in.write_bytes(pathlib.Path(dl_path).read_bytes())
    rows = [json.loads(ln) for ln in local_in.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"Loaded {len(rows)} multilang_distill rows", flush=True)

    qe_m = load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["zh"]) + len(rows[i]["target"]))
    scores = [0.0] * len(rows)
    chunk_sz = 2000
    for start in range(0, len(order), chunk_sz):
        idxs = order[start:start + chunk_sz]
        chunk_data = [{"src": rows[i]["zh"], "mt": rows[i]["target"]} for i in idxs]
        chunk_sc = qe_m.predict(chunk_data, batch_size=16, gpus=1, num_workers=0, progress_bar=False).scores
        for i, sc in zip(idxs, chunk_sc):
            scores[i] = float(sc)
        print(f"[ML-Filter] Scored {min(start + chunk_sz, len(order))}/{len(order)} ({time.time() - t0:.1f}s)", flush=True)

    by_lang = collections.defaultdict(list)
    for r, sc in zip(rows, scores):
        r["qe"] = float(sc)
        by_lang[r["lang"]].append(r)

    kept = []
    ml_stats = {}
    for lg in sorted(by_lang):
        grp = sorted(by_lang[lg], key=lambda x: x["qe"], reverse=True)
        n_keep = max(1, int(round(0.85 * len(grp))))
        top = grp[:n_keep]
        before = statistics.mean(x["qe"] for x in grp) * 100
        after = statistics.mean(x["qe"] for x in top) * 100
        ml_stats[lg] = {
            "total": len(grp),
            "kept": len(top),
            "qe_before": round(before, 2),
            "qe_after": round(after, 2),
        }
        print(f"[ML-Filter] {lg}: {len(top)}/{len(grp)} kept | QE {before:.2f} -> {after:.2f}", flush=True)
        kept.extend(top)

    out_p = WORK / "multilang_distill_qe85.jsonl"
    with open(out_p, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats_p = RESULTS / "multilang_qe85_stats.json"
    summary = {"total_in": len(rows), "total_kept": len(kept), "elapsed_secs": round(time.time() - t0, 1), "per_lang": ml_stats}
    stats_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    api.upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo="data/distilled/multilang_distill_qe85.jsonl",
        repo_id=WORK_REPO,
        repo_type="dataset",
    )
    print(f"Uploaded {len(kept)} rows to {WORK_REPO}/data/distilled/multilang_distill_qe85.jsonl in {summary['elapsed_secs']}s", flush=True)


if __name__ == "__main__":
    main()
