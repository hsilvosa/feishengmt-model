"""Submit and optionally wait on a Hugging Face Job using HF_TOKEN from .env.

Usage:
  python scripts/hf_jobs/submit_job.py --script scripts/eval_suite_v2.py --flavor l4x1 --timeout 2400 --wait \
    --env OUT_PATH=results/phase0_baseline.json --env EVAL_MODELS='[...]'
"""
import argparse
import os
import pathlib
import sys
import time

from huggingface_hub import HfApi

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_WORK_REPO = "hsilvosa/feishengmt-v2-work"
IMAGE = "ghcr.io/astral-sh/uv:python3.12-trixie"
PRICING_USD_HR = {
    "cpu-basic": 0.01, "cpu-upgrade": 0.03, "cpu-xl": 1.00, "cpu-performance": 1.90,
    "t4-small": 0.40, "t4-medium": 0.60, "l4x1": 0.80, "a10g-small": 1.00,
    "a10g-large": 1.50, "l40sx1": 1.80, "a100-large": 2.50, "rtx-pro-6000": 2.75,
    "h200": 5.00,
}


def load_hf_token() -> str:
    env_p = REPO_ROOT / ".env"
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, help="Script path inside WORK_REPO dataset")
    ap.add_argument("--work-repo", default=DEFAULT_WORK_REPO)
    ap.add_argument("--flavor", default="l4x1")
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE environment variable")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--poll-secs", type=int, default=20)
    args = ap.parse_args()

    token = load_hf_token()
    api = HfApi(token=token)
    env = {"WORK_REPO": args.work_repo, "JOB_SCRIPT": args.script, "PYTHONUNBUFFERED": "1"}
    for item in args.env:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VAL for --env, got: {item}")
        k, v = item.split("=", 1)
        env[k] = v

    bootstrap = (
        "set -euo pipefail; "
        "uv run --with huggingface_hub python -c \""
        "import os; from huggingface_hub import hf_hub_download; "
        "p = hf_hub_download(os.environ['WORK_REPO'], os.environ['JOB_SCRIPT'], "
        "repo_type='dataset', token=os.environ['HF_TOKEN']); "
        "open('/tmp/job.py', 'wb').write(open(p, 'rb').read())"
        "\"; "
        "uv run --with huggingface_hub python /tmp/job.py"
    )
    job = api.run_job(
        image=IMAGE,
        command=["bash", "-lc", bootstrap],
        env=env,
        secrets={"HF_TOKEN": token},
        flavor=args.flavor,
        timeout=args.timeout,
    )
    stage = job.status.stage if job.status else "UNKNOWN"
    print(f"SUBMITTED job_id={job.id} flavor={args.flavor} timeout={args.timeout}s stage={stage}", flush=True)
    if not args.wait:
        return

    t0 = time.time()
    last_stage = stage
    while True:
        time.sleep(args.poll_secs)
        info = api.inspect_job(job_id=job.id)
        stage = info.status.stage if info.status else "UNKNOWN"
        elapsed = time.time() - t0
        if stage != last_stage or int(elapsed) % 120 < args.poll_secs:
            print(f"[{elapsed:.0f}s] job_id={job.id} stage={stage}", flush=True)
            last_stage = stage
        if stage in ("COMPLETED", "ERROR", "CANCELED"):
            break

    logs = list(api.fetch_job_logs(job_id=job.id))
    print(f"\n=== JOB {job.id} LOGS (last 80 lines of {len(logs)}) ===", flush=True)
    for ln in logs[-80:]:
        print(ln.rstrip(), flush=True)

    dur = getattr(info, "durations", None)
    run_s = (dur.get("runningSecs") if isinstance(dur, dict) else getattr(dur, "running_secs", None)) or elapsed
    rate = PRICING_USD_HR.get(args.flavor, 0.0)
    est_usd = (run_s / 3600.0) * rate
    print(f"\nSUMMARY job_id={job.id} stage={stage} run_secs={run_s:.0f}s est_cost=${est_usd:.3f}", flush=True)
    if stage != "COMPLETED":
        msg = info.status.message if info.status else ""
        raise SystemExit(f"Job {job.id} ended in {stage}: {msg}")


if __name__ == "__main__":
    main()
