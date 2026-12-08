"""Run the exact Phase 0 evaluation suite locally on RTX 3060 ($0.00) reusing GEN_SCRIPT and COMET_SCRIPT.

Usage:
  python scripts/eval/run_local_eval_v2.py --name v2_18b_gloss --model work/v2/v2_18b_final --out results/phase2_v2_18b_eval.json
"""
import argparse
import importlib.util
import json
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, help="Local dir or HF repo id")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--mode", default="gloss")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", default=str(ROOT / "work" / "v2"))
    ap.add_argument("--tr-py", default=str(ROOT / "work" / "v2" / ".venv_tr" / "Scripts" / "python.exe"))
    ap.add_argument("--comet-py", default=r"C:\Users\Usuario\miniconda3\envs\wuxia\python.exe")
    args = ap.parse_args()

    work = pathlib.Path(args.work_dir).resolve()
    spec = importlib.util.spec_from_file_location("eval_suite_v2", str(ROOT / "scripts" / "hf_jobs" / "eval_suite_v2.py"))
    os.environ.setdefault("WORK_REPO", "hsilvosa/feishengmt-v2-work")
    os.environ.setdefault("HF_TOKEN", "local")
    es = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(es)

    gen_src = (
        es.GEN_SCRIPT
        .replace('pathlib.Path("/tmp/work")', f'pathlib.Path(r"{work}")')
        .replace('attn_implementation="sdpa",', 'attn_implementation="sdpa", use_kernels=False,')
    )
    comet_src = (
        es.COMET_SCRIPT
        .replace('pathlib.Path("/tmp/work")', f'pathlib.Path(r"{work}")')
        .replace("batch_size=64", "batch_size=32")
    )
    (work / "local_run_gen.py").write_text(gen_src, encoding="utf-8")
    (work / "local_run_comet.py").write_text(comet_src, encoding="utf-8")

    models = [{
        "name": args.name,
        "repo": args.model,
        "resolved_repo": args.model,
        "adapter": args.adapter or None,
        "resolved_adapter": args.adapter or None,
        "mode": args.mode,
        "batch": args.batch,
    }]
    t0 = time.time()
    env_tr = dict(os.environ, PYTHONUNBUFFERED="1", EVAL_MODELS=json.dumps(models), PYTHONPATH=str(ROOT))
    subprocess.run([args.tr_py, str(work / "local_run_gen.py")], env=env_tr, check=True)
    env_comet = dict(os.environ, PYTHONUNBUFFERED="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    subprocess.run([args.comet_py, str(work / "local_run_comet.py")], env=env_comet, check=True)

    out_data = json.loads((work / "out.json").read_text(encoding="utf-8"))
    out_data["elapsed_secs"] = round(time.time() - t0, 1)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved local eval -> {out_p} ({out_data['elapsed_secs']}s)", flush=True)


if __name__ == "__main__":
    main()
