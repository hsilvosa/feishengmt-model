"""Phase 4 Step 5: Upload verified GGUF & WebGPU ONNX artifacts to PRIVATE HF v2 staging repos
(hsilvosa/feishengmt-v2-18b-GGUF, -ONNX, hsilvosa/feishengmt-v2-mini-GGUF, -ONNX) + results -> feishengmt-v2-work.

Safety: Only uploads to private `hsilvosa/feishengmt-v2-*` repositories. Never touches public repos or qwen4.
"""
import json
import os
import pathlib

from huggingface_hub import HfApi

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPORT = ROOT / "work" / "v2" / "export"
GGUF_DIR = EXPORT / "gguf"
ONNX_DIR = EXPORT / "onnx"
GGUF_EVAL_P = ROOT / "results" / "phase4_gguf_eval.json"
ONNX_REP_P = ROOT / "results" / "phase4_onnx_report.json"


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


def assert_safe_private_repo(repo_id: str):
    allowed = {
        "hsilvosa/feishengmt-v2-18b-GGUF",
        "hsilvosa/feishengmt-v2-mini-GGUF",
        "hsilvosa/feishengmt-v2-18b-ONNX",
        "hsilvosa/feishengmt-v2-mini-ONNX",
        "hsilvosa/feishengmt-v2-work",
    }
    assert repo_id in allowed, f"Refusing unsafe repo_id: {repo_id}"


def fmt_gguf_readme(title: str, base_repo: str, gguf_eval: dict, tag_prefix: str) -> str:
    rows = []
    for tag, d in gguf_eval["models"].items():
        if not tag.startswith(tag_prefix):
            continue
        sp_g = d["bench"]["gpu"]
        sp_c = d["bench"]["cpu_8t"]
        h = d["holdout"]
        b_cm = d["bwbtest"]["COMET"] if "bwbtest" in d else "—"
        o_cm = d["own"]["COMET"] if "own" in d else "—"
        od_qe = d["ood"]["COMET_QE"] if "ood" in d else "—"
        ml = f"{d['multilang']['total_pct']}% / {d['multilang']['COMET_QE']}" if "multilang" in d else "—"
        rows.append(
            f"| `{d['file']}` | {d['size_mb']:.2f} MB | {sp_g.get('tg128_tok_s', '—')} tok/s | {sp_c.get('tg64_tok_s', '—')} tok/s | "
            f"{h['COMET']} ({h['chrF']}/{h['BLEU']}) | {b_cm} | {o_cm} | {od_qe} | {ml} | {h['paras_as_ref']:.3f} / {h['cjk_chars']} |"
        )
    table = "\n".join(rows)
    return f"""---
license: apache-2.0
base_model: {base_repo}
tags:
- gguf
- llama.cpp
- imatrix
- chinese-to-english
- webnovel
---

# {title} (Private v2 Staging)

Quantized `llama.cpp` GGUF artifacts built from `{base_repo}` using a leak-free 300-sample `imatrix` (240 English webnovel windows + 60 multilingual windows).

Benchmarked locally on **NVIDIA RTX 3060 (12 GB)** and **AMD Ryzen 7 5700X (8 threads)** (`llama-bench` + greedy `llama-server`):

| File | Size | GPU tg128 | CPU 8t tg64 | Holdout COMET (chrF/BLEU) | BWB COMET | Own COMET | OOD QE | Multilang | Paras / CJK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}
"""


def fmt_onnx_readme(title: str, base_repo: str, onnx_rep: dict, prefix: str) -> str:
    rows = []
    for name, d in onnx_rep["variants"].items():
        if not name.startswith(prefix):
            continue
        loc = "root (`onnx/`)" if "bs128_kq" in name else "`variants/bs32/onnx/`"
        rows.append(
            f"| `{name}` | {loc} | {d['weights_mb']:.2f} MB | {d['onnx_graph_mb']:.2f} MB | `8192` | `128` static |"
        )
    table = "\n".join(rows)
    return f"""---
license: apache-2.0
base_model: {base_repo}
library_name: transformers.js
tags:
- onnx
- webgpu
- q4f16
- chinese-to-english
- webnovel
---

# {title} (Private v2 Staging)

WebGPU (`q4f16`) ONNX builds exported with `onnxruntime_genai.models.builder` (`-p int4 -e webgpu`), static KV-cache head dim (`128`), and `8192`-row RoPE tables for `transformers.js`.

| Variant | Location | Weights (`model_q4f16.onnx_data`) | Graph (`model_q4f16.onnx`) | RoPE Max Len | KV Head Dim |
|---|---|---:|---:|---:|---:|
{table}
"""


def main():
    assert GGUF_EVAL_P.exists(), f"Missing {GGUF_EVAL_P}"
    assert ONNX_REP_P.exists(), f"Missing {ONNX_REP_P}"
    gguf_eval = json.loads(GGUF_EVAL_P.read_text(encoding="utf-8"))
    onnx_rep = json.loads(ONNX_REP_P.read_text(encoding="utf-8"))

    token = load_hf_token()
    api = HfApi(token=token)

    # 1. GGUF private repos
    gguf_repos = [
        (
            "hsilvosa/feishengmt-v2-18b-GGUF",
            "feishengmt v2.2-1.8B GGUF",
            "hsilvosa/feishengmt-v2-18b",
            "v22_",
            "feishengmt-v2.2-1.8B-",
            "v22_18b.imatrix",
        ),
        (
            "hsilvosa/feishengmt-v2-mini-GGUF",
            "feishengmt v2-mini 1.2B GGUF",
            "hsilvosa/feishengmt-v2-mini",
            "mini_",
            "feishengmt-v2-mini-1.2B-",
            "v2_mini.imatrix",
        ),
    ]
    for repo_id, title, base_repo, tag_pref, file_pref, ima_name in gguf_repos:
        assert_safe_private_repo(repo_id)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        readme = fmt_gguf_readme(title, base_repo, gguf_eval, tag_pref)
        (GGUF_DIR / f"README_{tag_pref}.md").write_text(readme, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(GGUF_DIR / f"README_{tag_pref}.md"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(GGUF_DIR / ima_name),
            path_in_repo=ima_name,
            repo_id=repo_id,
            repo_type="model",
        )
        for p in sorted(GGUF_DIR.glob(f"{file_pref}*.gguf")):
            if p.name.endswith("-F16.gguf"):
                continue
            print(f"[Upload] {p.name} -> {repo_id}", flush=True)
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=repo_id, repo_type="model")

    # 2. ONNX private repos
    onnx_repos = [
        (
            "hsilvosa/feishengmt-v2-18b-ONNX",
            "feishengmt v2.2-1.8B ONNX (WebGPU q4f16)",
            "hsilvosa/feishengmt-v2-18b",
            "v22_18b_onnx_",
            ONNX_DIR / "v22_18b_onnx_bs128_kq",
            ONNX_DIR / "v22_18b_onnx_bs32",
        ),
        (
            "hsilvosa/feishengmt-v2-mini-ONNX",
            "feishengmt v2-mini 1.2B ONNX (WebGPU q4f16)",
            "hsilvosa/feishengmt-v2-mini",
            "v2_mini_onnx_",
            ONNX_DIR / "v2_mini_onnx_bs128_kq",
            ONNX_DIR / "v2_mini_onnx_bs32",
        ),
    ]
    for repo_id, title, base_repo, pref, root_dir, bs32_dir in onnx_repos:
        assert_safe_private_repo(repo_id)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        (root_dir / "README.md").write_text(fmt_onnx_readme(title, base_repo, onnx_rep, pref), encoding="utf-8")
        print(f"[Upload] {root_dir.name} -> {repo_id} (root)", flush=True)
        api.upload_folder(folder_path=str(root_dir), repo_id=repo_id, repo_type="model")
        print(f"[Upload] {bs32_dir.name} -> {repo_id}/variants/bs32", flush=True)
        api.upload_folder(folder_path=str(bs32_dir), path_in_repo="variants/bs32", repo_id=repo_id, repo_type="model")

    # 3. Phase 4 eval & ONNX reports -> work repo
    assert_safe_private_repo("hsilvosa/feishengmt-v2-work")
    for p in (GGUF_EVAL_P, ONNX_REP_P):
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"results/{p.name}",
            repo_id="hsilvosa/feishengmt-v2-work",
            repo_type="dataset",
        )
    print("[Done] All Phase 4 private repos and result reports uploaded cleanly.", flush=True)


if __name__ == "__main__":
    main()
