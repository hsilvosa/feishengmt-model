"""Standardize private feishengmt v2 Hugging Face staging repos & upload polished model cards.

Does NOT touch public `hsilvosa/feishengmt*` repos or `qwen4`, and keeps ALL v2 repos `private=True`.
Original extra local files (Q8_0, Q3_K_M, bs32 ONNX, .imatrix) remain intact under `work/v2/export/`.
"""
import hashlib
import os
import pathlib
import re

from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    HfApi,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPORT = ROOT / "work" / "v2" / "export"
GGUF_DIR = EXPORT / "gguf"
ONNX_DIR = EXPORT / "onnx"
RELEASE = ROOT / "release"

ALLOWED_PREFIX = "hsilvosa/feishengmt-v2-"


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


def assert_private_v2(repo_id: str):
    assert repo_id.startswith(ALLOWED_PREFIX), f"Refusing non-v2 repo: {repo_id}"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def preflight_card(card_path: pathlib.Path):
    txt = card_path.read_text(encoding="utf-8")
    assert txt.startswith("---\n"), f"{card_path.name}: missing YAML frontmatter"
    assert "license: apache-2.0" in txt, f"{card_path.name}: missing apache-2.0"
    assert "Tencent" in txt and "not endorsed by Tencent" in txt, f"{card_path.name}: missing Tencent attribution"
    assert "TODO" not in txt and "TBD" not in txt and "<placeholder" not in txt.lower(), f"{card_path.name}: unfilled placeholder"
    long_cjk = re.findall(r"[\u4e00-\u9fff]{40,}", txt)
    assert not long_cjk, f"{card_path.name}: unexpected long CJK run: {long_cjk[0][:30]}"
    print(f"[Preflight] {card_path.name}: OK ({len(txt):,} bytes)", flush=True)


def pipeline_ops() -> list[CommitOperationAdd]:
    ops = []
    pkg_dir = ROOT / "webnovel_mt"
    for p in sorted(pkg_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
            rel = p.relative_to(ROOT).as_posix()
            ops.append(CommitOperationAdd(path_in_repo=f"pipeline/{rel}", path_or_fileobj=str(p)))
    return ops


def repo_exists(api: HfApi, repo_id: str) -> bool:
    try:
        api.repo_info(repo_id, repo_type="model")
        return True
    except Exception:
        return False


def main():
    cards = [
        RELEASE / "MODEL_CARD_V2_1.8B.md",
        RELEASE / "MODEL_CARD_V2_1.8B_GGUF.md",
        RELEASE / "MODEL_CARD_V2_1.8B_ONNX.md",
        RELEASE / "MODEL_CARD_V2_1.2B.md",
        RELEASE / "MODEL_CARD_V2_1.2B_GGUF.md",
        RELEASE / "MODEL_CARD_V2_1.2B_ONNX.md",
    ]
    for c in cards:
        preflight_card(c)

    api = HfApi(token=load_hf_token())

    # 1. Back up imatrix files & docs/V2_RESULTS.md into private work dataset
    work_repo = "hsilvosa/feishengmt-v2-work"
    assert_private_v2(work_repo)
    work_ops = [
        CommitOperationAdd(path_in_repo="imatrix/v2-1.8B.imatrix", path_or_fileobj=str(GGUF_DIR / "v22_18b.imatrix")),
        CommitOperationAdd(path_in_repo="imatrix/v2-1.2B.imatrix", path_or_fileobj=str(GGUF_DIR / "v2_mini.imatrix")),
        CommitOperationAdd(path_in_repo="results/V2_RESULTS.md", path_or_fileobj=str(ROOT / "docs" / "V2_RESULTS.md")),
    ]
    api.create_commit(repo_id=work_repo, repo_type="dataset", operations=work_ops, commit_message="Backup imatrix files and V2_RESULTS.md")
    print(f"[Backup] Uploaded imatrix & V2_RESULTS.md -> {work_repo}", flush=True)

    # 2. Server-side atomic rename of private staging repos (zero re-upload)
    renames = [
        ("hsilvosa/feishengmt-v2-18b", "hsilvosa/feishengmt-v2-1.8B"),
        ("hsilvosa/feishengmt-v2-18b-GGUF", "hsilvosa/feishengmt-v2-1.8B-GGUF"),
        ("hsilvosa/feishengmt-v2-18b-ONNX", "hsilvosa/feishengmt-v2-1.8B-ONNX"),
        ("hsilvosa/feishengmt-v2-mini", "hsilvosa/feishengmt-v2-1.2B"),
        ("hsilvosa/feishengmt-v2-mini-GGUF", "hsilvosa/feishengmt-v2-1.2B-GGUF"),
        ("hsilvosa/feishengmt-v2-mini-ONNX", "hsilvosa/feishengmt-v2-1.2B-ONNX"),
    ]
    for old_id, new_id in renames:
        assert_private_v2(old_id)
        assert_private_v2(new_id)
        if repo_exists(api, new_id):
            print(f"[Move] Already renamed: {new_id}", flush=True)
        else:
            api.move_repo(from_id=old_id, to_id=new_id, repo_type="model")
            print(f"[Move] {old_id} -> {new_id}", flush=True)
        info = api.repo_info(new_id, repo_type="model")
        assert info.private is True, f"Repo {new_id} is NOT private!"

    lic_p = ROOT / "LICENSE"
    not_p = ROOT / "NOTICE"

    # 3. Main BF16 repos: model card + LICENSE + NOTICE + PreTrainedTokenizerFast + special_tokens_map + pipeline + SHA256SUMS
    for repo_id, hf_gguf_dir, card_p in (
        ("hsilvosa/feishengmt-v2-1.8B", EXPORT / "v22_18b_hf_gguf", RELEASE / "MODEL_CARD_V2_1.8B.md"),
        ("hsilvosa/feishengmt-v2-1.2B", EXPORT / "v2_mini_hf_gguf", RELEASE / "MODEL_CARD_V2_1.2B.md"),
    ):
        assert_private_v2(repo_id)
        sum_lines = []
        for fn in ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
            sum_lines.append(f"{sha256_file(hf_gguf_dir / fn)}  {fn}")
        sums_bytes = ("\n".join(sum_lines) + "\n").encode("utf-8")
        ops = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_p)),
            CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(lic_p)),
            CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(not_p)),
            CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=sums_bytes),
            CommitOperationAdd(path_in_repo="special_tokens_map.json", path_or_fileobj=str(hf_gguf_dir / "special_tokens_map.json")),
            CommitOperationAdd(path_in_repo="tokenizer_config.json", path_or_fileobj=str(hf_gguf_dir / "tokenizer_config.json")),
            *pipeline_ops(),
        ]
        api.create_commit(repo_id=repo_id, repo_type="model", operations=ops, commit_message="Add v2 model card, pipeline, LICENSE/NOTICE, SHA256SUMS, and PreTrainedTokenizerFast config")
        print(f"[Update] {repo_id}: OK", flush=True)

    # 4. GGUF repos: keep ONLY the 3 best quantizations with clean standard names (server-side copy!)
    gguf_specs = [
        (
            "hsilvosa/feishengmt-v2-1.8B-GGUF",
            RELEASE / "MODEL_CARD_V2_1.8B_GGUF.md",
            [
                ("feishengmt-v2.2-1.8B-IQ4_XS-q4kemb.gguf", "feishengmt-v2-1.8B-IQ4_XS.gguf"),
                ("feishengmt-v2.2-1.8B-Q4_K_S.gguf", "feishengmt-v2-1.8B-Q4_K_S.gguf"),
                ("feishengmt-v2.2-1.8B-Q4_K_M.gguf", "feishengmt-v2-1.8B-Q4_K_M.gguf"),
            ],
            ["feishengmt-v2.2-1.8B-Q8_0.gguf", "feishengmt-v2.2-1.8B-Q3_K_M.gguf", "v22_18b.imatrix"],
        ),
        (
            "hsilvosa/feishengmt-v2-1.2B-GGUF",
            RELEASE / "MODEL_CARD_V2_1.2B_GGUF.md",
            [
                ("feishengmt-v2-mini-1.2B-IQ4_XS-q4kemb.gguf", "feishengmt-v2-1.2B-IQ4_XS.gguf"),
                ("feishengmt-v2-mini-1.2B-Q4_K_S.gguf", "feishengmt-v2-1.2B-Q4_K_S.gguf"),
                ("feishengmt-v2-mini-1.2B-Q4_K_M.gguf", "feishengmt-v2-1.2B-Q4_K_M.gguf"),
            ],
            ["feishengmt-v2-mini-1.2B-Q8_0.gguf", "feishengmt-v2-mini-1.2B-Q3_K_M.gguf", "v2_mini.imatrix"],
        ),
    ]
    for repo_id, card_p, file_renames, drop_files in gguf_specs:
        assert_private_v2(repo_id)
        existing = set(api.list_repo_files(repo_id, repo_type="model"))
        ops = []
        sum_lines = []
        for old_fn, new_fn in file_renames:
            sum_lines.append(f"{sha256_file(GGUF_DIR / old_fn)}  {new_fn}")
            if new_fn not in existing and old_fn in existing:
                ops.append(CommitOperationCopy(src_path_in_repo=old_fn, path_in_repo=new_fn))
            if old_fn in existing and old_fn != new_fn:
                ops.append(CommitOperationDelete(path_in_repo=old_fn))
        for df in drop_files:
            if df in existing:
                ops.append(CommitOperationDelete(path_in_repo=df))
        sums_bytes = ("\n".join(sum_lines) + "\n").encode("utf-8")
        ops.extend([
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_p)),
            CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(lic_p)),
            CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(not_p)),
            CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=sums_bytes),
            *pipeline_ops(),
        ])
        api.create_commit(repo_id=repo_id, repo_type="model", operations=ops, commit_message="Standardize best 3 GGUF names (IQ4_XS, Q4_K_S, Q4_K_M), add full model card, pipeline, and SHA256SUMS")
        print(f"[Update] {repo_id}: OK", flush=True)

    # 5. ONNX repos: keep ONLY the best k_quant RoPE-8k build at root (remove duplicate variants/bs32/*)
    for repo_id, local_dir, card_p in (
        ("hsilvosa/feishengmt-v2-1.8B-ONNX", ONNX_DIR / "v22_18b_onnx_bs128_kq", RELEASE / "MODEL_CARD_V2_1.8B_ONNX.md"),
        ("hsilvosa/feishengmt-v2-1.2B-ONNX", ONNX_DIR / "v2_mini_onnx_bs128_kq", RELEASE / "MODEL_CARD_V2_1.2B_ONNX.md"),
    ):
        assert_private_v2(repo_id)
        existing = api.list_repo_files(repo_id, repo_type="model")
        ops = [CommitOperationDelete(path_in_repo=f) for f in existing if f.startswith("variants/")]
        sum_lines = []
        for rel in ("onnx/model_q4f16.onnx", "onnx/model_q4f16.onnx_data", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            sum_lines.append(f"{sha256_file(local_dir / rel)}  {rel}")
        sums_bytes = ("\n".join(sum_lines) + "\n").encode("utf-8")
        ops.extend([
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_p)),
            CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(lic_p)),
            CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(not_p)),
            CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=sums_bytes),
        ])
        api.create_commit(repo_id=repo_id, repo_type="model", operations=ops, commit_message="Keep best k_quant RoPE-8k WebGPU build, add full model card, LICENSE/NOTICE, and SHA256SUMS")
        print(f"[Update] {repo_id}: OK", flush=True)

    # 6. Final verification listing
    print("\n=== Final Staged Private Repos ===", flush=True)
    for _, new_id in renames:
        info = api.repo_info(new_id, repo_type="model")
        files = sorted(api.list_repo_files(new_id, repo_type="model"))
        top = [f for f in files if not f.startswith("pipeline/")]
        pipe_n = sum(1 for f in files if f.startswith("pipeline/"))
        print(f"  {new_id} (private={info.private}) | top={top} | pipeline_files={pipe_n}", flush=True)


if __name__ == "__main__":
    main()
