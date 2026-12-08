"""Publish feishengmt v2.0 (Option B, explicitly approved by user).

Actions:
1. Keep existing immutable tags (`v1.0`, `v1.1`, `v1.2`) untouched on the 3 canonical repos:
   - `hsilvosa/feishengmt`
   - `hsilvosa/feishengmt-GGUF`
   - `hsilvosa/feishengmt-ONNX`
2. Tag current `main` (`v1.2-glossary-v2`) on those 3 canonical repos if not yet tagged.
3. Promote v2.0 (1.8B) weights, configs, PreTrainedTokenizerFast tokenizer, pipeline, LICENSE,
   NOTICE, SHA256SUMS, and updated README.md (with Legacy v1.x section) to those 3 repos,
   removing stale v1.2 `adapter/*` and `feishengmt-Q4_K_M.gguf` from `main` (preserved under tags).
4. Tag the promoted commits as `v2.0`.
5. Update README.md on the 3 compact 1.2B repos (`hsilvosa/feishengmt-v2-1.2B{,-GGUF,-ONNX}`),
   tag them `v2.0`, and flip them to public (`private=False`).
6. Keep private staging clones (`hsilvosa/feishengmt-v2-1.8B*`) and `hsilvosa/feishengmt-v2-work`
   untouched and `private=True` (no destructive repo deletions).
"""
import hashlib
import os
import pathlib
import re

from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPORT = ROOT / "work" / "v2" / "export"
GGUF_DIR = EXPORT / "gguf"
ONNX_DIR = EXPORT / "onnx"
RELEASE = ROOT / "release"

ALLOWED_PUBLIC = {
    "hsilvosa/feishengmt",
    "hsilvosa/feishengmt-GGUF",
    "hsilvosa/feishengmt-ONNX",
    "hsilvosa/feishengmt-v2-1.2B",
    "hsilvosa/feishengmt-v2-1.2B-GGUF",
    "hsilvosa/feishengmt-v2-1.2B-ONNX",
}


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


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def preflight_card(card_path: pathlib.Path, forbid_private_18b_links: bool = True):
    txt = card_path.read_text(encoding="utf-8")
    assert txt.startswith("---\n"), f"{card_path.name}: missing YAML frontmatter"
    assert "license: apache-2.0" in txt, f"{card_path.name}: missing apache-2.0"
    assert "Tencent" in txt and "not endorsed by Tencent" in txt, f"{card_path.name}: missing Tencent attribution"
    assert "TODO" not in txt and "TBD" not in txt and "<placeholder" not in txt.lower(), f"{card_path.name}: placeholder"
    if forbid_private_18b_links:
        assert "huggingface.co/hsilvosa/feishengmt-v2-1.8B" not in txt, f"{card_path.name}: broken link to private v2-1.8B repo!"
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


def ensure_tag(api: HfApi, repo_id: str, tag: str, revision: str, message: str):
    assert repo_id in ALLOWED_PUBLIC
    refs = api.list_repo_refs(repo_id, repo_type="model")
    existing = {t.name: t.target_commit for t in refs.tags}
    if tag in existing:
        print(f"[Tag] {repo_id}@{tag} already exists -> {existing[tag][:12]}", flush=True)
        return
    api.create_tag(repo_id=repo_id, tag=tag, revision=revision, tag_message=message, repo_type="model")
    print(f"[Tag] Created {repo_id}@{tag} -> {revision[:12]}", flush=True)


def main():
    cards = {
        "main": RELEASE / "MODEL_CARD_MAIN_V2.md",
        "gguf": RELEASE / "MODEL_CARD_GGUF_V2.md",
        "onnx": RELEASE / "MODEL_CARD_ONNX_V2.md",
        "1.2b": RELEASE / "MODEL_CARD_V2_1.2B.md",
        "1.2b_gguf": RELEASE / "MODEL_CARD_V2_1.2B_GGUF.md",
        "1.2b_onnx": RELEASE / "MODEL_CARD_V2_1.2B_ONNX.md",
    }
    for c in cards.values():
        preflight_card(c, forbid_private_18b_links=True)

    api = HfApi(token=load_hf_token())
    lic_p = ROOT / "LICENSE"
    not_p = ROOT / "NOTICE"

    # Expected pre-v2.0 main SHAs (so tag v1.2-glossary-v2 stays strictly pinned even on re-run)
    pre_v2_shas = {
        "hsilvosa/feishengmt": "24a95f34ffee",
        "hsilvosa/feishengmt-GGUF": "8ba6e5796efe",
        "hsilvosa/feishengmt-ONNX": "8ef4255b951f",
    }
    for repo_id, prefix in pre_v2_shas.items():
        refs = api.list_repo_refs(repo_id, repo_type="model")
        tags = {t.name for t in refs.tags}
        if "v1.2-glossary-v2" not in tags:
            main_sha = [b.target_commit for b in refs.branches if b.name == "main"][0]
            assert main_sha.startswith(prefix), f"{repo_id} main SHA mismatch: {main_sha} vs {prefix}"
            ensure_tag(
                api,
                repo_id,
                "v1.2-glossary-v2",
                main_sha,
                "Pin v1.2 + Glossary v2 commit prior to v2.0 promotion",
            )
        else:
            print(f"[Tag] {repo_id}@v1.2-glossary-v2 already pinned", flush=True)

    # 1. Promote hsilvosa/feishengmt -> v2.0 (1.8B bf16)
    repo_main = "hsilvosa/feishengmt"
    hf_dir = EXPORT / "v22_18b_hf_gguf"
    existing_main = api.list_repo_files(repo_main, repo_type="model")
    main_files = (
        "model.safetensors",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    )
    sum_lines = [f"{sha256_file(hf_dir / fn)}  {fn}" for fn in main_files]
    ops_main = [CommitOperationDelete(path_in_repo=f) for f in existing_main if f.startswith("adapter/")]
    ops_main.extend([
        CommitOperationAdd(path_in_repo=fn, path_or_fileobj=str(hf_dir / fn)) for fn in main_files
    ])
    ops_main.extend([
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cards["main"])),
        CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(lic_p)),
        CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(not_p)),
        CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=("\n".join(sum_lines) + "\n").encode("utf-8")),
        *pipeline_ops(),
    ])
    print(f"[Promote] Uploading v2.0 -> {repo_main}...", flush=True)
    api.create_commit(
        repo_id=repo_main,
        repo_type="model",
        operations=ops_main,
        commit_message="Release feishengmt v2.0 (1.8B bf16, multi-objective SFT + multi-teacher DPO, legacy v1.x pinned in tags)",
    )
    main_new_sha = api.model_info(repo_main).sha
    ensure_tag(api, repo_main, "v2.0", main_new_sha, "feishengmt v2.0 (1.8B bf16)")

    # 2. Promote hsilvosa/feishengmt-GGUF -> v2.0 (IQ4_XS, Q4_K_S, Q4_K_M)
    repo_gguf = "hsilvosa/feishengmt-GGUF"
    existing_gguf = set(api.list_repo_files(repo_gguf, repo_type="model"))
    gguf_map = [
        ("feishengmt-v2.2-1.8B-IQ4_XS-q4kemb.gguf", "feishengmt-v2-1.8B-IQ4_XS.gguf"),
        ("feishengmt-v2.2-1.8B-Q4_K_S.gguf", "feishengmt-v2-1.8B-Q4_K_S.gguf"),
        ("feishengmt-v2.2-1.8B-Q4_K_M.gguf", "feishengmt-v2-1.8B-Q4_K_M.gguf"),
    ]
    ops_gguf = []
    if "feishengmt-Q4_K_M.gguf" in existing_gguf:
        ops_gguf.append(CommitOperationDelete(path_in_repo="feishengmt-Q4_K_M.gguf"))
    sum_gguf = []
    for local_fn, remote_fn in gguf_map:
        p = GGUF_DIR / local_fn
        sum_gguf.append(f"{sha256_file(p)}  {remote_fn}")
        ops_gguf.append(CommitOperationAdd(path_in_repo=remote_fn, path_or_fileobj=str(p)))
    ops_gguf.extend([
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cards["gguf"])),
        CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(lic_p)),
        CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(not_p)),
        CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=("\n".join(sum_gguf) + "\n").encode("utf-8")),
        *pipeline_ops(),
    ])
    print(f"[Promote] Uploading v2.0 -> {repo_gguf}...", flush=True)
    api.create_commit(
        repo_id=repo_gguf,
        repo_type="model",
        operations=ops_gguf,
        commit_message="Release feishengmt v2.0 GGUF (IQ4_XS, Q4_K_S, Q4_K_M with imatrix; legacy v1.2 pinned in tags)",
    )
    gguf_new_sha = api.model_info(repo_gguf).sha
    ensure_tag(api, repo_gguf, "v2.0", gguf_new_sha, "feishengmt v2.0 GGUF (1.8B)")

    # 3. Promote hsilvosa/feishengmt-ONNX -> v2.0 (bs128 + k_quant + RoPE 8k)
    repo_onnx = "hsilvosa/feishengmt-ONNX"
    onnx_dir = ONNX_DIR / "v22_18b_onnx_bs128_kq"
    onnx_files = (
        "onnx/model_q4f16.onnx",
        "onnx/model_q4f16.onnx_data",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    )
    sum_onnx = [f"{sha256_file(onnx_dir / rel)}  {rel}" for rel in onnx_files]
    ops_onnx = [
        CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(onnx_dir / rel)) for rel in onnx_files
    ]
    ops_onnx.extend([
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cards["onnx"])),
        CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(lic_p)),
        CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(not_p)),
        CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=("\n".join(sum_onnx) + "\n").encode("utf-8")),
    ])
    print(f"[Promote] Uploading v2.0 -> {repo_onnx}...", flush=True)
    api.create_commit(
        repo_id=repo_onnx,
        repo_type="model",
        operations=ops_onnx,
        commit_message="Release feishengmt v2.0 WebGPU ONNX (q4f16 bs128 k_quant RoPE 8k, 932.83 MB; legacy v1.x pinned in tags)",
    )
    onnx_new_sha = api.model_info(repo_onnx).sha
    ensure_tag(api, repo_onnx, "v2.0", onnx_new_sha, "feishengmt v2.0 ONNX WebGPU (1.8B)")

    # 4. Update README links, tag v2.0, and publish 1.2B repos
    for repo_id, card_key in (
        ("hsilvosa/feishengmt-v2-1.2B", "1.2b"),
        ("hsilvosa/feishengmt-v2-1.2B-GGUF", "1.2b_gguf"),
        ("hsilvosa/feishengmt-v2-1.2B-ONNX", "1.2b_onnx"),
    ):
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=[CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cards[card_key]))],
            commit_message="Point flagship links to canonical hsilvosa/feishengmt* repos and update ORT verification note",
        )
        sha = api.model_info(repo_id).sha
        ensure_tag(api, repo_id, "v2.0", sha, f"{repo_id} v2.0")
        api.update_repo_visibility(repo_id=repo_id, private=False, repo_type="model")
        print(f"[Publish] {repo_id} -> public (private=False)", flush=True)

    # 5. Final live verification across all public + kept-private repos
    print("\n=== Final Verification ===", flush=True)
    for r in [
        "hsilvosa/feishengmt",
        "hsilvosa/feishengmt-GGUF",
        "hsilvosa/feishengmt-ONNX",
        "hsilvosa/feishengmt-v2-1.2B",
        "hsilvosa/feishengmt-v2-1.2B-GGUF",
        "hsilvosa/feishengmt-v2-1.2B-ONNX",
        "hsilvosa/feishengmt-v2-1.8B",
        "hsilvosa/feishengmt-v2-1.8B-GGUF",
        "hsilvosa/feishengmt-v2-1.8B-ONNX",
    ]:
        info = api.model_info(r, files_metadata=True)
        tags = sorted(t.name for t in api.list_repo_refs(r, repo_type="model").tags)
        big = [(s.rfilename, round((s.size or 0) / 1e6, 2)) for s in info.siblings if (s.size or 0) > 100_000]
        print(f"  {r} | private={info.private} | files={len(info.siblings)} | tags={tags} | large={big}", flush=True)


if __name__ == "__main__":
    main()
