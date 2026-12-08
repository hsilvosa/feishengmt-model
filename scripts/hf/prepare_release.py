"""Assemble the Hugging Face upload folders under dist/. Nothing is uploaded here.

Usage:
  python scripts/hf/prepare_release.py --merged work/merged_model --adapter work/ft_gloss \
      --gguf work/feishengmt-Q4_K_M.gguf [--onnx work/feishengmt-onnx] [--model-repo USER/NAME]
      [--gguf-repo USER/NAME-GGUF] [--onnx-repo USER/NAME-ONNX] [--out dist]

Produces:
  dist/model/  merged checkpoint, adapter/, pipeline/ (webnovel_mt package), README.md (model card), LICENSE, NOTICE,
               SHA256SUMS
  dist/gguf/   the GGUF file, pipeline/, README.md (GGUF card), LICENSE, NOTICE, SHA256SUMS
  dist/onnx/   the WebGPU ONNX model folder (when --onnx is given), README.md (ONNX card), LICENSE, NOTICE, SHA256SUMS
Large files are hard-linked when possible to save disk space and time.
"""
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_REPO = "hsilvosa/feishengmt"
MODEL_FILES = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "chat_template.jinja"]
ADAPTER_FILES = ["adapter_model.safetensors", "adapter_config.json"]


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copy_pipeline(dst: Path):
    pkg = dst / "pipeline" / "webnovel_mt"
    if pkg.exists():
        shutil.rmtree(pkg)
    shutil.copytree(REPO / "webnovel_mt", pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def fill(text: str, values: dict) -> str:
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(folder: Path):
    lines = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts:
            lines.append(f"{sha256(p)}  {p.relative_to(folder).as_posix()}")
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def refresh_existing(out: Path, model_repo: str, gguf_repo: str, onnx_repo: str, gguf_file: str):
    """Update pipeline/, README.md, LICENSE, NOTICE, and SHA256SUMS in existing dist/ folders without touching weights."""
    values = {"MODEL_REPO": model_repo, "GGUF_REPO": gguf_repo, "MODEL_NAME": model_repo.split("/")[-1],
              "GGUF_NAME": gguf_repo.split("/")[-1], "GGUF_FILE": gguf_file, "ONNX_REPO": onnx_repo,
              "ONNX_NAME": onnx_repo.split("/")[-1]}
    cards = [("model", "release/MODEL_CARD.md", True),
             ("gguf", "release/MODEL_CARD_GGUF.md", True),
             ("onnx", "release/MODEL_CARD_ONNX.md", False)]
    for name, card_rel, has_pipeline in cards:
        folder = out / name
        if not folder.exists():
            continue
        if has_pipeline:
            copy_pipeline(folder)
        (folder / "README.md").write_text(fill((REPO / card_rel).read_text(encoding="utf-8"), values),
                                          encoding="utf-8", newline="\n")
        shutil.copy2(REPO / "LICENSE", folder / "LICENSE")
        shutil.copy2(REPO / "NOTICE", folder / "NOTICE")
        write_checksums(folder)
        total = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        print(f"refreshed {name}: {folder} ({total / 1e9:.2f} GB, {sum(1 for p in folder.rglob('*') if p.is_file())} files)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", type=Path, help="merged HF checkpoint directory")
    ap.add_argument("--adapter", type=Path, help="LoRA adapter directory")
    ap.add_argument("--gguf", type=Path, help="Q4_K_M GGUF file")
    ap.add_argument("--refresh", action="store_true",
                    help="update pipeline/, model cards, LICENSE/NOTICE, and SHA256SUMS in-place under --out")
    ap.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    ap.add_argument("--gguf-repo", default=None, help="default: <model-repo>-GGUF")
    ap.add_argument("--onnx", type=Path, default=None, help="ONNX model folder (transformers.js layout)")
    ap.add_argument("--onnx-repo", default=None, help="default: <model-repo>-ONNX")
    ap.add_argument("--out", type=Path, default=REPO / "dist")
    args = ap.parse_args()
    gguf_repo = args.gguf_repo or args.model_repo + "-GGUF"
    onnx_repo = args.onnx_repo or args.model_repo + "-ONNX"
    gguf_file = "feishengmt-Q4_K_M.gguf"
    if args.refresh:
        refresh_existing(args.out, args.model_repo, gguf_repo, onnx_repo, gguf_file)
        return
    if not (args.merged and args.adapter and args.gguf):
        ap.error("--merged, --adapter, and --gguf are required unless --refresh is set")
    values = {"MODEL_REPO": args.model_repo, "GGUF_REPO": gguf_repo, "MODEL_NAME": args.model_repo.split("/")[-1],
              "GGUF_NAME": gguf_repo.split("/")[-1], "GGUF_FILE": gguf_file, "ONNX_REPO": onnx_repo,
              "ONNX_NAME": onnx_repo.split("/")[-1]}

    missing = [str(p) for p in [args.merged / f for f in MODEL_FILES] + [args.adapter / f for f in ADAPTER_FILES] + [args.gguf]
               if not p.exists()]
    if missing:
        sys.exit("missing files:\n  " + "\n  ".join(missing))

    model, gguf = args.out / "model", args.out / "gguf"
    for d in (model, gguf):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    for f in MODEL_FILES:
        link_or_copy(args.merged / f, model / f)
    for f in ADAPTER_FILES:
        link_or_copy(args.adapter / f, model / "adapter" / f)
    copy_pipeline(model)
    (model / "README.md").write_text(fill((REPO / "release/MODEL_CARD.md").read_text(encoding="utf-8"), values),
                                     encoding="utf-8", newline="\n")

    link_or_copy(args.gguf, gguf / gguf_file)
    copy_pipeline(gguf)
    (gguf / "README.md").write_text(fill((REPO / "release/MODEL_CARD_GGUF.md").read_text(encoding="utf-8"), values),
                                    encoding="utf-8", newline="\n")

    folders = [model, gguf]
    if args.onnx:
        onnx = args.out / "onnx"
        if onnx.exists():
            shutil.rmtree(onnx)
        for p in sorted(args.onnx.rglob("*")):
            if p.is_file():
                link_or_copy(p, onnx / p.relative_to(args.onnx))
        (onnx / "README.md").write_text(fill((REPO / "release/MODEL_CARD_ONNX.md").read_text(encoding="utf-8"), values),
                                        encoding="utf-8", newline="\n")
        folders.append(onnx)

    for d in folders:
        shutil.copy2(REPO / "LICENSE", d / "LICENSE")
        shutil.copy2(REPO / "NOTICE", d / "NOTICE")
        write_checksums(d)

    import json
    (args.out / "release.json").write_text(json.dumps({"model_repo": args.model_repo, "gguf_repo": gguf_repo,
                                                      "gguf_file": gguf_file,
                                                      "onnx_repo": onnx_repo if args.onnx else None}, indent=1) + "\n", encoding="utf-8")
    listing = [("model", model, args.model_repo), ("gguf", gguf, gguf_repo)]
    if args.onnx:
        listing.append(("onnx", args.out / "onnx", onnx_repo))
    for name, d, repo in listing:
        total = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
        print(f"{name}: {d}  ->  {repo}  ({total / 1e9:.2f} GB, {sum(1 for p in d.rglob('*') if p.is_file())} files)")


if __name__ == "__main__":
    main()
