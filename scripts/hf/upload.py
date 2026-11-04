"""Check the folders built by prepare_release.py and, only with --yes, upload them to the Hugging Face Hub.

Default is a dry run: it lists every file with its size and runs the pre-flight checks, then exits without contacting
the Hub. Uploading needs --yes and a token (HF_TOKEN or a prior `huggingface-cli login`). Repositories are created
private; pass --public to create them public. Always test the private repositories before making them public.

Usage:
  python scripts/hf/upload.py                      # dry run
  python scripts/hf/upload.py --yes                # upload as private repositories
  python scripts/hf/upload.py --yes --public
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CJK = re.compile(r"[\u4e00-\u9fff]")


def read_front_matter_field(readme: Path, field: str):
    m = re.search(rf"^{field}:\s*(.+)$", readme.read_text(encoding="utf-8"), flags=re.M)
    return m.group(1).strip() if m else None


def preflight(folder: Path, kind: str):
    problems = []
    readme = folder / "README.md"
    if not readme.exists():
        return [f"{kind}: README.md missing"]
    text = readme.read_text(encoding="utf-8")
    if "{{" in text:
        problems.append(f"{kind}: unfilled placeholder in README.md")
    if read_front_matter_field(readme, "license") != "apache-2.0":
        problems.append(f"{kind}: license metadata is not apache-2.0")
    for need in ("LICENSE", "NOTICE", "SHA256SUMS", "pipeline/webnovel_mt/glossary.py", "pipeline/webnovel_mt/data/glossary_core.json"):
        if not (folder / need).exists():
            problems.append(f"{kind}: {need} missing")
    if "Tencent" not in (folder / "NOTICE").read_text(encoding="utf-8"):
        problems.append(f"{kind}: NOTICE does not credit Tencent")
    if "tencent/Hy-MT2-1.8B" not in text:
        problems.append(f"{kind}: README does not name the base model")
    # no corpus passages: long Chinese runs outside the glossary data are suspicious
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix in {".md", ".json", ".txt", ".py"} and "glossary" not in p.name and p.name != "tokenizer.json" \
                and p.name != "tokenizer_config.json" and p.stat().st_size < 2_000_000:
            body = p.read_text(encoding="utf-8", errors="ignore")
            long_runs = [m for m in re.findall(r"[\u4e00-\u9fff，。！？“”：；、]{60,}", body)]
            if long_runs:
                problems.append(f"{kind}: {p.relative_to(folder)} contains a Chinese run of {len(long_runs[0])} characters")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist", type=Path, default=REPO / "dist")
    ap.add_argument("--model-repo", default=None, help="override the repo id (default: read from the model card)")
    ap.add_argument("--gguf-repo", default=None)
    ap.add_argument("--yes", action="store_true", help="really upload (default: dry run)")
    ap.add_argument("--public", action="store_true", help="create the repositories as public")
    args = ap.parse_args()

    targets = [("model", args.dist / "model"), ("gguf", args.dist / "gguf")]
    problems = []
    for kind, folder in targets:
        if not folder.exists():
            sys.exit(f"{folder} does not exist: run scripts/hf/prepare_release.py first")
        problems += preflight(folder, kind)
        print(f"\n== {kind}: {folder}")
        for p in sorted(folder.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                print(f"  {p.stat().st_size / 1e6:10.2f} MB  {p.relative_to(folder).as_posix()}")
    print()
    if problems:
        print("PRE-FLIGHT PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("pre-flight checks passed")

    info = json.loads((args.dist / "release.json").read_text(encoding="utf-8"))
    model_repo = args.model_repo or info["model_repo"]
    gguf_repo = args.gguf_repo or info["gguf_repo"]
    print(f"model -> {model_repo}\ngguf  -> {gguf_repo}\nvisibility: {'public' if args.public else 'private'}")
    if not args.yes:
        print("\nDry run only. Nothing was uploaded. Re-run with --yes to upload.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    print("authenticated as:", api.whoami()["name"])
    for (kind, folder), repo in zip(targets, (model_repo, gguf_repo)):
        api.create_repo(repo, repo_type="model", private=not args.public, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(folder),
                          commit_message=f"Upload {kind} v0.1 preview", ignore_patterns=["__pycache__/*", "*.pyc"])
        print("uploaded", repo)


if __name__ == "__main__":
    main()
