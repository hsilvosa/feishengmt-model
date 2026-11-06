"""Paths shared by the library and the scripts. Everything is configurable through environment variables.

WEBNOVEL_WORK       working directory for adapters, merged weights, GGUF files and model outputs (default: ./work)
WUXIA_CORPUS_ROOT   the corpus' `processed_data` directory (only needed by training and evaluation scripts)
WUXIA_RAW_ROOT      the corpus' `wuxia_corpus/data` directory (segmented chapters and alignments; only the block builder needs it)
LLAMA_CPP_BIN       directory with llama-server / llama-quantize (default: look them up on PATH)
"""
import os
import shutil
from pathlib import Path

WORK = Path(os.environ.get("WEBNOVEL_WORK", "work")).resolve()
DATA_DIR = Path(__file__).resolve().parent / "data"


def corpus_root() -> Path:
    root = os.environ.get("WUXIA_CORPUS_ROOT")
    if not root:
        raise RuntimeError("Set WUXIA_CORPUS_ROOT to the corpus' processed_data directory.")
    return Path(root)


def raw_root() -> Path:
    root = os.environ.get("WUXIA_RAW_ROOT")
    if not root:
        raise RuntimeError("Set WUXIA_RAW_ROOT to the corpus' wuxia_corpus/data directory (segmented chapters and alignments).")
    return Path(root)


def llama_bin(name: str) -> str:
    """Return the path of a llama.cpp executable (e.g. 'llama-server')."""
    folder = os.environ.get("LLAMA_CPP_BIN")
    if folder:
        for cand in (Path(folder) / name, Path(folder) / f"{name}.exe"):
            if cand.exists():
                return str(cand)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"{name} not found: install llama.cpp or set LLAMA_CPP_BIN.")
    return found
