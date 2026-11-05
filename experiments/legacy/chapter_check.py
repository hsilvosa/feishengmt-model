# LEGACY (first chapter overlap audit; superseded by scripts/prepare/chapter_overlap.py). Kept as the record of an earlier iteration; paths come from WEBNOVEL_WORK / WUXIA_CORPUS_ROOT.
# Renamed scripts in the repo: see docs/ITERATIONS.md.
"""Leakage audit for chapter-level evaluation: share of 20-char ZH shingles of each chapter_data test chapter
that also occur in the training sources (selected-v2 train, chunk_data train, chapter_data train)."""
import os
import json
import re

import numpy as np
import pyarrow as pa

ROOT = os.environ["WUXIA_CORPUS_ROOT"]
K = 20


def rd(p):
    return pa.ipc.open_stream(pa.memory_map(p)).read_all().to_pylist()


def norm(s):
    return re.sub(r"\s+", "", s)


def shingles(text):
    t = norm(text)
    return [hash(t[i:i + K]) for i in range(0, max(0, len(t) - K + 1))]


def build(rows):
    arr = []
    for r in rows:
        arr.extend(shingles(r["zh"]))
    return np.unique(np.array(arr, dtype=np.int64))


sources = {
    "selected_train": build(rd(f"{ROOT}/wuxia_selected_100000_v2/train/data-00000-of-00001.arrow")),
    "chunk_train": build(rd(f"{ROOT}/chunk_data/train/data-00000-of-00001.arrow")),
    "chapter_train": build(rd(f"{ROOT}/chapter_data/train/data-00000-of-00001.arrow")),
}
print({k: len(v) for k, v in sources.items()}, flush=True)

test = rd(f"{ROOT}/chapter_data/test/data-00000-of-00001.arrow")
rows = []
for i, r in enumerate(test):
    sh = np.array(shingles(r["zh"]), dtype=np.int64)
    row = {"idx": i, "zh_chars": len(r["zh"]), "en_words": len(r["en"].split())}
    for k, s in sources.items():
        row[k] = round(float(np.isin(sh, s).mean()), 3) if len(sh) else None
    rows.append(row)
json.dump(rows, open(os.environ.get("WEBNOVEL_WORK", "work") + "/chapter_overlap.json", "w"))
import statistics as st
for k in sources:
    v = [r[k] for r in rows if r[k] is not None]
    print(k, "mean", round(st.mean(v), 3), "median", st.median(v), "share of chapters with <2% overlap:",
          round(sum(x < 0.02 for x in v) / len(v), 2))
clean = [r for r in rows if all(r[k] < 0.02 for k in sources)]
print("chapters clean against all three sources:", len(clean))
