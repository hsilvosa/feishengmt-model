"""Leakage audit for chapter-level evaluation (fast version): share of 20-char ZH shingles of each chapter_data test
chapter that also occur in training sources (selected-v2 train, chunk_data train, chapter_data train)."""
import json
import re
import statistics as st

import numpy as np
import pyarrow as pa
from webnovel_mt import config  # noqa: E402

ROOT = str(config.corpus_root())
K = 20


def rd(p):
    return pa.ipc.open_stream(pa.memory_map(p)).read_all().to_pylist()


def norm(s):
    return re.sub(r"\s+", "", s)


def shingles(text):
    t = norm(text)
    return np.array([hash(t[i:i + K]) for i in range(0, max(0, len(t) - K + 1))], dtype=np.int64)


test = rd(f"{ROOT}/chapter_data/test/data-00000-of-00001.arrow")
tsh = [shingles(r["zh"]) for r in test]
uniq = np.unique(np.concatenate(tsh))
print("test chapters", len(test), "unique shingles", len(uniq), flush=True)

found = {}
for name, path in [("selected_train", "wuxia_selected_100000_v2/train"), ("chunk_train", "chunk_data/train"),
                   ("chapter_train", "chapter_data/train")]:
    rows = rd(f"{ROOT}/{path}/data-00000-of-00001.arrow")
    hit = []
    for b in range(0, len(rows), 2000):
        arr = np.concatenate([shingles(r["zh"]) for r in rows[b:b + 2000]] or [np.empty(0, np.int64)])
        if not len(arr):
            continue
        idx = np.minimum(np.searchsorted(uniq, arr), len(uniq) - 1)
        hit.append(np.unique(arr[uniq[idx] == arr]))
    found[name] = np.unique(np.concatenate(hit)) if hit else np.empty(0, np.int64)
    print(name, "rows", len(rows), "test shingles found", len(found[name]), flush=True)

out = []
for i, (r, sh) in enumerate(zip(test, tsh)):
    row = {"idx": i, "zh_chars": len(r["zh"]), "en_words": len(r["en"].split())}
    for name, f in found.items():
        row[name] = round(float(np.isin(sh, f).mean()), 3) if len(sh) else None
    out.append(row)
json.dump(out, open(f"{config.WORK.as_posix()}/chapter_overlap.json", "w"))
for name in found:
    v = [r[name] for r in out if r[name] is not None]
    print(name, "mean", round(st.mean(v), 3), "median", st.median(v), "share of chapters <2% overlap:",
          round(sum(x < 0.02 for x in v) / len(v), 2))
print("chapters clean (<2%) vs all three sources:", sum(all(r[n] < 0.02 for n in found) for r in out))
