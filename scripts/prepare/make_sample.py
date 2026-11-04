"""Build a small, reproducible ZH->EN test sample from the wuxia corpus (v2 test + chunk_data test)."""
import json
import random
import sys

import pyarrow as pa
from webnovel_mt import config  # noqa: E402

ROOT = str(config.corpus_root())
N_SENT = int(sys.argv[1]) if len(sys.argv) > 1 else 150
N_PARA = int(sys.argv[2]) if len(sys.argv) > 2 else 20


def read(path):
    return pa.ipc.open_stream(pa.memory_map(path)).read_all().to_pylist()


rng = random.Random(0)

sent = read(f"{ROOT}/wuxia_selected_100000_v2/test/data-00000-of-00001.arrow")
sent = [r for r in sent if 10 <= len(r["zh"]) <= 150 and r["en"].strip()]
sent = rng.sample(sent, N_SENT)

para = read(f"{ROOT}/chunk_data/test/data-00000-of-00001.arrow")
para = [r for r in para if 150 <= len(r["zh"]) <= 400 and r["en"].strip()]
para = rng.sample(para, N_PARA)

out = [{"id": f"s{i}", "kind": "sentence", "zh": r["zh"], "en": r["en"]} for i, r in enumerate(sent)]
out += [{"id": f"p{i}", "kind": "paragraph", "zh": r["zh"], "en": r["en"]} for i, r in enumerate(para)]
config.WORK.mkdir(parents=True, exist_ok=True)
json.dump(out, open(f"{config.WORK.as_posix()}/sample.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(sent), "sentences,", len(para), "paragraphs")
print("mean zh chars sent/para:",
      sum(len(r["zh"]) for r in sent) / len(sent), sum(len(r["zh"]) for r in para) / len(para))
