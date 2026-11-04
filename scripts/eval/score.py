"""Score out_<key>.json files against sample.json: SacreBLEU + chrF by kind, plus empty/overlong checks."""
import json
import sys

import sacrebleu
from webnovel_mt import config  # noqa: E402

items = json.load(open(f"{config.WORK.as_posix()}/sample.json", encoding="utf-8"))
keys = sys.argv[1:] or ["hy", "index", "qwen", "gemma"]
rows = []
for k in keys:
    try:
        d = json.load(open(f"{config.WORK.as_posix()}/out_{k}.json", encoding="utf-8"))
    except FileNotFoundError:
        continue
    row = {"model": d["stats"]["model"], "tok/s": d["stats"]["tok_per_s_batched"],
           "gen_s": d["stats"]["gen_s"], "vram": d["stats"]["peak_vram_gb"]}
    for kind in ("sentence", "paragraph"):
        sub = [i for i in items if i["kind"] == kind]
        hyp = [d["hyp"][i["id"]] for i in sub]
        ref = [[i["en"] for i in sub]]
        row[f"{kind[:4]}_BLEU"] = round(sacrebleu.corpus_bleu(hyp, ref).score, 1)
        row[f"{kind[:4]}_chrF"] = round(sacrebleu.corpus_chrf(hyp, ref).score, 1)
        row[f"{kind[:4]}_empty"] = sum(1 for h in hyp if not h.strip())
        row[f"{kind[:4]}_hasCJK"] = sum(1 for h in hyp if any("\u4e00" <= c <= "\u9fff" for c in h))
    rows.append(row)
for r in rows:
    print(r)
