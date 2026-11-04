"""Build a glossary proposal from the training split only (wuxia_selected_100000_v2/train).
Step 1: seed honorific/cultivation terms -> distribution of English renderings.
Step 2: auto candidates: recurring ZH nouns/names with a dominant English rendering (Dice association over segments).
Outputs glossary_seed.json / glossary_auto.json."""
import collections
import json
import re

import jieba.posseg as pseg
import pyarrow as pa
from webnovel_mt import config  # noqa: E402

R = str(config.corpus_root())
rows = pa.ipc.open_stream(pa.memory_map(f"{R}/wuxia_selected_100000_v2/train/data-00000-of-00001.arrow")).read_all().to_pylist()
rows = [r for r in rows if r["zh"].strip() and r["en"].strip()]
print("segments", len(rows), flush=True)

TOK = re.compile(r"[A-Za-z][A-Za-z'’\-]*")


def en_ngrams(text, nmax=3):
    w = [t.replace("’", "'") for t in TOK.findall(text)]
    lo = [t.lower() for t in w]
    out = {}
    for n in range(1, nmax + 1):
        for i in range(len(w) - n + 1):
            key = " ".join(lo[i:i + n])
            out.setdefault(key, " ".join(w[i:i + n]))  # keep first surface form
    return out


docs = [en_ngrams(r["en"]) for r in rows]
df = collections.Counter(k for d in docs for k in d)
print("english n-gram types", len(df), flush=True)

SEED = ["前辈", "晚辈", "道友", "师兄", "师弟", "师姐", "师妹", "师父", "师尊", "师叔", "师伯", "师祖", "弟子", "掌门", "长老",
        "宗主", "少爷", "小姐", "公子", "姑娘", "大侠", "少侠", "在下", "老夫", "本座", "小侄", "贤侄", "贤弟", "世伯", "魔道", "正道",
        "仙窍", "元石", "真元", "仙元", "福地", "洞天", "储物袋", "灵石", "丹药", "金丹", "元婴", "渡劫", "修为", "宗门", "外门",
        "内门", "内力", "内功", "武功", "轻功", "江湖", "武林", "蛊师", "蛊仙", "蛊虫", "杀招", "时辰", "炉鼎"]
seed_out = {}
for t in SEED:
    idx = [i for i, r in enumerate(rows) if t in r["zh"]]
    if len(idx) < 3:
        continue
    c = collections.Counter(k for i in idx for k in docs[i] if k.count(" ") <= 2)
    best = sorted(((2 * v / (len(idx) + df[k]), k, v) for k, v in c.items() if v >= max(3, 0.12 * len(idx))), reverse=True)[:4]
    seed_out[t] = {"n": len(idx), "top": [{"en": k, "in_segments": v, "dice": round(d, 2)} for d, k, v in best]}
json.dump(seed_out, open(f"{config.WORK.as_posix()}/glossary_seed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for t, v in seed_out.items():
    print(t, v["n"], "|", "; ".join(f"{x['en']} ({x['in_segments']})" for x in v["top"]), flush=True)

# ---- auto candidates -------------------------------------------------------------------------------------------
zcount = collections.Counter()
zsegs = collections.defaultdict(set)
for i, r in enumerate(rows):
    seen = set()
    for w, flag in pseg.cut(r["zh"]):
        if 2 <= len(w) <= 5 and flag[0] in ("n", "l") and re.fullmatch(r"[\u4e00-\u9fff]+", w):
            seen.add(w)
    for w in seen:
        zcount[w] += 1
        zsegs[w].add(i)
cands = [w for w, c in zcount.items() if c >= 25]
print("ZH candidates (freq>=25):", len(cands), flush=True)
out = []
for w in cands:
    idx = zsegs[w]
    c = collections.Counter(k for i in idx for k in docs[i])
    best = None
    for k, v in c.items():
        if v < 0.45 * len(idx) or df[k] > 6 * len(idx):
            continue
        d = 2 * v / (len(idx) + df[k])
        if best is None or d > best[0]:
            best = (d, k, v)
    if best and best[0] >= 0.5:
        k = best[1]
        # expand to a longer n-gram that contains it when almost as frequent ("Fang" -> "Fang Yuan")
        longer = [(len(k2.split()), v2, k2) for k2, v2 in c.items()
                  if k2 != k and f" {k} " in f" {k2} " and v2 >= 0.8 * best[2] and len(k2.split()) <= 3]
        if longer:
            k = max(longer)[2]
        v = sum(1 for i in idx if k in docs[i])
        surf = collections.Counter(docs[i][k] for i in idx if k in docs[i]).most_common(1)[0][0]
        out.append({"zh": w, "en": surf, "n": len(idx), "consistency": round(v / len(idx), 2), "dice": round(best[0], 2)})
out.sort(key=lambda x: -x["n"])
json.dump(out, open(f"{config.WORK.as_posix()}/glossary_auto.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("auto entries:", len(out))
for e in out[:60]:
    print(e["zh"], "->", e["en"], e["n"], e["consistency"], flush=True)
