"""Extract per-novel entity glossaries (characters, sects, techniques) for v1.3 Stage 1 SFT.

Scans BWB train books (data/train/train/<id>.chs + .enu, id <= 300) and/or window JSONL datasets,
applies the 20-char ZH anti-leakage guard against data/test/ and results/term_eval_v2.json,
and writes {novel_id: {zh: en}} to work/v13/novel_glossaries.json.

Usage:
  python scripts/glossary/extract_novel_glossaries.py --out work/v13/novel_glossaries.json
"""
import argparse
import collections
import json
import pathlib
import re

from webnovel_mt import glossary

EN_NAME_RE = re.compile(r"\b([A-Z][a-z]{1,12}(?: [A-Z][a-z]{1,12}){1,2})\b")
ZH_CAND_RE = re.compile(r"[\u4e00-\u9fff]{2,4}")
BAD_FIRST = {
    "The", "This", "That", "These", "Those", "When", "After", "Before", "However",
    "Although", "Because", "Since", "While", "Then", "There", "Here", "What", "Which",
    "Senior", "Junior", "Young", "Elder", "Master", "Sect", "Golden", "Nascent",
}
GENRE_MARKERS = (
    "修为", "灵气", "灵石", "丹田", "真元", "元婴", "金丹", "筑基", "炼气",
    "神识", "法宝", "阵法", "丹药", "秘境", "储物", "宗门", "长老", "掌门",
    "师兄", "师弟", "前辈", "晚辈", "道友", "武功", "内力", "江湖", "玄气",
)


def norm(s):
    return re.sub(r"\s+", "", s)


def build_leak_shingles():
    eval_sh = set()
    texts = []
    tv2 = pathlib.Path("results/term_eval_v2.json")
    if tv2.exists():
        for it in json.loads(tv2.read_text(encoding="utf-8"))["items"]:
            texts.append(it["zh"])
    for p in pathlib.Path("data/test").rglob("*.chs.txt"):
        texts.extend(ln for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
    for txt in texts:
        t = norm(txt)
        for i in range(0, max(0, len(t) - 19)):
            eval_sh.add(hash(t[i:i + 20]))
    return eval_sh


def leaks(zh, eval_sh):
    t = norm(zh)
    return any(hash(t[i:i + 20]) in eval_sh for i in range(0, max(0, len(t) - 19)))


def extract_from_pairs(pairs, core_keys, min_count=5, min_consistency=0.70, min_dice=0.65):
    if len(pairs) < 20:
        return {}
    en_df = collections.Counter()
    zh_df = collections.Counter()
    co = collections.defaultdict(collections.Counter)
    for z, e in pairs:
        ens = {m for m in EN_NAME_RE.findall(e) if m.split()[0] not in BAD_FIRST}
        zhs = {w for w in ZH_CAND_RE.findall(z) if w not in core_keys}
        for en in ens:
            en_df[en] += 1
        for zh in zhs:
            zh_df[zh] += 1
            for en in ens:
                co[zh][en] += 1
    out = {}
    for zh, cnt in zh_df.items():
        if cnt < min_count or not co[zh]:
            continue
        en, v = co[zh].most_common(1)[0]
        dice = 2 * v / (cnt + en_df[en])
        if v >= min_count and (v / cnt) >= min_consistency and dice >= min_dice:
            out[zh] = en
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default="data/train/train")
    ap.add_argument("--blocks", default="", help="optional JSONL of windows with {novel, zh_clean, en}")
    ap.add_argument("--max-id", type=int, default=300)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--out", default="work/v13/novel_glossaries.json")
    args = ap.parse_args()

    core_keys = set(glossary.load_glossary("core").keys())
    eval_sh = build_leak_shingles()
    result = {}

    td = pathlib.Path(args.train_dir)
    if td.exists():
        for p in sorted(td.glob("*.chs")):
            if not p.stem.isdigit() or int(p.stem) > args.max_id:
                continue
            enu = p.with_suffix(".enu")
            if not enu.exists():
                continue
            cl = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            el = enu.read_text(encoding="utf-8", errors="ignore").splitlines()
            if sum(1 for m in GENRE_MARKERS if m in "\n".join(cl[:15])) < 5:
                continue
            pairs = []
            for c_l, e_l in zip(cl, el):
                zs = [s.strip() for s in c_l.split("<sep>") if s.strip()]
                es = [s.strip() for s in e_l.split("<sep>") if s.strip()]
                if len(zs) != len(es):
                    continue
                for z, e in zip(zs, es):
                    if 15 <= len(z) <= 250 and EN_NAME_RE.search(e) and not leaks(z, eval_sh):
                        pairs.append((z, e))
            ents = extract_from_pairs(pairs, core_keys, min_count=args.min_count)
            if ents:
                result[f"bwb{p.stem}"] = ents

    if args.blocks and pathlib.Path(args.blocks).exists():
        by_novel = collections.defaultdict(list)
        with open(args.blocks, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                z = r.get("zh_clean", r["zh"])
                if not leaks(z, eval_sh):
                    by_novel[r.get("novel", "unknown")].append((z, r["en"]))
        for novel, pairs in by_novel.items():
            ents = extract_from_pairs(pairs, core_keys, min_count=args.min_count)
            if ents:
                result[novel] = ents

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    total_ents = sum(len(v) for v in result.values())
    print(f"Extracted {total_ents} entities across {len(result)} novels -> {out_path}")


if __name__ == "__main__":
    main()
