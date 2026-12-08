"""Audit wuxia/xianxia glossary candidate terms on BWB train books (id <= 300).

Reads data/train/train/<id>.chs and <id>.enu for id <= 300, filters to genre books
(density of cultivation/martial terms >= threshold), and reports empirical English
n-gram frequencies & consistency for candidate terms.

Usage:
  python scripts/glossary/audit_core_bwb.py [--out results/glossary_bwb_audit.json]
"""
import argparse
import collections
import json
import pathlib
import re

TOK = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "by", "from", "is", "are", "was", "were", "be", "been", "being", "it", "its",
    "he", "she", "they", "his", "her", "their", "this", "that", "these", "those",
    "as", "but", "not", "no", "if", "so", "than", "then", "into", "out", "up",
    "down", "had", "has", "have", "would", "could", "should", "will", "can",
    "one", "all", "you", "your", "i", "my", "we", "our", "me", "him", "them",
    "who", "which", "what", "when", "where", "how", "why", "there", "here",
}

GENRE_MARKERS = (
    "修为", "灵气", "灵石", "丹田", "真元", "元婴", "金丹", "筑基", "炼气",
    "神识", "法宝", "阵法", "丹药", "秘境", "储物", "宗门", "长老", "掌门",
    "师兄", "师弟", "前辈", "晚辈", "道友", "武功", "内力", "内功", "江湖",
    "玄气", "斗气", "经脉", "妖兽", "修士", "仙人", "闭关",
)

CANDIDATES = {
    # Honorifics & forms of address
    "前辈": "honorifics",
    "晚辈": "honorifics",
    "道友": "honorifics",
    "道长": "honorifics",
    "施主": "honorifics",
    "师兄": "honorifics",
    "师弟": "honorifics",
    "师姐": "honorifics",
    "师妹": "honorifics",
    "师叔": "honorifics",
    "师伯": "honorifics",
    "师祖": "honorifics",
    "师尊": "honorifics",
    "师父": "honorifics",
    "师侄": "honorifics",
    "贤侄": "honorifics",
    "贤弟": "honorifics",
    "弟子": "honorifics",
    "长老": "honorifics",
    "太上长老": "honorifics",
    "大长老": "honorifics",
    "掌门": "honorifics",
    "宗主": "honorifics",
    "少宗主": "honorifics",
    "门主": "honorifics",
    "阁主": "honorifics",
    "谷主": "honorifics",
    "殿主": "honorifics",
    "堂主": "honorifics",
    "老祖": "honorifics",
    "老夫": "honorifics",
    "老朽": "honorifics",
    "在下": "honorifics",
    "本座": "honorifics",
    "本尊": "honorifics",
    "阁下": "honorifics",
    "少爷": "honorifics",
    "公子": "honorifics",
    "小姐": "honorifics",
    "姑娘": "honorifics",
    "少侠": "honorifics",
    "大侠": "honorifics",
    "侠士": "honorifics",
    "仙子": "honorifics",
    "真人": "honorifics",
    "散修": "honorifics",
    "修士": "honorifics",
    "炼丹师": "honorifics",
    "炼器师": "honorifics",
    "阵法师": "honorifics",
    # Cultivation realms & stages
    "修为": "cultivation",
    "炼气": "cultivation",
    "练气": "cultivation",
    "炼气期": "cultivation",
    "炼气境": "cultivation",
    "筑基": "cultivation",
    "筑基期": "cultivation",
    "筑基境": "cultivation",
    "结丹": "cultivation",
    "金丹": "cultivation",
    "金丹期": "cultivation",
    "金丹境": "cultivation",
    "元婴": "cultivation",
    "元婴期": "cultivation",
    "元婴境": "cultivation",
    "化神": "cultivation",
    "化神期": "cultivation",
    "化神境": "cultivation",
    "合体期": "cultivation",
    "合体境": "cultivation",
    "大乘期": "cultivation",
    "大乘境": "cultivation",
    "渡劫": "cultivation",
    "渡劫期": "cultivation",
    "飞升": "cultivation",
    "后天境": "cultivation",
    "先天境": "cultivation",
    "宗师": "cultivation",
    "大宗师": "cultivation",
    "半步": "cultivation",
    "巅峰": "cultivation",
    "瓶颈": "cultivation",
    "突破": "cultivation",
    "闭关": "cultivation",
    "打坐": "cultivation",
    "吐纳": "cultivation",
    "心魔": "cultivation",
    "天劫": "cultivation",
    "雷劫": "cultivation",
    "走火入魔": "cultivation",
    "夺舍": "cultivation",
    "辟谷": "cultivation",
    "肉身": "cultivation",
    "元神": "cultivation",
    "神魂": "cultivation",
    "神识": "cultivation",
    "灵识": "cultivation",
    "念力": "cultivation",
    "血脉": "cultivation",
    "体质": "cultivation",
    "灵根": "cultivation",
    # Energy, body & techniques
    "灵气": "energy",
    "灵力": "energy",
    "真气": "energy",
    "真元": "energy",
    "仙气": "energy",
    "仙元": "energy",
    "元气": "energy",
    "玄气": "energy",
    "斗气": "energy",
    "煞气": "energy",
    "魔气": "energy",
    "鬼气": "energy",
    "杀气": "energy",
    "杀意": "energy",
    "剑意": "energy",
    "刀意": "energy",
    "剑气": "energy",
    "威压": "energy",
    "丹田": "body",
    "经脉": "body",
    "穴道": "body",
    "穴位": "body",
    "识海": "body",
    "气海": "body",
    "内功": "martial",
    "内力": "martial",
    "武功": "martial",
    "武技": "martial",
    "轻功": "martial",
    "身法": "martial",
    "功法": "martial",
    "心法": "martial",
    "秘籍": "martial",
    "神通": "martial",
    "仙法": "martial",
    "法术": "martial",
    "术法": "martial",
    "杀招": "martial",
    "绝招": "martial",
    "招式": "martial",
    "剑诀": "martial",
    # Items, treasures & pills
    "灵石": "items",
    "下品灵石": "items",
    "中品灵石": "items",
    "上品灵石": "items",
    "极品灵石": "items",
    "元石": "items",
    "仙石": "items",
    "储物袋": "items",
    "储物戒": "items",
    "空间戒指": "items",
    "纳戒": "items",
    "乾坤袋": "items",
    "法宝": "items",
    "法器": "items",
    "灵器": "items",
    "宝器": "items",
    "圣器": "items",
    "仙器": "items",
    "神器": "items",
    "本命法宝": "items",
    "飞剑": "items",
    "玉简": "items",
    "玉佩": "items",
    "传音符": "items",
    "符箓": "items",
    "符篆": "items",
    "丹药": "items",
    "灵药": "items",
    "灵草": "items",
    "仙丹": "items",
    "丹方": "items",
    "炼丹": "items",
    "丹炉": "items",
    "药鼎": "items",
    "炉鼎": "items",
    "阵法": "items",
    "大阵": "items",
    "禁制": "items",
    "聚灵阵": "items",
    "传送阵": "items",
    # World, sects, creatures & paths
    "江湖": "world",
    "武林": "world",
    "宗门": "world",
    "门派": "world",
    "外门": "world",
    "内门": "world",
    "核心弟子": "world",
    "亲传弟子": "world",
    "记名弟子": "world",
    "正道": "world",
    "魔道": "world",
    "邪道": "world",
    "魔修": "world",
    "妖修": "world",
    "剑修": "world",
    "体修": "world",
    "鬼修": "world",
    "秘境": "world",
    "福地": "world",
    "洞天": "world",
    "洞府": "world",
    "禁地": "world",
    "藏经阁": "world",
    "炼丹房": "world",
    "妖兽": "creatures",
    "灵兽": "creatures",
    "凶兽": "creatures",
    "魔兽": "creatures",
    "神兽": "creatures",
    "妖丹": "creatures",
    "魔核": "creatures",
    "兽核": "creatures",
    "蛊师": "gu",
    "蛊仙": "gu",
    "蛊虫": "gu",
    # Gestures, tropes & units
    "拱手": "gestures",
    "抱拳": "gestures",
    "作揖": "gestures",
    "行礼": "gestures",
    "磕头": "gestures",
    "传音": "gestures",
    "滴血认主": "gestures",
    "一炷香": "units",
    "半炷香": "units",
    "一盏茶": "units",
    "一刻钟": "units",
    "天材地宝": "idiom",
    "灵丹妙药": "idiom",
    "奇遇": "idiom",
}


def en_ngrams(text, nmax=3):
    w = [t.replace("’", "'") for t in TOK.findall(text)]
    lo = [t.lower() for t in w]
    out = {}
    for n in range(1, nmax + 1):
        for i in range(len(w) - n + 1):
            sub = lo[i:i + n]
            if all(tok in STOPWORDS for tok in sub):
                continue
            if sub[0] in STOPWORDS or sub[-1] in STOPWORDS:
                continue
            key = " ".join(sub)
            out.setdefault(key, " ".join(w[i:i + n]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default="data/train/train")
    ap.add_argument("--max-id", type=int, default=300)
    ap.add_argument("--min-markers", type=int, default=5)
    ap.add_argument("--out", default="results/glossary_bwb_audit.json")
    args = ap.parse_args()

    td = pathlib.Path(args.train_dir)
    books = []
    pairs = []
    for p in sorted(td.glob("*.chs")):
        if not p.stem.isdigit() or int(p.stem) > args.max_id:
            continue
        enu = p.with_suffix(".enu")
        if not enu.exists():
            continue
        chs_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        enu_lines = enu.read_text(encoding="utf-8", errors="ignore").splitlines()
        sample_txt = "\n".join(chs_lines[:10])
        marker_hits = sum(1 for m in GENRE_MARKERS if m in sample_txt)
        if marker_hits < args.min_markers:
            continue
        books.append(p.stem)
        for chs_l, enu_l in zip(chs_lines, enu_lines):
            zh_segs = [s.strip() for s in chs_l.split("<sep>") if s.strip()]
            en_segs = [s.strip() for s in enu_l.split("<sep>") if s.strip()]
            if len(zh_segs) != len(en_segs):
                continue
            for z, e in zip(zh_segs, en_segs):
                if z and e and len(z) <= 500:
                    pairs.append((p.stem, z, e))

    print(f"Genre books (id <= {args.max_id}): {len(books)}, aligned segments: {len(pairs)}", flush=True)
    docs = [en_ngrams(e) for _, _, e in pairs]
    df = collections.Counter(k for d in docs for k in d)

    results = {}
    for term, cat in CANDIDATES.items():
        idx = [i for i, (_, z, _) in enumerate(pairs) if term in z]
        if not idx:
            continue
        t_books = len({pairs[i][0] for i in idx})
        c = collections.Counter(k for i in idx for k in docs[i])
        scored = []
        for k, v in c.items():
            if v < max(2, 0.08 * len(idx)):
                continue
            dice = 2 * v / (len(idx) + df[k])
            surf = collections.Counter(docs[i][k] for i in idx if k in docs[i]).most_common(1)[0][0]
            scored.append((dice, v, surf, k))
        scored.sort(reverse=True)
        top = [
            {"en": surf, "key": k, "count": v, "consistency": round(v / len(idx), 3), "dice": round(d, 3)}
            for d, v, surf, k in scored[:5]
        ]
        results[term] = {
            "category": cat,
            "n_segments": len(idx),
            "n_books": t_books,
            "top": top,
        }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"books": len(books), "segments": len(pairs), "terms": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {len(results)} audited terms to {out_path}", flush=True)
    for term, info in sorted(results.items(), key=lambda kv: -kv[1]["n_segments"]):
        top_str = "; ".join(f"{x['en']} ({x['count']}/{info['n_segments']}={int(100*x['consistency'])}%)" for x in info["top"][:3])
        print(f"  {term:6s} [{info['category']:10s}] books={info['n_books']:3d} n={info['n_segments']:5d} | {top_str}")


if __name__ == "__main__":
    main()
