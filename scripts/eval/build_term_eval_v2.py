"""Build TermEval v2 benchmark (results/term_eval_v2.json) strictly from held-out sources:
- data/valid/ (BWB validation books)
- data/train/train/<id>.chs + <id>.enu with id > 300 (disjoint from the id <= 300 glossary audit)

5 blocks:
1. cultivation: ~140 segments across >=25 xianxia/wuxia terms
2. honorifics: ~50 segments across honorifics & titles
3. time_units: ~18 segments across 时辰, 一炷香, 半炷香, 一盏茶, 一刻钟
4. fp_traps: ~18 non-RI segments containing v1 false-positive triggers (雪松, 逆流, 狐仙, 仙鹤, 王庭, 长毛, 真元, 元石)
5. dynamic_override: ~25 segments testing novel-specific extra_glossary & convention overrides
"""
import argparse
import json
import pathlib
import random
import re

from webnovel_mt import glossary

GENRE_MARKERS = (
    "修为", "灵气", "灵石", "丹田", "真元", "元婴", "金丹", "筑基", "炼气",
    "神识", "法宝", "阵法", "丹药", "秘境", "储物", "宗门", "长老", "掌门",
    "师兄", "师弟", "前辈", "晚辈", "道友", "武功", "内力", "江湖", "玄气",
)

# (term, core_glossary_expected_regex, broad_valid_regex)
CULTIVATION_TERMS = [
    ("筑基", r"Foundation Establishment", r"Foundation Establishment"),
    ("金丹", r"Golden Core", r"(?:Gold|Golden|Aurous) Core"),
    ("元婴", r"Nascent Soul", r"Nascent Soul"),
    ("炼气", r"Qi Condensation", r"Qi (?:Condensation|Refining|Practitioner|Cultivat)"),
    ("化神", r"Soul Formation", r"(?:Soul Formation|Deity Transformation)"),
    ("灵石", r"spirit stones?", r"[Ss]pirit(?:ual)? [Ss]tones?"),
    ("灵气", r"spiritual qi", r"[Ss]piritual (?:qi|energy)|[Ss]pirit [Qq]i"),
    ("灵力", r"spiritual power", r"[Ss]piritual (?:power|energy)|[Ss]pirit (?:power|energy)"),
    ("丹田", r"[Dd]antian", r"[Dd]antian"),
    ("经脉", r"meridians?", r"meridians?"),
    ("神识", r"divine sense", r"(?:divine|spiritual) sense|spiritual consciousness"),
    ("法宝", r"magic treasures?", r"magic(?:al)? treasures?"),
    ("法器", r"magic artifacts?", r"magic(?:al)? (?:artifact|weapon|tool|device)s?"),
    ("阵法", r"formations?", r"formations?|arrays?"),
    ("丹药", r"(?:medicinal )?pills?", r"(?:medicinal )?pills?|elixirs?"),
    ("闭关", r"seclusion", r"seclu(?:sion|ded)|closed[- ]door"),
    ("心魔", r"inner demons?", r"(?:inner|heart) demons?"),
    ("秘境", r"mystic realms?", r"(?:mystic|secret) realms?"),
    ("储物戒", r"storage rings?", r"(?:storage|spatial|interspatial) rings?"),
    ("储物袋", r"storage bags?", r"storage bags?|bags? of holding"),
    ("玉简", r"jade slips?", r"jade slips?"),
    ("修为", r"cultivation base", r"cultivation(?: base| level)?"),
    ("渡劫", r"tribulations?", r"tribulations?"),
    ("妖兽", r"demonic beasts?", r"(?:demonic|monster|spirit) beasts?"),
    ("灵兽", r"spirit beasts?", r"spirit(?:ual)? beasts?"),
    ("宗门", r"sects?", r"sects?"),
    ("剑意", r"sword intent", r"sword intent"),
    ("剑气", r"sword qi", r"sword (?:qi|energy)"),
    ("血脉", r"bloodlines?", r"bloodlines?"),
    ("内力", r"inner energy", r"(?:inner|internal) (?:energy|force)"),
]

HONORIFIC_TERMS = [
    ("前辈", r"[Ss]enior", r"[Ss]enior"),
    ("晚辈", r"[Jj]unior", r"[Jj]unior"),
    ("道友", r"Fellow Daoist", r"(?:Fellow )?Daoist"),
    ("道长", r"Daoist Priest", r"Daoist(?: Priest)?"),
    ("师兄", r"Senior Brother", r"(?:Senior|Elder|Martial) Brother"),
    ("师弟", r"Junior Brother", r"(?:Junior|Younger|Martial) Brother"),
    ("师姐", r"Senior Sister", r"(?:Senior|Elder|Martial) Sister"),
    ("师妹", r"Junior Sister", r"(?:Junior|Younger|Martial) Sister"),
    ("师叔", r"Martial Uncle", r"(?:Martial|Sect) Uncle"),
    ("师父", r"[Mm]aster", r"[Mm]aster"),
    ("太上长老", r"Supreme Elder", r"(?:Supreme|Grand) Elder"),
    ("长老", r"[Ee]lder", r"[Ee]lder"),
    ("掌门", r"Sect Leader", r"Sect (?:Leader|Master)"),
    ("宗主", r"Sect Master", r"Sect (?:Master|Leader)"),
    ("少爷", r"Young Master", r"Young Master"),
    ("公子", r"Young Master", r"Young (?:Master|Noble|Lord)"),
    ("老祖", r"[Aa]ncestor", r"[Aa]ncestor|[Pp]atriarch"),
    ("阁下", r"Your Excellency", r"(?:Your )?Excellency|[Ss]ir"),
]

TIME_TERMS = [
    ("半个时辰", r"an hour|one hour", r"an hour|one hour"),
    ("三个时辰", r"six hours", r"six hours"),
    ("两三个时辰", r"four to six hours", r"four to six hours"),
    ("数个时辰", r"several hours", r"several hours"),
    ("一炷香", r"incense stick", r"incense stick"),
    ("半炷香", r"half an incense stick", r"half (?:an )?incense"),
    ("一盏茶", r"cup of tea", r"(?:cup|pot) of tea"),
    ("一刻钟", r"quarter of an hour", r"quarter of an hour|fifteen minutes"),
]

# Legacy v1 false-positive traps: (term, bad_v1_output_regex)
FP_TRAPS = [
    ("雪松", r"Xue Song"),
    ("逆流", r"Reverse Flow"),
    ("狐仙", r"Hu Immortal"),
    ("仙鹤", r"Immortal Crane"),
    ("王庭", r"Imperial Court"),
    ("长毛", r"Long Hair"),
    ("真元", r"primeval essence"),
    ("元石", r"primeval stones?"),
]


def load_heldout_pairs():
    """Load (source_id, zh, en) strictly from data/valid/ and data/train/train/ (id > 300)."""
    pool = []
    # 1. data/valid/
    vd = pathlib.Path("data/valid")
    for b in sorted(vd.iterdir()):
        if not b.is_dir():
            continue
        for chs in sorted(b.glob("*.chs.txt")):
            ref = chs.with_name(chs.name.replace(".chs.txt", ".ref.txt"))
            if not ref.exists():
                continue
            cl = chs.read_text(encoding="utf-8", errors="ignore").splitlines()
            rl = ref.read_text(encoding="utf-8", errors="ignore").splitlines()
            if len(cl) != len(rl):
                continue
            for z, e in zip(cl, rl):
                z, e = z.strip(), e.strip()
                if 15 <= len(z) <= 280 and e:
                    pool.append((f"valid/{b.name}", z, e))

    # 2. data/train/train/ id > 300 (genre books)
    td = pathlib.Path("data/train/train")
    for p in sorted(td.glob("*.chs")):
        if not p.stem.isdigit() or int(p.stem) <= 300:
            continue
        enu = p.with_suffix(".enu")
        if not enu.exists():
            continue
        cl = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        el = enu.read_text(encoding="utf-8", errors="ignore").splitlines()
        sample_txt = "\n".join(cl[:15])
        is_genre = sum(1 for m in GENRE_MARKERS if m in sample_txt) >= 5
        for c_l, e_l in zip(cl, el):
            zs = [s.strip() for s in c_l.split("<sep>") if s.strip()]
            es = [s.strip() for s in e_l.split("<sep>") if s.strip()]
            if len(zs) != len(es):
                continue
            for z, e in zip(zs, es):
                if 15 <= len(z) <= 280 and e:
                    pool.append((f"train_gt300/{p.stem}", z, e, is_genre))
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/term_eval_v2.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    raw_pool = load_heldout_pairs()
    genre_pool = []
    all_pool = []
    for item in raw_pool:
        if len(item) == 3:
            src, z, e = item
            all_pool.append((src, z, e))
            genre_pool.append((src, z, e))
        else:
            src, z, e, is_g = item
            all_pool.append((src, z, e))
            if is_g:
                genre_pool.append((src, z, e))

    items = []
    used_zh = set()

    def sample_block(block, terms, per_term, pool_src, filter_fn):
        picked = []
        for term, pat1, pat2 in terms:
            cands = [
                (src, z, e) for src, z, e in pool_src
                if term in z and z not in used_zh and filter_fn(term, z, e, pat1, pat2)
            ]
            rng.shuffle(cands)
            # Spread across different books when possible
            by_book = {}
            for src, z, e in cands:
                by_book.setdefault(src, []).append((src, z, e))
            chosen = []
            books = list(by_book.keys())
            rng.shuffle(books)
            while len(chosen) < per_term and any(by_book.values()):
                for bk in books:
                    if by_book[bk] and len(chosen) < per_term:
                        chosen.append(by_book[bk].pop())
            for src, z, e in chosen:
                used_zh.add(z)
                picked.append({
                    "id": f"{block}-{len(picked)}",
                    "block": block,
                    "term": term,
                    "source": src,
                    "zh": z,
                    "en": e,
                    "core_pat": pat1,
                    "broad_pat": pat2,
                })
        return picked

    # Block 1: Cultivation & vocabulary (5 per term across 30 terms -> up to 150)
    b_cult = sample_block(
        "cultivation", CULTIVATION_TERMS, 5, genre_pool,
        lambda t, z, e, p1, p2: bool(re.search(p2, e))
    )
    items.extend(b_cult)

    # Block 2: Honorifics (3 per term across 18 terms -> up to 54)
    b_hon = sample_block(
        "honorifics", HONORIFIC_TERMS, 3, genre_pool,
        lambda t, z, e, p1, p2: bool(re.search(p2, e))
    )
    items.extend(b_hon)

    # Block 3: Time units (up to 3 per term -> ~18-24)
    b_time = sample_block(
        "time_units", TIME_TERMS, 3, genre_pool,
        lambda t, z, e, p1, p2: True
    )
    items.extend(b_time)

    # Block 4: False-positive traps for legacy_v1 (non-RI/non-Condor segments containing v1 triggers)
    b_fp = sample_block(
        "fp_traps", [(t, bad, bad) for t, bad in FP_TRAPS], 3, all_pool,
        lambda t, z, e, bad, _: not re.search(bad, e, re.I)
    )
    items.extend(b_fp)

    # Block 5: Dynamic novel glossary & convention overrides
    # 5a: Convention overrides on real segments containing 师兄/师弟/金丹/储物袋/灵石
    override_specs = [
        ("师兄", "Martial Brother", r"Martial Brother"),
        ("师弟", "Shidi", r"\bShidi\b"),
        ("金丹", "Gold Core", r"Gold Core"),
        ("储物袋", "bag of holding", r"bag of holding"),
        ("灵石", "spirit crystals", r"spirit crystals?"),
    ]
    b_dyn = []
    for term, forced_en, pat in override_specs:
        cands = [(src, z, e) for src, z, e in genre_pool if term in z and z not in used_zh]
        rng.shuffle(cands)
        for src, z, e in cands[:3]:
            used_zh.add(z)
            b_dyn.append({
                "id": f"dynamic-{len(b_dyn)}",
                "block": "dynamic_override",
                "term": term,
                "source": src,
                "zh": z,
                "en": e,
                "extra_glossary": {term: forced_en.rstrip("?")},
                "core_pat": pat,
                "broad_pat": pat,
            })

    # 5b: Novel-specific entities from data/valid/ (book153, book270, book383)
    novel_entities = [
        ("valid/book153", "夜清落", "Ye Qingluo", r"Ye Qingluo"),
        ("valid/book153", "三泉宗", "Three Springs Sect", r"Three Springs Sect"),
        ("valid/book270", "百里红妆", "Baili Hongzhuang", r"Baili Hongzhuang"),
        ("valid/book270", "帝北宸", "Di Beichen", r"Di Beichen"),
        ("valid/book383", "林枫", "Lin Feng", r"Lin Feng"),
    ]
    for src_bk, term, forced_en, pat in novel_entities:
        cands = [(src, z, e) for src, z, e in genre_pool if src == src_bk and term in z and z not in used_zh]
        rng.shuffle(cands)
        for src, z, e in cands[:2]:
            used_zh.add(z)
            b_dyn.append({
                "id": f"dynamic-{len(b_dyn)}",
                "block": "dynamic_override",
                "term": term,
                "source": src,
                "zh": z,
                "en": e,
                "extra_glossary": {term: forced_en},
                "core_pat": pat,
                "broad_pat": pat,
            })
    items.extend(b_dyn)

    counts = {}
    for it in items:
        counts[it["block"]] = counts.get(it["block"], 0) + 1

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"counts": counts, "total": len(items), "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Built TermEval v2:", len(items), "items ->", counts)


if __name__ == "__main__":
    main()
