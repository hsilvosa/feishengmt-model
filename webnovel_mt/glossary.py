"""Glossary injection for Hy-MT2's native terminology prompt ('参考下面的翻译').

Core genre terms (glossary_core.json) + optional presets (glossary_presets.json) +
user/novel-specific overrides + Chinese cultural time-unit rules (时辰, 一炷香, etc.).
"""
import csv
import json
import re
from pathlib import Path

from webnovel_mt import config

MT = str(config.DATA_DIR)
PLAIN = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
MAX_ENTRIES = 12
NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
WORDS = {2: "two", 4: "four", 6: "six", 8: "eight", 10: "ten", 12: "twelve", 14: "fourteen", 16: "sixteen",
         18: "eighteen", 20: "twenty"}

# Kept for backward compatibility with callers inspecting BLOCK.
BLOCK = {"仙游", "紫山真", "雪胡", "天君", "天魔", "冰晶", "凝冰", "白云", "紫薇", "心慈", "陆畏", "百足", "黑城", "黎山", "天塔", "僵盟",
         "常山", "凤仙", "飞车", "魔窟", "神宫", "天山", "余亮", "池曲", "庙明", "战部", "大法师", "元宝", "长毛", "陈衣"}


def _load_legacy_v1() -> dict[str, str]:
    """Load the frozen v1.0-v1.2 76-entry glossary for reproducible A/B evaluation."""
    legacy_path = Path(MT) / "glossary_legacy_v1.json"
    if legacy_path.exists():
        return json.loads(legacy_path.read_text(encoding="utf-8"))
    g = {c["zh"]: c["en"] for c in json.loads((Path(MT) / "glossary_core.json").read_text(encoding="utf-8"))}
    for e in json.loads((Path(MT) / "glossary_auto_clean.json").read_text(encoding="utf-8")):
        en = e["en"]
        words = en.split()
        if (e["zh"] not in g and e["zh"] not in BLOCK and e["consistency"] >= 0.88 and len(words) >= 2
                and all(w[0].isupper() for w in words)):
            g[e["zh"]] = en
    return g


def load_extra_glossary(path) -> dict[str, str]:
    """Load a novel/user glossary from JSON ({zh: en} or [{zh, en}]) or TSV/CSV."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip() and str(v).strip()}
        if isinstance(data, list):
            return {str(e["zh"]).strip(): str(e["en"]).strip()
                    for e in data if e.get("zh") and e.get("en")}
        raise ValueError(f"Unsupported JSON glossary shape in {path}")
    delim = "\t" if p.suffix.lower() == ".tsv" or "\t" in text else ","
    out = {}
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    for row in csv.reader(lines, delimiter=delim):
        if len(row) < 2:
            continue
        zh, en = row[0].strip(), row[1].strip()
        if zh.lower() in ("zh", "source", "src") and en.lower() in ("en", "target", "tgt"):
            continue
        if zh and en:
            out[zh] = en
    return out


def load_glossary(preset="core", extra_path=None, extra=None) -> dict[str, str]:
    """Build a zh->en glossary dict from 'core' (or preset 'ri'|'martial'|'pinyin'|'legacy_v1') + extras."""
    if preset == "legacy_v1":
        g = _load_legacy_v1()
    else:
        g = {c["zh"]: c["en"] for c in json.loads((Path(MT) / "glossary_core.json").read_text(encoding="utf-8"))}
        if preset and preset != "core":
            presets_path = Path(MT) / "glossary_presets.json"
            presets = json.loads(presets_path.read_text(encoding="utf-8")) if presets_path.exists() else {}
            if preset not in presets:
                raise ValueError(f"Unknown glossary preset: {preset!r}")
            g.update(presets[preset])
    if extra_path:
        g.update(load_extra_glossary(extra_path))
    if extra:
        g.update({k: v for k, v in extra.items() if k and v})
    return g


def load_multilang_glossary(lang: str) -> dict[str, str]:
    """Load the core genre glossary for a secondary target language ('es', 'fr', 'pt', 'id', 'ja', 'ko')."""
    path = Path(MT) / "glossary_multilang.json"
    if not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {row["zh"]: row[lang] for row in rows if row.get("zh") and row.get(lang)}


GLOSSARY = load_glossary("core")
SORTED = sorted(GLOSSARY, key=len, reverse=True)


def _mark_non_overlapping(candidates):
    """Given (start, end, zh, en) sorted by priority/length, return non-overlapping (start, zh, en)."""
    used = []
    out = []
    for s, e, zh, en in candidates:
        if any(not (e <= us or s >= ue) for us, ue in used):
            continue
        used.append((s, e))
        out.append((s, zh, en))
    return out


def shichen(src):
    """Extract Chinese double-hour (时辰) expressions and map them to English hours."""
    cands = []
    for pat, en in (
        (r"半个时辰", "an hour"),
        (r"一两个时辰", "two to four hours"),
        (r"两三个时辰", "four to six hours"),
        (r"[数几]个时辰", "several hours"),
    ):
        for m in re.finditer(pat, src):
            cands.append((m.start(), m.end(), m.group(0), en))
    for m in re.finditer(r"([一二两三四五六七八九十])个时辰", src):
        hours = 2 * NUM[m.group(1)]
        if hours in WORDS:
            cands.append((m.start(), m.end(), m.group(0), f"{WORDS[hours]} hours"))
    # Prefer longer expressions (e.g. '两三个时辰' over '三个时辰')
    cands.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    out = _mark_non_overlapping(cands)
    out.sort()
    return out


def time_units(src):
    """Extract 时辰 and cultural time units (一炷香, 一盏茶, 一刻钟)."""
    out = list(shichen(src))
    for pat, en in (
        (r"半炷香", "half an incense stick's time"),
        (r"一炷香", "an incense stick's time"),
        (r"一盏茶", "the time to drink a cup of tea"),
        (r"一刻钟", "a quarter of an hour"),
    ):
        for m in re.finditer(pat, src):
            out.append((m.start(), m.group(0), en))
    out.sort()
    return out


def _scan_tier(src, term_map, occupied, tier):
    """Match terms in `term_map` (longest first) without overlapping already occupied character spans."""
    matches = []
    seen = set()
    for zh in sorted(term_map, key=len, reverse=True):
        if not zh:
            continue
        first_pos = None
        start = 0
        ln = len(zh)
        while True:
            i = src.find(zh, start)
            if i < 0:
                break
            if not any(occupied[i:i + ln]):
                for k in range(i, i + ln):
                    occupied[k] = True
                if first_pos is None:
                    first_pos = i
            start = i + 1
        if first_pos is not None and zh not in seen:
            seen.add(zh)
            matches.append((tier, first_pos, zh, term_map[zh]))
    return matches


def entries_for(src, ref=None, extra=None, glossary=None, max_entries=None):
    """Entries (zh, en) occurring in `src` using span-masked longest-match and priority tiers.

    Tier 1: `extra` (novel/user overrides)
    Tier 2: cultural time units (`time_units`)
    Tier 3: `glossary` (defaults to core `GLOSSARY`)
    If `ref` is given (training), keep only entries whose English target appears in `ref`.
    """
    limit = MAX_ENTRIES if max_entries is None else max_entries
    base_map = GLOSSARY if glossary is None else glossary
    occupied = [False] * len(src)

    found = []
    if extra:
        found.extend(_scan_tier(src, extra, occupied, tier=0))

    # Tier 2: time units (longest first), masked against occupied spans
    tu_cands = sorted(time_units(src), key=lambda x: (-len(x[1]), x[0]))
    seen_tu = set()
    for pos, zh, en in tu_cands:
        ln = len(zh)
        if any(occupied[pos:pos + ln]):
            continue
        for k in range(pos, pos + ln):
            occupied[k] = True
        if zh not in seen_tu:
            seen_tu.add(zh)
            found.append((1, pos, zh, en))

    # Tier 3: base glossary (skip terms already covered by extra)
    if base_map:
        filtered_base = {k: v for k, v in base_map.items() if not extra or k not in extra}
        found.extend(_scan_tier(src, filtered_base, occupied, tier=2))

    if ref is not None:
        low = ref.lower()
        found = [item for item in found if item[3].lower() in low]

    # Select top `limit` by priority (tier asc, reading order asc), then emit in reading order
    found.sort(key=lambda x: (x[0], x[1]))
    selected = found[:limit]
    selected.sort(key=lambda x: x[1])
    return [(zh, en) for _, _, zh, en in selected]


def build_prompt(src, ents, target_lang="English"):
    base = PLAIN.format(src=src) if target_lang == "English" else (
        f"将以下文本翻译为{target_lang}，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
    )
    if not ents:
        return base
    return "参考下面的翻译：\n" + "\n".join(f"{zh} 翻译成 {en}" for zh, en in ents) + "\n" + base


SCHOOL = {  # school-relative address terms: map mixed corpus renderings to Senior/Junior convention
    "师兄": ([r"[Ee]lder [Bb]rother", r"[Oo]lder [Bb]rother"], [r"[Mm]artial [Bb]rother"], "Senior Brother"),
    "师姐": ([r"[Ee]lder [Ss]ister", r"[Oo]lder [Ss]ister"], [r"[Mm]artial [Ss]ister"], "Senior Sister"),
    "师妹": ([r"[Yy]ounger [Ss]ister"], [r"[Mm]artial [Ss]ister"], "Junior Sister"),
    "师弟": ([r"[Yy]ounger [Bb]rother"], [r"[Mm]artial [Bb]rother"], "Junior Brother"),
    "师叔": ([r"[Ss]ect [Uu]ncle"], [], "Martial Uncle"),
}


def normalize_ref(zh, ref):
    """Training only: rewrite reference school terms to the Senior/Junior convention safely.

    Unambiguous patterns (e.g. 'Elder Brother', 'Younger Brother') are always rewritten when their
    matching Chinese term appears. Ambiguous patterns ('Martial Brother'/'Martial Sister') are
    rewritten only when the opposite-seniority term does not also appear in `zh`.
    """
    has_bro_pair = "师兄" in zh and "师弟" in zh
    has_sis_pair = "师姐" in zh and "师妹" in zh
    for term, (unambig, ambig, canon) in SCHOOL.items():
        if term not in zh:
            continue
        for p in unambig:
            ref = re.sub(p, canon, ref)
        is_ambig = (term in ("师兄", "师弟") and has_bro_pair) or (term in ("师姐", "师妹") and has_sis_pair)
        if not is_ambig:
            for p in ambig:
                ref = re.sub(p, canon, ref)
    return ref


if __name__ == "__main__":
    print(len(GLOSSARY), "entries;", sum(1 for z in GLOSSARY if len(GLOSSARY[z].split()) >= 2), "multi-word")
    for s in [
        "他是我的师弟，也是魔道中人。",
        "一个时辰后，她取出储物袋与下品灵石。",
        "太上长老对门内长老说道：两三个时辰后再闭关。",
        "一炷香后，前辈与金丹期修士一同进入秘境。",
    ]:
        print(build_prompt(s, entries_for(s)).replace("\n", " | "))
