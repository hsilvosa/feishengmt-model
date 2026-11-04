"""Glossary injection for Hy-MT2's native terminology prompt ('参考下面的翻译').
Curated entries (glossary_core.json) + cleaned auto-extracted names (glossary_auto_clean.json) + the 时辰 rule.
Both JSON files ship inside the package (webnovel_mt/data)."""
import json
import re

from webnovel_mt import config

MT = str(config.DATA_DIR)
PLAIN = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
MAX_ENTRIES = 8
NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
WORDS = {2: "two", 4: "four", 6: "six", 8: "eight", 10: "ten", 12: "twelve", 14: "fourteen", 16: "sixteen",
         18: "eighteen", 20: "twenty"}


BLOCK = {"仙游", "紫山真", "雪胡", "天君", "天魔", "冰晶", "凝冰", "白云", "紫薇", "心慈", "陆畏", "百足", "黑城", "黎山", "天塔", "僵盟",
         "常山", "凤仙", "飞车", "魔窟", "神宫", "天山", "余亮", "池曲", "庙明", "战部", "大法师", "元宝", "长毛", "陈衣"}


def _load():
    g = {c["zh"]: c["en"] for c in json.load(open(f"{MT}/glossary_core.json", encoding="utf-8"))}
    for e in json.load(open(f"{MT}/glossary_auto_clean.json", encoding="utf-8")):
        en = e["en"]
        words = en.split()
        # keep multi-word capitalised names / titles only; single generic words are too risky
        if (e["zh"] not in g and e["zh"] not in BLOCK and e["consistency"] >= 0.88 and len(words) >= 2
                and all(w[0].isupper() for w in words)):
            g[e["zh"]] = en
    return g


GLOSSARY = _load()
SORTED = sorted(GLOSSARY, key=len, reverse=True)


def shichen(src):
    out = []
    for m in re.finditer(r"([一二两三四五六七八九十])个时辰", src):
        hours = 2 * NUM[m.group(1)]
        if hours in WORDS:
            out.append((m.start(), m.group(0), f"{WORDS[hours]} hours"))
    for m in re.finditer(r"半个时辰", src):
        out.append((m.start(), m.group(0), "an hour"))
    return out


def entries_for(src, ref=None):
    """Entries (zh, en) whose term occurs in src. If ref is given (training), keep only those the reference respects."""
    found = []
    taken = []
    for zh in SORTED:
        i = src.find(zh)
        if i < 0 or any(zh in t for t in taken):
            continue
        taken.append(zh)
        found.append((i, zh, GLOSSARY[zh]))
    found += shichen(src)
    found.sort()
    ents = [(zh, en) for _, zh, en in found]
    if ref is not None:
        low = ref.lower()
        ents = [(zh, en) for zh, en in ents if en.lower() in low]
    return ents[:MAX_ENTRIES]


def build_prompt(src, ents):
    if not ents:
        return PLAIN.format(src=src)
    return "参考下面的翻译：\n" + "\n".join(f"{zh} 翻译成 {en}" for zh, en in ents) + "\n" + PLAIN.format(src=src)


SCHOOL = {  # school-relative address terms: map the corpus' mixed renderings to the convention the user chose
    "师兄": ([r"[Ee]lder [Bb]rother", r"[Mm]artial [Bb]rother", r"[Oo]lder [Bb]rother"], "Senior Brother"),
    "师姐": ([r"[Ee]lder [Ss]ister", r"[Mm]artial [Ss]ister", r"[Oo]lder [Ss]ister"], "Senior Sister"),
    "师妹": ([r"[Mm]artial [Ss]ister", r"[Yy]ounger [Ss]ister"], "Junior Sister"),
    "师弟": ([r"[Mm]artial [Bb]rother", r"[Yy]ounger [Bb]rother"], "Junior Brother"),
    "师叔": ([r"[Ss]ect [Uu]ncle"], "Martial Uncle"),
}


def normalize_ref(zh, ref):
    """Training only: rewrite the reference to the chosen convention when the source has exactly one school term."""
    present = [t for t in ("师兄", "师弟", "师姐", "师妹") if t in zh]
    if "师叔" in zh and not present:
        present = ["师叔"]
    if len(present) != 1:
        return ref
    pats, canon = SCHOOL[present[0]]
    for p in pats:
        ref = re.sub(p, canon, ref)
    return ref


if __name__ == "__main__":
    print(len(GLOSSARY), "entries;", sum(1 for z in GLOSSARY if len(GLOSSARY[z].split()) >= 2), "multi-word")
    for s in ["他是我的师弟，也是魔道中人。", "一个时辰后，她取出储物袋。", "前辈，晚辈来迟了。", "三个时辰后，众人回到福地。"]:
        print(build_prompt(s, entries_for(s)).replace("\n", " | "))
