"""Assemble glossary_proposal.md, glossary_core.json (curated, with status) and glossary_auto_clean.json."""
import json
from webnovel_mt import config  # noqa: E402

seed = json.load(open(f"{config.WORK.as_posix()}/glossary_seed.json", encoding="utf-8"))
auto = json.load(open(f"{config.WORK.as_posix()}/glossary_auto.json", encoding="utf-8"))

# (zh, proposed English, status). status "ok" = corpus supports it clearly; "decide" = corpus is mixed, needs your call.
CURATED = [
    ("前辈", "Senior", "ok"), ("晚辈", "Junior", "ok"), ("道友", "Fellow Daoist", "ok"),
    ("师兄", "Senior Brother", "decide"), ("师弟", "Junior Brother", "ok"), ("师姐", "Senior Sister", "decide"),
    ("师妹", "Junior Sister", "decide"), ("师叔", "Martial Uncle", "decide"), ("师父", "Master", "ok"),
    ("师尊", "Master", "ok"), ("贤侄", "Junior", "decide"), ("贤弟", "Junior Brother", "decide"),
    ("弟子", "disciple", "ok"), ("长老", "Elder", "ok"), ("掌门", "Sect Leader", "ok"), ("宗主", "Sect Leader", "ok"),
    ("少爷", "Young Master", "ok"), ("公子", "Young Master", "ok"), ("小姐", "Miss", "decide"),
    ("魔道", "demonic path", "ok"), ("正道", "righteous path", "ok"), ("仙窍", "immortal aperture", "ok"),
    ("福地", "blessed land", "ok"), ("洞天", "grotto-heaven", "ok"), ("储物袋", "bag of holding", "ok"),
    ("元石", "primeval stones", "ok"), ("真元", "primeval essence", "ok"), ("仙元", "immortal essence", "ok"),
    ("元婴", "Nascent Soul", "ok"), ("金丹", "Gold Core", "ok"), ("修为", "cultivation base", "ok"),
    ("渡劫", "tribulation", "ok"), ("外门", "Outer Sect", "ok"), ("内门", "Inner Sect", "ok"),
    ("蛊师", "Gu Master", "ok"), ("蛊仙", "Gu Immortal", "ok"), ("蛊虫", "Gu worm", "ok"), ("杀招", "killer move", "ok"),
    ("内功", "internal energy", "decide"), ("武功", "martial arts", "ok"), ("轻功", "lightness kungfu", "decide"),
    ("江湖", "jianghu", "ok"), ("武林", "wulin", "decide"), ("炉鼎", "furnace", "decide"),
]
core = []
for zh, en, status in CURATED:
    ev = seed.get(zh)
    evid = "; ".join(f"{x['en']} ({x['in_segments']})" for x in ev["top"][:3]) if ev else "no data"
    core.append({"zh": zh, "en": en, "status": status, "n_train": ev["n"] if ev else 0, "corpus": evid})
json.dump(core, open(f"{config.WORK.as_posix()}/glossary_core.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

BAD = {"仙道", "魔女", "手段", "速度", "天地", "弟子", "修士", "求真", "鸿运", "皇城", "墨瑶", "任务", "核心", "智慧", "巅峰", "眉头"}
core_zh = {c["zh"] for c in core}
clean = [e for e in auto if e["consistency"] >= 0.75 and e["n"] >= 40 and e["zh"] not in BAD and e["zh"] not in core_zh
         and len(e["en"]) >= 3]
json.dump(clean, open(f"{config.WORK.as_posix()}/glossary_auto_clean.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

md = ["# Glossary proposal (built from wuxia_selected_100000_v2/train only)\n",
      "## A. Curated terms (honorifics, cultivation vocabulary)\n",
      "`decide` = the corpus is mixed, so the proposed English is my suggestion and needs your decision.\n",
      "| ZH | Proposed | Status | Train segments | What the corpus does (English n-gram: segments) |", "|---|---|---|---|---|"]
for c in core:
    md.append(f"| {c['zh']} | {c['en']} | {c['status']} | {c['n_train']} | {c['corpus']} |")
md += ["\n## B. Auto-extracted terms and names (consistency >= 75%, >= 40 segments) - review before use\n",
       f"{len(clean)} entries. Same-segment association, so a few are partial or wrong.\n",
       "| ZH | English | Segments | Consistency |", "|---|---|---|---|"]
for e in clean:
    md.append(f"| {e['zh']} | {e['en']} | {e['n']} | {int(100 * e['consistency'])}% |")
open(f"{config.WORK.as_posix()}/glossary_proposal.md", "w", encoding="utf-8").write("\n".join(md))
print("curated", len(core), "auto clean", len(clean))
print([c["zh"] + "→" + c["en"] for c in core if c["status"] == "decide"])
