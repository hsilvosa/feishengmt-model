"""Unit tests for glossary loading, span matching, time rules, normalization, and window integration."""
import json
from pathlib import Path

from webnovel_mt import glossary, windows


def test_core_removes_novel_names_and_legacy_retains_them():
    core = glossary.load_glossary("core")
    legacy = glossary.load_glossary("legacy_v1")
    assert len(legacy) == 76
    assert len(core) >= 120
    for bad_name in ("雪松", "逆流", "狐仙", "仙鹤", "王庭", "郭靖", "黄蓉"):
        assert bad_name not in core
        assert bad_name in legacy


def test_presets_override_core():
    ri = glossary.load_glossary("ri")
    assert ri["真元"] == "primeval essence"
    assert ri["元石"] == "primeval stones"
    assert ri["仙窍"] == "immortal aperture"

    martial = glossary.load_glossary("martial")
    assert martial["师兄"] == "Senior Martial Brother"
    assert martial["师弟"] == "Junior Martial Brother"
    assert martial["师姐"] == "Senior Martial Sister"
    assert martial["师妹"] == "Junior Martial Sister"

    pinyin = glossary.load_glossary("pinyin")
    assert pinyin["师兄"] == "Shixiong"
    assert pinyin["道友"] == "Daoyou"


def test_multilang_glossary_and_prompt():
    es_map = glossary.load_multilang_glossary("es")
    assert es_map["筑基"] == "Establecimiento de Cimientos"
    assert es_map["师兄"] == "Hermano Mayor"
    ents = glossary.entries_for("师兄正在筑基。", glossary=es_map)
    prompt = glossary.build_prompt("师兄正在筑基。", ents, target_lang="Spanish")
    assert "翻译为Spanish" in prompt
    assert "师兄 翻译成 Hermano Mayor" in prompt
    assert "筑基 翻译成 Establecimiento de Cimientos" in prompt


def test_span_masking_longest_match_and_independent_occurrence():
    # 太上长老 blocks 長老 inside itself, but an independent 长老 still matches
    ents = glossary.entries_for("太上长老看着外门。")
    assert ents == [("太上长老", "Supreme Elder"), ("外门", "Outer Sect")]

    ents_both = glossary.entries_for("太上长老对长老说。")
    assert ents_both == [("太上长老", "Supreme Elder"), ("长老", "Elder")]

    # 下品灵石 blocks 灵石
    ents_stone = glossary.entries_for("他拿出一块下品灵石。")
    assert ents_stone == [("下品灵石", "low-grade spirit stones")]

    # 储物袋 blocks 储物
    ents_bag = glossary.entries_for("他打开了储物袋。")
    assert ents_bag == [("储物袋", "storage bag")]


def test_extra_priority_in_spans_and_max_entries():
    extra = {"玄天宗": "Mystic Heaven Sect", "师兄": "Martial Brother", "灵石": "spirit crystals"}
    # Extra overrides core and takes precedence under max_entries limit
    src = "玄天宗的师兄拿出了灵石、丹田、经脉、筑基、金丹、元婴。"
    ents = glossary.entries_for(src, extra=extra, max_entries=4)
    assert len(ents) == 4
    keys = [k for k, _ in ents]
    assert "玄天宗" in keys
    assert "师兄" in keys
    assert "灵石" in keys
    assert dict(ents)["师兄"] == "Martial Brother"
    assert dict(ents)["灵石"] == "spirit crystals"


def test_time_units_and_shichen_non_overlapping():
    src = "半个时辰前还是白天，三个时辰后已是深夜，两三个时辰和数个时辰外加一炷香、半炷香、一盏茶与一刻钟。"
    ents = dict(glossary.entries_for(src, max_entries=20))
    assert ents["半个时辰"] == "an hour"
    assert ents["三个时辰"] == "six hours"
    assert ents["两三个时辰"] == "four to six hours"
    assert ents["数个时辰"] == "several hours"
    assert ents["一炷香"] == "an incense stick's time"
    assert ents["半炷香"] == "half an incense stick's time"
    assert ents["一盏茶"] == "the time to drink a cup of tea"
    assert ents["一刻钟"] == "a quarter of an hour"

    # 两三个时辰 should NOT also trigger 三个时辰 when standing alone
    only_range = glossary.entries_for("两三个时辰后他醒了。")
    assert only_range == [("两三个时辰", "four to six hours")]


def test_load_extra_glossary_formats(tmp_path: Path):
    p_dict = tmp_path / "d.json"
    p_dict.write_text(json.dumps({"血宗": "Blood Sect"}, ensure_ascii=False), encoding="utf-8")
    assert glossary.load_extra_glossary(p_dict) == {"血宗": "Blood Sect"}

    p_list = tmp_path / "l.json"
    p_list.write_text(json.dumps([{"zh": "青云门", "en": "Qingyun Sect"}], ensure_ascii=False), encoding="utf-8")
    assert glossary.load_extra_glossary(p_list) == {"青云门": "Qingyun Sect"}

    p_tsv = tmp_path / "g.tsv"
    p_tsv.write_text("# comment\nzh\ten\n天剑宗\tHeavenly Sword Sect\n韩立\tHan Li\n", encoding="utf-8")
    assert glossary.load_extra_glossary(p_tsv) == {"天剑宗": "Heavenly Sword Sect", "韩立": "Han Li"}


def test_normalize_ref_single_and_multi_terms():
    assert glossary.normalize_ref("师兄请留步。", "Elder Brother, please wait.") == "Senior Brother, please wait."
    assert glossary.normalize_ref("师兄请留步。", "Martial Brother, please wait.") == "Senior Brother, please wait."
    # Both 师兄 and 师弟 present: unambiguous Elder/Younger normalize, ambiguous Martial stays untouched
    ref = "Elder Brother looked at Younger Brother and Martial Brother."
    out = glossary.normalize_ref("师兄看着师弟。", ref)
    assert out == "Senior Brother looked at Junior Brother and Martial Brother."


def test_windows_integration_with_extra_glossary():
    seen_prompts = []

    def capture(prompts):
        seen_prompts.extend(prompts)
        return ["T " + p.split("\n\n", 1)[1] for p in prompts]

    out = windows.translate_document_windows(
        "玄天宗的师兄说道：“走。”",
        capture,
        extra_glossary={"玄天宗": "Mystic Heaven Sect", "师兄": "Martial Brother"},
    )
    assert out.startswith("T ")
    assert len(seen_prompts) == 1
    assert "玄天宗 翻译成 Mystic Heaven Sect" in seen_prompts[0]
    assert "师兄 翻译成 Martial Brother" in seen_prompts[0]
