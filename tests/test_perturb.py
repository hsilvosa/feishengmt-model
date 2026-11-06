"""Tests for the text transformations that build the training and evaluation windows."""
import random

import pytest

from webnovel_mt import perturb

ZH = "他淡淡道：“我不会走。你们回去吧。天亮前，我自会去见他。”"
EN = "He said calmly, “I will not leave. You may go back. Before dawn, I will see him myself.”"


def test_smart_quotes_curls_double_and_single():
    assert perturb.smart_quotes("He said, \"Don't go.\" She replied, 'No,' and left.") == (
        "He said, “Don’t go.” She replied, ‘No,’ and left.")


def test_smart_quotes_leaves_curly_text_alone():
    assert perturb.smart_quotes(EN) == EN


def test_clean_zh_removes_stray_spaces_but_keeps_latin_words():
    assert perturb.clean_zh("心想 “这个怪女人 难道” 便是") == "心想“这个怪女人难道”便是"
    assert perturb.clean_zh("他叫 Bai Xiaochun 啊") == "他叫Bai Xiaochun啊"


def test_quotes_consistent():
    assert perturb.quotes_consistent(ZH, EN)
    assert not perturb.quotes_consistent(ZH, EN.replace("”", ""))
    assert not perturb.quotes_consistent("他说：“好。", EN)


@pytest.mark.parametrize("style,expected", [("corner", "他淡淡道：「我不会走。"), ("ascii", '他淡淡道："我不会走。'),
                                            ("mixed", "他淡淡道：“我不会走。"), ("curly", "他淡淡道：“我不会走。")])
def test_quote_styles(style, expected):
    assert perturb.to_quote_style(ZH, style).startswith(expected)


def test_corner_style_maps_nested_quotes():
    assert perturb.to_quote_style("“他说‘好’。”", "corner") == "「他说『好』。」"


def test_split_quote_keeps_every_word_and_repeats_english_opener():
    res = perturb.split_quote(ZH, EN, random.Random(0), repeat_opener=True)
    assert res
    (z1, z2), (e1, e2) = res
    assert z2.startswith("“") and e2.startswith("“") and z2.endswith("”") and e2.endswith("”")
    assert z1.count("“") == 1 and z1.count("”") == 0 and e1.count("“") == 1 and e1.count("”") == 0
    assert (z1 + z2).replace("“", "").replace("”", "") == ZH.replace("“", "").replace("”", "")


def test_split_quote_without_repeated_chinese_opener():
    res = perturb.split_quote(ZH, EN, random.Random(0), repeat_opener=False)
    assert res
    (_, z2), (_, e2) = res
    assert not z2.startswith("“") and e2.startswith("“")


@pytest.mark.parametrize("zh,en", [
    ("他说：“好。”", "He said, “Fine.”"),  # one sentence: nothing to split
    ("他说：“好。走吧。”她说：“嗯。”", "He said, “Fine. Let us go.” She said, “Mm.”"),  # two quotes
    ("他说：“好。走吧。”", "He said, “Fine.”"),  # sentence counts differ
    ("没有对话。", "No dialogue."),
])
def test_split_quote_refuses_what_it_cannot_split_safely(zh, en):
    assert perturb.split_quote(zh, en, random.Random(0), True) is None


def test_make_windows_never_cuts_a_block_and_covers_all():
    blocks = [{"zh": "字" * n} for n in (30, 200, 50, 700, 10, 10, 90)]
    wins = perturb.make_windows(blocks, random.Random(3))
    assert [b for w in wins for b in w] == blocks
    assert all(w for w in wins)


def test_perturb_window_forced_variants_keep_paragraph_counts_aligned():
    zh_p, en_p, tags = perturb.perturb_window([(ZH, EN), ("他走了。", "He left.")], random.Random(1),
                                              force={"split": True, "script": "s2t", "style": "corner", "indent": True})
    assert len(zh_p) == len(en_p) == 3
    assert zh_p[0] == "\u3000\u3000他淡淡道：「我不會走。" and "corner" in tags and "s2t" in tags and "split" in tags
    assert "個" not in zh_p[0] and "我不會走" in zh_p[0]


def test_perturb_window_clean_force_returns_input():
    zh_p, en_p, tags = perturb.perturb_window([(ZH, EN)], random.Random(1),
                                              force={"split": False, "script": None, "style": None, "indent": False})
    assert (zh_p, en_p, tags) == ([ZH], [EN], [])
