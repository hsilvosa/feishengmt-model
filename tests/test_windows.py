"""Tests for the paragraph-window pipeline, with fake translators (no model)."""
from webnovel_mt import windows


def echo(prompts):
    """Pretend model: English is 'T' plus the paragraph text, quotes kept, one line per source line."""
    out = []
    for p in prompts:
        src = p.split("\n\n", 1)[1] if "\n\n" in p else p
        out.append("\n".join("T" + line for line in src.split("\n")))
    return out


def test_net_open_and_delta():
    assert windows.net_open("“a” “b") == 1
    assert windows.net_open("a”") == 0  # a closer alone never goes below zero
    assert windows.delta("a”") == -1 and windows.delta("「a「b」") == 1


def test_plan_groups_paragraphs_into_windows_by_size():
    text = "甲" * 30 + "\n" + "乙" * 30 + "\n\n" + "丙" * 30
    lines, units, wins = windows.plan(text, cap=70)
    assert len(units) == 3 and wins == [[0, 1], [2]] and lines[2] == ""


def test_plan_cuts_a_long_paragraph_at_sentence_ends():
    text = "。".join("字" * 40 for _ in range(6)) + "。"
    _, units, _ = windows.plan(text, cap=100)
    assert len(units) > 1 and all(len(u["text"]) <= 100 for u in units)
    assert [u["cont"] for u in units] == [False] + [True] * (len(units) - 1)


def test_open_quote_is_carried_into_the_next_window():
    text = "他说：“你听我说。\n你要小心。\n还有一件事。”\n然后他走了。"
    _, units, _ = windows.plan(text, cap=9)
    # every paragraph is its own window; the two that sit inside the quote and do not start with a mark get one back
    assert [u["inject"] for u in units] == ["", "“", "“", ""]


def test_closed_quote_is_not_carried():
    _, units, _ = windows.plan("他说：“好。”\n她说：“嗯。”", cap=8)
    assert [u["inject"] for u in units] == ["", ""]


def test_forgotten_quote_is_dropped_after_max_carry():
    text = "他说：“开头。\n" + "\n".join("段落一二三。" for _ in range(windows.MAX_CARRY + 4))
    _, units, _ = windows.plan(text, cap=6)
    assert units[-1]["inject"] == ""


def test_corner_quotes_use_corner_mark_when_carrying():
    _, units, _ = windows.plan("他说：「你听我说。\n你要小心。」", cap=12)
    assert units[1]["inject"] == "「"


def test_translate_keeps_lines_blank_lines_and_order():
    text = "甲甲。\n\n乙乙。\n丙丙。"
    assert windows.translate_document_windows(text, echo, cap=400, use_glossary=False) == "T甲甲。\n\nT乙乙。\nT丙丙。"


def test_failed_window_is_split_and_retried():
    calls = []

    def flaky(prompts):
        calls.append(len(prompts))
        res = []
        for p in prompts:
            src = p.split("\n\n", 1)[1]
            lines = src.split("\n")
            res.append("T" + " ".join(lines) if len(lines) > 1 else "T" + lines[0])  # merges paragraphs: wrong count
        return res

    out = windows.translate_document_windows("甲。\n乙。\n丙。\n丁。", flaky, cap=400, use_glossary=False)
    assert out == "T甲。\nT乙。\nT丙。\nT丁。"
    assert len(calls) >= 3  # one pass for the whole window, then the halves, then single paragraphs


def test_unbalanced_quotes_in_the_answer_trigger_a_retry():
    def bad_first(prompts):
        return ["\n".join("T" + x.replace("“", "").replace("”", "") for x in p.split("\n\n", 1)[1].split("\n"))
                if len(p.split("\n\n", 1)[1].split("\n")) > 1 else p.split("\n\n", 1)[1] for p in prompts]

    out = windows.translate_document_windows("他说：“好。”\n她说：“嗯。”", bad_first, cap=400, use_glossary=False)
    assert out == "他说：“好。”\n她说：“嗯。”"  # the single-paragraph answers are accepted as they come


def test_dropped_quote_in_the_answer_triggers_a_retry():
    src = "他说：“好。”\n她说：“嗯。”"
    assert windows.valid(src, 2, "He said, “Fine.”\nShe said, “Mm.”")
    assert not windows.valid(src, 2, "He said, “Fine.”\nShe said, mm.")  # one quote lost, the rest still balanced
    assert not windows.valid(src, 2, "He said, “Fine.”\nShe said, “Mm.” “")  # one quote too many
    assert windows.valid("他说：「好。」", 1, "He said, “Fine.”")  # corner quotes count as quotes


def test_quote_that_continues_over_paragraphs_may_repeat_the_english_opener():
    src = "他说：“你听我说。\n你要小心。”"
    assert windows.repeated_openers(src) == 1
    assert windows.valid(src, 2, "He said, “Listen to me.\n“Be careful.”")  # English convention
    assert windows.valid(src, 2, "He said, “Listen to me.\nBe careful.”")  # repeat omitted: still accepted
    assert not windows.valid(src, 2, "He said, “Listen to me.\n“Be careful.” “")  # one quote too many
    assert not windows.valid(src, 2, "He said, Listen to me.\nBe careful.”")  # the opening quote is lost


def test_closed_quotes_do_not_expect_repeats():
    assert windows.repeated_openers("他说：“好。”\n她说：“嗯。”") == 0
    assert windows.repeated_openers("他说：“好。\n“嗯。”") == 0  # the Chinese already repeats it


def test_injected_mark_is_dropped_when_a_paragraph_continues_in_the_next_window():
    text = "他说：“" + "。".join("字" * 40 for _ in range(4)) + "。”"
    result = windows.translate_document_windows(text, lambda ps: [p.split("\n\n", 1)[1] for p in ps], cap=100,
                                                use_glossary=False)
    assert result.count("“") == 1 and result.count("”") == 1


def test_repeated_opener_in_the_next_paragraph_leaves_nothing_open():
    # Lao Can style: a long speech opens again at the start of every paragraph and closes only at the end
    text = "他說：「第一段。\n「第二段。\n「第三段。」\n他走了。"
    _, units, _ = windows.plan(text, cap=7)
    assert all(u["inject"] == "" for u in units)


def test_unclosed_quote_that_nobody_closes_is_forgotten():
    text = "他想：「我悄悄的去。\n天亮了。他走了。\n他說：「好。」"
    _, units, _ = windows.plan(text, cap=9)
    assert all(u["inject"] == "" for u in units)


def test_quote_closed_by_a_loose_closer_in_a_later_paragraph_is_carried():
    text = "他說：「你聽我說。\n你要小心。\n別忘了。」"
    _, units, _ = windows.plan(text, cap=9)
    assert [u["inject"] for u in units] == ["", "「", "「"]


def test_closer_is_dropped_when_the_speech_goes_on_in_the_next_paragraph():
    src = ["他說：「你聽我說。", "「你要小心。」"]
    out = ["He said, “Listen to me.”", "“Be careful.”"]
    assert windows.drop_closers_of_continued_quotes(src, out) == ["He said, “Listen to me.", "“Be careful.”"]


def test_closer_stays_when_the_source_closes_the_quote():
    src = ["他說：「好。」", "「你要小心。」"]
    out = ["He said, “Fine.”", "“Be careful.”"]
    assert windows.drop_closers_of_continued_quotes(src, out) == out


def test_blank_line_after_a_paragraph_does_not_count_as_an_opener():
    src = ["他說：「你聽我說。", "", "天黑了。"]
    out = ["He said, “Listen to me.”", "", "It got dark."]
    assert windows.drop_closers_of_continued_quotes(src, out) == out
