"""Text transformations used to build the training and evaluation windows.

Training targets always use one convention (curly double quotes, nested curly single quotes, the opening mark repeated in
every paragraph of a quote that continues). The Chinese source is what varies: script (simplified or traditional),
quotation style (curly, corner brackets), indentation, and a quote that continues over several paragraphs. These helpers
produce those variations from clean aligned text, so the model sees every form with the same English answer.
"""
import random
import re

CJK = "\u3000-\u303f\u4e00-\u9fff\uff00-\uffef“”‘’"
_SPACE = re.compile(rf"(?<=[{CJK}])[ \t\u3000]+|[ \t\u3000]+(?=[{CJK}])")
_OPENERS = "([{—-“‘"
CORNER = str.maketrans({"“": "「", "”": "」", "‘": "『", "’": "』"})
MIXED = str.maketrans({"‘": "『", "’": "』"})
ASCII = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
ZH_QUOTE = re.compile(r"“([^“”‘’]*)”")
EN_QUOTE = re.compile(r"“([^“”‘’]*)”")
ZH_SENTENCES = re.compile(r"[^。！？…]*[。！？…]+|[^。！？…]+$")
EN_SENTENCES = re.compile(r"(?<=[.!?…])\s+")
SCRIPTS = ("s2t", "s2tw", "s2hk")
_converters = {}


def clean_zh(text):
    """Remove the stray spaces the corpus leaves between Chinese characters and around quotation marks."""
    return _SPACE.sub("", text).strip()


def smart_quotes(text):
    """Turn straight quotes and apostrophes into the curly forms used by the targets."""
    out = []
    for i, c in enumerate(text):
        prev = text[i - 1] if i else " "
        nxt = text[i + 1] if i + 1 < len(text) else " "
        opening = i == 0 or prev.isspace() or prev in _OPENERS
        if c == '"':
            out.append("“" if opening else "”")
        elif c == "'":
            if prev.isalnum() and nxt.isalnum():
                out.append("’")
            else:
                out.append("‘" if opening else "’")
        else:
            out.append(c)
    return "".join(out)


def quotes_consistent(zh, en):
    """True when both sides have balanced double quotes and the same number of them."""
    return zh.count("“") == zh.count("”") == en.count("“") == en.count("”")


def to_script(text, name):
    if name not in _converters:
        from opencc import OpenCC  # pip install opencc-python-reimplemented

        _converters[name] = OpenCC(name)
    return _converters[name].convert(text)


def to_quote_style(text, style):
    """`style`: 'corner' (「」『』), 'mixed' (curly double, corner single), 'ascii' (straight) or 'curly' (unchanged)."""
    table = {"corner": CORNER, "mixed": MIXED, "ascii": ASCII}.get(style)
    return text.translate(table) if table else text


def indent(paragraphs):
    return ["\u3000\u3000" + p for p in paragraphs]


def split_quote(zh, en, rng, repeat_opener):
    """Split the one quote of an aligned paragraph over two paragraphs, at a sentence boundary both sides share.

    Returns ((zh1, zh2), (en1, en2)) or None when the paragraph holds no single quote with the same number (2 to 8) of
    sentences in both languages. The English second paragraph always repeats the opening mark; the Chinese one does only
    when `repeat_opener` is set, since both habits occur in real texts.
    """
    z, e = ZH_QUOTE.search(zh), EN_QUOTE.search(en)
    if not z or not e or zh.count("“") != 1 or en.count("“") != 1:
        return None
    zs = [s for s in ZH_SENTENCES.findall(z[1]) if s.strip()]
    es = [s for s in EN_SENTENCES.split(e[1].strip()) if s.strip()]
    if "".join(zs) != z[1] or len(zs) != len(es) or not 2 <= len(zs) <= 8:
        return None
    k = rng.randint(1, len(zs) - 1)
    zh1 = zh[:z.start()] + "“" + "".join(zs[:k])
    zh2 = ("“" if repeat_opener else "") + "".join(zs[k:]) + "”" + zh[z.end():]
    en1 = en[:e.start()] + "“" + " ".join(es[:k])
    en2 = "“" + " ".join(es[k:]) + "”" + en[e.end():]
    return (zh1, zh2), (en1, en2)


def make_windows(blocks, rng, lo=60, hi=600):
    """Group consecutive blocks into windows. Each window gets its own size cap, drawn log-uniformly in [lo, hi] Chinese
    characters, so training sees everything from a single short line to several paragraphs. A block is never cut."""
    out, i = [], 0
    while i < len(blocks):
        cap = int(lo * (hi / lo) ** rng.random())
        win, size = [], 0
        while i < len(blocks) and (not win or size + len(blocks[i]["zh"]) <= cap):
            win.append(blocks[i])
            size += len(blocks[i]["zh"])
            i += 1
        out.append(win)
    return out


def perturb_window(paras, rng, p_script=0.25, p_style=0.30, p_split=0.30, p_indent=0.15, force=None):
    """Perturb the paragraphs of one window. `paras` is a list of (zh, en) pairs. Returns (zh_paragraphs, en_paragraphs,
    tags). `force` is a dict that overrides the random choices: script, style, split (bool), indent (bool)."""
    force = force or {}
    tags, out = [], []
    do_split = force.get("split")
    for zh, en in paras:
        if do_split is None:
            take = rng.random() < p_split
        else:
            take = do_split
        res = split_quote(zh, en, rng, rng.random() < 0.4) if take else None
        if res:
            tags.append("split")
            out += list(zip(*res))
        else:
            out.append((zh, en))
    zh_p = [z for z, _ in out]
    en_p = [e for _, e in out]
    script = force.get("script", rng.choice(SCRIPTS) if rng.random() < p_script else None)
    style = force.get("style", rng.choices(["corner", "mixed", "ascii"], [0.6, 0.25, 0.15])[0] if rng.random() < p_style else None)
    if style:
        zh_p = [to_quote_style(z, style) for z in zh_p]
        tags.append(style)
    if script:
        zh_p = [to_script(z, script) for z in zh_p]
        tags.append(script)
    if force.get("indent", rng.random() < p_indent):
        zh_p = indent(zh_p)
        tags.append("indent")
    return zh_p, en_p, tags


if __name__ == "__main__":
    rng = random.Random(1)
    zh = "他淡淡道：“我不会走。你们回去吧。天亮前，我自会去见他。”"
    en = "He said calmly, “I will not leave. You may go back. Before dawn, I will see him myself.”"
    print(perturb_window([(zh, en)], rng, force={"split": True, "script": "s2t", "style": "corner"}))
