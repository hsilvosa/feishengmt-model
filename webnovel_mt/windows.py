"""Paragraph-window translation for the model trained on paragraph windows (scripts/prepare/build_dataset.py).

The model sees several paragraphs at once and writes the quotation marks itself. The pipeline only guarantees the shape of
the input:

* paragraphs are grouped into windows of up to `cap` Chinese characters (a longer paragraph is cut at sentence ends);
* a window that starts inside a quote the previous window left open gets the opening mark put back in front of its first
  paragraph, so the model knows it is in a quote (the English convention repeats the mark in every paragraph);
* each answer is checked (same number of paragraphs, same net quotes, no Chinese left, no runaway repetition); a window
  that fails is split in two and translated again, down to one paragraph.
"""
import re

from webnovel_mt import docmt, glossary, perturb

OPEN, CLOSE = "“「", "”」"
CJK = re.compile(r"[\u4e00-\u9fff]")
MAX_CARRY = 6  # a quote still open after this many paragraphs is taken for a typo and forgotten
_t2s = []


def simplify(text):
    """Traditional to simplified, for the glossary lookup only (the glossary is simplified). Identity without OpenCC."""
    if not _t2s:
        try:
            from opencc import OpenCC

            _t2s.append(OpenCC("t2s").convert)
        except ImportError:
            _t2s.append(lambda s: s)
    return _t2s[0](text)


def net_open(text):
    """Quotes a text leaves open (opening marks minus closing marks, never below zero)."""
    depth, straight = 0, False
    for c in text:
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth = max(0, depth - 1)
        elif c == '"':
            straight = not straight
            depth = depth + 1 if straight else max(0, depth - 1)
    return depth


def delta(text):
    """Opening minus closing quote marks of a text (can be negative: a paragraph that only closes a quote)."""
    return sum(c in OPEN for c in text) - sum(c in CLOSE for c in text)


def plan(text, cap=400):
    """Split a document into lines, units (one paragraph or one piece of a long paragraph) and windows of unit indexes."""
    lines = text.split("\n")
    units = []
    for i, line in enumerate(lines):
        t = line.replace("\u3000", " ").strip()
        if not t:
            continue
        parts = [t] if len(t) <= cap else docmt._split_long(t, cap)
        units += [{"line": i, "text": p, "cont": k > 0, "inject": ""} for k, p in enumerate(parts)]
    windows, cur, size = [], [], 0
    for j, u in enumerate(units):
        if cur and size + len(u["text"]) > cap:
            windows.append(cur)
            cur, size = [], 0
        cur.append(j)
        size += len(u["text"])
    if cur:
        windows.append(cur)
    # put back the opening mark of a quote that was left open before a window starts, but only when the quote really
    # goes on: the next mark in the text is its closer. If the next mark is an opener at the start of a paragraph the
    # Chinese repeats the mark (as some classical novels do) and nothing is left open; if no closer follows soon, it is a typo.
    opener = "「" if "「" in text else "“"
    depth = 0
    first = {w[0] for w in windows}
    for j, u in enumerate(units):
        if depth and not continues(units, j):
            depth = 0
        if depth and j in first:
            u["inject"] = opener
        depth = max(0, depth + delta(u["text"]))
    return lines, units, windows


def continues(units, j):
    """Whether a quote left open before unit `j` is closed by a mark found within MAX_CARRY paragraphs."""
    nested, paragraphs = 0, 0
    for k in range(j, len(units)):
        u = units[k]
        paragraphs += not u["cont"]
        if paragraphs > MAX_CARRY:
            return False
        for pos, ch in enumerate(u["text"]):
            if ch in OPEN:
                if nested == 0 and pos == 0 and not u["cont"]:
                    return False
                nested += 1
            elif ch in CLOSE:
                if nested == 0:
                    return True
                nested -= 1
    return False


def window_source(units, idx):
    """Prompt text of a window: one line per source line (injected opening mark included)."""
    by_line = {}
    for j in idx:
        u = units[j]
        by_line.setdefault(u["line"], []).append(u["inject"] + u["text"])
    return "\n".join(" ".join(parts) for parts in by_line.values()), len(by_line)


def count_open(text):
    """Primary opening marks in a text (curly, corner or a pair of straight quotes)."""
    return sum(c in OPEN for c in text) + text.count('"') // 2


def count_close(text):
    return sum(c in CLOSE for c in text) + text.count('"') // 2


def repeated_openers(src):
    """Paragraphs of a window that start inside a quote without an opening mark. The English repeats the mark there."""
    depth, extra = 0, 0
    for line in src.split("\n"):
        if depth and line[:1] not in OPEN:
            extra += 1
        depth = max(0, depth + delta(line))
    return extra


def valid(src, n_lines, out):
    lines = [x for x in out.split("\n") if x.strip()]
    if len(lines) != n_lines or CJK.search(out) or len(out) > 7 * len(src) + 40:
        return False
    out = perturb.smart_quotes(out)
    # no quote may be dropped or invented: same closing marks, and the opening marks of the source, plus the ones the
    # English repeats at the start of paragraphs that continue a quote (the model may or may not repeat them)
    opens = count_open(out)
    if count_close(out) != count_close(src) or not count_open(src) <= opens <= count_open(src) + repeated_openers(src):
        return False
    words = out.split()
    grams = {}
    for i in range(len(words) - 5):
        g = tuple(words[i:i + 6])
        grams[g] = grams.get(g, 0) + 1
    return not grams or max(grams.values()) < 4


def translate_documents_windows(texts, translate_prompts, cap=400, use_glossary=True, extra_glossary=None,
                                glossary_map=None):
    """Translate several documents paragraph by paragraph in windows. Every round sends the pending windows of all the
    documents in one call, so batches stay full. `translate_prompts` maps a list of prompts to their translations."""
    plans = [plan(t, cap) for t in texts]
    outs = [{} for _ in texts]  # per document: unit index -> English
    pending = [(d, w) for d, (_, _, wins) in enumerate(plans) for w in wins]
    while pending:
        srcs = [window_source(plans[d][1], w) for d, w in pending]
        if use_glossary:
            prompts = [glossary.build_prompt(s, glossary.entries_for(simplify(s), extra=extra_glossary,
                                                                     glossary=glossary_map)) for s, _ in srcs]
        else:
            prompts = [glossary.PLAIN.format(src=s) for s, _ in srcs]
        retry = []
        for (d, w), (src, n_lines), res in zip(pending, srcs, translate_prompts(prompts)):
            if valid(src, n_lines, res) or len(w) == 1:
                paras = [x for x in res.split("\n") if x.strip()] or [res.strip()]
                if len(paras) != len(w):  # only possible for an accepted failure: keep the text in the first unit
                    paras = [" ".join(paras)] + [""] * (len(w) - 1)
                outs[d].update(dict(zip(w, (x.strip() for x in paras))))
            else:
                half = len(w) // 2
                retry += [(d, w[:half]), (d, w[half:])]
        pending = retry
    return [assemble(lines, units, out) for (lines, units, _), out in zip(plans, outs)]


def assemble(lines, units, out):
    result = list(lines)
    by_line = {}
    for j, u in enumerate(units):
        t = out.get(j, "")
        if u["inject"] and u["cont"] and t[:1] in "“\"":  # the mark was only added for the model, mid-paragraph
            t = t[1:]
        by_line.setdefault(u["line"], []).append(t)
    for i, parts in by_line.items():
        result[i] = " ".join(p for p in parts if p)
    return "\n".join(drop_closers_of_continued_quotes(lines, result))


def drop_closers_of_continued_quotes(src_lines, out_lines):
    """English leaves a quote open at the end of a paragraph whose speech goes on in the next one (the next paragraph
    opens it again). The model sometimes closes it anyway: take that last closing mark away."""
    out = list(out_lines)
    for i in range(len(out) - 1):
        s, o = src_lines[i].strip(), out[i].rstrip()
        nxt = next((x.strip() for x in src_lines[i + 1:] if x.strip()), "")
        if nxt and net_open(s) > 0 and nxt[0] in OPEN and o[-1:] in ("”", '"') and count_close(o) > count_close(s):
            out[i] = o[:-1].rstrip()
    return out


def translate_document_windows(text, translate_prompts, cap=400, use_glossary=True, extra_glossary=None,
                               glossary_map=None):
    """Translate `text` paragraph by paragraph in windows (see translate_documents_windows)."""
    return translate_documents_windows([text], translate_prompts, cap, use_glossary,
                                       extra_glossary=extra_glossary, glossary_map=glossary_map)[0]
