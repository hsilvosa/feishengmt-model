"""Quote-aware segmentation for document translation.
Splits a ZH chapter at quotation marks so that dialogue and narration are translated separately; the quote marks are
re-inserted around the translated dialogue pieces, so the output keeps one pair of quotes per source quote."""
import re

QUOTE = re.compile(r"([“「][^”」]*[”」])")
SENT_END = re.compile(r"(?<=[。！？!?…])\s*|\s+")


def _split_long(text, size):
    segs = [s for s in SENT_END.split(text) if s.strip()]
    out, cur = [], ""
    for s in segs:
        if cur and len(cur) + len(s) > size:
            out.append(cur)
            cur = ""
        cur += s
    if cur:
        out.append(cur)
    return out or [text]


def pieces(zh, size=250):
    """Return a list of (text, open_quote, close_quote). Translate `text`; wrap with “ ” where flagged."""
    out = []
    for part in QUOTE.split(zh):
        if not part.strip():
            continue
        if QUOTE.fullmatch(part):
            inner = part[1:-1].strip()
            chunks = _split_long(inner, size) if inner else []
            for i, c in enumerate(chunks):
                out.append((c, i == 0, i == len(chunks) - 1))
        else:
            for c in _split_long(part, size):
                out.append((c, False, False))
    return out


PUN = {"。": ".", "！": "!", "？": "?", "，": ",", "：": ":", "；": ";", "…": "...", "、": ","}


def assemble(ps, translations):
    res = []
    for (src, oq, cq), t in zip(ps, translations):
        t = t.strip().lstrip("“\"").rstrip("”\"").strip()
        # the model was trained without final punctuation: restore it from the Chinese source
        last = src.rstrip()[-1] if src.strip() else ""
        if t and last in PUN and t[-1] not in ".!?,:;…":
            t += PUN[last]
        if oq:
            t = "“" + t
        if cq:
            t = t + "”"
        res.append(t)
    return " ".join(res)


if __name__ == "__main__":
    z = "“前辈，请指教。”少年躬身行礼，神色恭敬。 老者微微一笑。 他说道：“不必多礼，坐吧。”"
    for p in pieces(z):
        print(p)
