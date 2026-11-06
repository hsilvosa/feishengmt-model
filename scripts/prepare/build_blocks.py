"""Rebuild paragraph-level ZH/EN blocks, with quotation marks, from the original chapters.

The processed corpus has no paragraph breaks and the LaBSE alignments (final_*.txt) have no quotation marks, and they
align clauses, not paragraphs. The original chapters (segmented/**/{n}ch.txt, {n}en.txt) have both paragraphs and quotes
but their paragraphs do not line up between the two languages. This script uses the alignment as anchors:

1. every aligned pair is located, in order, inside the original ZH and EN chapter (letters only, so quotes, spaces and
   punctuation do not matter);
2. consecutive pairs that fall in the same ZH paragraph (or in paragraphs that one pair spans) form one block;
3. the block keeps the original ZH paragraph(s) and the EN stretch between its first and last pair, quotes included.

A block is kept only when its pairs cover at least MIN_COV of the ZH paragraph and of the EN stretch, so unaligned or
edited text never ends up in a block. Output: $WEBNOVEL_WORK/blocks/<novel>.jsonl plus blocks_stats.json (git-ignored).
"""
import argparse
import bisect
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import median

from webnovel_mt import config

MIN_COV = 0.97
# (novel, volume, aligned file, chapter directory, EN fix), paths relative to WUXIA_RAW_ROOT. The Condor alignment script
# expanded contractions and dropped possessive 's before aligning, so the original EN must get the same treatment to match.
SOURCES = [
    ("gu", 1, "gu/processed/final_gu.txt", "gu/segmented/chapter", None),
    ("awe", 1, "awe/processed/final_awe.txt", "awe/segmented/chapter", None),
    ("condor", 1, "condor/processed/final_condor_1.txt", "condor/segmented/Condor1", "contractions"),
    ("condor", 2, "condor/processed/final_condor_2.txt", "condor/segmented/Condor2", "contractions"),
    ("condor", 3, "condor/processed/final_condor_3.txt", "condor/segmented/Condor3", "contractions"),
]
TAG_ADDED = re.compile(r"^chapter-(\d+)(?: (.*))?$", re.DOTALL)  # AWE: the tag is added in front of the EN text (may stand alone)
TAG_TEXT = re.compile(r"^Chapter (\d+)\b")  # GU, Condor: the tag is the chapter heading itself
OPEN_Q = "“\"‘'"
CLOSE = ".,!?;:…”\"’'—)"


def letters_only(s):
    return "".join(c.lower() for c in s if unicodedata.category(c)[0] in "LMN")


POSSESSIVE = re.compile(r"\b(\w+)[’']s\b(?=\s|$)")


def contractions_fix(word):
    import contractions  # pip install contractions (only needed for Condor)

    return POSSESSIVE.sub(r"\1", contractions.fix(word))


EN_FIXES = {None: None, "contractions": contractions_fix}


class Raw:
    """A chapter file with its letter stream, so segments can be found regardless of quotes and punctuation."""

    def __init__(self, text, fix=None):
        """`fix` rewrites each whitespace-separated word before its letters are taken (word mode); the letters then map
        to the start and end of their word. Without it every letter maps to its own character."""
        self.text = text
        self.starts = [0] + [m.end() for m in re.finditer(r"\n", text)]
        letters, self.idx, self.end = [], [], []
        if fix is None:
            for i, c in enumerate(text):
                if unicodedata.category(c)[0] in "LMN":
                    letters.append(c.lower())
                    self.idx.append(i)
                    self.end.append(i + 1)
        else:
            for m in re.finditer(r"\S+", text):
                for c in letters_only(fix(m[0])):
                    letters.append(c)
                    self.idx.append(m.start())
                    self.end.append(m.end())
        self.stream = "".join(letters)

    def par(self, k):
        """Index of the line holding letter k of the stream."""
        return bisect.bisect_right(self.starts, self.idx[k]) - 1

    def line(self, p):
        end = self.starts[p + 1] - 1 if p + 1 < len(self.starts) else len(self.text)
        return self.text[self.starts[p]:end]

    def letters_in_line(self, p):
        return len(letters_only(self.line(p)))

    def locate(self, segments):
        """Find each segment in order. Returns (start, end) in stream coordinates, or None when not found."""
        pos, out = 0, []
        for seg in segments:
            t = letters_only(seg)
            i = self.stream.find(t, pos) if t else -1
            if i < 0 or i - pos > (150 if len(t) < 8 else 4000):  # short segments repeat: allow only a short jump
                out.append(None)
                continue
            out.append((i, i + len(t)))
            pos = i + len(t)
        return out


def read_aligned(path):
    """Chapter number -> ordered list of (zh, en) aligned pairs."""
    chapters, cur = {}, 0
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if " ; " not in line:
            continue
        zh, en = line.split(" ; ", 1)
        m = TAG_ADDED.match(en)
        t = TAG_TEXT.match(en)
        n = int(m[1]) if m else int(t[1]) if t else 0
        if m:
            en = m[2] or ""
        if n > cur:
            cur = n
            chapters[cur] = []
        if cur:
            chapters[cur].append((zh.strip(), en.strip()))
    return chapters


def en_slice(raw, start, end):
    """Raw EN text for stream range [start, end), widened to the quote marks and punctuation stuck to its edges."""
    a, b = raw.idx[start], raw.end[end - 1]
    while a > 0 and raw.text[a - 1] in OPEN_Q:
        a -= 1
    while b < len(raw.text) and raw.text[b] in CLOSE:
        b += 1
    return " ".join(raw.text[a:b].split())


def blocks_of_chapter(pairs, zraw, eraw):
    zloc = zraw.locate([z for z, _ in pairs])
    eloc = eraw.locate([e for _, e in pairs])
    found = [(z, e) if z and e else None for z, e in zip(zloc, eloc)]
    groups, cur = [], None
    for pr in found:
        if pr is None:
            cur = None
            continue
        (zs, ze), _ = pr
        lo, hi = zraw.par(zs), zraw.par(ze - 1)
        if cur and lo <= cur["hi"]:
            cur["hi"] = max(cur["hi"], hi)
            cur["pairs"].append(pr)
        else:
            cur = {"lo": lo, "hi": hi, "pairs": [pr]}
            groups.append(cur)
    out, dropped = [], 0
    for g in groups:
        zl = sum(zraw.letters_in_line(p) for p in range(g["lo"], g["hi"] + 1))
        z_got = sum(z[1] - z[0] for z, _ in g["pairs"])
        es, ee = g["pairs"][0][1][0], g["pairs"][-1][1][1]
        e_got = sum(e[1] - e[0] for _, e in g["pairs"])
        if not zl or z_got < MIN_COV * zl or e_got < MIN_COV * (ee - es):
            dropped += 1
            continue
        zh = "\n".join(zraw.line(p).strip() for p in range(g["lo"], g["hi"] + 1) if zraw.line(p).strip())
        out.append({"zh": zh, "en": en_slice(eraw, es, ee), "n_pairs": len(g["pairs"]), "n_par": g["hi"] - g["lo"] + 1})
    return out, dropped, len(pairs), sum(p is not None for p in found)


def quote_openers_en(s):
    return s.count("“") + s.count('"') // 2


def find_chapter_files(root, cdir, n, pairs, offset):
    """Raw ZH/EN file numbers for aligned chapter n. The alignment's numbering can skip a number that the files do not
    (GU jumps from 1213 to 1215), so try the offset in use first, then its neighbours; accept a file when the first
    pairs are found in it. Returns (ZH Raw, EN path, new offset) or None."""
    head = [z for z, _ in pairs[:12]]
    for off in [offset] + [offset + d for d in (-1, 1, -2, 2, -3, 3)]:
        zf, ef = root / cdir / f"{n + off}ch.txt", root / cdir / f"{n + off}en.txt"
        if not (zf.exists() and ef.exists()):
            continue
        zraw = Raw(zf.read_text(encoding="utf-8"))
        if sum(x is not None for x in zraw.locate(head)) >= 0.5 * len(head):
            return zraw, ef, off
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--novels", nargs="*", default=sorted({s[0] for s in SOURCES}))
    ap.add_argument("--limit", type=int, default=0, help="chapters per source (quick test)")
    args = ap.parse_args()
    root = config.raw_root()
    out_dir = config.WORK / "blocks"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for novel in args.novels:
        rows, st = [], Counter()
        zlens = []
        for nv, vol, aligned, cdir, en_fix in (s for s in SOURCES if s[0] == novel):
            chapters = read_aligned(root / aligned)
            offset = 0
            for n, pairs in list(chapters.items())[: args.limit or None]:
                st["chapters_aligned"] += 1
                found = find_chapter_files(root, cdir, n, pairs, offset)
                if not found:
                    st["chapters_unmatched"] += 1
                    continue
                zraw, ef, offset = found
                blocks, dropped, n_pairs, n_found = blocks_of_chapter(
                    pairs, zraw, Raw(ef.read_text(encoding="utf-8"), EN_FIXES[en_fix]))
                st["pairs"] += n_pairs
                st["pairs_located"] += n_found
                st["blocks_dropped"] += dropped
                for i, b in enumerate(blocks):
                    rows.append({"novel": novel, "vol": vol, "chapter": n, "i": i, **b})
        for r in rows:
            zlens.append(len(r["zh"]))
            zo = r["zh"].count("“")
            if zo:
                st["blocks_with_quotes"] += 1
                st["quote_count_equal"] += zo == quote_openers_en(r["en"])
            st["en_curly"] += "“" in r["en"]
            st["en_straight"] += '"' in r["en"]
        with open(out_dir / f"{novel}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        zlens.sort()
        st.update({"blocks": len(rows), "zh_len_median": int(median(zlens)) if zlens else 0,
                   "zh_len_p90": zlens[int(0.9 * len(zlens))] if zlens else 0, "zh_len_max": zlens[-1] if zlens else 0,
                   "zh_over_600": sum(x > 600 for x in zlens)})
        stats[novel] = dict(st)
        print(novel, json.dumps(stats[novel]), flush=True)
    (out_dir / "blocks_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
