"""Assemble paragraph-window training and evaluation sets from the blocks written by build_blocks.py.

Training windows: consecutive paragraphs of one chapter, with a size cap drawn per window (60 to 600 Chinese characters),
so the model sees a single short line as well as several paragraphs. The English target is always the clean convention
(curly quotes, one English paragraph per Chinese paragraph); the Chinese source is perturbed (script, quote style,
indentation, a quote split over two paragraphs) in a share of the windows. See webnovel_mt/perturb.py.

Held-out data: the last --holdout-chapters chapters of every training novel (valid_in) and, when --eval-novel is given,
that whole novel (eval_<novel>). Both come as variants of the same windows (clean, traditional, corner quotes, both,
split quote) so robustness can be measured as the gap to the clean variant.

Output (in --out): <name>_train.jsonl, valid_in.jsonl, eval_<novel>.jsonl. Rows: zh (what the model sees), en (target),
zh_clean (simplified, curly quotes; used only for the glossary lookup), novel, chapter, tags.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from webnovel_mt import config, perturb

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EST_TOK_PER_ZH_CHAR = 1.56  # measured: 0.72 ZH tokens per char, EN about 1.17 times that
PROMPT_TOKENS = 45


def est_tokens(w):
    return int(EST_TOK_PER_ZH_CHAR * len(w["zh_clean"]) + PROMPT_TOKENS)


BROKEN = re.compile(r"\b([A-Za-z]{3,}) ([a-z]{1,2})\b(?![’'])")
SHORT_WORDS = {"a", "i", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it", "me", "my", "no", "of", "on",
               "or", "so", "to", "up", "us", "we", "am", "oh", "ok"}


def fix_broken_words(text, vocab):
    """Rejoin words the source split ('dow n'): merge when the joined word is common in the same novel and the first
    part is not itself a frequent word."""
    def merge(m):
        a, b = m[1], m[2]
        joined = (a + b).lower()
        if b.lower() in SHORT_WORDS or vocab[joined] < 20 or vocab[a.lower()] >= 0.5 * vocab[joined] + 3:
            return m[0]
        return a + b

    return BROKEN.sub(merge, text)


def usable(b, why, vocab):
    """Clean one block and decide whether its pair is safe to train on. Returns (zh, en) or None."""
    zh, en = perturb.clean_zh(b["zh"]), perturb.smart_quotes(fix_broken_words(b["en"], vocab)).strip()
    if b["n_par"] != 1 or not zh or not en:
        why["multi-paragraph or empty"] += 1
    elif len(zh) > 600:
        why["longer than 600"] += 1
    elif CJK_RE.search(en):
        why["Chinese in the English"] += 1
    elif not 1.2 <= len(en) / len(zh) <= 9:
        why["length ratio"] += 1
    elif not perturb.quotes_consistent(zh, en):
        why["quotes differ between languages"] += 1
    else:
        return zh, en
    return None


def load(novel, why):
    """{(vol, chapter): [(zh, en)]} in reading order, only usable blocks."""
    with open(config.WORK / "blocks" / f"{novel}.jsonl", encoding="utf-8") as f:
        blocks = [json.loads(line) for line in f]
    vocab = Counter(w.lower() for b in blocks for w in re.findall(r"[A-Za-z]+", b["en"]))
    chapters = defaultdict(list)
    for b in blocks:
        why["blocks"] += 1
        pair = usable(b, why, vocab)
        if pair:
            chapters[(b["vol"], b["chapter"])].append({"zh": pair[0], "en": pair[1]})
    return dict(chapters)


def window_record(novel, key, win, rng, force=None, **probs):
    paras = [(b["zh"], b["en"]) for b in win]
    zh_p, en_p, tags = perturb.perturb_window(paras, rng, force=force, **probs)
    return {"zh": "\n".join(zh_p), "en": "\n".join(en_p), "zh_clean": "\n".join(z for z, _ in paras),
            "novel": novel, "chapter": f"{key[0]}-{key[1]}", "tags": tags}


VARIANTS = {
    "clean": {"script": None, "style": None, "split": False, "indent": False},
    "trad": {"script": "s2t", "style": None, "split": False, "indent": False},
    "corner": {"script": None, "style": "corner", "split": False, "indent": False},
    "trad_corner": {"script": "s2tw", "style": "corner", "split": False, "indent": False},
    "split": {"script": None, "style": None, "split": True, "indent": False},
}


def eval_set(novel, chapters, n, rng):
    """n windows of 150 to 450 characters (70 % with dialogue), each in every variant."""
    wins = [(k, w) for k, bl in sorted(chapters.items()) for w in perturb.make_windows(bl, rng, 150, 450)]
    with_q = [x for x in wins if "“" in x[1][0]["zh"] or any("“" in b["zh"] for b in x[1])]
    without = [x for x in wins if x not in with_q]
    pick = rng.sample(with_q, min(int(0.7 * n), len(with_q))) + rng.sample(without, min(n - int(0.7 * n), len(without)))
    rows = []
    for i, (k, w) in enumerate(pick):
        for name, force in VARIANTS.items():
            r = window_record(novel, k, w, rng, force=force)
            if name == "split" and "split" not in r["tags"]:
                continue  # no quote in this window could be split
            rows.append({"id": f"{novel}-{i}", "variant": name, **r})
    # windows chosen because a quote in them can be split over two paragraphs: only the 'split' variant is scored
    splittable = [x for x in wins if x not in pick
                  and any(perturb.split_quote(b["zh"], b["en"], random.Random(0), True) for b in x[1])]
    for j, (k, w) in enumerate(rng.sample(splittable, min(max(n // 3, 20), len(splittable)))):
        r = window_record(novel, k, w, rng, force=VARIANTS["split"])
        if "split" in r["tags"]:
            rows.append({"id": f"{novel}-s{j}", "variant": "split", **r})
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="full")
    ap.add_argument("--train-novels", nargs="+", default=["gu", "awe"])
    ap.add_argument("--eval-novel", default="condor", help="novel kept out of training; '' for none")
    ap.add_argument("--holdout-chapters", type=int, default=20,
                    help="last chapters of each training novel kept out (at most a tenth of its chapters)")
    ap.add_argument("--weights", default="", help="share of the token budget per novel, e.g. gu=0.45,awe=0.25,condor=0.3")
    ap.add_argument("--tokens", type=float, default=6e6, help="estimated token budget of the training set")
    ap.add_argument("--eval-windows", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(config.WORK / "dataset"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_wins, valid_rows = [], []
    for novel in args.train_novels:
        why = Counter()
        chapters = load(novel, why)
        keys = sorted(chapters)
        held = set(keys[-min(args.holdout_chapters, max(3, len(keys) // 10)):])
        print(f"{novel}: {why['blocks']} blocks, usable {sum(len(v) for v in chapters.values())}; dropped {dict(why)}",
              flush=True)
        valid_rows += eval_set(novel, {k: chapters[k] for k in held}, args.eval_windows // 2, rng)
        for k in keys:
            if k not in held:
                train_wins += [(novel, k, w) for w in perturb.make_windows(chapters[k], rng)]
    if args.eval_novel:
        why = Counter()
        chapters = load(args.eval_novel, why)
        print(f"{args.eval_novel} (held out): usable {sum(len(v) for v in chapters.values())}; dropped {dict(why)}")
        write(out / f"eval_{args.eval_novel}.jsonl", eval_set(args.eval_novel, chapters, args.eval_windows, rng))
    write(out / "valid_in.jsonl", valid_rows)

    rng.shuffle(train_wins)
    weights = {k: float(v) for k, v in (kv.split("=") for kv in args.weights.split(",") if kv)}
    quota = {n: args.tokens * weights.get(n, 0) / (sum(weights.values()) or 1) for n in args.train_novels}
    rows, tokens, used = [], 0, Counter()
    for novel, k, w in train_wins:
        r = window_record(novel, k, w, rng)
        t = est_tokens(r)
        if weights and used[novel] + t > quota[novel]:
            continue
        if tokens + t > args.tokens:
            break
        rows.append(r)
        tokens += t
        used[novel] += t
    if weights:
        short = {n: round(quota[n] - used[n]) for n in quota if used[n] < 0.98 * quota[n]}
        print(f"  quota not reached (estimated tokens missing): {short}" if short else "  all quotas reached")
    write(out / f"{args.name}_train.jsonl", rows)
    tags = Counter(t for r in rows for t in r["tags"])
    sizes = sorted(len(r["zh_clean"]) for r in rows)
    print(f"{args.name}_train: {len(rows)} windows from {len(train_wins)} available, est. {tokens / 1e6:.2f} M tokens")
    print(f"  zh chars p10/median/p90/max: {sizes[len(sizes) // 10]} {sizes[len(sizes) // 2]} {sizes[9 * len(sizes) // 10]} {sizes[-1]}")
    print(f"  paragraphs per window (median): {sorted(r['zh'].count(chr(10)) + 1 for r in rows)[len(rows) // 2]}")
    print(f"  perturbations: {dict(tags)}; unperturbed: {sum(not r['tags'] for r in rows)}; with dialogue: "
          f"{sum('“' in r['zh_clean'] for r in rows)}; novels: {dict(Counter(r['novel'] for r in rows))}")


if __name__ == "__main__":
    main()
