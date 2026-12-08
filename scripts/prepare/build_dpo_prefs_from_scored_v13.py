"""Build prefs_v13.jsonl from scored_*.jsonl enforcing windows.valid, 0 CJK, and 100% glossary compliance."""
import argparse
import json
import re
import statistics
from pathlib import Path

from webnovel_mt import perturb, windows

CJK = re.compile(r"[\u4e00-\u9fff]")


def glossary_ok(ents, out):
    if not ents:
        return True
    low = out.lower()
    return all(en.lower() in low for _, en in ents)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-gap", type=float, default=0.025)
    args = ap.parse_args()

    d = Path(args.dir)
    out_path = Path(args.out) if args.out else d / "prefs_v13.jsonl"
    scored_files = sorted(d.glob("scored_*.jsonl"))
    recs = [json.loads(ln) for p in scored_files for ln in open(p, encoding="utf-8") if ln.strip()]

    pairs, g_all, b_all = [], [], []
    rej_cjk_cnt = rej_gloss_cnt = no_valid = small_gap = 0
    for r in recs:
        cands = r["cands"]
        scores = r["comet"]
        g_all.append(scores[0])
        n_lines = len([x for x in r["zh"].split("\n") if x.strip()])
        ents = r.get("ents", [])
        evaluated = []
        for c, sc in zip(cands, scores):
            if not c.strip():
                continue
            c_norm = perturb.smart_quotes(c)
            is_valid = windows.valid(r["zh"], n_lines, c_norm)
            no_cjk = not CJK.search(c_norm)
            g_ok = glossary_ok(ents, c_norm)
            evaluated.append((is_valid and no_cjk and g_ok, no_cjk, g_ok, sc, c_norm))

        good = [x for x in evaluated if x[0]]
        if not good:
            no_valid += 1
            b_all.append(scores[0])
            continue
        chosen = max(good, key=lambda x: x[3])
        b_all.append(chosen[3])

        bad_pool = [x for x in evaluated if x[4] != chosen[4]]
        if not bad_pool:
            continue
        rejected = min(bad_pool, key=lambda x: (int(x[1]), int(x[2]), x[3]))
        rej_no_cjk, rej_gloss_ok = rejected[1], rejected[2]
        gap = chosen[3] - rejected[3]
        if rej_no_cjk and rej_gloss_ok and gap < args.min_gap:
            small_gap += 1
            continue
        if not rej_no_cjk:
            rej_cjk_cnt += 1
        if not rej_gloss_ok:
            rej_gloss_cnt += 1
        pairs.append({
            "prompt": r["prompt"],
            "chosen": chosen[4],
            "rejected": rejected[4],
            "gap": round(gap, 4),
            "rejected_cjk": not rej_no_cjk,
            "rejected_gloss_fail": not rej_gloss_ok,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in pairs) + "\n", encoding="utf-8")
    n = max(1, len(recs))
    np = max(1, len(pairs))
    print(f"Windows: {len(recs)} | Pairs: {len(pairs)} | No valid: {no_valid} | Small gap: {small_gap}")
    if g_all:
        mg, mb = statistics.mean(g_all), statistics.mean(b_all)
        print(f"Mean COMET greedy {100 * mg:.2f} -> best valid {100 * mb:.2f} (oracle {100 * (mb - mg):+.2f})")
    print(
        f"Rejected w/ CJK: {rej_cjk_cnt}/{len(pairs)} ({100 * rej_cjk_cnt / np:.1f}%) | "
        f"Rejected w/ glossary fail: {rej_gloss_cnt}/{len(pairs)} ({100 * rej_gloss_cnt / np:.1f}%)"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
