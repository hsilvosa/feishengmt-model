"""Evaluate glossary v2 vs legacy_v1 vs plain on BWB Official Test (data/test/) and TermEval v2.

Runs feishengmt v1.2 (dist/gguf/feishengmt-Q4_K_M.gguf) via llama-server with greedy decoding
and exact-prompt deduplication/caching. Saves full metrics and qualitative diffs to results/glossary_v2_eval.json.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import sacrebleu

from webnovel_mt import config, glossary, perturb, windows

CJK = re.compile(r"[\u4e00-\u9fff]")
GENRE_BOOKS = {"book153", "book270", "book383"}
MODERN_BOOKS = {"book0", "book1", "book216"}


def start_server(gguf, port=8099, parallel=4):
    os.environ.setdefault(
        "LLAMA_CPP_BIN",
        r"C:\Users\Usuario\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe",
    )
    srv = subprocess.Popen(
        [
            config.llama_bin("llama-server"),
            "-m", gguf,
            "-ngl", "99",
            "-c", "8192",
            "-np", str(parallel),
            "--port", str(port),
            "--jinja",
            "--no-webui",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    for _ in range(150):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            break
        except OSError:
            time.sleep(1.5)
    else:
        srv.kill()
        raise RuntimeError("llama-server did not start within timeout")

    cache = {}
    stats = {"api_calls": 0, "cache_hits": 0}
    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

    def one(prompt):
        body = json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 900,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["choices"][0]["message"]["content"].strip()

    def run(prompts):
        missing = []
        for p in prompts:
            if p in cache:
                stats["cache_hits"] += 1
            elif p not in missing:
                missing.append(p)
        if missing:
            stats["api_calls"] += len(missing)
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                outs = list(pool.map(one, missing))
            for p, o in zip(missing, outs):
                cache[p] = o
        return [cache[p] for p in prompts]

    return run, srv.kill, stats


# Exact reproduction of pre-refactor v1 glossary matching for honest A/B comparison
_LEGACY_MAP = glossary.load_glossary("legacy_v1")
_LEGACY_SORTED = sorted(_LEGACY_MAP, key=len, reverse=True)


def legacy_entries_for(src):
    found, taken = [], []
    for zh in _LEGACY_SORTED:
        i = src.find(zh)
        if i < 0 or any(zh in t for t in taken):
            continue
        taken.append(zh)
        found.append((i, zh, _LEGACY_MAP[zh]))
    for m in re.finditer(r"([一二两三四五六七八九十])个时辰", src):
        hours = 2 * glossary.NUM[m.group(1)]
        if hours in glossary.WORDS:
            found.append((m.start(), m.group(0), f"{glossary.WORDS[hours]} hours"))
    for m in re.finditer(r"半个时辰", src):
        found.append((m.start(), m.group(0), "an hour"))
    found.sort()
    return [(zh, en) for _, zh, en in found[:8]]


def translate_chapters_with_mode(chapters, run, mode):
    """Translate chapters using windows.plan + validation/retry, matching the requested glossary mode."""
    texts = [c["zh"] for c in chapters]
    plans = [windows.plan(t, cap=400) for t in texts]
    outs = [{} for _ in texts]
    pending = [(d, w) for d, (_, _, wins) in enumerate(plans) for w in wins]
    prompt_records = {}
    while pending:
        srcs = [windows.window_source(plans[d][1], w) for d, w in pending]
        prompts = []
        for (d, w), (s, _) in zip(pending, srcs):
            simp = windows.simplify(s)
            if mode == "plain":
                p = glossary.PLAIN.format(src=s)
            elif mode == "legacy_v1":
                p = glossary.build_prompt(s, legacy_entries_for(simp))
            elif mode == "v2_core":
                p = glossary.build_prompt(s, glossary.entries_for(simp))
            else:
                raise ValueError(mode)
            prompts.append(p)
            prompt_records[(d, tuple(w))] = p
        retry = []
        for (d, w), (src, n_lines), res in zip(pending, srcs, run(prompts)):
            if windows.valid(src, n_lines, res) or len(w) == 1:
                paras = [x for x in res.split("\n") if x.strip()] or [res.strip()]
                if len(paras) != len(w):
                    paras = [" ".join(paras)] + [""] * (len(w) - 1)
                outs[d].update(dict(zip(w, (x.strip() for x in paras))))
            else:
                half = len(w) // 2
                retry += [(d, w[:half]), (d, w[half:])]
        pending = retry
    hyps = [windows.assemble(lines, units, out) for (lines, units, _), out in zip(plans, outs)]
    return hyps, prompt_records


def load_bwb_test():
    d = pathlib.Path("data/test")
    chaps = []
    for b in sorted(d.iterdir()):
        if not b.is_dir():
            continue
        group = "genre" if b.name in GENRE_BOOKS else "modern"
        for chs in sorted(b.glob("*.chs.txt"), key=lambda p: int(p.stem.split(".")[0])):
            ref = chs.with_name(chs.name.replace(".chs.txt", ".ref.txt"))
            zh_t = chs.read_text(encoding="utf-8").strip()
            en_t = ref.read_text(encoding="utf-8").strip()
            chaps.append({
                "id": f"{b.name}/{chs.stem.split('.')[0]}",
                "book": b.name,
                "group": group,
                "zh": zh_t,
                "ref": en_t,
            })
    return chaps


def score_bwb_subset(chaps, hyps, idx):
    hs = [perturb.smart_quotes(hyps[i]) for i in idx]
    refs = [chaps[i]["ref"] for i in idx]
    cjk_chaps = sum(1 for h in hs if CJK.search(h))
    cjk_chars = sum(len(CJK.findall(h)) for h in hs)
    parity_ok = sum(
        len([x for x in h.splitlines() if x.strip()]) == len([x for x in r.splitlines() if x.strip()])
        for h, r in zip(hs, refs)
    )
    return {
        "chapters": len(idx),
        "chrF": round(sacrebleu.corpus_chrf(hs, [refs]).score, 2),
        "BLEU": round(sacrebleu.corpus_bleu(hs, [refs]).score, 2),
        "cjk_chapters": cjk_chaps,
        "cjk_chars": cjk_chars,
        "para_parity": round(parity_ok / len(idx), 4),
    }


def eval_bwb(run):
    chaps = load_bwb_test()
    genre_idx = [i for i, c in enumerate(chaps) if c["group"] == "genre"]
    modern_idx = [i for i, c in enumerate(chaps) if c["group"] == "modern"]
    all_idx = list(range(len(chaps)))

    by_mode = {}
    prompts_by_mode = {}
    for mode in ("plain", "legacy_v1", "v2_core"):
        t0 = time.time()
        hyps, precs = translate_chapters_with_mode(chaps, run, mode)
        by_mode[mode] = hyps
        prompts_by_mode[mode] = precs
        print(f"[BWB] {mode} done in {time.time() - t0:.1f}s", flush=True)

    summary = {}
    for mode in ("plain", "legacy_v1", "v2_core"):
        summary[mode] = {
            "genre": score_bwb_subset(chaps, by_mode[mode], genre_idx),
            "modern": score_bwb_subset(chaps, by_mode[mode], modern_idx),
            "total": score_bwb_subset(chaps, by_mode[mode], all_idx),
        }

    # Collect chapter/line diffs between legacy_v1 and v2_core
    diffs = []
    for i, c in enumerate(chaps):
        if by_mode["legacy_v1"][i] == by_mode["v2_core"][i]:
            continue
        z_lines = [x.strip() for x in c["zh"].splitlines() if x.strip()]
        r_lines = [x.strip() for x in c["ref"].splitlines() if x.strip()]
        h1_lines = [x.strip() for x in by_mode["legacy_v1"][i].splitlines() if x.strip()]
        h2_lines = [x.strip() for x in by_mode["v2_core"][i].splitlines() if x.strip()]
        if len(z_lines) == len(h1_lines) == len(h2_lines) == len(r_lines):
            for zl, rl, l1, l2 in zip(z_lines, r_lines, h1_lines, h2_lines):
                if l1 != l2:
                    diffs.append({"id": c["id"], "zh": zl, "ref": rl, "legacy_v1": l1, "v2_core": l2})

    # Try COMET on GPU after caller closes server? No, return hyps so main() can run COMET if available after stopping server
    return summary, diffs, chaps, by_mode


def eval_termeval_v2(run, tv2_path):
    data = json.loads(pathlib.Path(tv2_path).read_text(encoding="utf-8"))
    items = data["items"]

    def make_prompts(mode):
        ps = []
        for it in items:
            z = it["zh"]
            if mode == "plain":
                ps.append(glossary.PLAIN.format(src=z))
            elif mode == "legacy_v1":
                ps.append(glossary.build_prompt(z, legacy_entries_for(z)))
            elif mode == "v2_core":
                ps.append(glossary.build_prompt(z, glossary.entries_for(z)))
            elif mode == "v2_extra":
                ps.append(glossary.build_prompt(z, glossary.entries_for(z, extra=it.get("extra_glossary"))))
        return ps

    modes = ("plain", "legacy_v1", "v2_core", "v2_extra")
    hyps = {}
    for m in modes:
        t0 = time.time()
        hyps[m] = run(make_prompts(m))
        print(f"[TermEval v2] {m} done in {time.time() - t0:.1f}s", flush=True)

    # Score by block
    blocks = ("cultivation", "honorifics", "time_units", "fp_traps", "dynamic_override")
    report = {}
    for blk in blocks:
        idx = [i for i, it in enumerate(items) if it["block"] == blk]
        blk_res = {"n": len(idx)}
        for m in modes:
            if blk != "dynamic_override" and m == "v2_extra":
                continue
            hs = [perturb.smart_quotes(hyps[m][i]) for i in idx]
            refs = [items[i]["en"] for i in idx]
            chrf = round(sacrebleu.corpus_chrf(hs, [refs]).score, 2)
            bleu = round(sacrebleu.corpus_bleu(hs, [refs]).score, 2)
            cjk_n = sum(1 for h in hs if CJK.search(h))
            if blk == "fp_traps":
                clean_n = sum(not re.search(items[i]["core_pat"], hyps[m][i], re.I) for i in idx)
                blk_res[m] = {
                    "clean_pct": round(100 * clean_n / len(idx), 1),
                    "clean_n": clean_n,
                    "chrF": chrf,
                    "cjk_n": cjk_n,
                }
            else:
                core_n = sum(bool(re.search(items[i]["core_pat"], hyps[m][i], re.I)) for i in idx)
                broad_n = sum(bool(re.search(items[i]["broad_pat"], hyps[m][i], re.I)) for i in idx)
                blk_res[m] = {
                    "core_hit_pct": round(100 * core_n / len(idx), 1),
                    "core_hits": core_n,
                    "broad_hit_pct": round(100 * broad_n / len(idx), 1),
                    "broad_hits": broad_n,
                    "chrF": chrf,
                    "BLEU": bleu,
                    "cjk_n": cjk_n,
                }
        report[blk] = blk_res

    # Collect instructive examples
    examples = {"cultivation": [], "time_units": [], "fp_traps": [], "dynamic_override": []}
    for i, it in enumerate(items):
        blk = it["block"]
        if blk in ("cultivation", "time_units"):
            h1, h2 = hyps["legacy_v1"][i], hyps["v2_core"][i]
            hit1 = bool(re.search(it["core_pat"], h1, re.I))
            hit2 = bool(re.search(it["core_pat"], h2, re.I))
            if (not hit1 and hit2) and len(examples[blk]) < 5:
                examples[blk].append({"id": it["id"], "term": it["term"], "zh": it["zh"], "ref": it["en"],
                                      "legacy_v1": h1, "v2_core": h2})
        elif blk == "fp_traps":
            h1, h2 = hyps["legacy_v1"][i], hyps["v2_core"][i]
            bad1 = bool(re.search(it["core_pat"], h1, re.I))
            bad2 = bool(re.search(it["core_pat"], h2, re.I))
            if (bad1 and not bad2) and len(examples[blk]) < 5:
                examples[blk].append({"id": it["id"], "term": it["term"], "zh": it["zh"], "ref": it["en"],
                                      "legacy_v1": h1, "v2_core": h2})
        elif blk == "dynamic_override":
            h_core, h_ext = hyps["v2_core"][i], hyps["v2_extra"][i]
            ok_core = bool(re.search(it["core_pat"], h_core, re.I))
            ok_ext = bool(re.search(it["core_pat"], h_ext, re.I))
            if (not ok_core and ok_ext) and len(examples[blk]) < 5:
                examples[blk].append({"id": it["id"], "term": it["term"], "extra": it["extra_glossary"],
                                      "zh": it["zh"], "v2_core": h_core, "v2_extra": h_ext})

    return report, examples, items, hyps


def _load_comet():
    from comet import download_model, load_from_checkpoint
    return load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))


def try_comet_bwb(model, chaps, by_mode):
    try:
        modes = list(by_mode.keys())
        # Evaluate at aligned paragraph/line level on chapters with exact line parity across all modes
        seg_meta = []
        valid_chaps = 0
        for ci, c in enumerate(chaps):
            zl = [x.strip() for x in c["zh"].splitlines() if x.strip()]
            rl = [x.strip() for x in c["ref"].splitlines() if x.strip()]
            hl_by_m = {m: [x.strip() for x in by_mode[m][ci].splitlines() if x.strip()] for m in modes}
            if len(zl) != len(rl) or any(len(hl_by_m[m]) != len(zl) for m in modes):
                continue
            valid_chaps += 1
            for li in range(len(zl)):
                seg_meta.append((c["group"], zl[li], rl[li], {m: hl_by_m[m][li] for m in modes}))

        out = {"chapters_scored": valid_chaps, "n_segments": len(seg_meta), "scores": {}}
        for m in modes:
            data = [{"src": z, "mt": hm[m], "ref": r} for _, z, r, hm in seg_meta]
            scores = model.predict(data, batch_size=32, gpus=1, num_workers=0, progress_bar=False).scores
            g_s = [s for (grp, _, _, _), s in zip(seg_meta, scores) if grp == "genre"]
            m_s = [s for (grp, _, _, _), s in zip(seg_meta, scores) if grp == "modern"]
            out["scores"][m] = {
                "genre": round(100 * sum(g_s) / len(g_s), 2),
                "modern": round(100 * sum(m_s) / len(m_s), 2),
                "total": round(100 * sum(scores) / len(scores), 2),
            }
        return {"status": "ok", **out}
    except Exception as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def try_comet_termeval(model, items, hyps):
    try:
        blocks = ("cultivation", "honorifics", "time_units", "fp_traps", "dynamic_override")
        modes = ("plain", "legacy_v1", "v2_core", "v2_extra")
        scores_by_mode = {}
        for m in modes:
            data = [{"src": it["zh"], "mt": hyps[m][i], "ref": it["en"]} for i, it in enumerate(items)]
            scores_by_mode[m] = model.predict(data, batch_size=32, gpus=1, num_workers=0, progress_bar=False).scores

        out = {}
        for blk in blocks:
            idx = [i for i, it in enumerate(items) if it["block"] == blk]
            out[blk] = {"n": len(idx)}
            for m in modes:
                if blk != "dynamic_override" and m == "v2_extra":
                    continue
                vals = [scores_by_mode[m][i] for i in idx]
                out[blk][m] = round(100 * sum(vals) / len(vals), 2)
        return {"status": "ok", "scores": out}
    except Exception as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="dist/gguf/feishengmt-Q4_K_M.gguf")
    ap.add_argument("--termeval", default="results/term_eval_v2.json")
    ap.add_argument("--out", default="results/glossary_v2_eval.json")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--parallel", type=int, default=4)
    args = ap.parse_args()

    t_start = time.time()
    run, stop, stats = start_server(args.gguf, port=args.port, parallel=args.parallel)
    try:
        bwb_summary, bwb_diffs, bwb_chaps, bwb_hyps = eval_bwb(run)
        tv2_summary, tv2_examples, tv2_items, tv2_hyps = eval_termeval_v2(run, args.termeval)
    finally:
        stop()

    try:
        comet_model = _load_comet()
        comet_bwb = try_comet_bwb(comet_model, bwb_chaps, bwb_hyps)
        comet_tv2 = try_comet_termeval(comet_model, tv2_items, tv2_hyps)
    except Exception as exc:
        err = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
        comet_bwb, comet_tv2 = err, err

    result = {
        "elapsed_seconds": round(time.time() - t_start, 1),
        "cache_stats": stats,
        "glossary_sizes": {
            "legacy_v1": len(_LEGACY_MAP),
            "v2_core": len(glossary.GLOSSARY),
        },
        "bwb_test": bwb_summary,
        "bwb_comet": comet_bwb,
        "bwb_diffs_count": len(bwb_diffs),
        "bwb_diffs_sample": bwb_diffs[:25],
        "term_eval_v2": tv2_summary,
        "term_eval_v2_comet": comet_tv2,
        "term_eval_v2_examples": tv2_examples,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n=== SUMMARY SAVED TO", out_path, "===")
    print("Cache stats:", stats, "elapsed:", result["elapsed_seconds"], "s")
    print("BWB Test:", json.dumps(bwb_summary, ensure_ascii=False))
    print("BWB COMET:", json.dumps(comet_bwb, ensure_ascii=False))
    print("TermEval v2:", json.dumps(tv2_summary, ensure_ascii=False))
    print("TermEval v2 COMET:", json.dumps(comet_tv2, ensure_ascii=False))


if __name__ == "__main__":
    main()
