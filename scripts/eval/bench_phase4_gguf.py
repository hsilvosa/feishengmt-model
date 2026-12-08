"""Phase 4 Step 3: Local RTX 3060 (12 GB) & Ryzen 7 5700X (8t) GGUF benchmark.

Measures:
  1. llama-bench GPU (ngl=99 pp512/tg128) + CPU (ngl=0 -t 8 pp256/tg64) tok/s & exact file MB for all 10 GGUFs.
  2. Full 6-benchmark evaluation (Holdout, BWB, Own, OOD, TermEval v2, Multilang 60) via llama-server (greedy, np=4)
     on the 5 primary deployment quantizations + Holdout screening (120) on the remaining 5 quantizations.
  3. Unbabel/wmt22-comet-da & wmt20-comet-qe-da scoring in a single clean VRAM pass after servers terminate.

Usage:
  $env:PYTHONPATH="."; C:\\Users\\Usuario\\miniconda3\\envs\\wuxia\\python.exe scripts/eval/bench_phase4_gguf.py
"""
import collections
import concurrent.futures
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
import urllib.request

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import sacrebleu

from webnovel_mt import glossary, perturb, windows

ROOT = pathlib.Path(__file__).resolve().parents[2]
GGUF_DIR = ROOT / "work" / "v2" / "export" / "gguf"
HYPS_DIR = ROOT / "work" / "v2" / "export" / "gguf_hyps"
EVAL_DIR = ROOT / "work" / "v2" / "eval"
OUT_JSON = ROOT / "results" / "phase4_gguf_eval.json"

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
STOP_WORDS = {
    "fr": (" le ", " la ", " les ", " de ", " un ", " une ", " et ", " est ", " pas ", " il ", " elle "),
    "pt": (" o ", " a ", " os ", " as ", " de ", " não ", " que ", " um ", " uma ", " para ", " com "),
    "es": (" el ", " la ", " los ", " las ", " de ", " que ", " un ", " una ", " no ", " y ", " en "),
    "id": (" yang ", " dan ", " di ", " tidak ", " ini ", " itu ", " dengan ", " untuk ", " dia "),
}

SPECS = [
    ("v22_q8_0", "feishengmt-v2.2-1.8B-Q8_0.gguf", False),
    ("v22_q4_k_m", "feishengmt-v2.2-1.8B-Q4_K_M.gguf", True),
    ("v22_q4_k_s", "feishengmt-v2.2-1.8B-Q4_K_S.gguf", False),
    ("v22_iq4_xs", "feishengmt-v2.2-1.8B-IQ4_XS-q4kemb.gguf", True),
    ("v22_q3_k_m", "feishengmt-v2.2-1.8B-Q3_K_M.gguf", True),
    ("mini_q8_0", "feishengmt-v2-mini-1.2B-Q8_0.gguf", False),
    ("mini_q4_k_m", "feishengmt-v2-mini-1.2B-Q4_K_M.gguf", True),
    ("mini_q4_k_s", "feishengmt-v2-mini-1.2B-Q4_K_S.gguf", False),
    ("mini_iq4_xs", "feishengmt-v2-mini-1.2B-IQ4_XS-q4kemb.gguf", True),
    ("mini_q3_k_m", "feishengmt-v2-mini-1.2B-Q3_K_M.gguf", False),
]


def load_jsonl(p: pathlib.Path):
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def clean_out(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "<think>" in text:
        text = text.split("<think>")[0]
    return text.strip()


def check_lang(lang: str, out: str) -> bool:
    if not out.strip():
        return False
    if lang != "ja" and CJK.search(out):
        return False
    if lang == "ja":
        return bool(KANA.search(out))
    if lang == "ko":
        return bool(HANGUL.search(out))
    low = " " + out.lower() + " "
    en_hits = sum(w in low for w in (" the ", " and ", " with ", " was ", " were ", " that ", " his ", " her "))
    lg_hits = sum(w in low for w in STOP_WORDS[lang])
    return lg_hits >= 1 and en_hits <= 1


def runaway(hyp: str, ref: str) -> bool:
    words = hyp.split()
    grams = collections.Counter(tuple(words[i:i + 6]) for i in range(max(0, len(words) - 5)))
    return len(hyp) > 2.5 * len(ref) + 40 or (bool(grams) and max(grams.values()) >= 4)


def score_windows(rows, hyps):
    hs = [perturb.smart_quotes(h) for h in hyps]
    refs = [r["en"] for r in rows]
    n = len(rows)
    return {
        "n": n,
        "chrF": round(sacrebleu.corpus_chrf(hs, [refs]).score, 2),
        "BLEU": round(sacrebleu.corpus_bleu(hs, [refs]).score, 2),
        "quotes_balanced": round(sum(h.count("“") == h.count("”") for h in hs) / n, 4),
        "quotes_as_ref": round(sum(h.count("“") == r.count("“") and h.count("”") == r.count("”") for h, r in zip(hs, refs)) / n, 4),
        "paras_as_ref": round(sum(h.strip().count("\n") == r.count("\n") for h, r in zip(hs, refs)) / n, 4),
        "cjk_win_pct": round(100 * sum(bool(CJK.search(h)) for h in hs) / n, 2),
        "cjk_chars": sum(len(CJK.findall(h)) for h in hs),
        "runaway_pct": round(100 * sum(bool(runaway(h, r)) for h, r in zip(hs, refs)) / n, 2),
    }


def score_ood(rows, hyps):
    hs = [perturb.smart_quotes(h) for h in hyps]
    n = len(rows)
    p_ok = sum(len([x for x in h.splitlines() if x.strip()]) == len([x for x in r["zh"].splitlines() if x.strip()]) for r, h in zip(rows, hs))
    q_ok = sum(perturb.quotes_consistent(r["zh"], h) for r, h in zip(rows, hs))
    return {
        "n": n,
        "paras_as_src": round(p_ok / n, 4),
        "quotes_consistent": round(q_ok / n, 4),
        "cjk_win_pct": round(100 * sum(bool(CJK.search(h)) for h in hs) / n, 2),
        "cjk_chars": sum(len(CJK.findall(h)) for h in hs),
    }


def run_llama_bench(gguf_path: pathlib.Path) -> dict:
    def _parse(cmd):
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = json.loads(res.stdout)
        out = {}
        for r in rows:
            if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
                out[f"pp{r['n_prompt']}_tok_s"] = round(float(r["avg_ts"]), 1)
            elif r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0:
                out[f"tg{r['n_gen']}_tok_s"] = round(float(r["avg_ts"]), 1)
        return out

    gpu_s = _parse(["llama-bench", "-m", str(gguf_path), "-ngl", "99", "-p", "512", "-n", "128", "-r", "3", "-o", "json"])
    cpu_s = _parse(["llama-bench", "-m", str(gguf_path), "-ngl", "0", "-t", "8", "-p", "256", "-n", "64", "-r", "3", "-o", "json"])
    return {"gpu": gpu_s, "cpu_8t": cpu_s}


def run_server_eval(gguf_path: pathlib.Path, tag: str, full: bool, holdout, bwbtest, own, ood, tv2_items, ml_prompts) -> dict:
    cache_p = HYPS_DIR / f"{tag}.json"
    if cache_p.exists():
        d = json.loads(cache_p.read_text(encoding="utf-8"))
        if (not full and "holdout" in d.get("hyps", {})) or (full and "multilang" in d.get("hyps", {})):
            print(f"[Cache] Reusing generations for {tag}", flush=True)
            return d

    port = 8099
    log_p = HYPS_DIR / f"server_{tag}.log"
    t0 = time.time()
    with open(log_p, "w", encoding="utf-8") as lf:
        srv = subprocess.Popen(
            [
                "llama-server", "-m", str(gguf_path),
                "-ngl", "99", "-c", "16384", "-np", "4",
                "--port", str(port), "--jinja", "--no-webui",
            ],
            stdout=lf, stderr=subprocess.STDOUT,
        )
    try:
        for _ in range(120):
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({srv.returncode}); see {log_p}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError(f"llama-server startup timeout for {tag}")

        def ask_one(prompt_text: str) -> str:
            max_tok = min(1400, max(160, int(len(prompt_text) * 1.9) + 60))
            body = json.dumps({
                "messages": [{"role": "user", "content": prompt_text}],
                "temperature": 0.0,
                "max_tokens": max_tok,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                r = json.load(resp)
            return clean_out(r["choices"][0]["message"]["content"])

        def run_batch(prompts: list[str]) -> list[str]:
            out = [None] * len(prompts)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = {ex.submit(ask_one, p): i for i, p in enumerate(prompts)}
                for fut in concurrent.futures.as_completed(futs):
                    out[futs[fut]] = fut.result()
            return out

        def build_gloss_prompts(rows):
            return [glossary.build_prompt(r["zh"], glossary.entries_for(r.get("zh_clean", r["zh"]))) for r in rows]

        hyps = {}
        metrics = {}

        hyps["holdout"] = run_batch(build_gloss_prompts(holdout))
        metrics["holdout"] = score_windows(holdout, hyps["holdout"])
        print(f"[{tag}] holdout done ({metrics['holdout']['chrF']}/{metrics['holdout']['BLEU']}) in {time.time()-t0:.1f}s", flush=True)

        if full:
            hyps["bwbtest"] = run_batch(build_gloss_prompts(bwbtest))
            metrics["bwbtest"] = score_windows(bwbtest, hyps["bwbtest"])
            print(f"[{tag}] bwbtest done ({metrics['bwbtest']['chrF']}/{metrics['bwbtest']['BLEU']}) in {time.time()-t0:.1f}s", flush=True)

            hyps["own"] = run_batch(build_gloss_prompts(own))
            metrics["own"] = score_windows(own, hyps["own"])
            print(f"[{tag}] own done ({metrics['own']['chrF']}/{metrics['own']['BLEU']}) in {time.time()-t0:.1f}s", flush=True)

            hyps["ood"] = windows.translate_documents_windows([r["zh"] for r in ood], run_batch, use_glossary=True)
            metrics["ood"] = score_ood(ood, hyps["ood"])

            # TermEval v2
            tv2_modes = ("plain", "v2_core", "v2_extra")
            tv2_hyps = {}
            for tm in tv2_modes:
                ps = []
                for it in tv2_items:
                    z = it["zh"]
                    if tm == "plain":
                        ps.append(glossary.PLAIN.format(src=z))
                    elif tm == "v2_core":
                        ps.append(glossary.build_prompt(z, glossary.entries_for(z)))
                    else:
                        ps.append(glossary.build_prompt(z, glossary.entries_for(z, extra=it.get("extra_glossary"))))
                tv2_hyps[tm] = run_batch(ps)

            tv2_report = {}
            for blk in ("cultivation", "honorifics", "time_units", "fp_traps", "dynamic_override"):
                idx = [i for i, it in enumerate(tv2_items) if it["block"] == blk]
                blk_res = {"n": len(idx)}
                for tm in tv2_modes:
                    if blk != "dynamic_override" and tm == "v2_extra":
                        continue
                    hs = [perturb.smart_quotes(tv2_hyps[tm][i]) for i in idx]
                    cjk_n = sum(1 for h in hs if CJK.search(h))
                    if blk == "fp_traps":
                        clean_n = sum(not re.search(tv2_items[i]["core_pat"], tv2_hyps[tm][i], re.I) for i in idx)
                        blk_res[tm] = {"clean_pct": round(100 * clean_n / len(idx), 1), "cjk_n": cjk_n}
                    else:
                        core_n = sum(bool(re.search(tv2_items[i]["core_pat"], tv2_hyps[tm][i], re.I)) for i in idx)
                        broad_n = sum(bool(re.search(tv2_items[i]["broad_pat"], tv2_hyps[tm][i], re.I)) for i in idx)
                        blk_res[tm] = {
                            "core_pct": round(100 * core_n / len(idx), 1),
                            "broad_pct": round(100 * broad_n / len(idx), 1),
                            "cjk_n": cjk_n,
                        }
                tv2_report[blk] = blk_res
            metrics["termeval_v2"] = tv2_report

            # Multilang
            ml_ps = [x["prompt"] for x in ml_prompts]
            ml_hyps = run_batch(ml_ps)
            hyps["multilang"] = ml_hyps
            ml_summary = {}
            ml_ok_tot = 0
            for lg in ("fr", "pt", "es", "id", "ja", "ko"):
                sub = [(x["kind"], o) for x, o in zip(ml_prompts, ml_hyps) if x["lang"] == lg]
                ok_zh = sum(check_lang(lg, o) for k, o in sub if k == "zh")
                ok_en = sum(check_lang(lg, o) for k, o in sub if k == "en")
                ml_ok_tot += ok_zh + ok_en
                ml_summary[lg] = {"zh": f"{ok_zh}/5", "en": f"{ok_en}/5", "pct": round(10 * (ok_zh + ok_en), 1)}
            ml_summary["total_pct"] = round(100 * ml_ok_tot / max(1, len(ml_prompts)), 1)
            metrics["multilang"] = ml_summary

        payload = {"tag": tag, "full": full, "gen_secs": round(time.time() - t0, 1), "metrics": metrics, "hyps": hyps}
        cache_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()


def main():
    t0 = time.time()
    HYPS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    holdout = load_jsonl(EVAL_DIR / "eval_holdout.jsonl")
    bwbtest = load_jsonl(EVAL_DIR / "eval_bwbtest.jsonl")
    own = load_jsonl(EVAL_DIR / "eval_own.jsonl")
    ood = json.loads((EVAL_DIR / "ood_sample.json").read_text(encoding="utf-8"))
    tv2_items = json.loads((EVAL_DIR / "term_eval_v2.json").read_text(encoding="utf-8"))["items"]
    ml_prompts = json.loads((EVAL_DIR / "multilang_prompts.json").read_text(encoding="utf-8"))

    all_records = {}
    for tag, fname, full in SPECS:
        gguf_p = GGUF_DIR / fname
        assert gguf_p.exists(), f"Missing {gguf_p}"
        bench_cache = HYPS_DIR / f"bench_{tag}.json"
        if bench_cache.exists():
            bench_res = json.loads(bench_cache.read_text(encoding="utf-8"))
        else:
            print(f"[Bench] Running llama-bench GPU+CPU for {fname} ...", flush=True)
            bench_res = run_llama_bench(gguf_p)
            bench_cache.write_text(json.dumps(bench_res, indent=2), encoding="utf-8")
        print(f"[Bench] {tag}: size={gguf_p.stat().st_size / 1e6:.2f} MB | {bench_res}", flush=True)

        gen_res = run_server_eval(gguf_p, tag, full, holdout, bwbtest, own, ood, tv2_items, ml_prompts)
        rec = {
            "file": fname,
            "size_mb": round(gguf_p.stat().st_size / 1e6, 2),
            "size_mib": round(gguf_p.stat().st_size / (1024 * 1024), 2),
            "full_eval": full,
            "bench": bench_res,
            "gen_secs": gen_res["gen_secs"],
            **gen_res["metrics"],
        }
        all_records[tag] = (rec, gen_res["hyps"])

    # Score COMET / COMET-QE in one clean GPU pass (servers already stopped!)
    from comet import download_model, load_from_checkpoint

    ref_m = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    for tag, (rec, hyps) in all_records.items():
        for sname, rows in (("holdout", holdout), ("bwbtest", bwbtest), ("own", own)):
            if sname in hyps:
                data = [{"src": r["zh"], "mt": h, "ref": r["en"]} for r, h in zip(rows, hyps[sname])]
                sc = ref_m.predict(data, batch_size=32, gpus=1, num_workers=0, progress_bar=False).scores
                rec[sname]["COMET"] = round(100 * statistics.mean(sc), 2)
                print(f"[COMET] {tag} {sname}: {rec[sname]['COMET']}", flush=True)
    del ref_m

    qe_m = load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))
    for tag, (rec, hyps) in all_records.items():
        if "ood" in hyps:
            ood_data = [{"src": r["zh"], "mt": h} for r, h in zip(ood, hyps["ood"])]
            ood_sc = qe_m.predict(ood_data, batch_size=32, gpus=1, num_workers=0, progress_bar=False).scores
            rec["ood"]["COMET_QE"] = round(100 * statistics.mean(ood_sc), 2)
        if "multilang" in hyps:
            ml_data = [{"src": x["zh"], "mt": h} for x, h in zip(ml_prompts, hyps["multilang"])]
            ml_sc = qe_m.predict(ml_data, batch_size=32, gpus=1, num_workers=0, progress_bar=False).scores
            rec["multilang"]["COMET_QE"] = round(100 * statistics.mean(ml_sc), 2)
            for lg in ("fr", "pt", "es", "id", "ja", "ko"):
                sub = [s for x, s in zip(ml_prompts, ml_sc) if x["lang"] == lg]
                rec["multilang"][lg]["COMET_QE"] = round(100 * statistics.mean(sub), 2)
        print(f"[COMET-QE] {tag} complete", flush=True)

    out = {
        "device": "NVIDIA GeForce RTX 3060 12GB + AMD Ryzen 7 5700X",
        "elapsed_secs": round(time.time() - t0, 1),
        "models": {tag: rec for tag, (rec, _) in all_records.items()},
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Wrote {OUT_JSON} in {out['elapsed_secs']}s", flush=True)


if __name__ == "__main__":
    main()
