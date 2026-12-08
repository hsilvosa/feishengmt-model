"""Build COMET + terminology + zero-CJK DPO preference pairs (work/v13/prefs_v13.jsonl) for Stage 3.

On held-out training windows (JSONL with {zh, en, zh_clean}), generates 8 candidates per window
(1 greedy + 7 sampled) via HF or llama-server, scores against references with Unbabel/wmt22-comet-da
(num_workers=0), enforces 0 CJK + windows.valid + 100% glossary compliance on `chosen`, and prefers
rejected candidates with CJK leakage, glossary violations, or lower COMET.
"""
import argparse
import json
import os
import pathlib
import random
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from webnovel_mt import config, glossary, perturb, windows

CJK = re.compile(r"[\u4e00-\u9fff]")


def start_gguf_server(gguf, port=8099, parallel=4):
    os.environ.setdefault(
        "LLAMA_CPP_BIN",
        r"C:\Users\Usuario\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe",
    )
    srv = subprocess.Popen(
        [config.llama_bin("llama-server"), "-m", gguf, "-ngl", "99", "-c", "16384", "-np", str(parallel),
         "--port", str(port), "--jinja", "--no-webui"],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    for _ in range(150):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            break
        except OSError:
            time.sleep(1.5)
    else:
        srv.kill()
        raise RuntimeError("llama-server failed to start")

    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

    def gen_one(args):
        prompt, temp = args
        body = json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp,
            "top_p": 0.9 if temp > 0 else 1.0,
            "max_tokens": 900,
        }).encode()
        req = urllib.request.Request(endpoint, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)["choices"][0]["message"]["content"].strip()
        except Exception:
            return ""

    def generate_8(prompts):
        tasks = [(p, 0.0 if k == 0 else 0.7) for p in prompts for k in range(8)]
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            flat = list(pool.map(gen_one, tasks))
        return [flat[i * 8:(i + 1) * 8] for i in range(len(prompts))]

    return generate_8, srv.kill


def glossary_ok(ents, out):
    if not ents:
        return True
    low = out.lower()
    return all(en.lower() in low for _, en in ents)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="JSONL of held-out training windows {zh, en, zh_clean, novel}")
    ap.add_argument("--gguf", required=True, help="Stage 2 quantized GGUF for fast 8x candidate sampling")
    ap.add_argument("--novel-gloss", default="", help="optional {novel: {zh: en}} JSON")
    ap.add_argument("--out", default="work/v13/prefs_v13.jsonl")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--min-gap", type=float, default=0.015, help="minimum COMET gap unless rejected fails hard checks")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from comet import download_model, load_from_checkpoint

    rng = random.Random(args.seed)
    novel_gloss = json.loads(pathlib.Path(args.novel_gloss).read_text(encoding="utf-8")) if args.novel_gloss else {}
    rows = [json.loads(ln) for ln in open(args.data, encoding="utf-8") if ln.strip()]
    rng.shuffle(rows)
    rows = rows[:args.limit]

    prompts, ents_list = [], []
    for r in rows:
        g = r.get("zh_clean", r["zh"])
        extra_raw = novel_gloss.get(r.get("novel", ""), {})
        extra = {k: v for k, v in extra_raw.items() if k in g and v.lower() in r["en"].lower()}
        ents = glossary.entries_for(g, ref=r["en"], extra=extra or None)
        prompts.append(glossary.build_prompt(r["zh"], ents))
        ents_list.append(ents)

    gen8, stop = start_gguf_server(args.gguf)
    try:
        t0 = time.time()
        cands_per_row = gen8(prompts)
        print(f"Generated 8x candidates for {len(rows)} windows in {time.time() - t0:.1f}s", flush=True)
    finally:
        stop()

    comet = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    flat_data = [{"src": r["zh"], "mt": c, "ref": r["en"]}
                 for r, cands in zip(rows, cands_per_row) for c in cands]
    flat_scores = comet.predict(flat_data, batch_size=32, gpus=1, num_workers=0, progress_bar=False).scores

    pairs = []
    for idx, (r, p, ents, cands) in enumerate(zip(rows, prompts, ents_list, cands_per_row)):
        scores = flat_scores[idx * 8:(idx + 1) * 8]
        n_lines = len([x for x in r["zh"].split("\n") if x.strip()])
        scored = []
        for c, sc in zip(cands, scores):
            if not c.strip():
                continue
            c_norm = perturb.smart_quotes(c)
            is_valid = windows.valid(r["zh"], n_lines, c_norm)
            no_cjk = not CJK.search(c_norm)
            g_ok = glossary_ok(ents, c_norm)
            scored.append((is_valid and no_cjk and g_ok, no_cjk, g_ok, sc, c_norm))
        good = [x for x in scored if x[0]]
        if not good:
            continue
        chosen = max(good, key=lambda x: x[3])
        # Prefer rejected candidates that violate hard constraints (CJK or glossary) or have lowest COMET
        bad_pool = [x for x in scored if x[4] != chosen[4]]
        if not bad_pool:
            continue
        rejected = min(bad_pool, key=lambda x: (int(x[1]), int(x[2]), x[3]))
        if rejected[1] and rejected[2] and (chosen[3] - rejected[3]) < args.min_gap:
            continue
        pairs.append({
            "prompt": p,
            "chosen": chosen[4],
            "rejected": rejected[4],
            "gap": round(chosen[3] - rejected[3], 4),
            "rejected_cjk": not rejected[1],
            "rejected_gloss_fail": not rejected[2],
        })

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in pairs) + "\n", encoding="utf-8")
    print(f"Saved {len(pairs)} DPO preference pairs to {out_path}")


if __name__ == "__main__":
    main()
