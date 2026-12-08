"""Modal Phase 3b ($0 HF spend):
  1. Generate & strictly filter 12,000 fresh IndexTeam/Index-Translate-2B multilang rows
     (6,000 short sentences from wuxia_selected_100000_v2 + 6,000 windows from scale_train).
  2. LoRA r=16 polish v2.2-1.8B -> v2.3-1.8B (time_units + ML QE boost), eval + gated HF push.
  3. Full-vocab KD Epoch 2 on /vol/models/v2_mini_kd (fixing alpha=0.15 ML starvation:
     alpha=0.85 EN, 0.70 multilang_oracle, 0.65 ml_extra_clean, time_units 3x dropout=0.0).
  4. Tri-Teacher DPO R2 (3,600 x 8 + Index-2B + v2.2 with 1.5x ML weight) -> v2_mini_r2_gloss.
  5. Full 6-benchmark eval + gated push to hsilvosa/feishengmt-v2-mini.

Usage:
  C:\\Users\\Usuario\\miniconda3\\python.exe -m modal run scripts/modal_jobs/phase3b_polish.py
"""
import json
import os
import pathlib
import sys
import time

import modal

WORK_REPO = "hsilvosa/feishengmt-v2-work"
TEACHER_REPO = "hsilvosa/feishengmt-v2-18b"
MINI_REPO = "hsilvosa/feishengmt-v2-mini"
INDEX_REPO = "IndexTeam/Index-Translate-2B"
VOL_PATH = "/vol"


def _load_hf_token_secret() -> modal.Secret:
    if not modal.is_local():
        return modal.Secret.from_dict({})
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    env_p = repo_root / ".env"
    tok = ""
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln.startswith("HF_TOKEN="):
                tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not tok:
        tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN not found in .env or environment")
    return modal.Secret.from_dict({"HF_TOKEN": tok})


app = modal.App("feishengmt-v2-phase3b-polish")
VOL = modal.Volume.from_name("feishengmt-v2-vol", create_if_missing=True)
HF_SECRET = _load_hf_token_secret()

IMG_TR = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers>=5.6",
        "peft",
        "safetensors",
        "accelerate",
        "pyarrow",
        "sacrebleu",
        "langdetect",
        "opencc-python-reimplemented",
        "huggingface_hub",
    )
    .env({"HF_HOME": f"{VOL_PATH}/hf_cache", "PYTHONUNBUFFERED": "1"})
)

IMG_VLLM = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "vllm",
        "transformers>=5.6",
        "accelerate",
        "opencc-python-reimplemented",
        "huggingface_hub",
    )
    .env({
        "HF_HOME": f"{VOL_PATH}/hf_cache",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "PYTHONUNBUFFERED": "1",
    })
)

IMG_COMET = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "unbabel-comet>=2.2",
        "transformers<5",
        "setuptools<75",
        "huggingface_hub",
    )
    .env({
        "HF_HOME": f"{VOL_PATH}/hf_cache",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "PYTHONUNBUFFERED": "1",
    })
)

LANG_NAMES = {
    "fr": ("法语", "French"),
    "pt": ("葡萄牙语", "Portuguese"),
    "es": ("西班牙语", "Spanish"),
    "id": ("印尼语", "Indonesian"),
    "ja": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
}
LANGS = ("fr", "pt", "es", "id", "ja", "ko")


def _build_leak_guard(vol: pathlib.Path, extra_texts: list[str] | None = None):
    import re

    eval_dir = vol / "eval"
    data_dir = vol / "data"
    eval_texts = list(extra_texts or [])
    for fn in ("eval_holdout.jsonl", "eval_bwbtest.jsonl", "eval_own.jsonl"):
        p = eval_dir / fn
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    eval_texts.extend([r.get("zh", ""), r.get("zh_clean", "")])
    for p in (
        eval_dir / "ood_sample.json",
        data_dir / "sample.json",
        data_dir / "eval_chapters.json",
    ):
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                eval_texts.append(it.get("zh", ""))
    tv2 = eval_dir / "term_eval_v2.json"
    if tv2.exists():
        for it in json.loads(tv2.read_text(encoding="utf-8"))["items"]:
            eval_texts.append(it["zh"])
    mlp = eval_dir / "multilang_prompts.json"
    if mlp.exists():
        for it in json.loads(mlp.read_text(encoding="utf-8")):
            eval_texts.append(it["zh"])

    def norm(s: str) -> str:
        return re.sub(r"\s+", "", s)

    eval_sh, eval_short = set(), set()
    for txt in eval_texts:
        t = norm(txt)
        if not t:
            continue
        eval_short.add(t)
        for s in re.split(r"[.。！？\n]+", txt):
            ns = norm(s)
            if len(ns) >= 8:
                eval_short.add(ns)
        for i in range(0, max(0, len(t) - 19)):
            eval_sh.add(hash(t[i:i + 20]))

    def leaks(zh: str) -> bool:
        t = norm(zh)
        if not t or t in eval_short:
            return True
        for s in re.split(r"[.。！？\n]+", zh):
            ns = norm(s)
            if len(ns) >= 8 and ns in eval_short:
                return True
        return any(hash(t[i:i + 20]) in eval_sh for i in range(0, max(0, len(t) - 19)))

    return leaks


def _pick(rec: dict, *keys: str, default=None):
    for k in keys:
        if k in rec and rec[k] is not None and rec[k] != "":
            return rec[k]
    return default


def _ml_valid(lang: str, zh: str, out: str):
    import collections
    import re
    from langdetect import detect

    cjk = re.compile(r"[\u4e00-\u9fff]")
    kana = re.compile(r"[\u3040-\u30ff]")
    hangul = re.compile(r"[\uac00-\ud7af]")
    kanji_run = re.compile(r"[\u4e00-\u9fff]{7,}")
    en_words = re.compile(r"\b(the|was|were|with|that|which|his|her|had|would|could|from|into)\b")
    quote_src = re.compile(r"[“「『\"]")
    quote_out = re.compile(r"[“”\"«»「」『』‘’—–]")

    src_lines = [x for x in zh.split("\n") if x.strip()]
    lines = [x for x in out.split("\n") if x.strip()]
    if not lines or len(lines) != len(src_lines):
        return False, False, False
    cjk_ok = True
    lang_ok = True
    if lang == "ja":
        lang_ok = bool(kana.search(out)) and not any(len(x) >= 8 and not kana.search(x) for x in lines)
        cjk_ok = not kanji_run.search(out)
    elif lang == "ko":
        lang_ok = bool(hangul.search(out))
        cjk_ok = not cjk.search(out)
    else:
        try:
            lang_ok = (detect(out) == lang)
        except Exception:
            lang_ok = False
        cjk_ok = not cjk.search(out)
        if en_words.search(out):
            lang_ok = False
    words = out.split()
    grams = (
        collections.Counter(tuple(words[i:i + 6]) for i in range(max(0, len(words) - 5)))
        if lang not in ("ja", "ko")
        else collections.Counter(out[i:i + 16] for i in range(max(0, len(out) - 16)))
    )
    rep_ok = not (grams and max(grams.values()) >= 3)
    q_ok = not (quote_src.search(zh) and not quote_out.search(out))
    return (lang_ok and cjk_ok and rep_ok and q_ok), cjk_ok, lang_ok


@app.function(
    image=IMG_TR,
    cpu=4,
    memory=16384,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=600,
)
def check_state() -> dict:
    import pyarrow.ipc as pa_ipc

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    paths = {
        "v22_18b_final": (vol / "models" / "v22_18b_final" / "model.safetensors").exists(),
        "v2_mini_kd": (vol / "models" / "v2_mini_kd" / "model.safetensors").exists(),
        "v23_18b_final": (vol / "models" / "v23_18b_final" / "model.safetensors").exists(),
        "v2_mini_kd_e2": (vol / "models" / "v2_mini_kd_e2" / "model.safetensors").exists(),
        "v2_mini_r2_final": (vol / "models" / "v2_mini_r2_final" / "model.safetensors").exists(),
        "multilang_oracle": (vol / "data" / "oracle" / "multilang_oracle.jsonl").exists(),
        "classical_oracle": (vol / "data" / "oracle" / "classical_oracle.jsonl").exists(),
        "scale_train": (vol / "data" / "scale_train.jsonl").exists(),
        "term_distill": (vol / "data" / "distilled" / "term_distill.jsonl").exists(),
        "arrow": (vol / "data" / "corpus" / "wuxia_selected_100000_v2" / "train" / "data-00000-of-00001.arrow").exists(),
        "dpo_prompts": (vol / "work_p2c" / "dpo_prompts.jsonl").exists(),
        "dpo_index_cands": (vol / "work_p2c" / "dpo_index_cands.jsonl").exists(),
        "dpo_v22_cands": (vol / "work_p3" / "dpo_v22_cands.jsonl").exists(),
        "ml_extra_raw": (vol / "work_p3b" / "ml_extra_raw.jsonl").exists(),
        "ml_extra_clean": (vol / "work_p3b" / "ml_extra_clean.jsonl").exists(),
        "v23_eval": (vol / "work_p3b" / "v23_eval" / "out.json").exists(),
        "mini_r2_dpo_cands": (vol / "work_p3b" / "dpo_cands.jsonl").exists(),
        "mini_r2_dpo_scored": (vol / "work_p3b" / "dpo_scored.jsonl").exists(),
        "mini_r2_eval": (vol / "work_p3b" / "mini_r2_eval" / "out.json").exists(),
    }
    schemas = {}
    for name, p in (
        ("term_distill", vol / "data" / "distilled" / "term_distill.jsonl"),
        ("multilang_oracle", vol / "data" / "oracle" / "multilang_oracle.jsonl"),
        ("classical_oracle", vol / "data" / "oracle" / "classical_oracle.jsonl"),
        ("scale_train", vol / "data" / "scale_train.jsonl"),
        ("dpo_prompts", vol / "work_p2c" / "dpo_prompts.jsonl"),
        ("dpo_index_cands", vol / "work_p2c" / "dpo_index_cands.jsonl"),
        ("dpo_v22_cands", vol / "work_p3" / "dpo_v22_cands.jsonl"),
    ):
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                first = f.readline().strip()
                if first:
                    obj = json.loads(first)
                    schemas[name] = sorted(obj.keys()) if isinstance(obj, dict) else type(obj).__name__

    arrow_p = vol / "data" / "corpus" / "wuxia_selected_100000_v2" / "train" / "data-00000-of-00001.arrow"
    if arrow_p.exists():
        try:
            with open(arrow_p, "rb") as f:
                try:
                    reader = pa_ipc.open_stream(f)
                except Exception:
                    f.seek(0)
                    reader = pa_ipc.open_file(f)
                schemas["arrow"] = reader.schema.names
        except Exception as e:
            schemas["arrow_err"] = str(e)

    print("[State] paths:", json.dumps(paths, indent=2), flush=True)
    print("[State] schemas:", json.dumps(schemas, indent=2), flush=True)
    return {"paths": paths, "schemas": schemas}


@app.function(
    image=IMG_TR,
    cpu=4,
    memory=16384,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=900,
)
def prepare_ml_extra_prompts() -> dict:
    import random
    import re
    import pyarrow.ipc as pa_ipc
    from opencc import OpenCC

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    out_dir = vol / "work_p3b"
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_p = out_dir / "ml_extra_prompts.jsonl"
    if prompts_p.exists():
        n = sum(1 for ln in prompts_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n >= 11500:
            print(f"[ML-Extra-Prep] Reusing cached {n} prompts at {prompts_p}", flush=True)
            return {"prompts": n, "cached": True}

    t0 = time.time()
    cc_t2s = OpenCC("t2s")
    seen_zh = []
    for p in (
        vol / "data" / "oracle" / "multilang_oracle.jsonl",
        vol / "work_p2c" / "dpo_prompts.jsonl",
    ):
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        r = json.loads(ln)
                        if r.get("zh"):
                            seen_zh.append(r["zh"])
    leaks = _build_leak_guard(vol, extra_texts=seen_zh)

    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    chap_head = re.compile(r"^\s*第[零一二三四五六七八九十百千万两\d]+\s*[章回卷节集篇]")
    rng = random.Random(3031)

    arrow_p = vol / "data" / "corpus" / "wuxia_selected_100000_v2" / "train" / "data-00000-of-00001.arrow"
    with open(arrow_p, "rb") as f:
        try:
            tbl = pa_ipc.open_stream(f).read_all()
        except Exception:
            f.seek(0)
            tbl = pa_ipc.open_file(f).read_all()

    cols = tbl.column_names
    zh_col = next((c for c in ("zh", "src", "chinese", "source", "text") if c in cols), cols[0])
    print(f"[ML-Extra-Prep] Arrow rows={tbl.num_rows} cols={cols} zh_col={zh_col}", flush=True)

    sent_cands = []
    sent_seen = set()
    col_vals = tbl[zh_col].to_pylist()
    rng.shuffle(col_vals)
    for raw_zh in col_vals:
        if not isinstance(raw_zh, str):
            continue
        for seg in re.split(r"(?<=[。！？!?])\s*|\n+", raw_zh):
            s = cc_t2s.convert(seg.strip())
            if not (15 <= len(s) <= 140):
                continue
            if len(cjk_re.findall(s)) < 8 or chap_head.match(s):
                continue
            if s in sent_seen or leaks(s):
                continue
            sent_seen.add(s)
            sent_cands.append(s)
            if len(sent_cands) >= 18000:
                break
        if len(sent_cands) >= 18000:
            break
    rng.shuffle(sent_cands)
    chosen_sents = sent_cands[:6000]
    assert len(chosen_sents) == 6000, f"Only {len(chosen_sents)} short sentences extracted"

    win_cands = []
    win_seen = set()
    with open(vol / "data" / "scale_train.jsonl", "r", encoding="utf-8") as f:
        scale_lines = [ln for ln in f if ln.strip()]
    rng.shuffle(scale_lines)
    for ln in scale_lines:
        r = json.loads(ln)
        z = cc_t2s.convert((r.get("zh_clean") or r.get("zh") or "").strip())
        if not (45 <= len(z) <= 650):
            continue
        if len(cjk_re.findall(z)) < 20 or chap_head.match(z):
            continue
        if z in win_seen or z in sent_seen or leaks(z):
            continue
        win_seen.add(z)
        win_cands.append(z)
        if len(win_cands) >= 6000:
            break
    assert len(win_cands) == 6000, f"Only {len(win_cands)} scale_train windows extracted"

    prompts_meta = []
    for i, s in enumerate(chosen_sents):
        prompts_meta.append({"lang": LANGS[i % 6], "kind": "sent", "zh": s})
    for i, w in enumerate(win_cands):
        prompts_meta.append({"lang": LANGS[i % 6], "kind": "win", "zh": w})

    with open(prompts_p, "w", encoding="utf-8") as f:
        for it in prompts_meta:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    dt = round(time.time() - t0, 1)
    print(f"[ML-Extra-Prep] Wrote {len(prompts_meta)} prompts (6k sent + 6k win) in {dt}s", flush=True)
    VOL.commit()
    return {"prompts": len(prompts_meta), "secs": dt}


@app.function(
    image=IMG_VLLM,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def gen_ml_extra_index2b() -> dict:
    import collections
    import re
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    out_dir = vol / "work_p3b"
    out_p = out_dir / "ml_extra_raw.jsonl"
    if out_p.exists():
        n = sum(1 for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n >= 11500:
            print(f"[ML-Extra-Gen] Reusing cached {n} rows at {out_p}", flush=True)
            return {"total": n, "cached": True}

    t0 = time.time()
    prompts_p = out_dir / "ml_extra_prompts.jsonl"
    prompts_meta = [json.loads(ln) for ln in prompts_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    tok = AutoTokenizer.from_pretrained(INDEX_REPO, trust_remote_code=True)
    rendered = []
    for it in prompts_meta:
        p = f"请将以下文本翻译为{LANG_NAMES[it['lang']][0]}，直接输出翻译结果，不要进行任何解释。\n\n{it['zh']}"
        try:
            r_p = tok.apply_chat_template(
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
        except TypeError:
            r_p = tok.apply_chat_template(
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
                tokenize=False,
            )
        rendered.append(r_p)

    llm = LLM(model=INDEX_REPO, dtype="bfloat16", gpu_memory_utilization=0.90, max_model_len=4096, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=768)
    outs = llm.generate(rendered, sp, use_tqdm=False)

    think_re = re.compile(r"<think>.*?</think>\s*", re.S)
    counts = collections.Counter()
    with open(out_p, "w", encoding="utf-8") as f:
        for it, out_obj in zip(prompts_meta, outs):
            txt = think_re.sub("", out_obj.outputs[0].text).strip()
            rec = {"lang": it["lang"], "kind": it["kind"], "zh": it["zh"], "target": txt, "source": "index_2b"}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts[f"{it['lang']}_{it['kind']}"] += 1

    dt = round(time.time() - t0, 1)
    print(f"[ML-Extra-Gen] Generated {len(prompts_meta)} Index-2B rows in {dt}s | {dict(sorted(counts.items()))}", flush=True)
    VOL.commit()
    return {"total": len(prompts_meta), "secs": dt, "counts": dict(counts)}


@app.function(
    image=IMG_COMET,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1200,
)
def score_ml_extra() -> dict:
    from comet import download_model, load_from_checkpoint

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    out_dir = vol / "work_p3b"
    raw_p = out_dir / "ml_extra_raw.jsonl"
    scored_p = out_dir / "ml_extra_scored.jsonl"
    if scored_p.exists():
        n = sum(1 for ln in scored_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n >= 11500:
            print(f"[ML-Extra-Score] Reusing cached {n} rows at {scored_p}", flush=True)
            return {"scored": n, "cached": True}

    t0 = time.time()
    raw = [json.loads(ln) for ln in raw_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    qe_m = load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))
    data = [{"src": r["zh"], "mt": (r.get("target") or "").strip()} for r in raw]
    scores = qe_m.predict(data, batch_size=256, gpus=1, num_workers=0, progress_bar=False).scores
    with open(scored_p, "w", encoding="utf-8") as f:
        for r, sc in zip(raw, scores):
            r["qe"] = round(float(sc) * 100.0, 2)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dt = round(time.time() - t0, 1)
    print(f"[ML-Extra-Score] Scored {len(raw)} rows in {dt}s", flush=True)
    VOL.commit()
    return {"scored": len(raw), "secs": dt}


@app.function(
    image=IMG_TR,
    cpu=4,
    memory=8192,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=600,
)
def filter_ml_extra() -> dict:
    import collections
    import statistics
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    out_dir = vol / "work_p3b"
    scored_p = out_dir / "ml_extra_scored.jsonl"
    clean_p = out_dir / "ml_extra_clean.jsonl"
    if clean_p.exists():
        rows = [json.loads(ln) for ln in clean_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) >= 7000:
            print(f"[ML-Extra-Filter] Reusing cached {len(rows)} clean rows at {clean_p}", flush=True)
            return {"kept": len(rows), "cached": True}

    t0 = time.time()
    raw = [json.loads(ln) for ln in scored_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    valid_rows = []
    drop_counts = collections.Counter()
    for r in raw:
        t = (r.get("target") or "").strip()
        if not t:
            drop_counts["empty"] += 1
            continue
        ok, cjk_ok, lang_ok = _ml_valid(r["lang"], r["zh"], t)
        if ok:
            valid_rows.append(r)
        else:
            drop_counts[f"{r['lang']}_invalid(cjk={cjk_ok},lg={lang_ok})"] += 1

    by_lang = collections.defaultdict(list)
    for r in valid_rows:
        by_lang[r["lang"]].append(r)

    kept = []
    per_lang = {}
    for lg in sorted(by_lang):
        grp = sorted(by_lang[lg], key=lambda x: x["qe"], reverse=True)
        n_keep = max(1, int(round(0.75 * len(grp))))
        top = grp[:n_keep]
        kept.extend(top)
        sent_n = sum(1 for x in top if x.get("kind") == "sent")
        win_n = sum(1 for x in top if x.get("kind") == "win")
        per_lang[lg] = {
            "valid": len(grp),
            "kept": len(top),
            "sent": sent_n,
            "win": win_n,
            "qe_before": round(statistics.mean(x["qe"] for x in grp), 2),
            "qe_after": round(statistics.mean(x["qe"] for x in top), 2),
        }
        print(
            f"[ML-Extra-Filter] {lg}: kept {len(top)}/{len(grp)} (sent={sent_n}, win={win_n}) | "
            f"QE {per_lang[lg]['qe_before']} -> {per_lang[lg]['qe_after']}",
            flush=True,
        )

    with open(clean_p, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dt = round(time.time() - t0, 1)
    print(f"[ML-Extra-Filter] Saved {len(kept)}/{len(raw)} clean rows in {dt}s | drops={dict(drop_counts)}", flush=True)
    VOL.commit()
    return {"raw": len(raw), "valid": len(valid_rows), "kept": len(kept), "per_lang": per_lang, "secs": dt}


def _build_polish_and_kd_rows(vol: pathlib.Path, mode: str, seed: int = 3032):
    """Build formatted (prompt, target, alpha, tag) training examples cleanly with strict anti-leakage."""
    import collections
    import random
    import pyarrow.ipc as pa_ipc

    sys.path.insert(0, f"{VOL_PATH}/repo")
    from webnovel_mt import glossary, perturb

    rng = random.Random(seed)
    leaks = _build_leak_guard(vol)
    data_dir = vol / "data"
    novel_gloss = json.loads((data_dir / "novel_glossaries.json").read_text(encoding="utf-8"))
    multi_gloss = {lg: glossary.load_multilang_glossary(lg) for lg in LANGS}
    presets = {name: glossary.load_glossary(name) for name in ("martial", "ri", "pinyin")}

    override_cands = {
        "师兄": ["Martial Brother", "Elder Brother", "Shixiong"],
        "师弟": ["Martial Brother", "Younger Brother", "Shidi"],
        "师姐": ["Martial Sister", "Elder Sister", "Shijie"],
        "师妹": ["Martial Sister", "Younger Sister", "Shimei"],
        "金丹": ["Gold Core", "Aurous Core"],
        "储物袋": ["bag of holding"],
        "秘境": ["secret realm"],
        "真元": ["primeval essence", "vital essence"],
        "灵石": ["Spiritual Stones", "spiritual stones"],
    }
    time_kws = ("时辰", "一炷香", "盏茶", "刻钟", "半柱香", "一弹指", "炷香", "半刻", "弹指")
    sparse_kws = (
        "前辈", "晚辈", "道友", "师叔", "元婴", "化神", "金丹", "筑基",
        "炼气", "合体", "渡劫", "大乘", "灵石", "储物袋", "秘境", "洞府", "宗门", "真元", "灵力", "神识",
    )

    def norm_nl(s: str) -> str:
        return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())

    def para_count(s: str) -> int:
        return len([x for x in s.splitlines() if x.strip()])

    rows = []
    counts = collections.Counter()

    def add_en_row(
        zh, zh_clean, en, alpha, tag, novel="",
        dropout=0.45, override_prob=0.12, distractor_prob=0.15, preset="core", force_ents=None,
    ):
        novel_map = novel_gloss.get(novel)
        extra = {}
        if force_ents is not None:
            ents = [tuple(x) for x in force_ents]
            en_target = en
            if dropout and rng.random() < dropout:
                ents = []
        else:
            if override_prob and rng.random() < override_prob:
                en_low = en.lower()
                for zh_t, alts in override_cands.items():
                    if zh_t in zh_clean:
                        for alt in alts:
                            if alt.lower() in en_low:
                                extra[zh_t] = alt
                                break
            en_target = en if extra else glossary.normalize_ref(zh_clean, en)
            if novel_map:
                for k, v in novel_map.items():
                    if k in zh_clean and v.lower() in en_target.lower():
                        extra.setdefault(k, v)
            use_core = not (dropout and rng.random() < dropout)
            base_map = (glossary.GLOSSARY if preset == "core" else presets[preset]) if use_core else {}
            ents = glossary.entries_for(zh_clean, ref=en_target, extra=extra or None, glossary=base_map)
            if distractor_prob and rng.random() < distractor_prob and len(ents) < glossary.MAX_ENTRIES:
                pool = [(k, v) for k, v in (novel_map or glossary.GLOSSARY).items() if k not in zh_clean]
                if pool:
                    ents = list(ents) + [rng.choice(pool)]
                    rng.shuffle(ents)
        content = glossary.build_prompt(zh, ents)
        if rng.random() < 0.25:
            content = content.replace("翻译为English", "翻译为英语", 1)
        target = norm_nl(en_target)
        if not target or para_count(zh) != para_count(target):
            return False
        rows.append((content, target, float(alpha), tag))
        counts[tag] += 1
        return True

    # 1. scale_train gold EN
    scale_rows = [json.loads(ln) for ln in (data_dir / "scale_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    scale_rows = [r for r in scale_rows if not leaks(r.get("zh_clean", r["zh"]))]
    rng.shuffle(scale_rows)
    n_en = 18000 if mode == "polish" else 55000
    for r in scale_rows:
        if counts["scale_en"] >= n_en:
            break
        tgt = norm_nl(r["en"])
        if not tgt or para_count(r["zh"]) != para_count(tgt):
            continue
        add_en_row(
            r["zh"], r.get("zh_clean", r["zh"]), tgt,
            alpha=0.85, tag="scale_en", novel=r.get("novel", ""),
            dropout=0.45, override_prob=0.12, distractor_prob=0.15,
        )

    # 2. sentences_gold from wuxia_selected_100000_v2 arrow
    arrow_p = data_dir / "corpus" / "wuxia_selected_100000_v2" / "train" / "data-00000-of-00001.arrow"
    if arrow_p.exists():
        with open(arrow_p, "rb") as f:
            try:
                sent_tbl = pa_ipc.open_stream(f).read_all()
            except Exception:
                f.seek(0)
                sent_tbl = pa_ipc.open_file(f).read_all()
        sent_rows = sent_tbl.to_pylist()
        rng.shuffle(sent_rows)
        n_base = 2000 if mode == "polish" else 4000
        s_drawn, s_seen = [], set()
        for r in sent_rows:
            if len(s_drawn) >= n_base:
                break
            zh_s = (r.get("zh") or "").strip()
            en_s = norm_nl(r.get("en") or "")
            if 10 <= len(zh_s) <= 150 and en_s and para_count(zh_s) == para_count(en_s) and not leaks(zh_s):
                s_drawn.append({"zh": zh_s, "en": en_s})
                s_seen.add(zh_s)
        hon = ("前辈", "晚辈", "道友", "师兄", "师弟", "师姐", "师妹", "师叔", "贤侄", "贤弟")
        s_boost = []
        if mode == "kd":
            s_boost = [
                {"zh": (r.get("zh") or "").strip(), "en": norm_nl(r.get("en") or "")}
                for r in sent_rows
                if any(t in (r.get("zh") or "") for t in hon)
                and (r.get("zh") or "").strip() not in s_seen
                and 10 <= len((r.get("zh") or "").strip()) <= 150
                and norm_nl(r.get("en") or "")
                and para_count((r.get("zh") or "").strip()) == para_count(norm_nl(r.get("en") or ""))
                and not leaks((r.get("zh") or "").strip())
            ]
        for r in s_drawn + s_boost:
            add_en_row(
                r["zh"], r["zh"], r["en"],
                alpha=0.85, tag="sentences_gold",
                dropout=0.45, override_prob=0.0, distractor_prob=0.10,
            )

    # 3. term_distill (r["preset"] is string "core"|"martial"|"ri"|"pinyin"!)
    td_p = data_dir / "distilled" / "term_distill.jsonl"
    if td_p.exists():
        td_all = [json.loads(ln) for ln in td_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        td_preset, td_time, td_sparse = [], [], []
        for r in td_all:
            zc = _pick(r, "zh_clean", "zh", default="")
            zh = _pick(r, "zh", "zh_clean", default="")
            if not zh or leaks(zc):
                continue
            tgt = norm_nl(str(_pick(r, "en", "target", default="") or ""))
            if not tgt or para_count(zh) != para_count(tgt):
                continue
            rc = dict(r, zh=zh, zh_clean=zc, en=tgt)
            if r.get("preset", "core") != "core":
                td_preset.append(rc)
            elif any(k in zc for k in time_kws):
                td_time.append(rc)
            elif any(k in zc for k in sparse_kws):
                td_sparse.append(rc)

        preset_reps = 1 if mode == "polish" else 2
        for _ in range(preset_reps):
            for r in td_preset:
                add_en_row(
                    r["zh"], r["zh_clean"], r["en"],
                    alpha=0.50, tag="term_preset", dropout=0.0, force_ents=r.get("ents", []),
                )
        time_al = 0.0 if mode == "polish" else 0.35
        for r in (td_time * 3)[:2400]:
            add_en_row(
                r["zh"], r["zh_clean"], r["en"],
                alpha=time_al, tag="term_time_3x", dropout=0.0, force_ents=r.get("ents", []),
            )
        if mode == "kd":
            rng.shuffle(td_sparse)
            for r in td_sparse[:1500]:
                add_en_row(
                    r["zh"], r["zh_clean"], r["en"],
                    alpha=0.75, tag="term_sparse", dropout=0.50, force_ents=r.get("ents", []),
                )

    # 4. classical_oracle
    cls_p = data_dir / "oracle" / "classical_oracle.jsonl"
    if cls_p.exists():
        cls_all = [json.loads(ln) for ln in cls_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(cls_all)
        n_cls = 3000 if mode == "polish" else len(cls_all)
        for r in cls_all:
            if counts["classical_oracle"] >= n_cls:
                break
            zh = _pick(r, "zh", "zh_clean", default="")
            zc = _pick(r, "zh_clean", "zh", default="")
            if not zh or leaks(zh) or leaks(zc):
                continue
            tgt = norm_nl(str(_pick(r, "en", "target", default="") or ""))
            if not tgt or para_count(zh) != para_count(tgt):
                continue
            add_en_row(
                zh, zc, tgt,
                alpha=0.85, tag="classical_oracle", dropout=0.50, force_ents=r.get("ents", []),
            )

    # 5. multilang_oracle (top 1,000/lang by qe in polish; full 12k x 2 in KD with alpha=0.70)
    ml_o_p = data_dir / "oracle" / "multilang_oracle.jsonl"
    if ml_o_p.exists():
        ml_o = [json.loads(ln) for ln in ml_o_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if mode == "polish":
            by_lg = collections.defaultdict(list)
            for r in ml_o:
                if r.get("lang") in LANGS:
                    by_lg[r["lang"]].append(r)
            ml_src = []
            for lg in LANGS:
                grp = sorted(by_lg[lg], key=lambda x: float(x.get("qe", -999.0)), reverse=True)
                ml_src.extend(grp[:1000])
            reps = 1
        else:
            ml_src = ml_o
            reps = 2
        for rep in range(reps):
            for idx, r in enumerate(ml_src):
                zh = _pick(r, "zh", "zh_clean", default="")
                if not zh or leaks(zh):
                    continue
                lg = _pick(r, "lang", default="")
                tgt = norm_nl(str(_pick(r, "target", "chosen", "output", default="") or ""))
                if lg not in LANGS or not tgt or para_count(zh) != para_count(tgt):
                    continue
                roll = rng.random()
                zh_in = zh
                if roll < 0.15:
                    zh_in = perturb.to_script(zh_in, rng.choice(perturb.SCRIPTS))
                elif roll < 0.25:
                    zh_in = perturb.to_quote_style(zh_in, "corner")
                lnk = str(r.get("lang_name_kind", "")).lower()
                kind_idx = 0 if lnk in ("0", "zh") else (1 if lnk in ("1", "en") else ((idx + rep) % 2))
                if rep == 1:
                    kind_idx = 1 - kind_idx
                lname = LANG_NAMES[lg][kind_idx]
                ents = [tuple(x) for x in r.get("ents", [])]
                if rng.random() < 0.50:
                    ents = []
                p = glossary.build_prompt(zh_in, ents, target_lang=lname)
                rows.append((p, tgt, 0.70, "multilang_oracle"))
                counts["multilang_oracle"] += 1

    # 6. ml_extra_clean (fresh Index-2B sentences + windows; 1x in polish, 2x in KD with alpha=0.65!)
    ml_e_p = vol / "work_p3b" / "ml_extra_clean.jsonl"
    if ml_e_p.exists():
        ml_e = [json.loads(ln) for ln in ml_e_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        reps = 1 if mode == "polish" else 2
        for rep in range(reps):
            for idx, r in enumerate(ml_e):
                zh = r["zh"]
                if leaks(zh):
                    continue
                lg = r["lang"]
                tgt = norm_nl(r["target"])
                if lg not in LANGS or not tgt or para_count(zh) != para_count(tgt):
                    continue
                roll = rng.random()
                zh_in = zh
                if roll < 0.15:
                    zh_in = perturb.to_script(zh_in, rng.choice(perturb.SCRIPTS))
                elif roll < 0.25:
                    zh_in = perturb.to_quote_style(zh_in, "corner")
                lname = LANG_NAMES[lg][(idx + rep) % 2]
                tgt_low = tgt.lower()
                matched = [x for x in glossary.entries_for(zh, glossary=multi_gloss[lg]) if x[1].lower() in tgt_low]
                ents = matched if (rng.random() >= 0.50) else []
                p = glossary.build_prompt(zh_in, ents, target_lang=lname)
                rows.append((p, tgt, 0.65, f"ml_extra_{r.get('kind', 'win')}"))
                counts[f"ml_extra_{r.get('kind', 'win')}"] += 1

    rng.shuffle(rows)
    return rows, dict(counts)


def _encode_samples(tok, rows, eos: int, max_len: int = 2048):
    encoded = []
    for s in range(0, len(rows), 4096):
        chunk = rows[s:s + 4096]
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False) for p, _, _, _ in chunk]
        p_ids_list = tok(prompts, add_special_tokens=False)["input_ids"]
        a_ids_list = tok([t.strip() for _, t, _, _ in chunk], add_special_tokens=False)["input_ids"]
        for pi, ai, (_, _, alpha, _) in zip(p_ids_list, a_ids_list, chunk):
            ai = ai + [eos]
            ids = (pi + ai)[:max_len]
            lab = ([-100] * len(pi) + ai)[:max_len]
            if sum(1 for x in lab[1:] if x != -100) < 2:
                continue
            encoded.append((ids, lab, float(alpha)))
    return encoded


def _pack_token_batches(encoded, tok_budget: int, seed: int):
    import random

    rng = random.Random(seed)
    # Sort into loose length pools and shuffle pools to balance padding & randomness
    idx = list(range(len(encoded)))
    idx.sort(key=lambda i: len(encoded[i][0]))
    pools = [idx[i:i + 512] for i in range(0, len(idx), 512)]
    for pl in pools:
        rng.shuffle(pl)
    rng.shuffle(pools)
    flat = [i for pl in pools for i in pl]

    batches = []
    cur, max_l = [], 0
    for i in flat:
        l = len(encoded[i][0])
        new_max = max(max_l, l)
        if cur and (new_max * (len(cur) + 1) > tok_budget or len(cur) >= 32):
            batches.append(cur)
            cur, max_l = [i], l
        else:
            cur.append(i)
            max_l = new_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


@app.function(
    image=IMG_TR,
    gpu="H100",
    memory=49152,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=2400,
)
def polish_v23_18b() -> dict:
    import math
    import shutil
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    VOL.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    vol = pathlib.Path(VOL_PATH)
    base_dir = str(vol / "models" / "v22_18b_final")
    out_dir = vol / "models" / "v23_18b_final"
    if (out_dir / "model.safetensors").exists():
        print(f"[Polish-v2.3] Reusing existing {out_dir}", flush=True)
        return {"model_dir": str(out_dir), "cached": True}

    t0 = time.time()
    rows, counts = _build_polish_and_kd_rows(vol, mode="polish", seed=3032)
    print(f"[Polish-v2.3] Dataset built: {len(rows)} rows | {counts}", flush=True)

    tok = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    causal = model.base_model.model

    encoded = _encode_samples(tok, rows, eos=eos, max_len=2048)
    del rows

    tok_budget, accum = 8192, 4
    batches = _pack_token_batches(encoded, tok_budget=tok_budget, seed=3032)
    n_steps = max(1, len(batches) // accum)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2.0e-5, weight_decay=0.01, fused=True)
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: ((s + 1) / warm) if s < warm else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, n_steps - warm)))),
    )

    def collate(idxs):
        L = max(len(encoded[i][0]) for i in idxs)
        ids = torch.full((len(idxs), L), pad, dtype=torch.long)
        lab = torch.full((len(idxs), L), -100, dtype=torch.long)
        att = torch.zeros((len(idxs), L), dtype=torch.long)
        for k, i in enumerate(idxs):
            s_i, l_i, _ = encoded[i]
            ids[k, :len(s_i)] = torch.tensor(s_i, dtype=torch.long)
            lab[k, :len(l_i)] = torch.tensor(l_i, dtype=torch.long)
            att[k, :len(s_i)] = 1
        return ids.cuda(), lab.cuda(), att.cuda()

    def _ce_chunk(hc, yc):
        return F.cross_entropy(causal.lm_head(hc).float(), yc, reduction="sum")

    def _run_mb(mb, n_lab):
        ids, lab, att = collate(mb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hid = causal.model(input_ids=ids, attention_mask=att).last_hidden_state
        m = lab[:, 1:] != -100
        h, y = hid[:, :-1][m], lab[:, 1:][m]
        tot = hid.new_zeros((), dtype=torch.float32)
        for s in range(0, h.size(0), 1024):
            tot = tot + checkpoint(_ce_chunk, h[s:s + 1024], y[s:s + 1024], use_reentrant=False)
        loss = tot / max(1, n_lab)
        loss.backward()
        return float(loss.item())

    model.train()
    grad_ckpt_enabled = False
    torch.cuda.reset_peak_memory_stats()
    for step in range(n_steps):
        mbs = batches[step * accum:(step + 1) * accum]
        n_lab = sum(sum(1 for x in encoded[j][1] if x != -100) for mb in mbs for j in mb)
        while True:
            tot = 0.0
            try:
                for mb in mbs:
                    tot += _run_mb(mb, n_lab)
                break
            except torch.cuda.OutOfMemoryError:
                if grad_ckpt_enabled:
                    raise
                print("[Polish-v2.3] OOM -> enabling gradient checkpointing and retrying step", flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                model.gradient_checkpointing_enable()
                model.enable_input_require_grads()
                grad_ckpt_enabled = True
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == n_steps - 1:
            el = time.time() - t0
            eta = (n_steps - step - 1) * el / max(1, step + 1)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"[Polish-v2.3] step {step+1}/{n_steps} loss={tot:.3f} lr={sched.get_last_lr()[0]:.2e} "
                f"vram={peak_gb:.1f}GB el={el:.0f}s eta={eta:.0f}s",
                flush=True,
            )

    merged = model.merge_and_unload()
    merged.config.use_cache = True
    tmp_dir = vol / "models" / "_tmp_v23"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(tmp_dir))
    tok.save_pretrained(str(tmp_dir))
    for fn in ("chat_template.jinja", "generation_config.json"):
        src = pathlib.Path(base_dir) / fn
        if src.exists():
            shutil.copy2(src, tmp_dir / fn)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)

    dt = round(time.time() - t0, 1)
    print(f"[Polish-v2.3] Saved merged {out_dir} in {dt}s", flush=True)
    VOL.commit()
    return {"model_dir": str(out_dir), "samples": len(encoded), "steps": n_steps, "counts": counts, "secs": dt}


@app.function(
    image=IMG_TR,
    gpu="H100",
    memory=65536,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=4500,
)
def kd_v2_mini_epoch2(teacher_dir: str) -> dict:
    import math
    import shutil
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    VOL.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    vol = pathlib.Path(VOL_PATH)
    student_dir = str(vol / "models" / "v2_mini_kd")
    out_dir = vol / "models" / "v2_mini_kd_e2"
    if (out_dir / "model.safetensors").exists():
        print(f"[KD-E2] Reusing existing {out_dir}", flush=True)
        return {"model_dir": str(out_dir), "cached": True}

    t0 = time.time()
    rows, counts = _build_polish_and_kd_rows(vol, mode="kd", seed=3033)
    print(f"[KD-E2] Teacher={teacher_dir} | Dataset={len(rows)} rows | {counts}", flush=True)

    tok = AutoTokenizer.from_pretrained(student_dir, trust_remote_code=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_dir,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
        use_kernels=False,
    ).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.config.use_cache = False

    student = AutoModelForCausalLM.from_pretrained(
        student_dir,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
        use_kernels=False,
    ).train()
    for p in student.parameters():
        p.requires_grad_(True)
    student.config.use_cache = False
    if hasattr(student.config, "attention_dropout"):
        student.config.attention_dropout = 0.0

    eos = student.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    encoded = _encode_samples(tok, rows, eos=eos, max_len=2048)
    del rows

    tok_budget, accum = 8192, 4
    batches = _pack_token_batches(encoded, tok_budget=tok_budget, seed=3033)
    n_steps = max(1, len(batches) // accum)

    params = list(student.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-5, weight_decay=0.01, fused=True)
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: ((s + 1) / warm) if s < warm else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, n_steps - warm)))),
    )

    def collate(idxs):
        L = max(len(encoded[i][0]) for i in idxs)
        ids = torch.full((len(idxs), L), pad, dtype=torch.long)
        lab = torch.full((len(idxs), L), -100, dtype=torch.long)
        att = torch.zeros((len(idxs), L), dtype=torch.long)
        als = torch.empty(len(idxs), dtype=torch.float32)
        for k, i in enumerate(idxs):
            s_i, l_i, al = encoded[i]
            ids[k, :len(s_i)] = torch.tensor(s_i, dtype=torch.long)
            lab[k, :len(l_i)] = torch.tensor(l_i, dtype=torch.long)
            att[k, :len(s_i)] = 1
            als[k] = al
        return ids.cuda(), lab.cuda(), att.cuda(), als.cuda()

    def kd_ce_chunk(h_s, h_t, y, a_tok):
        T = 1.5
        z_s = student.lm_head(h_s).float()
        with torch.no_grad():
            z_t = teacher.lm_head(h_t).float()
            log_p_t = torch.log_softmax(z_t / T, dim=-1)
            p_t = log_p_t.exp()
        log_p_s_T = torch.log_softmax(z_s / T, dim=-1)
        kl_tok = (p_t * (log_p_t - log_p_s_T)).sum(dim=-1) * (T * T)
        ce_tok = F.cross_entropy(z_s, y, reduction="none")
        return (a_tok * kl_tok + (1.0 - a_tok) * ce_tok).sum()

    def run_microbatch(mb, n_lab):
        ids, lab, att, als = collate(mb)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_hid = teacher.model(input_ids=ids, attention_mask=att).last_hidden_state
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s_hid = student.model(input_ids=ids, attention_mask=att).last_hidden_state
        m = lab[:, 1:] != -100
        h_s = s_hid[:, :-1][m]
        h_t = t_hid[:, :-1][m].detach()
        y = lab[:, 1:][m]
        a_tok = als[:, None].expand_as(m)[m]
        tot = s_hid.new_zeros((), dtype=torch.float32)
        for s in range(0, h_s.size(0), 1024):
            tot = tot + checkpoint(
                kd_ce_chunk,
                h_s[s:s + 1024], h_t[s:s + 1024], y[s:s + 1024], a_tok[s:s + 1024],
                use_reentrant=False,
            )
        loss = tot / max(1, n_lab)
        loss.backward()
        return float(loss.item())

    grad_ckpt_enabled = False
    torch.cuda.reset_peak_memory_stats()
    for step in range(n_steps):
        mbs = batches[step * accum:(step + 1) * accum]
        n_lab = sum(sum(1 for x in encoded[j][1] if x != -100) for mb in mbs for j in mb)
        while True:
            tot = 0.0
            try:
                for mb in mbs:
                    tot += run_microbatch(mb, n_lab)
                break
            except torch.cuda.OutOfMemoryError:
                if grad_ckpt_enabled:
                    raise
                print("[KD-E2] OOM -> enabling student gradient checkpointing and retrying step", flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                student.gradient_checkpointing_enable()
                student.enable_input_require_grads()
                grad_ckpt_enabled = True
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == n_steps - 1:
            el = time.time() - t0
            eta = (n_steps - step - 1) * el / max(1, step + 1)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"[KD-E2] step {step+1}/{n_steps} loss={tot:.3f} lr={sched.get_last_lr()[0]:.2e} "
                f"vram={peak_gb:.1f}GB el={el:.0f}s eta={eta:.0f}s",
                flush=True,
            )

    del teacher
    torch.cuda.empty_cache()
    student.config.use_cache = True
    tmp_dir = vol / "models" / "_tmp_mini_kde2"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(tmp_dir))
    tok.save_pretrained(str(tmp_dir))
    for fn in ("chat_template.jinja", "generation_config.json"):
        src = pathlib.Path(student_dir) / fn
        if src.exists():
            shutil.copy2(src, tmp_dir / fn)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)

    dt = round(time.time() - t0, 1)
    print(f"[KD-E2] Saved {out_dir} in {dt}s", flush=True)
    VOL.commit()
    return {"model_dir": str(out_dir), "samples": len(encoded), "steps": n_steps, "counts": counts, "secs": dt}


@app.function(
    image=IMG_VLLM,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def dpo_gen_mini_r2() -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    out_dir = vol / "work_p3b"
    out_dir.mkdir(parents=True, exist_ok=True)
    cands_p = out_dir / "dpo_cands.jsonl"
    if cands_p.exists():
        n = sum(1 for ln in cands_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n >= 3500:
            print(f"[DPO-R2-Gen] Reusing cached {n} rows at {cands_p}", flush=True)
            return {"prompts": n, "cached": True}

    t0 = time.time()
    sel_idx = list(range(0, 1800)) + list(range(3600, 4200)) + list(range(4600, 5800))
    all_prompts = [json.loads(ln) for ln in (vol / "work_p2c" / "dpo_prompts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_idx2b = [json.loads(ln) for ln in (vol / "work_p2c" / "dpo_index_cands.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_v22 = [json.loads(ln) for ln in (vol / "work_p3" / "dpo_v22_cands.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(all_prompts) == len(all_idx2b) == len(all_v22), (len(all_prompts), len(all_idx2b), len(all_v22))

    tasks = [all_prompts[i] for i in sel_idx]
    s_dir = str(vol / "models" / "v2_mini_kd_e2")
    tok = AutoTokenizer.from_pretrained(s_dir, trust_remote_code=True)
    rendered = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], add_generation_prompt=True, tokenize=False) for t in tasks]

    llm = LLM(model=s_dir, dtype="bfloat16", gpu_memory_utilization=0.90, max_model_len=4096, trust_remote_code=True)
    sp_g = SamplingParams(temperature=0.0, max_tokens=700)
    sp_s = SamplingParams(n=5, temperature=0.85, top_p=0.95, max_tokens=700, seed=42)
    out_g = llm.generate(rendered, sp_g, use_tqdm=False)
    out_s = llm.generate(rendered, sp_s, use_tqdm=False)

    def _norm_nl(s: str) -> str:
        return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())

    def _extract_cand(rec):
        if isinstance(rec, str):
            return _norm_nl(rec)
        for k in ("index_out", "v22_out", "cand", "text", "output", "target", "en"):
            if k in rec and rec[k] is not None:
                return _norm_nl(str(rec[k]))
        if "cands" in rec and rec["cands"]:
            return _norm_nl(str(rec["cands"][0]))
        raise KeyError(f"Unknown cand schema: {list(rec.keys())}")

    with open(cands_p, "w", encoding="utf-8") as f:
        for orig_i, t, og, os_ in zip(sel_idx, tasks, out_g, out_s):
            on_pol = [og.outputs[0].text.strip()] + [o.text.strip() for o in os_.outputs]
            c_idx = _extract_cand(all_idx2b[orig_i])
            c_v22 = _extract_cand(all_v22[orig_i])
            rec = dict(t)
            rec["cands"] = on_pol + [c_idx, c_v22]
            rec["sources"] = ["on_policy"] * 6 + ["index2b", "v22"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dt = round(time.time() - t0, 1)
    print(f"[DPO-R2-Gen] Wrote {len(tasks)}x(6+2) candidates in {dt}s", flush=True)
    VOL.commit()
    return {"prompts": len(tasks), "secs": dt}


@app.function(
    image=IMG_COMET,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1200,
)
def dpo_score_mini_r2() -> dict:
    from comet import download_model, load_from_checkpoint

    VOL.reload()
    out_dir = pathlib.Path(VOL_PATH) / "work_p3b"
    scored_p = out_dir / "dpo_scored.jsonl"
    if scored_p.exists():
        n = sum(1 for ln in scored_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n >= 3500:
            print(f"[DPO-R2-Score] Reusing cached {n} rows at {scored_p}", flush=True)
            return {"scored_rows": n, "cached": True}

    t0 = time.time()
    rows = [json.loads(ln) for ln in (out_dir / "dpo_cands.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    en_idx = [i for i, r in enumerate(rows) if r["kind"] == "en"]
    qe_idx = [i for i, r in enumerate(rows) if r["kind"] != "en"]

    ref_m = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    en_data = [{"src": rows[i]["zh"], "mt": c, "ref": rows[i]["en"]} for i in en_idx for c in rows[i]["cands"]]
    en_sc = ref_m.predict(en_data, batch_size=256, gpus=1, num_workers=0, progress_bar=False).scores
    it = iter(en_sc)
    for i in en_idx:
        rows[i]["scores"] = [round(float(next(it)), 4) for _ in rows[i]["cands"]]
    del ref_m

    qe_m = load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))
    qe_data = [{"src": rows[i]["zh"], "mt": c} for i in qe_idx for c in rows[i]["cands"]]
    qe_sc = qe_m.predict(qe_data, batch_size=256, gpus=1, num_workers=0, progress_bar=False).scores
    it2 = iter(qe_sc)
    for i in qe_idx:
        rows[i]["scores"] = [round(float(next(it2)), 4) for _ in rows[i]["cands"]]

    with open(scored_p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dt = round(time.time() - t0, 1)
    print(f"[DPO-R2-Score] Scored {len(rows)}x10 candidates in {dt}s", flush=True)
    VOL.commit()
    return {"scored_rows": len(rows), "secs": dt}


@app.function(
    image=IMG_TR,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def dpo_train_mini_r2() -> dict:
    import collections
    import random
    import re
    import shutil
    import torch
    from langdetect import DetectorFactory
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    VOL.reload()
    sys.path.insert(0, f"{VOL_PATH}/repo")
    from webnovel_mt import perturb, windows

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    DetectorFactory.seed = 0

    vol = pathlib.Path(VOL_PATH)
    sft_dir = str(vol / "models" / "v2_mini_kd_e2")
    final_dir = vol / "models" / "v2_mini_r2_final"
    work_dir = vol / "work_p3b"
    if (final_dir / "model.safetensors").exists():
        print(f"[DPO-R2-Train] Reusing existing {final_dir}", flush=True)
        return {"model_dir": str(final_dir), "cached": True}

    cjk_re = re.compile(r"[\u4e00-\u9fff]")

    def strict_nl(out: str, n_lines: int) -> bool:
        s = out.strip()
        return bool(s) and ("\n\n" not in s) and (s.count("\n") == n_lines - 1)

    def gloss_ok(ents, out: str) -> bool:
        if not ents:
            return True
        low = out.lower()
        return all(str(en).lower() in low for _, en in ents)

    rows = [json.loads(ln) for ln in (work_dir / "dpo_scored.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs = []
    stats = collections.Counter()
    for r in rows:
        kind = r["kind"]
        n_lines = len([x for x in r["zh"].split("\n") if x.strip()])
        ents = r.get("ents", [])
        sources = r.get("sources", ["on_policy"] * len(r["cands"]))
        evaluated = []
        for c, sc, src in zip(r["cands"], r["scores"], sources):
            if not c.strip():
                continue
            if kind in ("en", "classical"):
                cn = perturb.smart_quotes(c.strip())
                nl_ok = strict_nl(cn, n_lines)
                st_ok = nl_ok and windows.valid(r["zh"], n_lines, cn)
                cjk_ok = not cjk_re.search(cn)
                g_ok = gloss_ok(ents, cn)
                evaluated.append((st_ok and cjk_ok and g_ok, cjk_ok, g_ok, nl_ok, st_ok, sc, cn, src))
            else:
                cs = c.strip()
                nl_ok = strict_nl(cs, n_lines)
                ml_ok, cjk_ok, lang_ok = _ml_valid(r["lang"], r["zh"], cs)
                st_ok = ml_ok and nl_ok
                evaluated.append((st_ok, cjk_ok, lang_ok, nl_ok, st_ok, sc, cs, src))

        good = [x for x in evaluated if x[0]]
        if not good:
            stats[f"{kind}_no_valid"] += 1
            continue
        chosen = max(good, key=lambda x: x[5])
        bad_pool = [x for x in evaluated if x[6] != chosen[6]]
        if not bad_pool:
            continue
        rejected = min(bad_pool, key=lambda x: (int(x[1]), int(x[2]), int(x[3]), int(x[4]), x[5]))
        gap = chosen[5] - rejected[5]
        min_gap = 0.015 if kind == "en" else 0.025
        if rejected[0] and gap < min_gap:
            stats[f"{kind}_small_gap"] += 1
            continue
        stats[f"{kind}_kept"] += 1
        stats[f"{kind}_chosen_{chosen[7]}"] += 1
        if not rejected[1]:
            stats["rej_cjk"] += 1
        if not rejected[2]:
            stats["rej_gloss_or_lang"] += 1
        if not rejected[3]:
            stats["rej_nl"] += 1
        if not rejected[4]:
            stats["rej_struct"] += 1
        w = 1.5 if kind == "multilang" else 1.0
        pairs.append({
            "kind": kind,
            "prompt": r["prompt"],
            "chosen": chosen[6],
            "rejected": rejected[6],
            "gap": round(gap, 4),
            "weight": w,
        })

    print(f"[DPO-R2-Train] Pairs built: {len(pairs)} | stats={dict(stats)}", flush=True)
    assert len(pairs) >= 600, f"Too few DPO pairs: {len(pairs)}"

    tok = AutoTokenizer.from_pretrained(sft_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        sft_dir, dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="sdpa", use_kernels=False,
    )
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    causal = model.base_model.model

    def encode(prompt: str, answer: str):
        p = tok(tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False),
                add_special_tokens=False)["input_ids"]
        a = tok(answer.strip(), add_special_tokens=False)["input_ids"] + [eos]
        return (p + a)[:2048], ([-100] * len(p) + a)[:2048]

    enc = [(encode(x["prompt"], x["chosen"]), encode(x["prompt"], x["rejected"]), x["weight"]) for x in pairs]

    def collate(seqs):
        L = max(len(i) for i, _ in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        lab = torch.full((len(seqs), L), -100, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for k, (i, l) in enumerate(seqs):
            ids[k, :len(i)] = torch.tensor(i, dtype=torch.long)
            lab[k, :len(l)] = torch.tensor(l, dtype=torch.long)
            att[k, :len(i)] = 1
        return ids.cuda(), lab.cuda(), att.cuda()

    def _tok_logp(h, y):
        return torch.log_softmax(causal.lm_head(h).float(), -1).gather(-1, y[:, None])[:, 0]

    def seq_logps(seqs):
        ids, lab, att = collate(seqs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hid = causal.model(input_ids=ids, attention_mask=att).last_hidden_state
        out, lens = [], []
        for b in range(ids.size(0)):
            m = lab[b, 1:] != -100
            h, y = hid[b, :-1][m], lab[b, 1:][m]
            tot = hid.new_zeros((), dtype=torch.float32)
            for s in range(0, h.size(0), 512):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tot = tot + checkpoint(_tok_logp, h[s:s + 512], y[s:s + 512], use_reentrant=False).sum()
            out.append(tot)
            lens.append(int(m.sum()))
        return torch.stack(out), lens

    model.eval()
    ref = []
    t_ref = time.time()
    with torch.no_grad():
        for s in range(0, len(enc), 8):
            batch = enc[s:s + 8]
            seqs = [seq for c, r, _ in batch for seq in (c, r)]
            lp, _ = seq_logps(seqs)
            ref.append(lp.float().view(len(batch), 2).cpu())
    ref = torch.cat(ref, dim=0)
    print(f"[DPO-R2-Ref] Done {len(enc)} pairs in {time.time()-t_ref:.0f}s", flush=True)

    rng = random.Random(3034)
    order = rng.sample(range(len(enc)), len(enc))
    batch_pairs, accum_batches = 4, 4
    pair_batches = [order[i:i + batch_pairs] for i in range(0, len(order), batch_pairs)]
    n_steps = max(1, len(pair_batches) // accum_batches)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=6e-6, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, int(0.1 * n_steps))) * max(0.0, 1.0 - s / n_steps),
    )

    model.train()
    t0 = time.time()
    beta, nll_w = 0.1, 0.2
    for step in range(n_steps):
        mbs = pair_batches[step * accum_batches:(step + 1) * accum_batches]
        total_w_step = sum(enc[idx][2] for mb in mbs for idx in mb)
        total_pairs_step = sum(len(mb) for mb in mbs)
        acc = {"loss": 0.0, "margin": 0.0, "win": 0}
        for mb in mbs:
            seqs = [seq for idx in mb for seq in enc[idx][:2]]
            ws = torch.tensor([enc[idx][2] for idx in mb], device="cuda", dtype=torch.float32)
            lp, lens = seq_logps(seqs)
            lp_c, lp_r = lp[0::2], lp[1::2]
            ref_b = ref[mb].cuda()
            lens_c = torch.tensor(lens[0::2], device=lp.device, dtype=torch.float32).clamp(min=1.0)
            logits = beta * ((lp_c - ref_b[:, 0]) - (lp_r - ref_b[:, 1]))
            per_pair_loss = ws * (-torch.nn.functional.logsigmoid(logits) + nll_w * (-lp_c / lens_c))
            loss = per_pair_loss.sum() / total_w_step
            loss.backward()
            acc["loss"] += loss.item()
            acc["margin"] += (logits.detach() / beta).sum().item() / total_pairs_step
            acc["win"] += int((logits.detach() > 0).sum().item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 20 == 0 or step == n_steps - 1:
            print(
                f"[DPO-R2] step {step+1}/{n_steps} loss={acc['loss']:.3f} margin={acc['margin']:.2f} "
                f"win={acc['win']}/{total_pairs_step} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    merged = model.merge_and_unload()
    merged.config.use_cache = True
    tmp_dir = vol / "models" / "_tmp_mini_r2"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(tmp_dir))
    tok.save_pretrained(str(tmp_dir))
    for fn in ("chat_template.jinja", "generation_config.json"):
        src = pathlib.Path(sft_dir) / fn
        if src.exists():
            shutil.copy2(src, tmp_dir / fn)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    tmp_dir.rename(final_dir)

    summary = {"model_dir": str(final_dir), "dpo_pairs": len(pairs), "dpo_steps": n_steps, "dpo_stats": dict(stats), "train_secs": round(time.time() - t0, 1)}
    print(f"[DPO-R2] Saved {final_dir} in {summary['train_secs']}s", flush=True)
    VOL.commit()
    return summary


@app.function(
    image=IMG_TR,
    cpu=4,
    memory=8192,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=900,
)
def upload_hf_model(local_dir: str, repo_id: str, commit_message: str) -> dict:
    from huggingface_hub import HfApi

    VOL.reload()
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    print(f"[HF-Upload] Uploaded {local_dir} -> {repo_id}", flush=True)
    return {"repo_id": repo_id, "local_dir": local_dir}


@app.function(
    image=IMG_TR,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def eval_generate(model_dir: str, model_name: str, eval_work_dir: str, batch: int = 32) -> dict:
    import importlib.util
    import subprocess

    VOL.reload()
    ew = pathlib.Path(eval_work_dir)
    if (ew / "summary_nocomets.json").exists():
        print(f"[Eval-Gen] Reusing cached {ew / 'summary_nocomets.json'}", flush=True)
        return {"model": model_name, "cached": True}

    os.environ.setdefault("WORK_REPO", WORK_REPO)
    spec = importlib.util.spec_from_file_location("eval_suite_v2", f"{VOL_PATH}/scripts/eval_suite_v2.py")
    es = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(es)

    ew = pathlib.Path(eval_work_dir)
    ew.mkdir(parents=True, exist_ok=True)
    gen_src = (
        es.GEN_SCRIPT
        .replace('eval_dir = WORK / "eval"', f'eval_dir = pathlib.Path("{VOL_PATH}/eval")')
        .replace('pathlib.Path("/tmp/work")', f'pathlib.Path("{eval_work_dir}")')
        .replace('attn_implementation="sdpa",', 'attn_implementation="sdpa", use_kernels=False,')
    )
    gen_p = ew / "run_gen.py"
    gen_p.write_text(gen_src, encoding="utf-8")

    models = [{
        "name": model_name,
        "repo": model_dir,
        "resolved_repo": model_dir,
        "mode": "gloss",
        "batch": batch,
    }]
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=f"{VOL_PATH}/repo", EVAL_MODELS=json.dumps(models))
    t0 = time.time()
    subprocess.run([sys.executable, str(gen_p)], env=env, check=True)
    VOL.commit()
    return {"model": model_name, "secs": round(time.time() - t0, 1)}


@app.function(
    image=IMG_COMET,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=900,
)
def eval_comet(eval_work_dir: str) -> dict:
    import importlib.util
    import subprocess

    VOL.reload()
    ew = pathlib.Path(eval_work_dir)
    if (ew / "out.json").exists():
        print(f"[Eval-COMET] Reusing cached {ew / 'out.json'}", flush=True)
        return json.loads((ew / "out.json").read_text(encoding="utf-8"))

    os.environ.setdefault("WORK_REPO", WORK_REPO)
    spec = importlib.util.spec_from_file_location("eval_suite_v2", f"{VOL_PATH}/scripts/eval_suite_v2.py")
    es = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(es)

    ew = pathlib.Path(eval_work_dir)
    comet_src = (
        es.COMET_SCRIPT
        .replace('eval_dir = WORK / "eval"', f'eval_dir = pathlib.Path("{VOL_PATH}/eval")')
        .replace('pathlib.Path("/tmp/work")', f'pathlib.Path("{eval_work_dir}")')
        .replace("batch_size=64", "batch_size=128")
    )
    comet_p = ew / "run_comet.py"
    comet_p.write_text(comet_src, encoding="utf-8")

    env = dict(os.environ, PYTHONUNBUFFERED="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    subprocess.run([sys.executable, str(comet_p)], env=env, check=True)
    out = json.loads((ew / "out.json").read_text(encoding="utf-8"))
    VOL.commit()
    return out


def _passes_v23_gate(m: dict) -> tuple[bool, dict]:
    checks = {
        "holdout>=78.25": m["holdout"]["COMET"] >= 78.25,
        "bwb>=81.25": m["bwbtest"]["COMET"] >= 81.25,
        "own>=77.55": m["own"]["COMET"] >= 77.55,
        "ood>=-36.5": m["ood"]["COMET_QE"] >= -36.5,
        "ml_pct>=100": m["multilang"]["total_pct"] >= 100.0,
        "ml_qe>19.85": m["multilang"]["COMET_QE"] > 19.85,
    }
    return all(checks.values()), checks


def _passes_mini_r2_gate(m: dict) -> tuple[bool, dict]:
    checks = {
        "holdout>=78.00": m["holdout"]["COMET"] >= 78.00,
        "bwb>=80.90": m["bwbtest"]["COMET"] >= 80.90,
        "own>=77.20": m["own"]["COMET"] >= 77.20,
        "ood>=-36.50": m["ood"]["COMET_QE"] >= -36.50,
        "ml_pct>=100": m["multilang"]["total_pct"] >= 100.0,
        "ml_qe>=17.50": m["multilang"]["COMET_QE"] >= 17.50,
    }
    return all(checks.values()), checks


@app.local_entrypoint()
def main():
    t0 = time.time()
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    st = check_state.remote()
    print("[Local] State:", json.dumps(st, indent=2), flush=True)

    ml_prep_res = prepare_ml_extra_prompts.remote()
    print("[Local] prepare_ml_extra_prompts:", ml_prep_res, flush=True)

    ml_raw_res = gen_ml_extra_index2b.remote()
    print("[Local] gen_ml_extra_index2b:", ml_raw_res, flush=True)

    ml_sc_res = score_ml_extra.remote()
    print("[Local] score_ml_extra:", ml_sc_res, flush=True)

    ml_flt_res = filter_ml_extra.remote()
    print("[Local] filter_ml_extra:", ml_flt_res, flush=True)

    pol_res = polish_v23_18b.remote()
    print("[Local] polish_v23_18b:", pol_res, flush=True)

    v23_ew = f"{VOL_PATH}/work_p3b/v23_eval"
    eg_v23 = eval_generate.remote(f"{VOL_PATH}/models/v23_18b_final", "v23_18b_gloss", v23_ew, 32)
    print("[Local] eval_generate v23:", eg_v23, flush=True)
    v23_eval = eval_comet.remote(v23_ew)
    v23_eval["elapsed_secs"] = round(time.time() - t0, 1)
    (results_dir / "phase3b_v23_18b_eval.json").write_text(json.dumps(v23_eval, ensure_ascii=False, indent=2), encoding="utf-8")

    v23_m = v23_eval["models"]["v23_18b_gloss"]
    v23_ok, v23_checks = _passes_v23_gate(v23_m)
    print(f"[Local] v2.3-1.8B gate={v23_ok} checks={v23_checks}", flush=True)
    if v23_ok:
        upload_hf_model.remote(
            f"{VOL_PATH}/models/v23_18b_final",
            TEACHER_REPO,
            "feishengmt v2.3-1.8B (LoRA r=16 polish: ML QE + time_units boost)",
        )
        teacher_dir = f"{VOL_PATH}/models/v23_18b_final"
    else:
        print("[Local] v2.3 did NOT pass gate -> keeping v2.2 in HF and using v22 teacher for KD Epoch 2", flush=True)
        teacher_dir = f"{VOL_PATH}/models/v22_18b_final"

    kd_res = kd_v2_mini_epoch2.remote(teacher_dir)
    print("[Local] kd_v2_mini_epoch2:", kd_res, flush=True)

    dpo_g = dpo_gen_mini_r2.remote()
    print("[Local] dpo_gen_mini_r2:", dpo_g, flush=True)
    dpo_s = dpo_score_mini_r2.remote()
    print("[Local] dpo_score_mini_r2:", dpo_s, flush=True)
    dpo_t = dpo_train_mini_r2.remote()
    print("[Local] dpo_train_mini_r2:", dpo_t, flush=True)

    mini_ew = f"{VOL_PATH}/work_p3b/mini_r2_eval"
    eg_mini = eval_generate.remote(f"{VOL_PATH}/models/v2_mini_r2_final", "v2_mini_r2_gloss", mini_ew, 32)
    print("[Local] eval_generate mini_r2:", eg_mini, flush=True)
    mini_eval = eval_comet.remote(mini_ew)
    mini_eval["elapsed_secs"] = round(time.time() - t0, 1)
    (results_dir / "phase3b_v2_mini_r2_eval.json").write_text(json.dumps(mini_eval, ensure_ascii=False, indent=2), encoding="utf-8")

    mini_m = mini_eval["models"]["v2_mini_r2_gloss"]
    mini_ok, mini_checks = _passes_mini_r2_gate(mini_m)
    print(f"[Local] v2_mini_r2 gate={mini_ok} checks={mini_checks}", flush=True)
    if mini_ok:
        upload_hf_model.remote(
            f"{VOL_PATH}/models/v2_mini_r2_final",
            MINI_REPO,
            "feishengmt v2-mini R2 (24L I=4608, KD Epoch 2 alpha=0.65-0.85 + Tri-Teacher DPO R2)",
        )
    else:
        print("[Local] v2_mini_r2 did NOT pass upload gate; kept v2_mini R1 on HF for safety", flush=True)

    stats = {
        "ml_raw": ml_raw_res,
        "ml_filter": ml_flt_res,
        "polish_v23": pol_res,
        "v23_gate": {"passed": v23_ok, "checks": v23_checks},
        "teacher_used_for_kd": teacher_dir,
        "kd_epoch2": kd_res,
        "dpo_r2_gen": dpo_g,
        "dpo_r2_score": dpo_s,
        "dpo_r2_train": dpo_t,
        "mini_r2_gate": {"passed": mini_ok, "checks": mini_checks},
        "total_secs": round(time.time() - t0, 1),
    }
    (results_dir / "phase3b_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Local] Phase 3b finished cleanly in {stats['total_secs']}s", flush=True)
