"""Modal Stage B ($0 HF spend): Oracle-Ensemble Super-Teacher (feishengmt v2.2-1.8B) on H100.

Builds Index-2B + Hy-MT3-30B-A3B COMET-QE oracle datasets for Multilang & Classical,
trains LoRA r=32 SFT warm-started from hsilvosa/feishengmt (100% scale_train gold + oracle pools),
runs Multi-Teacher DPO (6x on-policy + Index-2B candidate), and evaluates all 6 benchmarks.

Usage:
  C:\\Users\\Usuario\\miniconda3\\python.exe -m modal run scripts/modal_jobs/phase2c_oracle_v22.py
"""
import json
import os
import pathlib
import sys
import time

import modal

WORK_REPO = "hsilvosa/feishengmt-v2-work"
TEACHER_REPO = "hsilvosa/feishengmt-v2-18b"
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


app = modal.App("feishengmt-v2-stage-b")
VOL = modal.Volume.from_name("feishengmt-v2-vol", create_if_missing=True)
HF_SECRET = _load_hf_token_secret()

# Keep image definitions byte-for-byte identical to phase2b_dpo_and_eval.py for 100% cache reuse.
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


@app.function(
    image=IMG_TR,
    cpu=2,
    memory=8192,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=600,
)
def check_state() -> dict:
    from huggingface_hub import snapshot_download

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    token = os.environ["HF_TOKEN"]

    v12_dir = vol / "models" / "v12_base"
    if not (v12_dir / "model.safetensors").exists():
        snapshot_download("hsilvosa/feishengmt", local_dir=str(v12_dir), token=token)
    for req in ("config.json", "model.safetensors", "tokenizer.json", "chat_template.jinja", "generation_config.json"):
        assert (v12_dir / req).exists(), f"Missing {req} in {v12_dir}"

    for req_dir in (vol / "repo" / "webnovel_mt", vol / "data", vol / "eval", vol / "scripts" / "eval_suite_v2.py"):
        assert req_dir.exists(), f"Missing {req_dir}; run phase2b sync_assets first"

    state = {
        "has_oracle_idx": (vol / "data" / "oracle" / "index2b_raw.jsonl").exists(),
        "has_oracle_qe": (
            (vol / "data" / "oracle" / "index2b_scored.jsonl").exists()
            and (vol / "data" / "oracle" / "classical_30b_scored.jsonl").exists()
        ),
        "has_oracle_built": (
            (vol / "data" / "oracle" / "multilang_oracle.jsonl").exists()
            and (vol / "data" / "oracle" / "classical_oracle.jsonl").exists()
        ),
        "has_sft": (vol / "models" / "v22_18b_sft" / "model.safetensors").exists(),
        "has_dpo_onpolicy": (
            (vol / "work_p2c" / "dpo_prompts.jsonl").exists()
            and (vol / "work_p2c" / "dpo_onpolicy.jsonl").exists()
        ),
        "has_dpo_index": (vol / "work_p2c" / "dpo_index_cands.jsonl").exists(),
        "has_dpo_scored": (vol / "work_p2c" / "dpo_scored.jsonl").exists(),
        "has_dpo_final": (vol / "models" / "v22_18b_final" / "model.safetensors").exists(),
        "has_eval_raw": (vol / "work_p2c_eval" / "comet_payload.json").exists(),
        "has_eval_done": (vol / "work_p2c_eval" / "out.json").exists(),
    }
    print("[State]", state, flush=True)
    VOL.commit()
    return state


@app.function(
    image=IMG_VLLM,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def oracle_gen_index2b() -> dict:
    import re
    from transformers import AutoTokenizer

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    data_dir = vol / "data"
    out_dir = data_dir / "oracle"
    out_dir.mkdir(parents=True, exist_ok=True)

    LANG_ZH = {
        "en": "英语", "fr": "法语", "pt": "葡萄牙语", "es": "西班牙语",
        "id": "印尼语", "ja": "日语", "ko": "韩语",
    }
    THINK_RE = re.compile(r"<think>.*?</think>", re.S)

    def fmt_index(src: str, lang: str, ents) -> str:
        p = f"请将以下文本翻译为{LANG_ZH[lang]}，直接输出翻译结果，不要进行任何解释。\n\n{src}"
        if ents:
            p = "参考下面的翻译：\n" + "\n".join(f"{z} 翻译成 {e}" for z, e in ents) + "\n" + p
        return p

    def clean_out(text: str) -> str:
        text = THINK_RE.sub("", text)
        if "<think>" in text:
            text = text.split("<think>")[0]
        return text.strip()

    rows = []
    with open(data_dir / "multilang_src.jsonl", encoding="utf-8") as f:
        for idx, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            ents = [tuple(x) for x in r.get("ents", [])] if (idx % 2 == 0) else []
            rows.append({
                "kind": "multilang",
                "idx": idx,
                "id": r["id"],
                "lang": r["lang"],
                "novel": r.get("novel", ""),
                "zh": r["zh"],
                "zh_clean": r["zh"],
                "ents": ents,
                "lang_name_kind": "zh" if (idx % 2 == 0) else "en",
                "prompt": fmt_index(r["zh"], r["lang"], ents),
            })

    with open(data_dir / "distilled" / "classical_distill.jsonl", encoding="utf-8") as f:
        for idx, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            ents = [tuple(x) for x in r.get("ents", [])]
            rows.append({
                "kind": "classical",
                "idx": idx,
                "id": r["id"],
                "lang": "en",
                "novel": r.get("novel", ""),
                "zh": r["zh"],
                "zh_clean": r.get("zh_clean", r["zh"]),
                "ents": ents,
                "prompt": fmt_index(r["zh"], "en", ents),
            })

    print(f"[Oracle-Gen] Running IndexTeam/Index-Translate-2B on {len(rows)} prompts (14.4k ML + 9k CLS)...", flush=True)
    model_id = "IndexTeam/Index-Translate-2B"
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    rendered = []
    for r in rows:
        try:
            s = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, tokenize=False)
        rendered.append(s)

    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=model_id, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=700)
    outs = llm.generate(rendered, sp, use_tqdm=False)

    out_p = out_dir / "index2b_raw.jsonl"
    with open(out_p, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            rec = {k: v for k, v in r.items() if k != "prompt"}
            rec["index_out"] = clean_out(o.outputs[0].text)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dt = round(time.time() - t0, 1)
    print(f"[Oracle-Gen] Wrote {len(rows)} rows -> {out_p} in {dt}s", flush=True)
    VOL.commit()
    return {"rows": len(rows), "secs": dt}


@app.function(
    image=IMG_COMET,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def oracle_score_qe() -> dict:
    from comet import download_model, load_from_checkpoint

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    oracle_dir = vol / "data" / "oracle"
    dist_dir = vol / "data" / "distilled"

    idx_rows = [json.loads(ln) for ln in (oracle_dir / "index2b_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cls_rows = [json.loads(ln) for ln in (dist_dir / "classical_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    t0 = time.time()
    qe_m = load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))

    idx_data = [{"src": r["zh"], "mt": r["index_out"]} for r in idx_rows]
    idx_sc = qe_m.predict(idx_data, batch_size=256, gpus=1, num_workers=0, progress_bar=False).scores
    for r, sc in zip(idx_rows, idx_sc):
        r["qe"] = round(float(sc), 5)

    cls_data = [{"src": r["zh"], "mt": r["en"]} for r in cls_rows]
    cls_sc = qe_m.predict(cls_data, batch_size=256, gpus=1, num_workers=0, progress_bar=False).scores
    for r, sc in zip(cls_rows, cls_sc):
        r["qe"] = round(float(sc), 5)

    with open(oracle_dir / "index2b_scored.jsonl", "w", encoding="utf-8") as f:
        for r in idx_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(oracle_dir / "classical_30b_scored.jsonl", "w", encoding="utf-8") as f:
        for r in cls_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dt = round(time.time() - t0, 1)
    print(f"[Oracle-QE] Scored {len(idx_rows)} index2b + {len(cls_rows)} classical_30b in {dt}s", flush=True)
    VOL.commit()
    return {"idx_rows": len(idx_rows), "cls_rows": len(cls_rows), "secs": dt}


@app.function(
    image=IMG_TR,
    cpu=4,
    memory=16384,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=900,
)
def oracle_select() -> dict:
    import collections
    import re
    import statistics
    from langdetect import DetectorFactory, detect

    VOL.reload()
    sys.path.insert(0, f"{VOL_PATH}/repo")
    from webnovel_mt import perturb, windows

    DetectorFactory.seed = 0
    vol = pathlib.Path(VOL_PATH)
    oracle_dir = vol / "data" / "oracle"
    dist_dir = vol / "data" / "distilled"

    CJK = re.compile(r"[\u4e00-\u9fff]")
    KANA = re.compile(r"[\u3040-\u30ff]")
    HANGUL = re.compile(r"[\uac00-\ud7af]")
    KANJI_RUN = re.compile(r"[\u4e00-\u9fff]{7,}")
    EN_WORDS = re.compile(r"\b(the|was|were|with|that|which|his|her|had|would|could|from|into)\b")
    QUOTE_SRC = re.compile(r"[“「『\"]")
    QUOTE_OUT = re.compile(r"[“”\"«»「」『』‘’—–]")

    def norm_nl(s: str) -> str:
        return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())

    def para_count(s: str) -> int:
        return len([x for x in s.splitlines() if x.strip()])

    def ml_valid(lang: str, zh: str, out: str) -> bool:
        if not out or para_count(out) != para_count(zh):
            return False
        lines = [x for x in out.split("\n") if x.strip()]
        if lang == "ja":
            lang_ok = bool(KANA.search(out)) and not any(len(x) >= 8 and not KANA.search(x) for x in lines)
            cjk_ok = not KANJI_RUN.search(out)
        elif lang == "ko":
            lang_ok = bool(HANGUL.search(out))
            cjk_ok = not CJK.search(out)
        else:
            try:
                lang_ok = (detect(out) == lang)
            except Exception:
                lang_ok = False
            cjk_ok = not CJK.search(out)
            if EN_WORDS.search(out):
                lang_ok = False
        words = out.split()
        grams = (
            collections.Counter(tuple(words[i:i + 6]) for i in range(max(0, len(words) - 5)))
            if lang not in ("ja", "ko")
            else collections.Counter(out[i:i + 16] for i in range(max(0, len(out) - 16)))
        )
        rep_ok = not (grams and max(grams.values()) >= 3)
        q_ok = not (QUOTE_SRC.search(zh) and not QUOTE_OUT.search(out))
        return lang_ok and cjk_ok and rep_ok and q_ok

    def gloss_ok(ents, out: str) -> bool:
        if not ents:
            return True
        low = out.lower()
        return all(str(en).lower() in low for _, en in ents)

    idx_scored = [json.loads(ln) for ln in (oracle_dir / "index2b_scored.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ml_30b = {r["id"]: r for r in (json.loads(ln) for ln in (dist_dir / "multilang_distill_qe85.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
    cls_30b = {r["id"]: r for r in (json.loads(ln) for ln in (oracle_dir / "classical_30b_scored.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}

    # 1) Multilang Oracle (top 2,000 per lang = 12,000 rows)
    ml_by_lang = collections.defaultdict(list)
    ml_idx_rows = {r["id"]: r for r in idx_scored if r["kind"] == "multilang"}
    all_ml_ids = sorted(set(ml_idx_rows) | set(ml_30b))
    for mid in all_ml_ids:
        cands = []
        r30 = ml_30b.get(mid)
        if r30:
            t30 = norm_nl(r30["target"])
            if ml_valid(r30["lang"], r30["zh"], t30):
                cands.append(("30b", float(r30["qe"]), t30, r30))
        ri = ml_idx_rows.get(mid)
        if ri:
            ti = norm_nl(ri["index_out"])
            if ml_valid(ri["lang"], ri["zh"], ti):
                cands.append(("index2b", float(ri["qe"]), ti, ri))
        if not cands:
            continue
        src_name, best_qe, best_tgt, base_r = max(cands, key=lambda x: x[1])
        # Keep only glossary entries actually reflected in the chosen target
        ents = [list(e) for e in base_r.get("ents", []) if str(e[1]).lower() in best_tgt.lower()]
        ml_by_lang[base_r["lang"]].append({
            "id": mid,
            "lang": base_r["lang"],
            "novel": base_r.get("novel", ""),
            "zh": base_r["zh"],
            "target": best_tgt,
            "ents": ents,
            "lang_name_kind": base_r.get("lang_name_kind", "zh"),
            "qe": best_qe,
            "teacher": src_name,
        })

    ml_oracle = []
    ml_stats = {}
    for lg in sorted(ml_by_lang):
        pool = sorted(ml_by_lang[lg], key=lambda x: x["qe"], reverse=True)[:2000]
        wins = collections.Counter(x["teacher"] for x in pool)
        mean_qe = round(100 * statistics.mean(x["qe"] for x in pool), 2)
        ml_stats[lg] = {"valid_total": len(ml_by_lang[lg]), "kept": len(pool), "mean_qe": mean_qe, "winners": dict(wins)}
        print(f"[Oracle-ML] {lg}: kept={len(pool)} (of {len(ml_by_lang[lg])}) | mean_QE={mean_qe:.2f} | winners={dict(wins)}", flush=True)
        ml_oracle.extend(pool)

    with open(oracle_dir / "multilang_oracle.jsonl", "w", encoding="utf-8") as f:
        for r in ml_oracle:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2) Classical Oracle (top 6,000 rows)
    cls_idx_rows = {r["id"]: r for r in idx_scored if r["kind"] == "classical"}
    cls_pool = []
    for cid, r30 in cls_30b.items():
        cands = []
        n_lines = para_count(r30["zh"])
        ents = r30.get("ents", [])
        t30 = perturb.smart_quotes(norm_nl(r30["en"]))
        if t30 and para_count(t30) == n_lines and windows.valid(r30["zh"], n_lines, t30) and not CJK.search(t30) and gloss_ok(ents, t30):
            cands.append(("30b", float(r30["qe"]), t30))
        ri = cls_idx_rows.get(cid)
        if ri:
            ti = perturb.smart_quotes(norm_nl(ri["index_out"]))
            if ti and para_count(ti) == n_lines and windows.valid(r30["zh"], n_lines, ti) and not CJK.search(ti) and gloss_ok(ents, ti):
                cands.append(("index2b", float(ri["qe"]), ti))
        if not cands:
            continue
        src_name, best_qe, best_en = max(cands, key=lambda x: x[1])
        cls_pool.append({
            "id": cid,
            "novel": r30.get("novel", ""),
            "chapter": r30.get("chapter", ""),
            "zh": r30["zh"],
            "zh_clean": r30["zh_clean"],
            "en": best_en,
            "ents": ents,
            "qe": best_qe,
            "teacher": src_name,
        })

    cls_pool.sort(key=lambda x: x["qe"], reverse=True)
    cls_oracle = cls_pool[:6000]
    cls_wins = collections.Counter(x["teacher"] for x in cls_oracle)
    cls_stats = {
        "valid_total": len(cls_pool),
        "kept": len(cls_oracle),
        "mean_qe": round(100 * statistics.mean(x["qe"] for x in cls_oracle), 2),
        "winners": dict(cls_wins),
    }
    print(f"[Oracle-CLS] kept={len(cls_oracle)} (of {len(cls_pool)}) | mean_QE={cls_stats['mean_qe']:.2f} | winners={dict(cls_wins)}", flush=True)
    with open(oracle_dir / "classical_oracle.jsonl", "w", encoding="utf-8") as f:
        for r in cls_oracle:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {"multilang": ml_stats, "classical": cls_stats}
    (oracle_dir / "oracle_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    VOL.commit()
    return stats


@app.function(
    image=IMG_TR,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=3600,
)
def sft_v22() -> dict:
    import math
    import random
    import re
    import shutil
    import pyarrow as pa
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    VOL.reload()
    sys.path.insert(0, f"{VOL_PATH}/repo")
    from webnovel_mt import glossary, perturb

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    vol = pathlib.Path(VOL_PATH)
    data_dir = vol / "data"
    eval_dir = vol / "eval"
    base_dir = str(vol / "models" / "v12_base")
    out_dir = vol / "models" / "v22_18b_sft"
    work_dir = vol / "work_p2c"
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202624)

    def norm(s: str) -> str:
        return re.sub(r"\s+", "", s)

    def norm_nl(s: str) -> str:
        return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())

    def para_count(s: str) -> int:
        return len([x for x in s.splitlines() if x.strip()])

    # Strict anti-leakage guard across all eval sets
    eval_texts = []
    for fn in ("eval_holdout.jsonl", "eval_bwbtest.jsonl", "eval_own.jsonl"):
        for ln in (eval_dir / fn).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                eval_texts.extend([r.get("zh", ""), r.get("zh_clean", "")])
    for ln_src in (
        json.loads((eval_dir / "ood_sample.json").read_text(encoding="utf-8")),
        json.loads((data_dir / "sample.json").read_text(encoding="utf-8")),
        json.loads((data_dir / "eval_chapters.json").read_text(encoding="utf-8")),
    ):
        for it in ln_src:
            eval_texts.append(it.get("zh", ""))
    for it in json.loads((eval_dir / "term_eval_v2.json").read_text(encoding="utf-8"))["items"]:
        eval_texts.append(it["zh"])
    for it in json.loads((eval_dir / "multilang_prompts.json").read_text(encoding="utf-8")):
        eval_texts.append(it["zh"])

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
        if t in eval_short:
            return True
        for s in re.split(r"[.。！？\n]+", zh):
            ns = norm(s)
            if len(ns) >= 8 and ns in eval_short:
                return True
        return any(hash(t[i:i + 20]) in eval_sh for i in range(0, max(0, len(t) - 19)))

    NOVEL_GLOSS = json.loads((data_dir / "novel_glossaries.json").read_text(encoding="utf-8"))
    LANG_NAMES = {
        "fr": ("法语", "French"), "pt": ("葡萄牙语", "Portuguese"), "es": ("西班牙语", "Spanish"),
        "id": ("印尼语", "Indonesian"), "ja": ("日语", "Japanese"), "ko": ("韩语", "Korean"),
    }
    OVERRIDE_CANDS = {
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
    PRESETS = {name: glossary.load_glossary(name) for name in ("martial", "ri", "pinyin")}

    pairs_text = []
    counts = {}

    def add_en_row(zh, zh_clean, en, novel="", dropout=0.45, override_prob=0.12, distractor_prob=0.15, preset="core", force_ents=None):
        novel_map = NOVEL_GLOSS.get(novel)
        extra = {}
        if force_ents is not None:
            ents = [tuple(x) for x in force_ents]
            en_target = en
            if dropout and rng.random() < dropout:
                ents = []
        else:
            if override_prob and rng.random() < override_prob:
                en_low = en.lower()
                for zh_t, alts in OVERRIDE_CANDS.items():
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
            base_map = (glossary.GLOSSARY if preset == "core" else PRESETS[preset]) if use_core else {}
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
        if not target:
            return False
        pairs_text.append((content, target))
        return True

    # 1) 100% of human gold scale_train.jsonl
    n_scale = 0
    with open(data_dir / "scale_train.jsonl", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if leaks(r["zh_clean"]):
                continue
            tgt = norm_nl(r["en"])
            if not tgt or para_count(r["zh"]) != para_count(tgt):
                continue
            if add_en_row(r["zh"], r["zh_clean"], tgt, novel=r.get("novel", ""), dropout=0.45, override_prob=0.12, distractor_prob=0.15):
                n_scale += 1
    counts["scale_train_gold"] = n_scale

    # 2) Human gold arrow sentences (4000 + honorific boost)
    sent_rows = pa.ipc.open_stream(pa.memory_map(str(data_dir / "corpus/wuxia_selected_100000_v2/train/data-00000-of-00001.arrow"))).read_all().to_pylist()
    rng.shuffle(sent_rows)
    s_drawn, s_seen = [], set()
    for r in sent_rows:
        if len(s_drawn) >= 4000:
            break
        if 10 <= len(r["zh"]) <= 150 and r["en"].strip() and not leaks(r["zh"]):
            s_drawn.append(r)
            s_seen.add(r["zh"])
    HON = ("前辈", "晚辈", "道友", "师兄", "师弟", "师姐", "师妹", "师叔", "贤侄", "贤弟")
    s_boost = [r for r in sent_rows if any(t in r["zh"] for t in HON) and r["zh"] not in s_seen
               and 10 <= len(r["zh"]) <= 150 and r["en"].strip() and not leaks(r["zh"])]
    n_sent = 0
    for r in s_drawn + s_boost:
        if add_en_row(r["zh"], r["zh"], r["en"], dropout=0.45, override_prob=0.0, distractor_prob=0.10):
            n_sent += 1
    counts["sentences_gold_plus_boost"] = n_sent

    # 3) Targeted term_boost (NO core dilution: 2x presets + up to 1500 sparse genre terms)
    SPARSE = ("时辰", "一炷香", "盏茶", "刻钟", "前辈", "晚辈", "道友", "师叔",
              "元婴", "化神", "金丹", "筑基", "炼气", "合体", "渡劫", "大乘",
              "灵石", "储物袋", "秘境", "洞府", "宗门", "真元", "灵力", "神识")
    td_rows = [json.loads(ln) for ln in (data_dir / "distilled" / "term_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    td_preset, td_sparse = [], []
    for r in td_rows:
        if leaks(r["zh_clean"]):
            continue
        tgt = norm_nl(r["en"])
        if not tgt or para_count(r["zh"]) != para_count(tgt):
            continue
        r = dict(r, en=tgt)
        if r.get("preset", "core") != "core":
            td_preset.append(r)
        elif any(k in r["zh_clean"] for k in SPARSE):
            td_sparse.append(r)
    rng.shuffle(td_sparse)
    n_preset, n_sparse = 0, 0
    for _ in range(2):
        for r in td_preset:
            if add_en_row(r["zh"], r["zh_clean"], r["en"], dropout=0.0, force_ents=r.get("ents", [])):
                n_preset += 1
    for r in td_sparse[:1500]:
        if add_en_row(r["zh"], r["zh_clean"], r["en"], dropout=0.50, force_ents=r.get("ents", [])):
            n_sparse += 1
    counts["term_preset_2x"] = n_preset
    counts["term_sparse_core"] = n_sparse

    # 4) Classical Oracle (6,000 rows, 1x, 50% gloss dropout)
    cls_rows = [json.loads(ln) for ln in (data_dir / "oracle" / "classical_oracle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_cls = 0
    for r in cls_rows:
        if leaks(r["zh"]) or leaks(r["zh_clean"]):
            continue
        tgt = norm_nl(r["en"])
        if not tgt or para_count(r["zh"]) != para_count(tgt):
            continue
        if add_en_row(r["zh"], r["zh_clean"], tgt, dropout=0.50, force_ents=r.get("ents", [])):
            n_cls += 1
    counts["classical_oracle"] = n_cls

    # 5) Multilang Oracle (12,000 rows, 2,000/lang, 1x, 25% script/quote perturbs, 50% gloss dropout)
    ml_rows = [json.loads(ln) for ln in (data_dir / "oracle" / "multilang_oracle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_ml = 0
    for r in ml_rows:
        if leaks(r["zh"]):
            continue
        tgt = norm_nl(r["target"])
        if not tgt or para_count(r["zh"]) != para_count(tgt):
            continue
        zh = r["zh"]
        roll = rng.random()
        if roll < 0.15:
            zh = perturb.to_script(zh, rng.choice(perturb.SCRIPTS))
        elif roll < 0.25:
            zh = perturb.to_quote_style(zh, "corner")
        lg = r["lang"]
        lname = LANG_NAMES[lg][0] if r.get("lang_name_kind", "zh") == "zh" else LANG_NAMES[lg][1]
        ents = [tuple(x) for x in r.get("ents", [])]
        if rng.random() < 0.50:
            ents = []
        content = glossary.build_prompt(zh, ents, target_lang=lname)
        pairs_text.append((content, tgt))
        n_ml += 1
    counts["multilang_oracle"] = n_ml
    print(f"[SFT-v22] Dataset: {counts} | TOTAL={len(pairs_text)}", flush=True)

    tok = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_dir, dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="sdpa", use_kernels=False,
    )
    eos = base_model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    base_model.config.use_cache = False
    model = get_peft_model(base_model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()
    causal = model.base_model.model

    t_tok = time.time()
    enc = []
    for s in range(0, len(pairs_text), 4096):
        chunk = pairs_text[s:s + 4096]
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False) for p, _ in chunk]
        p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
        a_ids = tok([a for _, a in chunk], add_special_tokens=False)["input_ids"]
        for pi, ai in zip(p_ids, a_ids):
            ai = ai + [eos]
            ids = (pi + ai)[:2048]
            lab = ([-100] * len(pi) + ai)[:2048]
            enc.append((ids, lab))
    del pairs_text
    print(f"[SFT-v22] Tokenized {len(enc)} rows in {time.time()-t_tok:.1f}s | mean={sum(len(x[0]) for x in enc)/len(enc):.0f} | tot={sum(len(x[0]) for x in enc)/1e6:.2f}M", flush=True)

    def make_batches(tok_budget=12288):
        idx = list(range(len(enc)))
        rng.shuffle(idx)
        chunks = [sorted(idx[i:i + 512], key=lambda j: len(enc[j][0])) for i in range(0, len(idx), 512)]
        out = []
        for ch in chunks:
            cur = []
            for j in ch:
                if cur and (len(cur) + 1) * len(enc[j][0]) > tok_budget:
                    out.append(cur)
                    cur = []
                cur.append(j)
            if cur:
                out.append(cur)
        rng.shuffle(out)
        return out

    all_mb = make_batches(12288)
    accum = 3
    n_steps = max(1, len(all_mb) // accum)
    print(f"[SFT-v22] micro-batches={len(all_mb)}, accum={accum}, steps={n_steps}", flush=True)

    grad_ckpt_enabled = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=6e-5, weight_decay=0.01, fused=True)
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: ((s + 1) / warm) if s < warm else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warm) / max(1, n_steps - warm))))),
    )

    def collate(b):
        L = max(len(enc[j][0]) for j in b)
        ids = torch.full((len(b), L), pad, dtype=torch.long)
        lab = torch.full((len(b), L), -100, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for k, j in enumerate(b):
            i, l = enc[j]
            ids[k, :len(i)] = torch.tensor(i, dtype=torch.long)
            lab[k, :len(l)] = torch.tensor(l, dtype=torch.long)
            att[k, :len(i)] = 1
        return ids.cuda(), lab.cuda(), att.cuda()

    def ce_chunk(h, y):
        return torch.nn.functional.cross_entropy(causal.lm_head(h).float(), y, reduction="sum")

    def loss_sum(ids, lab, att):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hid = causal.model(input_ids=ids, attention_mask=att).last_hidden_state
        m = lab[:, 1:] != -100
        h, y = hid[:, :-1][m], lab[:, 1:][m]
        tot = hid.new_zeros((), dtype=torch.float32)
        for s in range(0, h.size(0), 2048):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot = tot + checkpoint(ce_chunk, h[s:s + 2048], y[s:s + 2048], use_reentrant=False)
        return tot

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    real_tok = 0
    for step in range(n_steps):
        mbs = all_mb[step * accum:(step + 1) * accum]
        n_lab = sum(sum(1 for x in enc[j][1] if x != -100) for mb in mbs for j in mb)
        while True:
            tot = 0.0
            step_tok = 0
            try:
                for mb in mbs:
                    ids, lab, att = collate(mb)
                    loss = loss_sum(ids, lab, att) / max(1, n_lab)
                    loss.backward()
                    tot += loss.item()
                    step_tok += int(att.sum())
                break
            except torch.cuda.OutOfMemoryError:
                if grad_ckpt_enabled:
                    raise
                print("[SFT-v22] OOM -> enabling gradient checkpointing and retrying step", flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                model.gradient_checkpointing_enable()
                model.enable_input_require_grads()
                grad_ckpt_enabled = True
        real_tok += step_tok
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == n_steps - 1:
            el = time.time() - t0
            eta = (n_steps - step - 1) * el / max(1, step + 1)
            print(
                f"[SFT-v22] step {step+1}/{n_steps} loss={tot:.3f} lr={sched.get_last_lr()[0]:.2e} "
                f"real={real_tok/el:.0f} tok/s peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB elapsed={el:.0f}s ETA={eta:.0f}s",
                flush=True,
            )

    merged = model.merge_and_unload()
    merged.config.use_cache = True
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    for fn in ("chat_template.jinja", "generation_config.json"):
        shutil.copy2(pathlib.Path(base_dir) / fn, out_dir / fn)

    dt = round(time.time() - t0, 1)
    (work_dir / "sft_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(f"[SFT-v22] Saved {out_dir} (use_cache={merged.config.use_cache}) in {dt}s", flush=True)
    VOL.commit()
    return {"counts": counts, "secs": dt}


@app.function(
    image=IMG_VLLM,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=2400,
)
def dpo_gen_onpolicy() -> dict:
    import random
    import re
    from opencc import OpenCC
    from transformers import AutoTokenizer

    VOL.reload()
    sys.path.insert(0, f"{VOL_PATH}/repo")
    from webnovel_mt import glossary

    vol = pathlib.Path(VOL_PATH)
    data_dir = vol / "data"
    eval_dir = vol / "eval"
    sft_dir = str(vol / "models" / "v22_18b_sft")
    work_dir = vol / "work_p2c"
    work_dir.mkdir(parents=True, exist_ok=True)
    cc_t2s = OpenCC("t2s")
    rng = random.Random(202625)

    def norm(s: str) -> str:
        return re.sub(r"\s+", "", s)

    eval_texts = []
    for fn in ("eval_holdout.jsonl", "eval_bwbtest.jsonl", "eval_own.jsonl"):
        for ln in (eval_dir / fn).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                eval_texts.extend([r.get("zh", ""), r.get("zh_clean", "")])
    for ln_src in (
        json.loads((eval_dir / "ood_sample.json").read_text(encoding="utf-8")),
        json.loads((data_dir / "sample.json").read_text(encoding="utf-8")),
        json.loads((data_dir / "eval_chapters.json").read_text(encoding="utf-8")),
    ):
        for it in ln_src:
            eval_texts.append(it.get("zh", ""))
    for it in json.loads((eval_dir / "term_eval_v2.json").read_text(encoding="utf-8"))["items"]:
        eval_texts.append(it["zh"])
    for it in json.loads((eval_dir / "multilang_prompts.json").read_text(encoding="utf-8")):
        eval_texts.append(it["zh"])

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
        if t in eval_short:
            return True
        for s in re.split(r"[.。！？\n]+", zh):
            ns = norm(s)
            if len(ns) >= 8 and ns in eval_short:
                return True
        return any(hash(t[i:i + 20]) in eval_sh for i in range(0, max(0, len(t) - 19)))

    novel_gloss = json.loads((data_dir / "novel_glossaries.json").read_text(encoding="utf-8"))
    pool_rows = [json.loads(ln) for ln in (data_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pool_rows = [r for r in pool_rows if not leaks(r.get("zh_clean", r["zh"]))]
    rng.shuffle(pool_rows)
    en_pool = pool_rows[:3600]
    ml_pool = pool_rows[3600:4800]

    cls_distilled_ids = {
        json.loads(ln)["id"]
        for ln in (data_dir / "distilled" / "classical_distill.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    cls_unseen = []
    for ln in (data_dir / "classical_src.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r["id"] in cls_distilled_ids:
            continue
        zc = cc_t2s.convert(r["zh"])
        if leaks(r["zh"]) or leaks(zc):
            continue
        cls_unseen.append(dict(r, zh_clean=zc))
        if len(cls_unseen) >= 1000:
            break

    multi_gloss = {lg: glossary.load_multilang_glossary(lg) for lg in ("fr", "pt", "es", "id", "ja", "ko")}
    lang_names = {
        "fr": ("法语", "French"), "pt": ("葡萄牙语", "Portuguese"), "es": ("西班牙语", "Spanish"),
        "id": ("印尼语", "Indonesian"), "ja": ("日语", "Japanese"), "ko": ("韩语", "Korean"),
    }

    def fmt_index(src: str, lang_zh: str, ents) -> str:
        p = f"请将以下文本翻译为{lang_zh}，直接输出翻译结果，不要进行任何解释。\n\n{src}"
        if ents:
            p = "参考下面的翻译：\n" + "\n".join(f"{z} 翻译成 {e}" for z, e in ents) + "\n" + p
        return p

    tasks = []
    for r in en_pool:
        zc = r.get("zh_clean", r["zh"])
        extra_raw = novel_gloss.get(r.get("novel", ""), {})
        extra = {k: v for k, v in extra_raw.items() if k in zc and v.lower() in r["en"].lower()}
        ents = glossary.entries_for(zc, extra=extra or None)
        tasks.append({
            "kind": "en", "lang": "en", "zh": r["zh"], "zh_clean": zc, "en": r["en"], "ents": ents,
            "prompt": glossary.build_prompt(r["zh"], ents),
            "index_prompt": fmt_index(r["zh"], "英语", ents),
        })

    for idx, r in enumerate(cls_unseen):
        zc = r["zh_clean"]
        ents = glossary.entries_for(zc) if (idx % 10 < 7) else []
        prompt = glossary.build_prompt(r["zh"], ents) if ents else glossary.PLAIN.format(src=r["zh"])
        tasks.append({
            "kind": "classical", "lang": "en", "zh": r["zh"], "zh_clean": zc, "en": "", "ents": ents,
            "prompt": prompt,
            "index_prompt": fmt_index(r["zh"], "英语", ents),
        })

    langs = ("fr", "pt", "es", "id", "ja", "ko")
    for idx, r in enumerate(ml_pool):
        lg = langs[idx % 6]
        zc = r.get("zh_clean", r["zh"])
        lname = lang_names[lg][0] if ((idx // 6) % 2 == 0) else lang_names[lg][1]
        ents = glossary.entries_for(zc, glossary=multi_gloss[lg]) if (idx % 2 == 0) else []
        tasks.append({
            "kind": "multilang", "lang": lg, "zh": zc, "zh_clean": zc, "en": "", "ents": ents,
            "prompt": glossary.build_prompt(zc, ents, target_lang=lname),
            "index_prompt": fmt_index(zc, lang_names[lg][0], ents),
        })

    with open(work_dir / "dpo_prompts.jsonl", "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"[DPO-Gen] Running v22_18b_sft 6x on {len(tasks)} prompts (en={len(en_pool)}, cls={len(cls_unseen)}, ml={len(ml_pool)})...", flush=True)
    tok = AutoTokenizer.from_pretrained(sft_dir, trust_remote_code=True)
    rendered = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], add_generation_prompt=True, tokenize=False) for t in tasks]

    t0 = time.time()
    from vllm import LLM, SamplingParams
    llm = LLM(model=sft_dir, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    sp_g = SamplingParams(temperature=0.0, max_tokens=700)
    sp_s = SamplingParams(n=5, temperature=0.85, top_p=0.95, max_tokens=700, seed=42)
    out_g = llm.generate(rendered, sp_g, use_tqdm=False)
    out_s = llm.generate(rendered, sp_s, use_tqdm=False)
    cands_all = [[og.outputs[0].text.strip()] + [o.text.strip() for o in os_.outputs] for og, os_ in zip(out_g, out_s)]

    with open(work_dir / "dpo_onpolicy.jsonl", "w", encoding="utf-8") as f:
        for t, cands in zip(tasks, cands_all):
            rec = {k: v for k, v in t.items() if k != "index_prompt"}
            rec["cands"] = cands
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    dt = round(time.time() - t0, 1)
    print(f"[DPO-Gen] Wrote {len(tasks)}x6 on-policy candidates in {dt}s", flush=True)
    VOL.commit()
    return {"prompts": len(tasks), "secs": dt}


@app.function(
    image=IMG_VLLM,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def dpo_gen_index_teacher() -> dict:
    import re
    from transformers import AutoTokenizer

    VOL.reload()
    work_dir = pathlib.Path(VOL_PATH) / "work_p2c"
    tasks = [json.loads(ln) for ln in (work_dir / "dpo_prompts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    THINK_RE = re.compile(r"<think>.*?</think>", re.S)
    def clean_out(text: str) -> str:
        text = THINK_RE.sub("", text)
        if "<think>" in text:
            text = text.split("<think>")[0]
        return text.strip()

    model_id = "IndexTeam/Index-Translate-2B"
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    rendered = []
    for t in tasks:
        try:
            s = tok.apply_chat_template([{"role": "user", "content": t["index_prompt"]}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template([{"role": "user", "content": t["index_prompt"]}], add_generation_prompt=True, tokenize=False)
        rendered.append(s)

    t0 = time.time()
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_id, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=700)
    outs = llm.generate(rendered, sp, use_tqdm=False)

    with open(work_dir / "dpo_index_cands.jsonl", "w", encoding="utf-8") as f:
        for o in outs:
            f.write(json.dumps({"index_out": clean_out(o.outputs[0].text)}, ensure_ascii=False) + "\n")
    dt = round(time.time() - t0, 1)
    print(f"[DPO-Idx] Generated {len(outs)} Index-2B teacher candidates in {dt}s", flush=True)
    VOL.commit()
    return {"rows": len(outs), "secs": dt}


@app.function(
    image=IMG_COMET,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def dpo_score_v22() -> dict:
    from comet import download_model, load_from_checkpoint

    VOL.reload()
    work_dir = pathlib.Path(VOL_PATH) / "work_p2c"
    onp_rows = [json.loads(ln) for ln in (work_dir / "dpo_onpolicy.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx_rows = [json.loads(ln) for ln in (work_dir / "dpo_index_cands.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(onp_rows) == len(idx_rows), (len(onp_rows), len(idx_rows))

    def norm_nl(s: str) -> str:
        return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())

    rows = []
    for r, ir in zip(onp_rows, idx_rows):
        rec = dict(r)
        rec["src_cands"] = len(r["cands"])
        rec["cands"] = list(r["cands"]) + [norm_nl(ir["index_out"])]
        rows.append(rec)

    t0 = time.time()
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

    with open(work_dir / "dpo_scored.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dt = round(time.time() - t0, 1)
    print(f"[DPO-Score] Scored {len(rows)}x7 candidates in {dt}s", flush=True)
    VOL.commit()
    return {"rows": len(rows), "secs": dt}


@app.function(
    image=IMG_TR,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def dpo_train_v22() -> dict:
    import collections
    import random
    import re
    import shutil
    import torch
    from huggingface_hub import HfApi
    from langdetect import DetectorFactory, detect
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
    sft_dir = str(vol / "models" / "v22_18b_sft")
    final_dir = vol / "models" / "v22_18b_final"
    work_dir = vol / "work_p2c"
    oracle_dir = vol / "data" / "oracle"
    token = os.environ["HF_TOKEN"]

    CJK = re.compile(r"[\u4e00-\u9fff]")
    KANA = re.compile(r"[\u3040-\u30ff]")
    HANGUL = re.compile(r"[\uac00-\ud7af]")
    KANJI_RUN = re.compile(r"[\u4e00-\u9fff]{7,}")
    EN_WORDS = re.compile(r"\b(the|was|were|with|that|which|his|her|had|would|could|from|into)\b")
    QUOTE_SRC = re.compile(r"[“「『\"]")
    QUOTE_OUT = re.compile(r"[“”\"«»「」『』‘’—–]")

    def strict_nl(out: str, n_lines: int) -> bool:
        s = out.strip()
        return bool(s) and ("\n\n" not in s) and (s.count("\n") == n_lines - 1)

    def gloss_ok(ents, out: str) -> bool:
        if not ents:
            return True
        low = out.lower()
        return all(str(en).lower() in low for _, en in ents)

    def ml_valid(lang: str, zh: str, out: str):
        src_lines = [x for x in zh.split("\n") if x.strip()]
        lines = [x for x in out.split("\n") if x.strip()]
        if len(lines) != len(src_lines):
            return False, False, False
        cjk_ok, lang_ok = True, True
        if lang == "ja":
            lang_ok = bool(KANA.search(out)) and not any(len(x) >= 8 and not KANA.search(x) for x in lines)
            cjk_ok = not KANJI_RUN.search(out)
        elif lang == "ko":
            lang_ok = bool(HANGUL.search(out))
            cjk_ok = not CJK.search(out)
        else:
            try:
                lang_ok = (detect(out) == lang)
            except Exception:
                lang_ok = False
            cjk_ok = not CJK.search(out)
            if EN_WORDS.search(out):
                lang_ok = False
        words = out.split()
        grams = (
            collections.Counter(tuple(words[i:i + 6]) for i in range(max(0, len(words) - 5)))
            if lang not in ("ja", "ko")
            else collections.Counter(out[i:i + 16] for i in range(max(0, len(out) - 16)))
        )
        rep_ok = not (grams and max(grams.values()) >= 3)
        q_ok = not (QUOTE_SRC.search(zh) and not QUOTE_OUT.search(out))
        return (lang_ok and cjk_ok and rep_ok and q_ok), cjk_ok, lang_ok

    rows = [json.loads(ln) for ln in (work_dir / "dpo_scored.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs = []
    stats = collections.Counter()
    for r in rows:
        kind = r["kind"]
        src_cands = int(r.get("src_cands", 6))
        n_lines = len([x for x in r["zh"].split("\n") if x.strip()])
        ents = r.get("ents", [])
        evaluated = []
        for idx, (c, sc) in enumerate(zip(r["cands"], r["scores"])):
            if not c.strip():
                continue
            if kind in ("en", "classical"):
                cn = perturb.smart_quotes(c.strip())
                nl_ok = strict_nl(cn, n_lines)
                st_ok = nl_ok and windows.valid(r["zh"], n_lines, cn)
                cjk_ok = not CJK.search(cn)
                g_ok = gloss_ok(ents, cn)
                evaluated.append((st_ok and cjk_ok and g_ok, cjk_ok, g_ok, nl_ok, st_ok, sc, cn, idx))
            else:
                cs = c.strip()
                nl_ok = strict_nl(cs, n_lines)
                ml_ok, cjk_ok, lang_ok = ml_valid(r["lang"], r["zh"], cs)
                st_ok = ml_ok and nl_ok
                evaluated.append((st_ok, cjk_ok, lang_ok, nl_ok, st_ok, sc, cs, idx))

        good = [x for x in evaluated if x[0]]
        if not good:
            stats[f"{kind}_no_valid"] += 1
            continue
        chosen = max(good, key=lambda x: x[5])
        bad_pool = [x for x in evaluated if x[7] < src_cands and x[6] != chosen[6]]
        if not bad_pool:
            stats[f"{kind}_no_bad"] += 1
            continue
        rejected = min(bad_pool, key=lambda x: (int(x[1]), int(x[2]), int(x[3]), int(x[4]), x[5]))
        gap = chosen[5] - rejected[5]
        min_gap = 0.015 if kind == "en" else 0.025
        if rejected[0] and gap < min_gap:
            stats[f"{kind}_small_gap"] += 1
            continue
        stats[f"{kind}_kept"] += 1
        if chosen[7] >= src_cands:
            stats[f"{kind}_chosen_index2b"] += 1
        if not rejected[1]:
            stats["rej_cjk"] += 1
        if not rejected[2]:
            stats["rej_gloss_or_lang"] += 1
        if not rejected[3]:
            stats["rej_nl"] += 1
        if not rejected[4]:
            stats["rej_struct"] += 1
        pairs.append({"kind": kind, "prompt": r["prompt"], "chosen": chosen[6], "rejected": rejected[6], "gap": round(gap, 4)})

    print(f"[DPO-v22] Pairs built: {len(pairs)} | stats={dict(stats)}", flush=True)
    assert len(pairs) >= 1000, f"Too few DPO pairs: {len(pairs)}"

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

    enc = [(encode(x["prompt"], x["chosen"]), encode(x["prompt"], x["rejected"])) for x in pairs]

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
            seqs = [seq for c, r in batch for seq in (c, r)]
            lp, _ = seq_logps(seqs)
            ref.append(lp.float().view(len(batch), 2).cpu())
            if s % 1024 == 0:
                print(f"[DPO-Ref] {s}/{len(enc)} ({time.time()-t_ref:.0f}s)", flush=True)
    ref = torch.cat(ref, dim=0)
    print(f"[DPO-Ref] Done {len(enc)} pairs in {time.time()-t_ref:.0f}s", flush=True)

    rng = random.Random(202626)
    order = rng.sample(range(len(enc)), len(enc))
    batch_pairs = 4
    accum_batches = 4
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
        total_pairs_step = sum(len(mb) for mb in mbs)
        acc = {"loss": 0.0, "margin": 0.0, "win": 0}
        for mb in mbs:
            seqs = [seq for idx in mb for seq in enc[idx]]
            lp, lens = seq_logps(seqs)
            lp_c, lp_r = lp[0::2], lp[1::2]
            ref_b = ref[mb].cuda()
            lens_c = torch.tensor(lens[0::2], device=lp.device, dtype=torch.float32).clamp(min=1.0)
            logits = beta * ((lp_c - ref_b[:, 0]) - (lp_r - ref_b[:, 1]))
            per_pair_loss = -torch.nn.functional.logsigmoid(logits) + nll_w * (-lp_c / lens_c)
            loss = per_pair_loss.sum() / total_pairs_step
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
                f"[DPO-v22] step {step+1}/{n_steps} loss={acc['loss']:.3f} margin={acc['margin']:.2f} "
                f"win={acc['win']}/{total_pairs_step} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    merged = model.merge_and_unload()
    merged.config.use_cache = True
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))
    for fn in ("chat_template.jinja", "generation_config.json"):
        src = pathlib.Path(sft_dir) / fn
        if src.exists():
            shutil.copy2(src, final_dir / fn)

    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(final_dir),
        repo_id=TEACHER_REPO,
        repo_type="model",
        commit_message=f"feishengmt v2.2-1.8B (Oracle-Ensemble SFT + {len(pairs)} multi-teacher DPO pairs)",
    )
    summary = {
        "base": "hsilvosa/feishengmt",
        "oracle_stats": json.loads((oracle_dir / "oracle_stats.json").read_text(encoding="utf-8")),
        "sft_counts": json.loads((work_dir / "sft_counts.json").read_text(encoding="utf-8")),
        "dpo_pairs": len(pairs),
        "dpo_steps": n_steps,
        "dpo_stats": dict(stats),
        "train_secs": round(time.time() - t0, 1),
    }
    stats_p = work_dir / "phase2c_v22_stats.json"
    stats_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(stats_p),
        path_in_repo="results/phase2c_v22_stats.json",
        repo_id=WORK_REPO,
        repo_type="dataset",
    )
    print(f"[DPO-v22] Uploaded final v2.2-1.8B to {TEACHER_REPO} (use_cache={merged.config.use_cache})", flush=True)
    VOL.commit()
    return summary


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


@app.local_entrypoint()
def main():
    t0 = time.time()
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    st = check_state.remote()
    if not st["has_oracle_idx"]:
        print("[Local] oracle_gen_index2b:", oracle_gen_index2b.remote(), flush=True)
    if not st["has_oracle_qe"]:
        print("[Local] oracle_score_qe:", oracle_score_qe.remote(), flush=True)
    if not st["has_oracle_built"]:
        oracle_stats = oracle_select.remote()
        print("[Local] oracle_select:", oracle_stats, flush=True)

    if not st["has_sft"]:
        print("[Local] sft_v22:", sft_v22.remote(), flush=True)
    if not st["has_dpo_onpolicy"]:
        print("[Local] dpo_gen_onpolicy:", dpo_gen_onpolicy.remote(), flush=True)
    if not st["has_dpo_index"]:
        print("[Local] dpo_gen_index_teacher:", dpo_gen_index_teacher.remote(), flush=True)
    if not st["has_dpo_scored"]:
        print("[Local] dpo_score_v22:", dpo_score_v22.remote(), flush=True)

    if not st["has_dpo_final"]:
        stats = dpo_train_v22.remote()
        print("[Local] dpo_train_v22:", stats, flush=True)
        (results_dir / "phase2c_v22_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    eval_work_dir = f"{VOL_PATH}/work_p2c_eval"
    if not st["has_eval_raw"]:
        print("[Local] eval_generate:", eval_generate.remote(f"{VOL_PATH}/models/v22_18b_final", "v22_18b_gloss", eval_work_dir, 32), flush=True)

    eval_out = eval_comet.remote(eval_work_dir)
    eval_out["elapsed_secs"] = round(time.time() - t0, 1)
    out_p = results_dir / "phase2c_v22_18b_eval.json"
    out_p.write_text(json.dumps(eval_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Local] Saved {out_p} in {eval_out['elapsed_secs']}s", flush=True)
