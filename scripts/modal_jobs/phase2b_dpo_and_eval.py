"""Modal Stage A ($0 HF spend): Finish v2.1-1.8B strict multi-objective DPO + full 6-benchmark eval on H100.

Usage:
  C:\\Users\\Usuario\\miniconda3\\python.exe -m modal run scripts/modal_jobs/phase2b_dpo_and_eval.py
"""
import json
import os
import pathlib
import sys
import tarfile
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


app = modal.App("feishengmt-v2-stage-a")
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


@app.function(
    image=IMG_TR,
    cpu=4,
    memory=16384,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=900,
)
def sync_assets(force_model: bool = False) -> dict:
    import shutil
    from huggingface_hub import hf_hub_download, snapshot_download

    VOL.reload()
    token = os.environ["HF_TOKEN"]
    vol = pathlib.Path(VOL_PATH)

    repo_dir = vol / "repo"
    if not (repo_dir / "webnovel_mt").exists():
        repo_tar = hf_hub_download(WORK_REPO, "code/repo_code.tar.gz", repo_type="dataset", token=token)
        with tarfile.open(repo_tar, "r:gz") as tf:
            tf.extractall(repo_dir)
    print(f"[Sync] repo ready at {repo_dir}", flush=True)

    data_dir = vol / "data"
    if not (data_dir / "pool.jsonl").exists():
        data_tar = hf_hub_download(WORK_REPO, "data/v2_base_data.tar.gz", repo_type="dataset", token=token)
        with tarfile.open(data_tar, "r:gz") as tf:
            tf.extractall(data_dir)
    print(f"[Sync] base data ready at {data_dir}", flush=True)

    dist_dir = data_dir / "distilled"
    dist_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("classical_distill.jsonl", "term_distill.jsonl", "multilang_distill_qe85.jsonl"):
        dst = dist_dir / fn
        if not dst.exists():
            p = hf_hub_download(WORK_REPO, f"data/distilled/{fn}", repo_type="dataset", token=token)
            shutil.copy2(p, dst)

    eval_dir = vol / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for fn in (
        "eval_holdout.jsonl",
        "eval_bwbtest.jsonl",
        "eval_own.jsonl",
        "ood_sample.json",
        "term_eval_v2.json",
        "multilang_prompts.json",
    ):
        dst = eval_dir / fn
        if not dst.exists():
            p = hf_hub_download(WORK_REPO, f"eval/{fn}", repo_type="dataset", token=token)
            shutil.copy2(p, dst)

    scripts_dir = vol / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    es_p = hf_hub_download(WORK_REPO, "scripts/eval_suite_v2.py", repo_type="dataset", token=token)
    shutil.copy2(es_p, scripts_dir / "eval_suite_v2.py")

    sft_dir = vol / "models" / "v21_18b_sft"
    if force_model or not (sft_dir / "model.safetensors").exists():
        snapshot_download(TEACHER_REPO, local_dir=str(sft_dir), token=token)

    cfg = json.loads((sft_dir / "config.json").read_text(encoding="utf-8"))
    for req in ("config.json", "model.safetensors", "tokenizer.json", "chat_template.jinja", "generation_config.json"):
        assert (sft_dir / req).exists(), f"Missing {req} in {sft_dir}"
    print(f"[Sync] SFT model verified at {sft_dir} | use_cache={cfg.get('use_cache')} L={cfg.get('num_hidden_layers')} I={cfg.get('intermediate_size')}", flush=True)

    VOL.commit()
    return {
        "use_cache": cfg.get("use_cache"),
        "layers": cfg.get("num_hidden_layers"),
        "intermediate": cfg.get("intermediate_size"),
        "has_cands": (vol / "work_p2b" / "dpo_cands.jsonl").exists(),
        "has_scored": (vol / "work_p2b" / "dpo_scored.jsonl").exists(),
    }


@app.function(
    image=IMG_VLLM,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def dpo_generate() -> dict:
    import random
    import re
    import traceback
    from opencc import OpenCC
    from transformers import AutoTokenizer

    VOL.reload()
    sys.path.insert(0, f"{VOL_PATH}/repo")
    from webnovel_mt import glossary

    vol = pathlib.Path(VOL_PATH)
    data_dir = vol / "data"
    eval_dir = vol / "eval"
    sft_dir = str(vol / "models" / "v21_18b_sft")
    out_dir = vol / "work_p2b"
    out_dir.mkdir(parents=True, exist_ok=True)

    cc_t2s = OpenCC("t2s")
    rng = random.Random(202622)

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
    en_pool = pool_rows[:2400]
    ml_pool = pool_rows[2400:3600]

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
        if len(cls_unseen) >= 1200:
            break

    multi_gloss = {lg: glossary.load_multilang_glossary(lg) for lg in ("fr", "pt", "es", "id", "ja", "ko")}
    lang_names = {
        "fr": ("法语", "French"),
        "pt": ("葡萄牙语", "Portuguese"),
        "es": ("西班牙语", "Spanish"),
        "id": ("印尼语", "Indonesian"),
        "ja": ("日语", "Japanese"),
        "ko": ("韩语", "Korean"),
    }

    tasks = []
    for r in en_pool:
        zc = r.get("zh_clean", r["zh"])
        extra_raw = novel_gloss.get(r.get("novel", ""), {})
        extra = {k: v for k, v in extra_raw.items() if k in zc and v.lower() in r["en"].lower()}
        ents = glossary.entries_for(zc, extra=extra or None)
        tasks.append({"kind": "en", "zh": r["zh"], "zh_clean": zc, "en": r["en"], "ents": ents, "prompt": glossary.build_prompt(r["zh"], ents)})

    for idx, r in enumerate(cls_unseen):
        zc = r["zh_clean"]
        ents = glossary.entries_for(zc) if (idx % 10 < 7) else []
        prompt = glossary.build_prompt(r["zh"], ents) if ents else glossary.PLAIN.format(src=r["zh"])
        tasks.append({"kind": "classical", "zh": r["zh"], "zh_clean": zc, "en": "", "ents": ents, "prompt": prompt})

    langs = ("fr", "pt", "es", "id", "ja", "ko")
    for idx, r in enumerate(ml_pool):
        lg = langs[idx % 6]
        zc = r.get("zh_clean", r["zh"])
        lname = lang_names[lg][0] if ((idx // 6) % 2 == 0) else lang_names[lg][1]
        use_mg = (idx % 2 == 0)
        ents = glossary.entries_for(zc, glossary=multi_gloss[lg]) if use_mg else []
        tasks.append({
            "kind": "multilang",
            "lang": lg,
            "zh": zc,
            "zh_clean": zc,
            "en": "",
            "ents": ents,
            "prompt": glossary.build_prompt(zc, ents, target_lang=lname),
        })

    print(f"[DPO-Gen] Prepared {len(tasks)} prompts (en={len(en_pool)}, cls={len(cls_unseen)}, ml={len(ml_pool)})", flush=True)
    tok = AutoTokenizer.from_pretrained(sft_dir, trust_remote_code=True)
    rendered = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], add_generation_prompt=True, tokenize=False) for t in tasks]

    t0 = time.time()
    try:
        from vllm import LLM, SamplingParams
        llm = LLM(model=sft_dir, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
        sp_g = SamplingParams(temperature=0.0, max_tokens=700)
        sp_s = SamplingParams(n=7, temperature=0.85, top_p=0.95, max_tokens=700, seed=42)
        out_g = llm.generate(rendered, sp_g, use_tqdm=False)
        out_s = llm.generate(rendered, sp_s, use_tqdm=False)
        cands_all = [[og.outputs[0].text.strip()] + [o.text.strip() for o in os_.outputs] for og, os_ in zip(out_g, out_s)]
        print(f"[DPO-Gen] vLLM generated 8x candidates for {len(tasks)} prompts in {time.time()-t0:.1f}s", flush=True)
    except Exception:
        print(f"[DPO-Gen] vLLM failed, falling back to HF batched generate:\n{traceback.format_exc()}", flush=True)
        import torch
        from transformers import AutoModelForCausalLM
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        lm = AutoModelForCausalLM.from_pretrained(sft_dir, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True, attn_implementation="sdpa").eval()
        cands_map = {}
        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            enc = tok([rendered[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            L = enc["input_ids"].shape[1]
            mn = min(700, int(L * 1.7) + 40)
            with torch.no_grad():
                g = lm.generate(**enc, max_new_tokens=mn, do_sample=False)
                s = lm.generate(**enc, max_new_tokens=mn, do_sample=True, temperature=0.85, top_p=0.95, num_return_sequences=7)
            gs = [tok.decode(x[L:], skip_special_tokens=True).strip() for x in g]
            ss = [tok.decode(x[L:], skip_special_tokens=True).strip() for x in s]
            for k, i in enumerate(idx):
                cands_map[i] = [gs[k]] + ss[k * 7:(k + 1) * 7]
        cands_all = [cands_map[i] for i in range(len(tasks))]

    cands_p = out_dir / "dpo_cands.jsonl"
    with open(cands_p, "w", encoding="utf-8") as f:
        for t, cands in zip(tasks, cands_all):
            rec = dict(t)
            rec["cands"] = cands
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    dt = round(time.time() - t0, 1)
    print(f"[DPO-Gen] Wrote {len(tasks)}x8 candidates to {cands_p} in {dt}s", flush=True)
    VOL.commit()
    return {"prompts": len(tasks), "en": len(en_pool), "cls": len(cls_unseen), "ml": len(ml_pool), "secs": dt}


@app.function(
    image=IMG_COMET,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1200,
)
def dpo_score() -> dict:
    from comet import download_model, load_from_checkpoint

    VOL.reload()
    out_dir = pathlib.Path(VOL_PATH) / "work_p2b"
    rows = [json.loads(ln) for ln in (out_dir / "dpo_cands.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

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

    scored_p = out_dir / "dpo_scored.jsonl"
    with open(scored_p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dt = round(time.time() - t0, 1)
    print(f"[DPO-Score] Scored {len(rows)}x8 candidates in {dt}s", flush=True)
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
def dpo_train() -> dict:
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
    sft_dir = str(vol / "models" / "v21_18b_sft")
    final_dir = vol / "models" / "v21_18b_final"
    work_dir = vol / "work_p2b"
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
        cjk_ok = True
        lang_ok = True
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
        n_lines = len([x for x in r["zh"].split("\n") if x.strip()])
        ents = r.get("ents", [])
        evaluated = []
        for c, sc in zip(r["cands"], r["scores"]):
            if not c.strip():
                continue
            if kind in ("en", "classical"):
                cn = perturb.smart_quotes(c.strip())
                nl_ok = strict_nl(cn, n_lines)
                st_ok = nl_ok and windows.valid(r["zh"], n_lines, cn)
                cjk_ok = not CJK.search(cn)
                g_ok = gloss_ok(ents, cn)
                evaluated.append((st_ok and cjk_ok and g_ok, cjk_ok, g_ok, nl_ok, st_ok, sc, cn))
            else:
                cs = c.strip()
                nl_ok = strict_nl(cs, n_lines)
                ml_ok, cjk_ok, lang_ok = ml_valid(r["lang"], r["zh"], cs)
                st_ok = ml_ok and nl_ok
                evaluated.append((st_ok, cjk_ok, lang_ok, nl_ok, st_ok, sc, cs))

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
        if not rejected[1]:
            stats["rej_cjk"] += 1
        if not rejected[2]:
            stats["rej_gloss_or_lang"] += 1
        if not rejected[3]:
            stats["rej_nl"] += 1
        if not rejected[4]:
            stats["rej_struct"] += 1
        pairs.append({"kind": kind, "prompt": r["prompt"], "chosen": chosen[6], "rejected": rejected[6], "gap": round(gap, 4)})

    print(f"[DPO-Train] Pairs built: {len(pairs)} | stats={dict(stats)}", flush=True)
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

    rng = random.Random(202623)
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
                f"[DPO] step {step+1}/{n_steps} loss={acc['loss']:.3f} margin={acc['margin']:.2f} "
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
        commit_message=f"feishengmt v2.1-1.8B final (Hy-MT2/v1.2 LoRA-64 SFT + {len(pairs)} strict multi-obj DPO pairs)",
    )
    summary = {
        "base": "hsilvosa/feishengmt",
        "sft_source": "hf_checkpoint_2026-12-05T23:34:07Z",
        "dpo_pairs": len(pairs),
        "dpo_steps": n_steps,
        "dpo_stats": dict(stats),
        "train_secs": round(time.time() - t0, 1),
    }
    stats_p = work_dir / "phase2b_v21_stats.json"
    stats_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(stats_p),
        path_in_repo="results/phase2b_v21_stats.json",
        repo_id=WORK_REPO,
        repo_type="dataset",
    )
    print(f"[DPO] Uploaded final v2.1-1.8B to {TEACHER_REPO} (use_cache={merged.config.use_cache})", flush=True)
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
    # Import without triggering HF main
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

    sync_res = sync_assets.remote()
    print("[Local] sync_assets:", sync_res, flush=True)

    if not sync_res.get("has_cands"):
        gen_res = dpo_generate.remote()
        print("[Local] dpo_generate:", gen_res, flush=True)
    else:
        print("[Local] Reusing cached /vol/work_p2b/dpo_cands.jsonl", flush=True)

    if not sync_res.get("has_scored"):
        score_res = dpo_score.remote()
        print("[Local] dpo_score:", score_res, flush=True)
    else:
        print("[Local] Reusing cached /vol/work_p2b/dpo_scored.jsonl", flush=True)

    dpo_stats = dpo_train.remote()
    print("[Local] dpo_train:", dpo_stats, flush=True)
    (results_dir / "phase2b_v21_stats.json").write_text(json.dumps(dpo_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    eval_work_dir = f"{VOL_PATH}/work_p2b_eval"
    eg_res = eval_generate.remote(f"{VOL_PATH}/models/v21_18b_final", "v21_18b_gloss", eval_work_dir, 32)
    print("[Local] eval_generate:", eg_res, flush=True)

    eval_out = eval_comet.remote(eval_work_dir)
    eval_out["elapsed_secs"] = round(time.time() - t0, 1)
    out_p = results_dir / "phase2b_v21_18b_eval.json"
    out_p.write_text(json.dumps(eval_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Local] Saved {out_p} in {eval_out['elapsed_secs']}s", flush=True)
