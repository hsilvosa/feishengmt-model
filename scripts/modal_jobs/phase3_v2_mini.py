"""Modal Phase 3 ($0 HF spend): Prune, White-Box Logit KD, Tri-Teacher DPO & Eval for feishengmt-v2-mini (1.18B).

Architecture target: 24L / H=2048 / I=4608 / 16-4 GQA / V=120818 (1,178.7M params, -34.2% vs 1.8B).
Stages (all checkpointed idempotently on persistent Volume /vol):
1. prune_v2_mini      : Greedy iterative CE-loss layer pruning (32->24) + activation-weighted SwiGLU pruning (6144->4608)
2. kd_v2_mini         : Full-vocab white-box Logit KD (T=1.5) from v2.2-1.8B + oracle multilang / time-unit / term boosts
3. dpo_gen_v22_teacher: 1x greedy candidates from v2.2-1.8B on cached 5,800 dpo_prompts.jsonl
4. dpo_gen_mini_onpolicy: 6x on-policy candidates from v2_mini_kd on 5,800 prompts
5. dpo_score_mini     : COMET (EN) + COMET-QE (Classical/ML) across all 8 cands (6 on-policy + v2.2-1.8B + Index-2B)
6. dpo_train_mini     : Weighted strict Tri-Teacher LoRA DPO (1.5x ML) -> merge -> upload hsilvosa/feishengmt-v2-mini
7. eval_generate + eval_comet : Exact 6-benchmark evaluation saved locally to results/phase3_v2_mini_eval.json

Usage:
  C:\\Users\\Usuario\\miniconda3\\python.exe -m modal run scripts/modal_jobs/phase3_v2_mini.py
"""
import json
import os
import pathlib
import sys
import time

import modal

WORK_REPO = "hsilvosa/feishengmt-v2-work"
MINI_REPO = "hsilvosa/feishengmt-v2-mini"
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


app = modal.App("feishengmt-v2-phase3-mini")
VOL = modal.Volume.from_name("feishengmt-v2-vol", create_if_missing=True)
HF_SECRET = _load_hf_token_secret()

# Keep image definitions byte-for-byte identical to phase2c_oracle_v22.py for 100% cache reuse.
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
    timeout=300,
)
def check_state() -> dict:
    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    for req in (
        vol / "models" / "v22_18b_final" / "model.safetensors",
        vol / "data" / "oracle" / "multilang_oracle.jsonl",
        vol / "data" / "oracle" / "classical_oracle.jsonl",
        vol / "work_p2c" / "dpo_prompts.jsonl",
        vol / "work_p2c" / "dpo_index_cands.jsonl",
        vol / "eval" / "eval_holdout.jsonl",
        vol / "repo" / "webnovel_mt",
        vol / "scripts" / "eval_suite_v2.py",
    ):
        assert req.exists(), f"Missing prerequisite on /vol: {req}"

    state = {
        "has_pruned": (vol / "models" / "v2_mini_init" / "model.safetensors").exists(),
        "has_kd": (vol / "models" / "v2_mini_kd" / "model.safetensors").exists(),
        "has_dpo_v22": (vol / "work_p3" / "dpo_v22_cands.jsonl").exists(),
        "has_dpo_onpolicy": (vol / "work_p3" / "dpo_onpolicy.jsonl").exists(),
        "has_dpo_scored": (vol / "work_p3" / "dpo_scored.jsonl").exists(),
        "has_dpo_final": (vol / "models" / "v2_mini_final" / "model.safetensors").exists(),
        "has_eval_raw": (vol / "work_p3_eval" / "comet_payload.json").exists(),
        "has_eval_done": (vol / "work_p3_eval" / "out.json").exists(),
    }
    print("[State-P3]", state, flush=True)
    return state


@app.function(
    image=IMG_TR,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1200,
)
def prune_v2_mini(target_layers: int = 24, target_intermediate: int = 4608) -> dict:
    import re
    import shutil
    import torch
    import torch.nn as nn
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    VOL.reload()
    sys.path.insert(0, f"{VOL_PATH}/repo")
    from webnovel_mt import glossary

    vol = pathlib.Path(VOL_PATH)
    data_dir = vol / "data"
    eval_dir = vol / "eval"
    teacher_dir = vol / "models" / "v22_18b_final"
    out_dir = vol / "models" / "v2_mini_init"
    work_dir = vol / "work_p3"
    work_dir.mkdir(parents=True, exist_ok=True)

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

    # Balanced leak-free calibration set (64 EN + 32 CLS + 32 ML = 128)
    LANG_NAMES = {
        "fr": ("法语", "French"), "pt": ("葡萄牙语", "Portuguese"), "es": ("西班牙语", "Spanish"),
        "id": ("印尼语", "Indonesian"), "ja": ("日语", "Japanese"), "ko": ("韩语", "Korean"),
    }
    pool_rows = [json.loads(ln) for ln in (data_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    en_cal = []
    for r in pool_rows[5000:]:
        zc = r.get("zh_clean", r["zh"])
        if leaks(zc):
            continue
        ents = glossary.entries_for(zc)
        en_cal.append((glossary.build_prompt(r["zh"], ents), r["en"].strip()))
        if len(en_cal) >= 64:
            break

    cls_rows = [json.loads(ln) for ln in (data_dir / "oracle" / "classical_oracle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cls_cal = []
    for r in cls_rows:
        if leaks(r["zh"]) or leaks(r["zh_clean"]):
            continue
        ents = [tuple(x) for x in r.get("ents", [])]
        cls_cal.append((glossary.build_prompt(r["zh"], ents), r["en"].strip()))
        if len(cls_cal) >= 32:
            break

    ml_rows = [json.loads(ln) for ln in (data_dir / "oracle" / "multilang_oracle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ml_by_lg = {}
    for r in ml_rows:
        if leaks(r["zh"]):
            continue
        lg = r["lang"]
        if len(ml_by_lg.get(lg, [])) < 6:
            lname = LANG_NAMES[lg][0] if r.get("lang_name_kind", "zh") == "zh" else LANG_NAMES[lg][1]
            ml_by_lg.setdefault(lg, []).append((glossary.build_prompt(r["zh"], [], target_lang=lname), r["target"].strip()))
    ml_cal = [x for lg in sorted(ml_by_lg) for x in ml_by_lg[lg]][:32]

    # Balanced order so first 48 are 24 EN + 12 CLS + 12 ML
    cal_48 = en_cal[:24] + cls_cal[:12] + ml_cal[:12]
    cal_128 = cal_48 + en_cal[24:] + cls_cal[12:] + ml_cal[12:]
    print(f"[Prune] Calibration windows: cal_48={len(cal_48)}, cal_128={len(cal_128)}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(teacher_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(teacher_dir), dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="sdpa", use_kernels=False,
    ).eval()
    model.config.use_cache = False
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    def tok_cal(pairs):
        out = []
        for p, a in pairs:
            pi = tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False),
                     add_special_tokens=False)["input_ids"]
            ai = tok(a, add_special_tokens=False)["input_ids"] + [eos]
            ids = (pi + ai)[:512]
            lab = ([-100] * len(pi) + ai)[:512]
            if any(x != -100 for x in lab[1:]):
                out.append((ids, lab))
        return out

    def make_cal_batches(items, bs=16):
        batches = []
        for s in range(0, len(items), bs):
            b = items[s:s + bs]
            L = max(len(i) for i, _ in b)
            ids = torch.full((len(b), L), pad, dtype=torch.long)
            lab = torch.full((len(b), L), -100, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for k, (i, l) in enumerate(b):
                ids[k, :len(i)] = torch.tensor(i, dtype=torch.long)
                lab[k, :len(l)] = torch.tensor(l, dtype=torch.long)
                att[k, :len(i)] = 1
            batches.append((ids.cuda(), lab.cuda(), att.cuda()))
        return batches

    batches_48 = make_cal_batches(tok_cal(cal_48), bs=16)
    batches_128 = make_cal_batches(tok_cal(cal_128), bs=16)

    def eval_ce(batches):
        tot_loss, tot_tok = 0.0, 0
        with torch.no_grad():
            for ids, lab, att in batches:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hid = model.model(input_ids=ids, attention_mask=att).last_hidden_state
                m = lab[:, 1:] != -100
                h, y = hid[:, :-1][m], lab[:, 1:][m]
                logits = model.lm_head(h).float()
                tot_loss += float(torch.nn.functional.cross_entropy(logits, y, reduction="sum").item())
                tot_tok += int(y.numel())
        return tot_loss / max(1, tot_tok)

    orig_layers = list(model.model.layers)
    active_orig_idx = list(range(len(orig_layers)))
    protected = {0, 1, 30, 31}

    t0 = time.time()
    base_ce = eval_ce(batches_48)
    print(f"[Prune] Baseline 32L cal_48 CE={base_ce:.4f}", flush=True)

    dropped_history = []
    n_drop = len(orig_layers) - target_layers
    for rnd in range(n_drop):
        cur_layers = list(model.model.layers)
        best_pos, best_ce = None, float("inf")
        for pos in range(len(cur_layers)):
            if active_orig_idx[pos] in protected:
                continue
            sub = [cur_layers[j] for j in range(len(cur_layers)) if j != pos]
            for new_i, lyr in enumerate(sub):
                if hasattr(lyr.self_attn, "layer_idx"):
                    lyr.self_attn.layer_idx = new_i
            model.model.layers = nn.ModuleList(sub)
            ce = eval_ce(batches_48)
            if ce < best_ce:
                best_ce = ce
                best_pos = pos
        dropped_orig = active_orig_idx.pop(best_pos)
        new_layers = [cur_layers[j] for j in range(len(cur_layers)) if j != best_pos]
        for new_i, lyr in enumerate(new_layers):
            if hasattr(lyr.self_attn, "layer_idx"):
                lyr.self_attn.layer_idx = new_i
        model.model.layers = nn.ModuleList(new_layers)
        dropped_history.append({"round": rnd + 1, "dropped_layer": dropped_orig, "ce_48": round(best_ce, 5)})
        print(f"[Prune] Round {rnd+1}/{n_drop}: dropped layer {dropped_orig:2d} -> cal_48 CE={best_ce:.5f}", flush=True)

    kept_layers = list(active_orig_idx)
    print(f"[Prune] Kept {len(kept_layers)} layers: {kept_layers} ({time.time()-t0:.1f}s)", flush=True)

    # Stage 2: Activation-weighted SwiGLU MLP channel pruning (6144 -> 4608)
    act_sums = [torch.zeros(6144, dtype=torch.float64, device="cuda") for _ in range(len(kept_layers))]
    tok_count = 0
    handles = []

    def make_hook(idx):
        def hook(_mod, inp):
            x = inp[0].detach().abs().float()
            act_sums[idx] += x.reshape(-1, x.shape[-1]).sum(dim=0, dtype=torch.float64)
        return hook

    for i, lyr in enumerate(model.model.layers):
        handles.append(lyr.mlp.down_proj.register_forward_pre_hook(make_hook(i)))

    with torch.no_grad():
        for ids, _lab, att in batches_128:
            tok_count += int(ids.numel())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model.model(input_ids=ids, attention_mask=att)

    for h in handles:
        h.remove()

    keep_indices = []
    for i, lyr in enumerate(model.model.layers):
        act_mean = (act_sums[i] / max(1, tok_count)).float()
        w_norm = lyr.mlp.down_proj.weight.detach().float().norm(dim=0)
        imp = act_mean * w_norm
        kidx = imp.topk(target_intermediate).indices.sort().values.cpu()
        keep_indices.append(kidx)

    # Stage 3: Build clean 266-tensor bf16 state dict and save /vol/models/v2_mini_init
    sd = model.state_dict()
    new_sd = {
        "model.embed_tokens.weight": sd["model.embed_tokens.weight"].detach().to(torch.bfloat16).cpu().contiguous(),
        "model.norm.weight": sd["model.norm.weight"].detach().to(torch.bfloat16).cpu().contiguous(),
    }
    for i in range(len(kept_layers)):
        kidx = keep_indices[i]
        pref = f"model.layers.{i}"
        for tail in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.query_layernorm.weight",
            "self_attn.key_layernorm.weight",
        ):
            k = f"{pref}.{tail}"
            new_sd[k] = sd[k].detach().to(torch.bfloat16).cpu().contiguous()
        new_sd[f"{pref}.mlp.gate_proj.weight"] = sd[f"{pref}.mlp.gate_proj.weight"].detach().cpu()[kidx, :].to(torch.bfloat16).contiguous()
        new_sd[f"{pref}.mlp.up_proj.weight"] = sd[f"{pref}.mlp.up_proj.weight"].detach().cpu()[kidx, :].to(torch.bfloat16).contiguous()
        new_sd[f"{pref}.mlp.down_proj.weight"] = sd[f"{pref}.mlp.down_proj.weight"].detach().cpu()[:, kidx].to(torch.bfloat16).contiguous()

    assert len(new_sd) == 2 + 24 * 11, f"Unexpected tensor count: {len(new_sd)}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(new_sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})

    cfg = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    cfg["num_hidden_layers"] = target_layers
    cfg["intermediate_size"] = target_intermediate
    cfg["use_cache"] = True
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"):
        src = teacher_dir / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)

    del model, sd, new_sd
    torch.cuda.empty_cache()

    # Smoke verification: reload clean pruned checkpoint and run 1 greedy generation
    smoke = AutoModelForCausalLM.from_pretrained(
        str(out_dir), dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="sdpa", use_kernels=False,
    ).eval()
    n_params = sum(p.numel() for p in smoke.parameters())
    assert smoke.config.num_hidden_layers == target_layers
    assert smoke.config.intermediate_size == target_intermediate
    assert 1170e6 <= n_params <= 1190e6, f"Unexpected param count: {n_params}"

    sample_p = tok.apply_chat_template(
        [{"role": "user", "content": "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n萧炎深吸一口气。"}],
        add_generation_prompt=True, tokenize=False,
    )
    enc_s = tok([sample_p], return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        gen_s = smoke.generate(**enc_s, max_new_tokens=24, do_sample=False)
    smoke_txt = tok.decode(gen_s[0, enc_s["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"[Prune] Smoke OK | params={n_params/1e6:.2f}M | L={target_layers} I={target_intermediate} | out={smoke_txt!r}", flush=True)

    report = {
        "baseline_32L_ce48": round(base_ce, 5),
        "target_layers": target_layers,
        "target_intermediate": target_intermediate,
        "params_M": round(n_params / 1e6, 2),
        "kept_layers": kept_layers,
        "dropped_history": dropped_history,
        "smoke_out": smoke_txt,
        "secs": round(time.time() - t0, 1),
    }
    (work_dir / "prune_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    VOL.commit()
    return report


@app.function(
    image=IMG_TR,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=4500,
)
def kd_v2_mini() -> dict:
    import math
    import random
    import re
    import shutil
    import pyarrow as pa
    import torch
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
    teacher_dir = vol / "models" / "v22_18b_final"
    init_dir = vol / "models" / "v2_mini_init"
    out_dir = vol / "models" / "v2_mini_kd"
    work_dir = vol / "work_p3"
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202631)

    def norm(s: str) -> str:
        return re.sub(r"\s+", "", s)

    def norm_nl(s: str) -> str:
        return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())

    def para_count(s: str) -> int:
        return len([x for x in s.splitlines() if x.strip()])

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

    rows_kd = []  # (prompt, target, alpha)
    counts = {}

    def add_en_row(zh, zh_clean, en, alpha, novel="", dropout=0.45, override_prob=0.12, distractor_prob=0.15, preset="core", force_ents=None):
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
        rows_kd.append((content, target, float(alpha)))
        return True

    # 1) 100% scale_train (alpha=0.75)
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
            if add_en_row(r["zh"], r["zh_clean"], tgt, alpha=0.75, novel=r.get("novel", ""), dropout=0.45, override_prob=0.12, distractor_prob=0.15):
                n_scale += 1
    counts["scale_train_gold"] = n_scale

    # 2) Arrow sentences (4000 + boost, alpha=0.75)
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
        if add_en_row(r["zh"], r["zh"], r["en"], alpha=0.75, dropout=0.45, override_prob=0.0, distractor_prob=0.10):
            n_sent += 1
    counts["sentences_gold"] = n_sent

    # 3) Targeted term_distill boosts
    TIME_KWS = ("时辰", "一炷香", "盏茶", "刻钟", "半柱香", "一弹指")
    SPARSE = ("前辈", "晚辈", "道友", "师叔", "元婴", "化神", "金丹", "筑基",
              "炼气", "合体", "渡劫", "大乘", "灵石", "储物袋", "秘境", "洞府", "宗门", "真元", "灵力", "神识")
    td_rows = [json.loads(ln) for ln in (data_dir / "distilled" / "term_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    td_preset, td_time, td_sparse = [], [], []
    for r in td_rows:
        if leaks(r["zh_clean"]):
            continue
        tgt = norm_nl(r["en"])
        if not tgt or para_count(r["zh"]) != para_count(tgt):
            continue
        r = dict(r, en=tgt)
        if r.get("preset", "core") != "core":
            td_preset.append(r)
        elif any(k in r["zh_clean"] for k in TIME_KWS):
            td_time.append(r)
        elif any(k in r["zh_clean"] for k in SPARSE):
            td_sparse.append(r)

    n_preset = 0
    for _ in range(2):
        for r in td_preset:
            if add_en_row(r["zh"], r["zh_clean"], r["en"], alpha=0.50, dropout=0.0, force_ents=r.get("ents", [])):
                n_preset += 1

    n_time = 0
    for r in (td_time * 3)[:2400]:
        if add_en_row(r["zh"], r["zh_clean"], r["en"], alpha=0.50, dropout=0.20, force_ents=r.get("ents", [])):
            n_time += 1

    rng.shuffle(td_sparse)
    n_sparse = 0
    for r in td_sparse[:1500]:
        if add_en_row(r["zh"], r["zh_clean"], r["en"], alpha=0.65, dropout=0.50, force_ents=r.get("ents", [])):
            n_sparse += 1
    counts["term_preset_2x"] = n_preset
    counts["term_time_3x"] = n_time
    counts["term_sparse_core"] = n_sparse

    # 4) Classical Oracle (6,000, alpha=0.75)
    cls_rows = [json.loads(ln) for ln in (data_dir / "oracle" / "classical_oracle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_cls = 0
    for r in cls_rows:
        if leaks(r["zh"]) or leaks(r["zh_clean"]):
            continue
        tgt = norm_nl(r["en"])
        if not tgt or para_count(r["zh"]) != para_count(tgt):
            continue
        if add_en_row(r["zh"], r["zh_clean"], tgt, alpha=0.75, dropout=0.50, force_ents=r.get("ents", [])):
            n_cls += 1
    counts["classical_oracle"] = n_cls

    # 5) Multilang Oracle (2.0x = 24,000, alpha=0.15)
    ml_rows = [json.loads(ln) for ln in (data_dir / "oracle" / "multilang_oracle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_ml = 0
    for _ in range(2):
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
            rows_kd.append((content, tgt, 0.15))
            n_ml += 1
    counts["multilang_oracle_2x"] = n_ml
    print(f"[KD-Mini] Dataset breakdown: {counts} | TOTAL={len(rows_kd)}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(init_dir), trust_remote_code=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        str(teacher_dir), dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="sdpa", use_kernels=False,
    ).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.config.use_cache = False

    student = AutoModelForCausalLM.from_pretrained(
        str(init_dir), dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="sdpa", use_kernels=False,
    ).train()
    for p in student.parameters():
        p.requires_grad = True
    student.config.use_cache = False

    eos = student.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    t_tok = time.time()
    enc = []
    for s in range(0, len(rows_kd), 4096):
        chunk = rows_kd[s:s + 4096]
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False) for p, _, _ in chunk]
        p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
        a_ids = tok([a for _, a, _ in chunk], add_special_tokens=False)["input_ids"]
        for pi, ai, (_, _, al) in zip(p_ids, a_ids, chunk):
            ai = ai + [eos]
            ids = (pi + ai)[:2048]
            lab = ([-100] * len(pi) + ai)[:2048]
            enc.append((ids, lab, al))
    del rows_kd
    print(f"[KD-Mini] Tokenized {len(enc)} rows in {time.time()-t_tok:.1f}s | mean={sum(len(x[0]) for x in enc)/len(enc):.0f} | tot={sum(len(x[0]) for x in enc)/1e6:.2f}M", flush=True)

    def make_batches(tok_budget=8192):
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

    all_mb = make_batches(8192)
    accum = 4
    n_steps = max(1, len(all_mb) // accum)
    print(f"[KD-Mini] micro-batches={len(all_mb)}, accum={accum}, optimizer steps={n_steps}", flush=True)

    params = list(student.parameters())
    opt = torch.optim.AdamW(params, lr=6e-5, weight_decay=0.01, fused=True)
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: ((s + 1) / warm) if s < warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warm) / max(1, n_steps - warm))))),
    )

    def collate(b):
        L = max(len(enc[j][0]) for j in b)
        ids = torch.full((len(b), L), pad, dtype=torch.long)
        lab = torch.full((len(b), L), -100, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        als = torch.empty(len(b), dtype=torch.float32)
        for k, j in enumerate(b):
            i, l, al = enc[j]
            ids[k, :len(i)] = torch.tensor(i, dtype=torch.long)
            lab[k, :len(l)] = torch.tensor(l, dtype=torch.long)
            att[k, :len(i)] = 1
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
        ce_tok = torch.nn.functional.cross_entropy(z_s, y, reduction="none")
        return (a_tok * kl_tok + (1.0 - a_tok) * ce_tok).sum()

    def kd_loss_sum(ids, lab, att, als):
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
        return tot

    grad_ckpt_enabled = False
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
                    ids, lab, att, als = collate(mb)
                    loss = kd_loss_sum(ids, lab, att, als) / max(1, n_lab)
                    loss.backward()
                    tot += loss.item()
                    step_tok += int(att.sum())
                break
            except torch.cuda.OutOfMemoryError:
                if grad_ckpt_enabled:
                    raise
                print("[KD-Mini] OOM -> enabling student gradient checkpointing and retrying step", flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                student.gradient_checkpointing_enable()
                student.enable_input_require_grads()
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
                f"[KD-Mini] step {step+1}/{n_steps} loss={tot:.3f} lr={sched.get_last_lr()[0]:.2e} "
                f"real={real_tok/el:.0f} tok/s peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB elapsed={el:.0f}s ETA={eta:.0f}s",
                flush=True,
            )

    student.config.use_cache = True
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    for fn in ("chat_template.jinja", "generation_config.json"):
        src = init_dir / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)

    dt = round(time.time() - t0, 1)
    (work_dir / "kd_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(f"[KD-Mini] Saved {out_dir} (use_cache={student.config.use_cache}) in {dt}s", flush=True)
    VOL.commit()
    return {"counts": counts, "secs": dt}


@app.function(
    image=IMG_VLLM,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1200,
)
def dpo_gen_v22_teacher() -> dict:
    from transformers import AutoTokenizer

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    teacher_dir = str(vol / "models" / "v22_18b_final")
    prompts_p = vol / "work_p2c" / "dpo_prompts.jsonl"
    work_dir = vol / "work_p3"
    work_dir.mkdir(parents=True, exist_ok=True)

    tasks = [json.loads(ln) for ln in prompts_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tok = AutoTokenizer.from_pretrained(teacher_dir, trust_remote_code=True)
    rendered = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], add_generation_prompt=True, tokenize=False) for t in tasks]

    t0 = time.time()
    from vllm import LLM, SamplingParams
    llm = LLM(model=teacher_dir, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=700)
    outs = llm.generate(rendered, sp, use_tqdm=False)

    with open(work_dir / "dpo_v22_cands.jsonl", "w", encoding="utf-8") as f:
        for o in outs:
            f.write(json.dumps({"v22_out": o.outputs[0].text.strip()}, ensure_ascii=False) + "\n")
    dt = round(time.time() - t0, 1)
    print(f"[DPO-v22-Teacher] Generated {len(outs)} greedy cands in {dt}s", flush=True)
    VOL.commit()
    return {"rows": len(outs), "secs": dt}


@app.function(
    image=IMG_VLLM,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def dpo_gen_mini_onpolicy() -> dict:
    from transformers import AutoTokenizer

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    kd_dir = str(vol / "models" / "v2_mini_kd")
    prompts_p = vol / "work_p2c" / "dpo_prompts.jsonl"
    work_dir = vol / "work_p3"
    work_dir.mkdir(parents=True, exist_ok=True)

    tasks = [json.loads(ln) for ln in prompts_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tok = AutoTokenizer.from_pretrained(kd_dir, trust_remote_code=True)
    rendered = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], add_generation_prompt=True, tokenize=False) for t in tasks]

    t0 = time.time()
    from vllm import LLM, SamplingParams
    llm = LLM(model=kd_dir, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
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
    print(f"[DPO-Mini-OnPolicy] Generated {len(tasks)}x6 cands in {dt}s", flush=True)
    VOL.commit()
    return {"prompts": len(tasks), "secs": dt}


@app.function(
    image=IMG_COMET,
    gpu="H100",
    memory=32768,
    volumes={VOL_PATH: VOL},
    secrets=[HF_SECRET],
    timeout=1800,
)
def dpo_score_mini() -> dict:
    from comet import download_model, load_from_checkpoint

    VOL.reload()
    vol = pathlib.Path(VOL_PATH)
    work_dir = vol / "work_p3"
    onp_rows = [json.loads(ln) for ln in (work_dir / "dpo_onpolicy.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    v22_rows = [json.loads(ln) for ln in (work_dir / "dpo_v22_cands.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx_rows = [json.loads(ln) for ln in (vol / "work_p2c" / "dpo_index_cands.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(onp_rows) == len(v22_rows) == len(idx_rows), (len(onp_rows), len(v22_rows), len(idx_rows))

    def norm_nl(s: str) -> str:
        return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())

    rows = []
    for r, vr, ir in zip(onp_rows, v22_rows, idx_rows):
        rec = dict(r)
        rec["src_cands"] = len(r["cands"])
        rec["cands"] = list(r["cands"]) + [norm_nl(vr["v22_out"]), norm_nl(ir["index_out"])]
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
    print(f"[DPO-Score-Mini] Scored {len(rows)}x8 candidates in {dt}s", flush=True)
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
def dpo_train_mini() -> dict:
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
    kd_dir = str(vol / "models" / "v2_mini_kd")
    final_dir = vol / "models" / "v2_mini_final"
    work_dir = vol / "work_p3"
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
        if chosen[7] < src_cands:
            stats[f"{kind}_chosen_onpolicy"] += 1
        elif chosen[7] == src_cands:
            stats[f"{kind}_chosen_v22"] += 1
        else:
            stats[f"{kind}_chosen_index2b"] += 1
        if not rejected[1]:
            stats["rej_cjk"] += 1
        if not rejected[2]:
            stats["rej_gloss_or_lang"] += 1
        if not rejected[3]:
            stats["rej_nl"] += 1
        if not rejected[4]:
            stats["rej_struct"] += 1
        pairs.append({
            "kind": kind,
            "weight": 1.5 if kind == "multilang" else 1.0,
            "prompt": r["prompt"],
            "chosen": chosen[6],
            "rejected": rejected[6],
        })

    print(f"[DPO-Mini] Pairs built: {len(pairs)} | stats={dict(stats)}", flush=True)
    assert len(pairs) >= 1000, f"Too few DPO pairs: {len(pairs)}"

    tok = AutoTokenizer.from_pretrained(kd_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        kd_dir, dtype=torch.bfloat16, device_map={"": 0},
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
    weights = [x["weight"] for x in pairs]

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
                print(f"[DPO-Ref-Mini] {s}/{len(enc)} ({time.time()-t_ref:.0f}s)", flush=True)
    ref = torch.cat(ref, dim=0)
    print(f"[DPO-Ref-Mini] Done {len(enc)} pairs in {time.time()-t_ref:.0f}s", flush=True)

    rng = random.Random(202632)
    order = rng.sample(range(len(enc)), len(enc))
    batch_pairs = 4
    accum_batches = 4
    pair_batches = [order[i:i + batch_pairs] for i in range(0, len(order), batch_pairs)]
    n_steps = max(1, len(pair_batches) // accum_batches)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=8e-6, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, int(0.1 * n_steps))) * max(0.0, 1.0 - s / n_steps),
    )

    model.train()
    t0 = time.time()
    beta, nll_w = 0.1, 0.2
    for step in range(n_steps):
        mbs = pair_batches[step * accum_batches:(step + 1) * accum_batches]
        total_w_step = sum(weights[idx] for mb in mbs for idx in mb)
        total_pairs_step = sum(len(mb) for mb in mbs)
        acc = {"loss": 0.0, "margin": 0.0, "win": 0}
        for mb in mbs:
            seqs = [seq for idx in mb for seq in enc[idx]]
            lp, lens = seq_logps(seqs)
            lp_c, lp_r = lp[0::2], lp[1::2]
            ref_b = ref[mb].cuda()
            w_b = torch.tensor([weights[idx] for idx in mb], device=lp.device, dtype=torch.float32)
            lens_c = torch.tensor(lens[0::2], device=lp.device, dtype=torch.float32).clamp(min=1.0)
            logits = beta * ((lp_c - ref_b[:, 0]) - (lp_r - ref_b[:, 1]))
            per_pair_loss = -torch.nn.functional.logsigmoid(logits) + nll_w * (-lp_c / lens_c)
            loss = (per_pair_loss * w_b).sum() / total_w_step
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
                f"[DPO-Mini] step {step+1}/{n_steps} loss={acc['loss']:.3f} margin={acc['margin']:.2f} "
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
        src = pathlib.Path(kd_dir) / fn
        if src.exists():
            shutil.copy2(src, final_dir / fn)

    api = HfApi(token=token)
    api.create_repo(MINI_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(final_dir),
        repo_id=MINI_REPO,
        repo_type="model",
        commit_message=f"feishengmt v2-mini 1.18B (24L/I=4608 pruned + white-box KD + {len(pairs)} tri-teacher DPO pairs)",
    )
    summary = {
        "prune_report": json.loads((work_dir / "prune_report.json").read_text(encoding="utf-8")),
        "kd_counts": json.loads((work_dir / "kd_counts.json").read_text(encoding="utf-8")),
        "dpo_pairs": len(pairs),
        "dpo_steps": n_steps,
        "dpo_stats": dict(stats),
        "train_secs": round(time.time() - t0, 1),
    }
    stats_p = work_dir / "phase3_v2_mini_stats.json"
    stats_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(stats_p),
        path_in_repo="results/phase3_v2_mini_stats.json",
        repo_id=WORK_REPO,
        repo_type="dataset",
    )
    print(f"[DPO-Mini] Uploaded final v2-mini to {MINI_REPO} (use_cache={merged.config.use_cache})", flush=True)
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
    if not st["has_pruned"]:
        print("[Local] prune_v2_mini:", prune_v2_mini.remote(), flush=True)
    if not st["has_kd"]:
        print("[Local] kd_v2_mini:", kd_v2_mini.remote(), flush=True)
    if not st["has_dpo_v22"]:
        print("[Local] dpo_gen_v22_teacher:", dpo_gen_v22_teacher.remote(), flush=True)
    if not st["has_dpo_onpolicy"]:
        print("[Local] dpo_gen_mini_onpolicy:", dpo_gen_mini_onpolicy.remote(), flush=True)
    if not st["has_dpo_scored"]:
        print("[Local] dpo_score_mini:", dpo_score_mini.remote(), flush=True)
    if not st["has_dpo_final"]:
        stats = dpo_train_mini.remote()
        print("[Local] dpo_train_mini:", stats, flush=True)
        (results_dir / "phase3_v2_mini_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    eval_work_dir = f"{VOL_PATH}/work_p3_eval"
    if not st["has_eval_raw"]:
        print("[Local] eval_generate:", eval_generate.remote(f"{VOL_PATH}/models/v2_mini_final", "v2_mini_gloss", eval_work_dir, 32), flush=True)

    eval_out = eval_comet.remote(eval_work_dir)
    eval_out["elapsed_secs"] = round(time.time() - t0, 1)
    out_p = results_dir / "phase3_v2_mini_eval.json"
    out_p.write_text(json.dumps(eval_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Local] Saved {out_p} in {eval_out['elapsed_secs']}s", flush=True)
