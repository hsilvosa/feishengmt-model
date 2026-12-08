"""Unified HF Jobs benchmark runner for feishengmt v2 optimization phases.

Downloads repo_code.tar.gz and eval/* from WORK_REPO, runs generation + structural/chrF/BLEU/
TermEval-v2/multilang/speed checks in /tmp/venv_tr (transformers>=5.6), then scores COMET and
COMET-QE in /tmp/venv_comet (transformers<5), and uploads JSON report to WORK_REPO at OUT_PATH.
"""
import json
import os
import pathlib
import subprocess
import tarfile
import time

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

WORK = pathlib.Path("/tmp/work")
WORK.mkdir(parents=True, exist_ok=True)
WORK_REPO = os.environ["WORK_REPO"]
TOKEN = os.environ["HF_TOKEN"]
OUT_PATH = os.environ.get("OUT_PATH", "results/phase0_baseline.json")

GEN_SCRIPT = r'''
import collections, json, os, pathlib, re, time, traceback
import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from webnovel_mt import glossary, perturb, windows

assert torch.cuda.is_available(), "CUDA GPU is NOT available inside HF Job container!"
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} ({props.total_memory / 1e9:.1f} GB)", flush=True)

WORK = pathlib.Path("/tmp/work")
CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
LANG_NAMES = {
    "fr": ("法语", "French"),
    "pt": ("葡萄牙语", "Portuguese"),
    "es": ("西班牙语", "Spanish"),
    "id": ("印尼语", "Indonesian"),
    "ja": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
}
STOP_WORDS = {
    "fr": (" le ", " la ", " les ", " de ", " un ", " une ", " et ", " est ", " pas ", " il ", " elle "),
    "pt": (" o ", " a ", " os ", " as ", " de ", " não ", " que ", " um ", " uma ", " para ", " com "),
    "es": (" el ", " la ", " los ", " las ", " de ", " que ", " un ", " una ", " no ", " y ", " en "),
    "id": (" yang ", " dan ", " di ", " tidak ", " ini ", " itu ", " dengan ", " untuk ", " dia "),
}

def check_lang(lang, out):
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

def runaway(hyp, ref):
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

def load_jsonl(p):
    return [json.loads(ln) for ln in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]

def clean_out(text):
    text = THINK_RE.sub("", text)
    if "<think>" in text:
        text = text.split("<think>")[0]
    return text.strip()

def fmt_prompt(mode, src, ents=None, target_lang_zh="英语", target_lang_en="English"):
    if mode == "index":
        p = f"请将以下文本翻译为{target_lang_zh}，直接输出翻译结果，不要进行任何解释。\n\n{src}"
        if ents:
            p = "参考下面的翻译：\n" + "\n".join(f"{zh} 翻译成 {en}" for zh, en in ents) + "\n" + p
        return p
    if mode == "plain_en":
        p = f"Translate the following Chinese text into {target_lang_en}. Output only the translation with no explanation:\n\n{src}"
        if ents:
            p = "Reference translations:\n" + "\n".join(f"{zh} -> {en}" for zh, en in ents) + "\n\n" + p
        return p
    if mode == "plain":
        return glossary.PLAIN.format(src=src)
    return glossary.build_prompt(src, ents or [], target_lang=target_lang_en)

eval_dir = WORK / "eval"
holdout = load_jsonl(eval_dir / "eval_holdout.jsonl")
bwbtest = load_jsonl(eval_dir / "eval_bwbtest.jsonl")
own = load_jsonl(eval_dir / "eval_own.jsonl")
ood = json.loads((eval_dir / "ood_sample.json").read_text(encoding="utf-8"))
tv2_items = json.loads((eval_dir / "term_eval_v2.json").read_text(encoding="utf-8"))["items"]
ml_prompts = json.loads((eval_dir / "multilang_prompts.json").read_text(encoding="utf-8"))

models = json.loads(os.environ["EVAL_MODELS"])
summary = {"gpu": props.name, "vram_gb": round(props.total_memory / 1e9, 1), "models": {}}
comet_payload = {"models": {}}

for spec in models:
    name = spec["name"]
    mode = spec.get("mode", "gloss")
    think = spec.get("think", None)
    default_batch = int(spec.get("batch", 24))
    model_path = spec.get("resolved_repo") or spec["repo"]
    adapter_path = spec.get("resolved_adapter") or spec.get("adapter")
    print(f"\n================ EVAL MODEL: {name} ({model_path}, mode={mode}, batch={default_batch}) ================", flush=True)
    lm = None
    try:
        t_load = time.time()
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        try:
            lm = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map={"": 0},
                trust_remote_code=True, attn_implementation="sdpa",
            )
        except ValueError:
            lm = AutoModelForImageTextToText.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map={"": 0},
                trust_remote_code=True, attn_implementation="sdpa",
            )
        if adapter_path:
            lm = PeftModel.from_pretrained(lm, adapter_path).merge_and_unload()
        lm.eval()
        n_params = sum(p.numel() for p in lm.parameters())
        cfg = lm.config
        tcfg = getattr(cfg, "text_config", cfg)
        n_layers = getattr(tcfg, "num_hidden_layers", None)
        h_size = getattr(tcfg, "hidden_size", None)
        i_size = getattr(tcfg, "intermediate_size", None)
        v_size = getattr(tcfg, "vocab_size", None)
        print(f"Loaded in {time.time() - t_load:.1f}s | params={n_params/1e6:.1f}M | L={n_layers} H={h_size} I={i_size} V={v_size}", flush=True)

        def render_chat(prompt_text):
            kw = dict(add_generation_prompt=True, tokenize=False)
            if think is False:
                kw["enable_thinking"] = False
            try:
                return tok.apply_chat_template([{"role": "user", "content": prompt_text}], **kw)
            except TypeError:
                kw.pop("enable_thinking", None)
                return tok.apply_chat_template([{"role": "user", "content": prompt_text}], **kw)

        def run_batch(prompts, batch=default_batch, count_tokens=False):
            out = {}
            gen_tok = 0
            order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
            t0 = time.time()
            for b in range(0, len(order), batch):
                idx = order[b:b + batch]
                texts = [render_chat(prompts[i]) for i in idx]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
                L = enc["input_ids"].shape[1]
                max_new = min(1400, int(L * 1.7) + 40)
                with torch.no_grad():
                    gen = lm.generate(**enc, max_new_tokens=max_new, do_sample=False)
                for k, i in enumerate(idx):
                    g = gen[k, L:]
                    if count_tokens:
                        eos_pos = (g == tok.eos_token_id).nonzero(as_tuple=False)
                        gen_tok += int(eos_pos[0].item() + 1) if len(eos_pos) else len(g)
                    out[i] = clean_out(tok.decode(g, skip_special_tokens=True))
            dt = time.time() - t0
            res = [out[i] for i in range(len(prompts))]
            return (res, gen_tok, dt) if count_tokens else res

        def build_prompts(rows):
            if mode == "gloss":
                return [glossary.build_prompt(r["zh"], glossary.entries_for(r.get("zh_clean", r["zh"]))) for r in rows]
            return [fmt_prompt(mode, r["zh"]) for r in rows]

        # 1. Speed benchmark (first 20 holdout windows at b=1 and b=min(8, default_batch))
        sp_prompts = build_prompts(holdout[:20])
        _ = run_batch(sp_prompts[:2], batch=1)
        torch.cuda.synchronize()
        _, tok_b1, dt_b1 = run_batch(sp_prompts, batch=1, count_tokens=True)
        torch.cuda.synchronize()
        b_sp = min(8, default_batch)
        _, tok_b8, dt_b8 = run_batch(sp_prompts, batch=b_sp, count_tokens=True)
        speed = {
            "b1_tok_s": round(tok_b1 / max(dt_b1, 1e-6), 1),
            f"b{b_sp}_tok_s": round(tok_b8 / max(dt_b8, 1e-6), 1),
            "b1_s_per_win": round(dt_b1 / 20.0, 3),
        }
        print(f"Speed: b=1 {speed['b1_tok_s']} tok/s ({speed['b1_s_per_win']}s/win) | b={b_sp} {speed[f'b{b_sp}_tok_s']} tok/s", flush=True)

        # 2. Main 3 sets
        hyps_hold = run_batch(build_prompts(holdout), batch=default_batch)
        hyps_bwb = run_batch(build_prompts(bwbtest), batch=default_batch)
        hyps_own = run_batch(build_prompts(own), batch=default_batch)

        # 3. OOD classical Traditional
        def ood_runner(ps):
            if mode in ("index", "plain_en"):
                # Replace Hy-MT2 PLAIN prefix if translate_documents_windows emitted plain prompts
                rewritten = []
                for p in ps:
                    src = p.split("\n\n", 1)[1] if "\n\n" in p else p
                    rewritten.append(fmt_prompt(mode, src))
                return run_batch(rewritten, batch=default_batch)
            return run_batch(ps, batch=default_batch)

        hyps_ood = windows.translate_documents_windows(
            [r["zh"] for r in ood],
            ood_runner,
            use_glossary=(mode == "gloss"),
        )

        # 4. TermEval v2
        tv2_modes = ("plain", "v2_core", "v2_extra")
        tv2_hyps = {}
        for tm in tv2_modes:
            ps = []
            for it in tv2_items:
                z = it["zh"]
                if tm == "plain":
                    ps.append(fmt_prompt(mode if mode in ("index", "plain_en") else "plain", z))
                elif tm == "v2_core":
                    ents = glossary.entries_for(z)
                    ps.append(fmt_prompt(mode if mode in ("index", "plain_en") else "gloss", z, ents=ents))
                else:
                    ents = glossary.entries_for(z, extra=it.get("extra_glossary"))
                    ps.append(fmt_prompt(mode if mode in ("index", "plain_en") else "gloss", z, ents=ents))
            tv2_hyps[tm] = run_batch(ps, batch=max(default_batch, 16))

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

        # 5. Multilang (60 prompts)
        ml_ps = []
        for x in ml_prompts:
            if mode in ("index", "plain_en"):
                zh_n, en_n = LANG_NAMES[x["lang"]]
                ml_ps.append(fmt_prompt(mode, x["zh"], target_lang_zh=zh_n, target_lang_en=en_n))
            else:
                ml_ps.append(x["prompt"])
        ml_hyps = run_batch(ml_ps, batch=default_batch)
        ml_summary = {}
        ml_ok_tot = 0
        for lg in ("fr", "pt", "es", "id", "ja", "ko"):
            sub = [(x["kind"], o) for x, o in zip(ml_prompts, ml_hyps) if x["lang"] == lg]
            ok_zh = sum(check_lang(lg, o) for k, o in sub if k == "zh")
            ok_en = sum(check_lang(lg, o) for k, o in sub if k == "en")
            ml_ok_tot += ok_zh + ok_en
            ml_summary[lg] = {"zh": f"{ok_zh}/5", "en": f"{ok_en}/5", "pct": round(10 * (ok_zh + ok_en), 1)}
        ml_summary["total_pct"] = round(100 * ml_ok_tot / max(1, len(ml_prompts)), 1)

        summary["models"][name] = {
            "params_M": round(n_params / 1e6, 2),
            "arch": {"layers": n_layers, "hidden": h_size, "intermediate": i_size, "vocab": v_size},
            "speed": speed,
            "holdout": score_windows(holdout, hyps_hold),
            "bwbtest": score_windows(bwbtest, hyps_bwb),
            "own": score_windows(own, hyps_own),
            "ood": score_ood(ood, hyps_ood),
            "termeval_v2": tv2_report,
            "multilang": ml_summary,
        }
        comet_payload["models"][name] = {
            "holdout": hyps_hold,
            "bwbtest": hyps_bwb,
            "own": hyps_own,
            "ood": hyps_ood,
            "multilang": ml_hyps,
        }
    except Exception:
        err = traceback.format_exc()
        print(f"ERROR evaluating {name}:\n{err}", flush=True)
        summary["models"][name] = {"error": err}
    finally:
        if lm is not None:
            del lm
        torch.cuda.empty_cache()

(WORK / "summary_nocomets.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
(WORK / "comet_payload.json").write_text(json.dumps(comet_payload, ensure_ascii=False), encoding="utf-8")
print("Generation pass finished cleanly.", flush=True)
'''

COMET_SCRIPT = r'''
import json, pathlib, statistics
from comet import download_model, load_from_checkpoint

WORK = pathlib.Path("/tmp/work")
eval_dir = WORK / "eval"
def load_jsonl(p):
    return [json.loads(ln) for ln in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]

holdout = load_jsonl(eval_dir / "eval_holdout.jsonl")
bwbtest = load_jsonl(eval_dir / "eval_bwbtest.jsonl")
own = load_jsonl(eval_dir / "eval_own.jsonl")
ood = json.loads((eval_dir / "ood_sample.json").read_text(encoding="utf-8"))
ml_prompts = json.loads((eval_dir / "multilang_prompts.json").read_text(encoding="utf-8"))

summary = json.loads((WORK / "summary_nocomets.json").read_text(encoding="utf-8"))
payload = json.loads((WORK / "comet_payload.json").read_text(encoding="utf-8"))

if payload["models"]:
    ref_model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    for name, d in payload["models"].items():
        for sname, rows in (("holdout", holdout), ("bwbtest", bwbtest), ("own", own)):
            data = [{"src": r["zh"], "mt": h, "ref": r["en"]} for r, h in zip(rows, d[sname])]
            sc = ref_model.predict(data, batch_size=64, gpus=1, num_workers=0, progress_bar=False).scores
            summary["models"][name][sname]["COMET"] = round(100 * statistics.mean(sc), 2)
    del ref_model

    qe_model = load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))
    for name, d in payload["models"].items():
        ood_data = [{"src": r["zh"], "mt": h} for r, h in zip(ood, d["ood"])]
        ood_sc = qe_model.predict(ood_data, batch_size=64, gpus=1, num_workers=0, progress_bar=False).scores
        summary["models"][name]["ood"]["COMET_QE"] = round(100 * statistics.mean(ood_sc), 2)

        ml_data = [{"src": x["zh"], "mt": h} for x, h in zip(ml_prompts, d["multilang"])]
        ml_sc = qe_model.predict(ml_data, batch_size=64, gpus=1, num_workers=0, progress_bar=False).scores
        summary["models"][name]["multilang"]["COMET_QE"] = round(100 * statistics.mean(ml_sc), 2)
        for lg in ("fr", "pt", "es", "id", "ja", "ko"):
            sub = [s for x, s in zip(ml_prompts, ml_sc) if x["lang"] == lg]
            summary["models"][name]["multilang"][lg]["COMET_QE"] = round(100 * statistics.mean(sub), 2)

(WORK / "out.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("=== COMET SCORING DONE ===", flush=True)
'''


def main():
    t_all = time.time()
    api = HfApi(token=TOKEN)

    repo_tar = hf_hub_download(WORK_REPO, "code/repo_code.tar.gz", repo_type="dataset", token=TOKEN)
    with tarfile.open(repo_tar, "r:gz") as tf:
        tf.extractall(WORK / "repo")

    eval_dir = WORK / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("eval_holdout.jsonl", "eval_bwbtest.jsonl", "eval_own.jsonl",
               "ood_sample.json", "term_eval_v2.json", "multilang_prompts.json"):
        p = hf_hub_download(WORK_REPO, f"eval/{fn}", repo_type="dataset", token=TOKEN)
        (eval_dir / fn).write_bytes(pathlib.Path(p).read_bytes())

    models = json.loads(os.environ["EVAL_MODELS"])
    models_dir = WORK / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for idx, spec in enumerate(models):
        if spec.get("work_repo_tar"):
            tar_p = hf_hub_download(WORK_REPO, spec["work_repo_tar"], repo_type="dataset", token=TOKEN)
            dst = models_dir / f"{idx}_{spec['name']}"
            dst.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_p, "r:gz") as tf:
                tf.extractall(dst)
            subs = [x for x in dst.iterdir() if x.is_dir()]
            if len(subs) == 1 and not (dst / "config.json").exists() and not (dst / "adapter_config.json").exists():
                resolved = str(subs[0])
            else:
                resolved = str(dst)
            if spec.get("is_adapter"):
                spec["resolved_adapter"] = resolved
            else:
                spec["resolved_repo"] = resolved
        elif spec.get("work_repo_dir"):
            dst = models_dir / f"{idx}_{spec['name']}"
            snapshot_download(
                WORK_REPO, repo_type="dataset", token=TOKEN,
                allow_patterns=f"{spec['work_repo_dir'].rstrip('/')}/*",
                local_dir=str(dst),
            )
            resolved = str(dst / spec["work_repo_dir"].rstrip("/"))
            if spec.get("is_adapter"):
                spec["resolved_adapter"] = resolved
            else:
                spec["resolved_repo"] = resolved

    subprocess.run(["uv", "venv", "/tmp/venv_tr"], check=True)
    subprocess.run([
        "uv", "pip", "install", "--python", "/tmp/venv_tr/bin/python",
        "torch", "transformers>=5.6", "peft", "safetensors", "accelerate",
        "sacrebleu", "langdetect", "opencc-python-reimplemented", "huggingface_hub",
    ], check=True)
    subprocess.run([
        "uv", "pip", "install", "--python", "/tmp/venv_tr/bin/python",
        "--no-deps", "-e", str(WORK / "repo"),
    ], check=True)

    (WORK / "run_gen.py").write_text(GEN_SCRIPT, encoding="utf-8")
    (WORK / "run_comet.py").write_text(COMET_SCRIPT, encoding="utf-8")

    # Pre-flight: build and smoke-test /tmp/venv_comet BEFORE spending GPU time on generation!
    subprocess.run(["uv", "venv", "/tmp/venv_comet"], check=True)
    subprocess.run([
        "uv", "pip", "install", "--python", "/tmp/venv_comet/bin/python",
        "unbabel-comet>=2.2", "transformers<5", "setuptools<75", "huggingface_hub",
    ], check=True)
    env_comet = dict(os.environ, PYTHONUNBUFFERED="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    subprocess.run([
        "/tmp/venv_comet/bin/python", "-c",
        "from comet import download_model, load_from_checkpoint; "
        "m = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da')); "
        "print('COMET preflight OK:', m.predict([{'src':'你好','mt':'Hello','ref':'Hello'}], "
        "batch_size=1, gpus=1, num_workers=0, progress_bar=False).scores)",
    ], env=env_comet, check=True)

    env_tr = dict(os.environ, PYTHONUNBUFFERED="1", EVAL_MODELS=json.dumps(models), PYTHONPATH=str(WORK / "repo"))
    subprocess.run(["/tmp/venv_tr/bin/python", str(WORK / "run_gen.py")], env=env_tr, check=True)

    # Save/upload non-COMET results immediately as checkpoint
    api.upload_file(
        path_or_fileobj=str(WORK / "summary_nocomets.json"),
        path_in_repo=OUT_PATH.replace(".json", "_nocomets.json"),
        repo_id=WORK_REPO,
        repo_type="dataset",
    )
    subprocess.run(["/tmp/venv_comet/bin/python", str(WORK / "run_comet.py")], env=env_comet, check=True)

    out_p = WORK / "out.json"
    out = json.loads(out_p.read_text(encoding="utf-8"))
    out["elapsed_secs"] = round(time.time() - t_all, 1)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    api.upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo=OUT_PATH,
        repo_id=WORK_REPO,
        repo_type="dataset",
    )
    print(f"Uploaded results -> {WORK_REPO}/{OUT_PATH} in {out['elapsed_secs']}s", flush=True)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
