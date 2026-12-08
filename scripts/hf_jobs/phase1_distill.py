"""Phase 1 HF Job: Distill Classical, Multilingual, and Terminology datasets using Hy-MT3-30B-A3B (or 7B fallback).

Runs on RTX PRO 6000 (96 GB):
1. Downloads code/repo_code.tar.gz and data/v2_base_data.tar.gz from WORK_REPO.
2. Installs teacher venv (/tmp/venv_vllm or fallback /tmp/venv_tr) and runs Subprocess 1 (prompt prep + teacher generation).
3. After teacher subprocess exits (100% GPU VRAM freed), runs Subprocess 2 (/tmp/venv_tr) for LaBSE filtering,
   strict structural/0-CJK/glossary filtering, uploading data/distilled/* and results/phase1_distill_summary.json.
"""
import os
import pathlib
import subprocess
import sys
import tarfile
import time

from huggingface_hub import hf_hub_download

WORK = pathlib.Path("/tmp/work")
WORK.mkdir(parents=True, exist_ok=True)
WORK_REPO = os.environ["WORK_REPO"]
TOKEN = os.environ["HF_TOKEN"]

GEN_SUBSCRIPT = r'''
import json, os, pathlib, random, time, traceback
from opencc import OpenCC
from transformers import AutoTokenizer
from webnovel_mt import glossary

WORK = pathlib.Path("/tmp/work")
DATA = WORK / "data"
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)

cc = OpenCC("t2s")
rng = random.Random(2026)

# 1. Load & prepare Pool A prompts (classical_src.jsonl, ~15,000 windows)
print("[Prep] Preparing Pool A (classical)...", flush=True)
pool_a = []
with open(DATA / "classical_src.jsonl", encoding="utf-8") as f:
    for ln in f:
        if not ln.strip():
            continue
        r = json.loads(ln)
        zh = r["zh"]
        zc = cc.convert(zh)
        use_gloss = rng.random() < 0.70
        ents = glossary.entries_for(zc) if use_gloss else []
        prompt = glossary.build_prompt(zh, ents) if ents else glossary.PLAIN.format(src=zh)
        pool_a.append({
            "id": r["id"], "novel": r["novel"], "chapter": r["chapter"],
            "zh": zh, "zh_clean": zc, "used_gloss": bool(ents), "ents": ents, "prompt": prompt,
        })

# 2. Load & prepare Pool B prompts (multilang_src.jsonl, 14,400 windows)
print("[Prep] Preparing Pool B (multilang)...", flush=True)
LANG_NAMES = {
    "fr": ("法语", "French"), "pt": ("葡萄牙语", "Portuguese"), "es": ("西班牙语", "Spanish"),
    "id": ("印尼语", "Indonesian"), "ja": ("日语", "Japanese"), "ko": ("韩语", "Korean"),
}
pool_b = []
with open(DATA / "multilang_src.jsonl", encoding="utf-8") as f:
    for idx, ln in enumerate(f):
        if not ln.strip():
            continue
        r = json.loads(ln)
        lg = r["lang"]
        zh_n, en_n = LANG_NAMES[lg]
        kind = "zh" if (idx % 2 == 0) else "en"
        lname = zh_n if kind == "zh" else en_n
        ents = [tuple(x) for x in r.get("ents", [])]
        prompt = glossary.build_prompt(r["zh"], ents, target_lang=lname)
        pool_b.append({
            "id": r["id"], "lang": lg, "novel": r.get("novel", ""), "zh": r["zh"],
            "ents": ents, "lang_name_kind": kind, "prompt": prompt,
        })

# 3. Load & prepare Pool C prompts (term_distill_src.jsonl, 15,000 windows; rebalance presets up to ~3,000 overrides)
print("[Prep] Preparing Pool C (term_distill)...", flush=True)
novel_gloss = json.loads((DATA / "novel_glossaries.json").read_text(encoding="utf-8"))
presets = {name: glossary.load_glossary(name) for name in ("martial", "ri", "pinyin")}
preset_diff_keys = {
    name: {k for k, v in pmap.items() if glossary.GLOSSARY.get(k) != v}
    for name, pmap in presets.items()
}
preset_names = ("martial", "ri", "pinyin")
pool_c = []
override_count = 0
with open(DATA / "term_distill_src.jsonl", encoding="utf-8") as f:
    for ln in f:
        if not ln.strip():
            continue
        r = json.loads(ln)
        zc = r["zh_clean"]
        extra_raw = novel_gloss.get(r.get("novel", ""), {})
        extra = {k: v for k, v in extra_raw.items() if k in zc}
        chosen_preset = "core"
        if override_count < 3000 and rng.random() < 0.50:
            cands = [pn for pn in preset_names if any(k in zc for k in preset_diff_keys[pn])]
            if cands:
                chosen_preset = rng.choice(cands)
                override_count += 1
        gmap = glossary.GLOSSARY if chosen_preset == "core" else presets[chosen_preset]
        ents = glossary.entries_for(zc, extra=extra or None, glossary=gmap)
        prompt = glossary.build_prompt(r["zh"], ents) if ents else glossary.PLAIN.format(src=r["zh"])
        pool_c.append({
            "id": r["id"], "novel": r.get("novel", ""), "chapter": r.get("chapter", ""),
            "zh": r["zh"], "zh_clean": zc, "preset": chosen_preset, "ents": ents, "prompt": prompt,
        })

print(f"[Prep] Counts: Pool A={len(pool_a)}, Pool B={len(pool_b)}, Pool C={len(pool_c)} (overrides={override_count})", flush=True)

# 4. Select best working teacher engine with automatic fallback
teacher_used = None
runner = None

def make_vllm_runner(model_id, dtype):
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    llm = LLM(
        model=model_id, dtype=dtype,
        gpu_memory_utilization=0.88, max_model_len=4096,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=1100)
    def render(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
    # Smoke test 2 prompts
    test_outs = llm.generate([render("将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n你好。")], sp, use_tqdm=False)
    assert test_outs[0].outputs[0].text.strip(), "Empty smoke output"
    def run_chunks(prompts):
        rendered = [render(p) for p in prompts]
        outs = llm.generate(rendered, sp, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outs]
    return run_chunks

def make_hf_runner(model_id):
    import torch
    from transformers import AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="sdpa",
    ).eval()
    def run_chunks(prompts, batch=64):
        out = {}
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": prompts[i]}], add_generation_prompt=True, tokenize=False) for i in idx]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
            L = enc["input_ids"].shape[1]
            max_new = min(1100, int(L * 1.7) + 40)
            with torch.no_grad():
                gen = lm.generate(**enc, max_new_tokens=max_new, do_sample=False)
            for k, i in enumerate(idx):
                out[i] = tok.decode(gen[k, L:], skip_special_tokens=True).strip()
        return [out[i] for i in range(len(prompts))]
    # Smoke test
    assert run_chunks(["将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n你好。"])[0]
    return run_chunks

attempts = [
    ("vllm:tencent/Hy-MT3-30B-A3B-FP8", lambda: make_vllm_runner("tencent/Hy-MT3-30B-A3B-FP8", "auto")),
    ("vllm:tencent/Hy-MT3-30B-A3B", lambda: make_vllm_runner("tencent/Hy-MT3-30B-A3B", "bfloat16")),
    ("vllm:tencent/Hy-MT3-7B", lambda: make_vllm_runner("tencent/Hy-MT3-7B", "bfloat16")),
    ("hf:tencent/Hy-MT3-7B", lambda: make_hf_runner("tencent/Hy-MT3-7B")),
]
for label, loader in attempts:
    try:
        t_l = time.time()
        print(f"[Engine] Trying {label}...", flush=True)
        runner = loader()
        teacher_used = label
        print(f"[Engine] Selected {label} in {time.time() - t_l:.1f}s", flush=True)
        break
    except Exception:
        print(f"[Engine] {label} failed:\n{traceback.format_exc()}", flush=True)

assert runner is not None, "All teacher engines failed!"
(OUT / "engine_meta.json").write_text(json.dumps({"teacher_used": teacher_used}), encoding="utf-8")

def generate_pool(items, out_file, name, chunk_sz=3000):
    t0 = time.time()
    n = len(items)
    with open(out_file, "w", encoding="utf-8") as f:
        for s in range(0, n, chunk_sz):
            sub = items[s:s + chunk_sz]
            outs = runner([x["prompt"] for x in sub])
            for rec, text in zip(sub, outs):
                r = dict(rec)
                r.pop("prompt", None)
                r["raw_out"] = text
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            done = min(s + chunk_sz, n)
            el = time.time() - t0
            eta = (n - done) * el / max(done, 1)
            print(f"[{name}] {done}/{n} generated in {el:.1f}s (ETA {eta:.0f}s)", flush=True)

generate_pool(pool_a, OUT / "raw_a.jsonl", "PoolA_classical")
generate_pool(pool_c, OUT / "raw_c.jsonl", "PoolC_term")
generate_pool(pool_b, OUT / "raw_b.jsonl", "PoolB_multilang")
print("[Engine] All raw generations finished cleanly.", flush=True)
'''

FILTER_SUBSCRIPT = r'''
import collections, json, os, pathlib, re, statistics, time
import torch
from huggingface_hub import HfApi
from langdetect import DetectorFactory, detect, detect_langs
from transformers import AutoModel, AutoTokenizer
from webnovel_mt import perturb, windows

DetectorFactory.seed = 0
WORK = pathlib.Path("/tmp/work")
OUT = WORK / "out"
WORK_REPO = os.environ["WORK_REPO"]
TOKEN = os.environ["HF_TOKEN"]
api = HfApi(token=TOKEN)

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
KANJI_RUN = re.compile(r"[\u4e00-\u9fff]{7,}")
EN_WORDS = re.compile(r"\b(the|was|were|with|that|which|his|her|had|would|could|from|into)\b")
QUOTE_SRC = re.compile(r"[“「『\"]")
QUOTE_OUT = re.compile(r"[“”\"«»「」『』‘’—–]")

def glossary_ok(ents, out):
    if not ents:
        return True
    low = out.lower()
    return all(str(en).lower() in low for _, en in ents)

def load_jsonl(p):
    return [json.loads(ln) for ln in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]

# 1. Filter Pool A (classical)
raw_a = load_jsonl(OUT / "raw_a.jsonl")
kept_a, drop_a = [], collections.Counter()
for r in raw_a:
    zh = r["zh"]
    c_norm = perturb.smart_quotes(r["raw_out"])
    n_lines = len([x for x in zh.split("\n") if x.strip()])
    if not c_norm.strip():
        drop_a["empty"] += 1
        continue
    if CJK.search(c_norm):
        drop_a["cjk"] += 1
        continue
    if not windows.valid(zh, n_lines, c_norm):
        drop_a["structure"] += 1
        continue
    ratio = len(c_norm) / max(1, len(zh))
    if not (0.8 <= ratio <= 9.0):
        drop_a["ratio"] += 1
        continue
    if r["ents"] and not glossary_ok(r["ents"], c_norm):
        drop_a["glossary"] += 1
        continue
    kept_a.append({
        "id": r["id"], "novel": r["novel"], "chapter": r["chapter"],
        "zh": zh, "zh_clean": r["zh_clean"], "en": c_norm, "trad": True,
        "used_gloss": r["used_gloss"], "ents": r["ents"],
    })
pa_path = OUT / "classical_distill.jsonl"
pa_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept_a) + "\n", encoding="utf-8")
api.upload_file(path_or_fileobj=str(pa_path), path_in_repo="data/distilled/classical_distill.jsonl", repo_id=WORK_REPO, repo_type="dataset")
print(f"[Pool A] kept {len(kept_a)}/{len(raw_a)} ({100*len(kept_a)/max(1,len(raw_a)):.1f}%) drops={dict(drop_a)}", flush=True)

# 2. Filter Pool C (term_distill)
raw_c = load_jsonl(OUT / "raw_c.jsonl")
kept_c, drop_c, preset_kept = [], collections.Counter(), collections.Counter()
for r in raw_c:
    zh = r["zh"]
    c_norm = perturb.smart_quotes(r["raw_out"])
    n_lines = len([x for x in zh.split("\n") if x.strip()])
    if not c_norm.strip():
        drop_c["empty"] += 1
        continue
    if CJK.search(c_norm):
        drop_c["cjk"] += 1
        continue
    if not windows.valid(zh, n_lines, c_norm):
        drop_c["structure"] += 1
        continue
    if not glossary_ok(r["ents"], c_norm):
        drop_c["glossary"] += 1
        continue
    preset_kept[r["preset"]] += 1
    kept_c.append({
        "id": r["id"], "novel": r["novel"], "chapter": r["chapter"],
        "zh": zh, "zh_clean": r["zh_clean"], "en": c_norm,
        "preset": r["preset"], "ents": r["ents"],
    })
pc_path = OUT / "term_distill.jsonl"
pc_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept_c) + "\n", encoding="utf-8")
api.upload_file(path_or_fileobj=str(pc_path), path_in_repo="data/distilled/term_distill.jsonl", repo_id=WORK_REPO, repo_type="dataset")
print(f"[Pool C] kept {len(kept_c)}/{len(raw_c)} ({100*len(kept_c)/max(1,len(raw_c)):.1f}%) presets={dict(preset_kept)} drops={dict(drop_c)}", flush=True)

# 3. Filter Pool B (multilang) with LaBSE on GPU
raw_b = load_jsonl(OUT / "raw_b.jsonl")
ltok = AutoTokenizer.from_pretrained("setu4993/LaBSE")
labse = AutoModel.from_pretrained("setu4993/LaBSE", dtype=torch.bfloat16).cuda().eval()

def embed(texts):
    vecs = []
    for i in range(0, len(texts), 256):
        enc = ltok(texts[i:i + 256], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        with torch.no_grad():
            v = torch.nn.functional.normalize(labse(**enc).pooler_output.float(), dim=-1).cpu()
        vecs.append(v)
    return torch.cat(vecs)

print("[Pool B] Computing LaBSE similarities...", flush=True)
zv = embed([r["zh"] for r in raw_b])
ov = embed([r["raw_out"] for r in raw_b])
sims = (zv * ov).sum(-1).tolist()

def repeats(text, lang):
    if lang in ("ja", "ko"):
        grams = collections.Counter(text[i:i + 16] for i in range(max(0, len(text) - 16)))
    else:
        words = text.split()
        grams = collections.Counter(tuple(words[i:i + 6]) for i in range(max(0, len(words) - 6)))
    return bool(grams) and max(grams.values()) >= 3

def line_is_english(line):
    if len(re.sub(r"\W", "", line)) < 25:
        return False
    try:
        return detect_langs(line)[0].lang == "en"
    except Exception:
        return False

def check_ml(lang, zh, out, sim):
    why = []
    src_lines = [x for x in zh.split("\n") if x.strip()]
    lines = [x for x in out.split("\n") if x.strip()]
    if len(lines) != len(src_lines):
        why.append("paragraphs")
    if lang == "ja":
        if not KANA.search(out) or any(len(x) >= 8 and not KANA.search(x) for x in lines):
            why.append("language")
        if KANJI_RUN.search(out):
            why.append("chinese")
    elif lang == "ko":
        if not HANGUL.search(out):
            why.append("language")
        if CJK.search(out):
            why.append("chinese")
    else:
        try:
            if detect(out) != lang:
                why.append("language")
        except Exception:
            why.append("language")
        if CJK.search(out):
            why.append("chinese")
        if EN_WORDS.search(out) or any(line_is_english(x) for x in lines):
            why.append("english")
    if repeats(out, lang):
        why.append("repetition")
    if sim < 0.72:
        why.append("similarity")
    if QUOTE_SRC.search(zh) and not QUOTE_OUT.search(out):
        why.append("quotes")
    return why

kept_b = []
per_lang = collections.defaultdict(list)
drop_b = collections.Counter()
for r, sim in zip(raw_b, sims):
    why = check_ml(r["lang"], r["zh"], r["raw_out"], sim)
    if why:
        drop_b.update(why)
        continue
    rec = {
        "id": r["id"], "lang": r["lang"], "novel": r["novel"],
        "zh": r["zh"], "target": r["raw_out"].strip(),
        "ents": r["ents"], "lang_name_kind": r["lang_name_kind"], "sim": round(float(sim), 3),
    }
    kept_b.append(rec)
    per_lang[r["lang"]].append(float(sim))

pb_path = OUT / "multilang_distill.jsonl"
pb_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept_b) + "\n", encoding="utf-8")
api.upload_file(path_or_fileobj=str(pb_path), path_in_repo="data/distilled/multilang_distill.jsonl", repo_id=WORK_REPO, repo_type="dataset")
ml_stats = {lg: {"kept": len(per_lang[lg]), "mean_sim": round(statistics.mean(per_lang[lg]), 3) if per_lang[lg] else 0.0}
            for lg in ("fr", "pt", "es", "id", "ja", "ko")}
print(f"[Pool B] kept {len(kept_b)}/{len(raw_b)} ({100*len(kept_b)/max(1,len(raw_b)):.1f}%) per_lang={ml_stats} drops={dict(drop_b)}", flush=True)

meta = json.loads((OUT / "engine_meta.json").read_text(encoding="utf-8"))
summary = {
    "teacher_used": meta["teacher_used"],
    "classical": {"total": len(raw_a), "kept": len(kept_a), "yield_pct": round(100 * len(kept_a) / max(1, len(raw_a)), 1), "drops": dict(drop_a)},
    "term_distill": {"total": len(raw_c), "kept": len(kept_c), "yield_pct": round(100 * len(kept_c) / max(1, len(raw_c)), 1), "presets": dict(preset_kept), "drops": dict(drop_c)},
    "multilang": {"total": len(raw_b), "kept": len(kept_b), "yield_pct": round(100 * len(kept_b) / max(1, len(raw_b)), 1), "per_lang": ml_stats, "drops": dict(drop_b)},
    "samples": {
        "classical": kept_a[:2],
        "term_distill": kept_c[:2],
        "multilang": kept_b[:2],
    },
}
sum_p = OUT / "phase1_distill_summary.json"
sum_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
api.upload_file(path_or_fileobj=str(sum_p), path_in_repo="results/phase1_distill_summary.json", repo_id=WORK_REPO, repo_type="dataset")
print("Uploaded summary -> results/phase1_distill_summary.json", flush=True)
'''


def main():
    t0 = time.time()
    repo_tar = hf_hub_download(WORK_REPO, "code/repo_code.tar.gz", repo_type="dataset", token=TOKEN)
    with tarfile.open(repo_tar, "r:gz") as tf:
        tf.extractall(WORK / "repo")

    data_tar = hf_hub_download(WORK_REPO, "data/v2_base_data.tar.gz", repo_type="dataset", token=TOKEN)
    with tarfile.open(data_tar, "r:gz") as tf:
        tf.extractall(WORK / "data")

    (WORK / "run_gen.py").write_text(GEN_SUBSCRIPT, encoding="utf-8")
    (WORK / "run_filter.py").write_text(FILTER_SUBSCRIPT, encoding="utf-8")

    # Setup /tmp/venv_tr cleanly
    subprocess.run(["uv", "venv", "/tmp/venv_tr"], check=True)
    subprocess.run([
        "uv", "pip", "install", "--python", "/tmp/venv_tr/bin/python",
        "torch", "transformers>=5.6", "accelerate", "safetensors",
        "opencc-python-reimplemented", "langdetect", "sacrebleu", "huggingface_hub",
    ], check=True)
    subprocess.run(["uv", "pip", "install", "--python", "/tmp/venv_tr/bin/python", "--no-deps", "-e", str(WORK / "repo")], check=True)

    # Try creating /tmp/venv_vllm with transformers>=5.6; fall back cleanly to /tmp/venv_tr if needed
    gen_py = "/tmp/venv_tr/bin/python"
    vllm_ready = False
    try:
        subprocess.run(["uv", "venv", "/tmp/venv_vllm"], check=True)
        subprocess.run([
            "uv", "pip", "install", "--python", "/tmp/venv_vllm/bin/python",
            "vllm", "transformers>=5.6", "opencc-python-reimplemented", "huggingface_hub",
        ], check=True)
        subprocess.run([
            "uv", "pip", "install", "--python", "/tmp/venv_vllm/bin/python",
            "--no-deps", "-e", str(WORK / "repo"),
        ], check=True)
        vllm_ready = True
        gen_py = "/tmp/venv_vllm/bin/python"
    except Exception as e:
        print(f"vllm+transformers>=5.6 setup skipped ({e}); using /tmp/venv_tr", flush=True)

    env_sub = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=str(WORK / "repo"))
    if vllm_ready:
        rc = subprocess.call([gen_py, str(WORK / "run_gen.py")], env=env_sub)
        if rc != 0:
            print(f"/tmp/venv_vllm run_gen failed (rc={rc}); falling back to /tmp/venv_tr", flush=True)
            subprocess.run(["/tmp/venv_tr/bin/python", str(WORK / "run_gen.py")], env=env_sub, check=True)
    else:
        subprocess.run(["/tmp/venv_tr/bin/python", str(WORK / "run_gen.py")], env=env_sub, check=True)
    subprocess.run(["/tmp/venv_tr/bin/python", str(WORK / "run_filter.py")], env=env_sub, check=True)
    print(f"=== PHASE 1 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
