"""Phase 2 HF Job: Full-Param SFT on Hy-MT3-1.8B + vLLM 8x COMET/QE-DPO + Full 6-Benchmark Eval.

Runs on RTX PRO 6000 (96 GB) inside 5 isolated subprocesses so GPU VRAM is 100% freed between stages:
1. /tmp/venv_tr   : Stage 2A Full-Parameter SFT -> /tmp/work/v2_sft
2. /tmp/venv_vllm : Stage 2B-gen 8x candidates (EN + unseen Classical + unseen Multilang) -> /tmp/work/dpo_cands.jsonl
3. /tmp/venv_comet: Stage 2B-score COMET (EN) & COMET-QE (Classical + Multilang) -> /tmp/work/dpo_scored.jsonl
4. /tmp/venv_tr   : Stage 2B-train Multi-Objective LoRA DPO + merge -> /tmp/work/v2_18b_final -> upload to hsilvosa/feishengmt-v2-18b
5. /tmp/venv_tr + /tmp/venv_comet: Exact eval_suite_v2.py benchmark -> upload results/phase2_v2_18b_eval.json
"""
import json
import os
import pathlib
import shutil
import subprocess
import tarfile
import time

from huggingface_hub import HfApi, hf_hub_download

WORK = pathlib.Path("/tmp/work")
WORK.mkdir(parents=True, exist_ok=True)
WORK_REPO = os.environ["WORK_REPO"]
TEACHER_REPO = os.environ.get("TEACHER_REPO", "hsilvosa/feishengmt-v2-18b")
TOKEN = os.environ["HF_TOKEN"]

SFT_SCRIPT = r'''
import json, math, os, pathlib, random, re, shutil, time
import pyarrow as pa
import torch
from opencc import OpenCC
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import glossary, perturb

assert torch.cuda.is_available(), "CUDA required"
WORK = pathlib.Path("/tmp/work")
DATA = WORK / "data"
EVAL = WORK / "eval"
OUT_DIR = WORK / "v2_sft"
rng = random.Random(202602)
cc_t2s = OpenCC("t2s")

def norm(s):
    return re.sub(r"\s+", "", s)

# ---- Strict 20-char shingle anti-leakage guard across ALL eval sets ----
eval_texts = []
for fn in ("eval_holdout.jsonl", "eval_bwbtest.jsonl", "eval_own.jsonl"):
    for ln in (EVAL / fn).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            eval_texts.extend([r.get("zh", ""), r.get("zh_clean", "")])
for ln_src in (
    json.loads((EVAL / "ood_sample.json").read_text(encoding="utf-8")),
    json.loads((DATA / "sample.json").read_text(encoding="utf-8")),
    json.loads((DATA / "eval_chapters.json").read_text(encoding="utf-8")),
):
    for it in ln_src:
        eval_texts.append(it.get("zh", ""))
for it in json.loads((EVAL / "term_eval_v2.json").read_text(encoding="utf-8"))["items"]:
    eval_texts.append(it["zh"])
for it in json.loads((EVAL / "multilang_prompts.json").read_text(encoding="utf-8")):
    eval_texts.append(it["zh"])

EVAL_SH, EVAL_SHORT = set(), set()
for txt in eval_texts:
    t = norm(txt)
    if not t:
        continue
    EVAL_SHORT.add(t)
    for s in re.split(r"[.。！？\n]+", txt):
        ns = norm(s)
        if len(ns) >= 8:
            EVAL_SHORT.add(ns)
    for i in range(0, max(0, len(t) - 19)):
        EVAL_SH.add(hash(t[i:i + 20]))

def leaks(zh):
    t = norm(zh)
    if t in EVAL_SHORT:
        return True
    for s in re.split(r"[.。！？\n]+", zh):
        ns = norm(s)
        if len(ns) >= 8 and ns in EVAL_SHORT:
            return True
    return any(hash(t[i:i + 20]) in EVAL_SH for i in range(0, max(0, len(t) - 19)))

print(f"[SFT] Leakage guard: {len(EVAL_SH)} shingles, {len(EVAL_SHORT)} short segs", flush=True)

# ---- Load & mix all 5 data sources ----
NOVEL_GLOSS = json.loads((DATA / "novel_glossaries.json").read_text(encoding="utf-8"))
MULTI_GLOSS = {lg: glossary.load_multilang_glossary(lg) for lg in ("fr", "pt", "es", "id", "ja", "ko")}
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

pairs_text = []  # (prompt_text, target_text)
counts = {}

def add_en_row(zh, zh_clean, en, novel="", dropout=0.40, override_prob=0.10, distractor_prob=0.15, preset="core", force_ents=None):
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
    pairs_text.append((content, en_target.strip()))

# 1) scale_train.jsonl
n_scale = 0
with open(DATA / "scale_train.jsonl", encoding="utf-8") as f:
    for ln in f:
        if not ln.strip():
            continue
        r = json.loads(ln)
        if leaks(r["zh_clean"]):
            continue
        add_en_row(r["zh"], r["zh_clean"], r["en"], novel=r.get("novel", ""), dropout=0.40, override_prob=0.10, distractor_prob=0.15)
        n_scale += 1
counts["scale_train"] = n_scale

# 2) arrow sentences (4000 + boost honorifics)
sent_rows = pa.ipc.open_stream(pa.memory_map(str(DATA / "corpus/wuxia_selected_100000_v2/train/data-00000-of-00001.arrow"))).read_all().to_pylist()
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
for r in s_drawn + s_boost:
    add_en_row(r["zh"], r["zh"], r["en"], dropout=0.40, override_prob=0.0, distractor_prob=0.10)
counts["sentences_plus_boost"] = len(s_drawn) + len(s_boost)

# 3) classical_distill.jsonl (1.5x upsampled)
cls_rows = [json.loads(ln) for ln in (DATA / "distilled/classical_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
cls_kept = [r for r in cls_rows if not leaks(r["zh"]) and not leaks(r["zh_clean"])]
cls_sample = cls_kept + rng.sample(cls_kept, len(cls_kept) // 2)
for r in cls_sample:
    add_en_row(r["zh"], r["zh_clean"], r["en"], dropout=0.50, force_ents=r.get("ents", []))
counts["classical_distill_1.5x"] = len(cls_sample)

# 4) term_distill.jsonl (core 1x w/ 40% dropout, preset overrides 2x w/ 0% dropout)
td_rows = [json.loads(ln) for ln in (DATA / "distilled/term_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
td_kept = [r for r in td_rows if not leaks(r["zh_clean"])]
n_td = 0
for r in td_kept:
    if r.get("preset", "core") == "core":
        add_en_row(r["zh"], r["zh_clean"], r["en"], dropout=0.40, force_ents=r.get("ents", []))
        n_td += 1
    else:
        for _ in range(2):
            add_en_row(r["zh"], r["zh_clean"], r["en"], dropout=0.0, force_ents=r.get("ents", []))
            n_td += 1
counts["term_distill"] = n_td

# 5) multilang_distill.jsonl (1.5x upsampled, 25% script/quote perturbations)
ml_rows = [json.loads(ln) for ln in (DATA / "distilled/multilang_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
ml_kept = [r for r in ml_rows if not leaks(r["zh"])]
ml_sample = ml_kept + rng.sample(ml_kept, len(ml_kept) // 2)
for r in ml_sample:
    zh = r["zh"]
    roll = rng.random()
    if roll < 0.15:
        zh = cc_t2s.convert(zh) if False else perturb.to_script(zh, rng.choice(perturb.SCRIPTS))
    elif roll < 0.25:
        zh = perturb.to_quote_style(zh, "corner")
    lg = r["lang"]
    lname = LANG_NAMES[lg][0] if r.get("lang_name_kind", "zh") == "zh" else LANG_NAMES[lg][1]
    ents = [tuple(x) for x in r.get("ents", [])]
    if rng.random() < 0.30:
        ents = []
    content = glossary.build_prompt(zh, ents, target_lang=lname)
    pairs_text.append((content, r["target"].strip()))
counts["multilang_distill_1.5x"] = len(ml_sample)
print(f"[SFT] Dataset breakdown: {counts} | TOTAL={len(pairs_text)}", flush=True)

# ---- Load Hy-MT3-1.8B & batch-tokenize ----
BASE = "tencent/Hy-MT3-1.8B"
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0},
                                             trust_remote_code=True, attn_implementation="sdpa")
eos = model.generation_config.eos_token_id
eos = eos[0] if isinstance(eos, list) else eos
pad = tok.pad_token_id if tok.pad_token_id is not None else eos

print("[SFT] Batch tokenizing...", flush=True)
t_tok = time.time()
enc = []
for s in range(0, len(pairs_text), 4096):
    chunk = pairs_text[s:s + 4096]
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False) for p, _ in chunk]
    p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
    a_ids = tok([a for _, a in chunk], add_special_tokens=False)["input_ids"]
    for pi, ai in zip(p_ids, a_ids):
        ai = ai + [eos]
        ids = (pi + ai)[:4096]
        lab = ([-100] * len(pi) + ai)[:4096]
        enc.append((ids, lab))
del pairs_text
print(f"[SFT] Tokenized {len(enc)} examples in {time.time()-t_tok:.1f}s | mean_tok={sum(len(x[0]) for x in enc)/len(enc):.0f} | total_tok={sum(len(x[0]) for x in enc)/1e6:.2f}M", flush=True)

# ---- Pack micro-batches ----
def make_batches(tok_budget=16384):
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

all_mb = make_batches(16384)
accum = 2
n_steps = max(1, len(all_mb) // accum)
print(f"[SFT] micro-batches={len(all_mb)}, accum={accum}, optimizer steps={n_steps}", flush=True)

for p in model.parameters():
    p.requires_grad = True
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.train()

params = list(model.parameters())
opt = torch.optim.AdamW(params, lr=2.5e-5, weight_decay=0.01, fused=True)
warm = max(1, int(0.05 * n_steps))
def lr_lambda(s):
    if s < warm:
        return (s + 1) / warm
    prog = (s - warm) / max(1, n_steps - warm)
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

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
    return torch.nn.functional.cross_entropy(model.lm_head(h).float(), y, reduction="sum")

def loss_sum(ids, lab, att):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hid = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    m = lab[:, 1:] != -100
    h, y = hid[:, :-1][m], lab[:, 1:][m]
    tot = 0.0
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
    tot = 0.0
    for mb in mbs:
        ids, lab, att = collate(mb)
        loss = loss_sum(ids, lab, att) / max(1, n_lab)
        loss.backward()
        tot += loss.item()
        real_tok += int(att.sum())
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    if step % 25 == 0 or step == n_steps - 1:
        el = time.time() - t0
        eta = (n_steps - step - 1) * el / max(1, step + 1)
        print(f"[SFT] step {step+1}/{n_steps} loss={tot:.3f} lr={sched.get_last_lr()[0]:.2e} "
              f"real={real_tok/el:.0f} tok/s peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB elapsed={el:.0f}s ETA={eta:.0f}s", flush=True)

OUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(OUT_DIR))
tok.save_pretrained(str(OUT_DIR))
from huggingface_hub import hf_hub_download
for fn in ("chat_template.jinja", "generation_config.json"):
    p = hf_hub_download(BASE, fn)
    shutil.copy2(p, OUT_DIR / fn)
print(f"[SFT] Saved full SFT model -> {OUT_DIR} in {time.time()-t0:.0f}s", flush=True)
'''

DPO_GEN_SCRIPT = r'''
import json, pathlib, random, time, traceback
from opencc import OpenCC
from transformers import AutoTokenizer
from webnovel_mt import glossary

WORK = pathlib.Path("/tmp/work")
DATA = WORK / "data"
SFT_DIR = str(WORK / "v2_sft")
cc_t2s = OpenCC("t2s")
rng = random.Random(202603)

novel_gloss = json.loads((DATA / "novel_glossaries.json").read_text(encoding="utf-8"))
pool_rows = [json.loads(ln) for ln in (DATA / "pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
rng.shuffle(pool_rows)
en_pool = pool_rows[:5000]
ml_pool = pool_rows[5000:5600]

cls_distilled_ids = {json.loads(ln)["id"] for ln in (DATA / "distilled/classical_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
cls_unseen = [json.loads(ln) for ln in (DATA / "classical_src.jsonl").read_text(encoding="utf-8").splitlines()
              if ln.strip() and json.loads(ln)["id"] not in cls_distilled_ids][:1000]

MULTI_GLOSS = {lg: glossary.load_multilang_glossary(lg) for lg in ("fr", "pt", "es", "id", "ja", "ko")}
LANG_NAMES = {
    "fr": ("法语", "French"), "pt": ("葡萄牙语", "Portuguese"), "es": ("西班牙语", "Spanish"),
    "id": ("印尼语", "Indonesian"), "ja": ("日语", "Japanese"), "ko": ("韩语", "Korean"),
}

tasks = []
for r in en_pool:
    zc = r.get("zh_clean", r["zh"])
    extra_raw = novel_gloss.get(r.get("novel", ""), {})
    extra = {k: v for k, v in extra_raw.items() if k in zc and v.lower() in r["en"].lower()}
    ents = glossary.entries_for(zc, extra=extra or None)
    tasks.append({"kind": "en", "zh": r["zh"], "zh_clean": zc, "en": r["en"], "ents": ents, "prompt": glossary.build_prompt(r["zh"], ents)})

for r in cls_unseen:
    zc = cc_t2s.convert(r["zh"])
    ents = glossary.entries_for(zc)
    tasks.append({"kind": "classical", "zh": r["zh"], "zh_clean": zc, "en": "", "ents": ents, "prompt": glossary.build_prompt(r["zh"], ents)})

langs = ("fr", "pt", "es", "id", "ja", "ko")
for idx, r in enumerate(ml_pool):
    lg = langs[idx % 6]
    zc = r.get("zh_clean", r["zh"])
    lname = LANG_NAMES[lg][0] if (idx % 2 == 0) else LANG_NAMES[lg][1]
    ents = glossary.entries_for(zc, glossary=MULTI_GLOSS[lg])
    tasks.append({"kind": "multilang", "lang": lg, "zh": zc, "zh_clean": zc, "en": "", "ents": ents, "prompt": glossary.build_prompt(zc, ents, target_lang=lname)})

print(f"[DPO-Gen] Prepared {len(tasks)} prompts (en=5000, cls={len(cls_unseen)}, ml={len(ml_pool)})", flush=True)

tok = AutoTokenizer.from_pretrained(SFT_DIR, trust_remote_code=True)
rendered = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], add_generation_prompt=True, tokenize=False) for t in tasks]

t0 = time.time()
try:
    from vllm import LLM, SamplingParams
    llm = LLM(model=SFT_DIR, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    sp_g = SamplingParams(temperature=0.0, max_tokens=1000)
    sp_s = SamplingParams(n=7, temperature=0.85, top_p=0.95, max_tokens=1000, seed=42)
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
    lm = AutoModelForCausalLM.from_pretrained(SFT_DIR, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True, attn_implementation="sdpa").eval()
    cands_map = {}
    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
    for b in range(0, len(order), 16):
        idx = order[b:b + 16]
        enc = tok([rendered[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        L = enc["input_ids"].shape[1]
        mn = min(1000, int(L * 1.7) + 40)
        with torch.no_grad():
            g = lm.generate(**enc, max_new_tokens=mn, do_sample=False)
            s = lm.generate(**enc, max_new_tokens=mn, do_sample=True, temperature=0.85, top_p=0.95, num_return_sequences=7)
        gs = [tok.decode(x[L:], skip_special_tokens=True).strip() for x in g]
        ss = [tok.decode(x[L:], skip_special_tokens=True).strip() for x in s]
        for k, i in enumerate(idx):
            cands_map[i] = [gs[k]] + ss[k * 7:(k + 1) * 7]
    cands_all = [cands_map[i] for i in range(len(tasks))]

with open(WORK / "dpo_cands.jsonl", "w", encoding="utf-8") as f:
    for t, cands in zip(tasks, cands_all):
        rec = dict(t)
        rec["cands"] = cands
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"[DPO-Gen] Wrote dpo_cands.jsonl ({len(tasks)} rows)", flush=True)
'''

DPO_SCORE_SCRIPT = r'''
import json, pathlib, time
from comet import download_model, load_from_checkpoint

WORK = pathlib.Path("/tmp/work")
rows = [json.loads(ln) for ln in (WORK / "dpo_cands.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

t0 = time.time()
en_idx = [i for i, r in enumerate(rows) if r["kind"] == "en"]
qe_idx = [i for i, r in enumerate(rows) if r["kind"] != "en"]

ref_m = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
en_data = [{"src": rows[i]["zh"], "mt": c, "ref": rows[i]["en"]} for i in en_idx for c in rows[i]["cands"]]
en_sc = ref_m.predict(en_data, batch_size=128, gpus=1, num_workers=0, progress_bar=False).scores
it = iter(en_sc)
for i in en_idx:
    rows[i]["scores"] = [round(float(next(it)), 4) for _ in rows[i]["cands"]]
del ref_m

qe_m = load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))
qe_data = [{"src": rows[i]["zh"], "mt": c} for i in qe_idx for c in rows[i]["cands"]]
qe_sc = qe_m.predict(qe_data, batch_size=128, gpus=1, num_workers=0, progress_bar=False).scores
it2 = iter(qe_sc)
for i in qe_idx:
    rows[i]["scores"] = [round(float(next(it2)), 4) for _ in rows[i]["cands"]]

with open(WORK / "dpo_scored.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[DPO-Score] Scored {len(rows)}x8 candidates in {time.time()-t0:.1f}s", flush=True)
'''

DPO_TRAIN_SCRIPT = r'''
import collections, json, os, pathlib, random, re, shutil, statistics, time
import torch
from huggingface_hub import HfApi, hf_hub_download
from langdetect import DetectorFactory, detect, detect_langs
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import perturb, windows

DetectorFactory.seed = 0
WORK = pathlib.Path("/tmp/work")
SFT_DIR = str(WORK / "v2_sft")
FINAL_DIR = WORK / "v2_18b_final"
WORK_REPO = os.environ["WORK_REPO"]
TEACHER_REPO = os.environ["TEACHER_REPO"]
TOKEN = os.environ["HF_TOKEN"]

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
KANJI_RUN = re.compile(r"[\u4e00-\u9fff]{7,}")
EN_WORDS = re.compile(r"\b(the|was|were|with|that|which|his|her|had|would|could|from|into)\b")
QUOTE_SRC = re.compile(r"[“「『\"]")
QUOTE_OUT = re.compile(r"[“”\"«»「」『』‘’—–]")

def gloss_ok(ents, out):
    if not ents:
        return True
    low = out.lower()
    return all(str(en).lower() in low for _, en in ents)

def ml_valid(lang, zh, out):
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
    grams = collections.Counter(tuple(words[i:i + 6]) for i in range(max(0, len(words) - 5))) if lang not in ("ja", "ko") else collections.Counter(out[i:i + 16] for i in range(max(0, len(out) - 16)))
    rep_ok = not (grams and max(grams.values()) >= 3)
    q_ok = not (QUOTE_SRC.search(zh) and not QUOTE_OUT.search(out))
    return (lang_ok and cjk_ok and rep_ok and q_ok), cjk_ok, lang_ok

rows = [json.loads(ln) for ln in (WORK / "dpo_scored.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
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
            cn = perturb.smart_quotes(c)
            st_ok = windows.valid(r["zh"], n_lines, cn)
            cjk_ok = not CJK.search(cn)
            g_ok = gloss_ok(ents, cn)
            evaluated.append((st_ok and cjk_ok and g_ok, cjk_ok, g_ok, st_ok, sc, cn))
        else:
            all_ok, cjk_ok, lang_ok = ml_valid(r["lang"], r["zh"], c)
            evaluated.append((all_ok, cjk_ok, lang_ok, all_ok, sc, c.strip()))

    good = [x for x in evaluated if x[0]]
    if not good:
        stats[f"{kind}_no_valid"] += 1
        continue
    chosen = max(good, key=lambda x: x[4])
    bad_pool = [x for x in evaluated if x[5] != chosen[5]]
    if not bad_pool:
        continue
    rejected = min(bad_pool, key=lambda x: (int(x[1]), int(x[2]), int(x[3]), x[4]))
    gap = chosen[4] - rejected[4]
    clean_rej = rejected[1] and rejected[2] and rejected[3]
    if clean_rej and gap < 0.02:
        stats[f"{kind}_small_gap"] += 1
        continue
    stats[f"{kind}_kept"] += 1
    if not rejected[1]:
        stats["rej_cjk"] += 1
    if not rejected[2]:
        stats["rej_gloss_or_lang"] += 1
    pairs.append({"kind": kind, "prompt": r["prompt"], "chosen": chosen[5], "rejected": rejected[5], "gap": round(gap, 4)})

print(f"[DPO-Train] Pairs built: {len(pairs)} | stats={dict(stats)}", flush=True)
assert len(pairs) >= 1000, f"Too few DPO pairs: {len(pairs)}"

tok = AutoTokenizer.from_pretrained(SFT_DIR, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(SFT_DIR, dtype=torch.bfloat16, device_map={"": 0},
                                             trust_remote_code=True, attn_implementation="sdpa")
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

def encode(prompt, answer):
    p = tok(tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False),
            add_special_tokens=False)["input_ids"]
    a = tok(answer.strip(), add_special_tokens=False)["input_ids"] + [eos]
    return (p + a)[:2048], ([-100] * len(p) + a)[:2048]

enc = [(encode(x["prompt"], x["chosen"]), encode(x["prompt"], x["rejected"])) for x in pairs]

def collate(seqs):
    L = max(len(i) for i, _ in seqs)
    ids = torch.full((len(seqs), L), pad)
    lab = torch.full((len(seqs), L), -100)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for k, (i, l) in enumerate(seqs):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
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
        tot = 0.0
        for s in range(0, h.size(0), 512):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot = tot + checkpoint(_tok_logp, h[s:s + 512], y[s:s + 512], use_reentrant=False).sum()
        out.append(tot)
        lens.append(int(m.sum()))
    return torch.stack(out), lens

model.eval()
ref, t_ref = [], time.time()
with torch.no_grad():
    for k, (c, r) in enumerate(enc):
        ref.append(seq_logps([c, r])[0].float().cpu())
        if k % 1000 == 0:
            print(f"[DPO-Ref] {k}/{len(enc)} ({time.time()-t_ref:.0f}s)", flush=True)
ref = torch.stack(ref)

rng = random.Random(0)
order = rng.sample(range(len(enc)), len(enc))
accum = 16
n_steps = max(1, len(order) // accum)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=5e-6, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * n_steps))) * max(0.0, 1 - s / n_steps))

model.train()
t0 = time.time()
beta, nll_w = 0.1, 0.2
for step in range(n_steps):
    acc = {"loss": 0.0, "margin": 0.0, "win": 0}
    for i in order[step * accum:(step + 1) * accum]:
        c, r = enc[i]
        lp, lens = seq_logps([c, r])
        logits = beta * ((lp[0] - ref[i][0].cuda()) - (lp[1] - ref[i][1].cuda()))
        loss = -torch.nn.functional.logsigmoid(logits) + nll_w * (-lp[0] / max(1, lens[0]))
        (loss / accum).backward()
        acc["loss"] += loss.item() / accum
        acc["margin"] += logits.item() / beta / accum
        acc["win"] += int(logits.item() > 0)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    if step % 25 == 0 or step == n_steps - 1:
        print(f"[DPO] step {step+1}/{n_steps} loss={acc['loss']:.3f} margin={acc['margin']:.2f} win={acc['win']}/{accum} ({time.time()-t0:.0f}s)", flush=True)

merged = model.merge_and_unload()
FINAL_DIR.mkdir(parents=True, exist_ok=True)
merged.save_pretrained(str(FINAL_DIR))
tok.save_pretrained(str(FINAL_DIR))
for fn in ("chat_template.jinja", "generation_config.json"):
    src = pathlib.Path(SFT_DIR) / fn
    if src.exists():
        shutil.copy2(src, FINAL_DIR / fn)

api = HfApi(token=TOKEN)
api.upload_folder(folder_path=str(FINAL_DIR), repo_id=TEACHER_REPO, repo_type="model",
                  commit_message=f"feishengmt v2.0-1.8B (Hy-MT3 SFT + {len(pairs)} multi-obj DPO pairs)")
dpo_summary = {"pairs": len(pairs), "steps": n_steps, "stats": dict(stats)}
(WORK / "phase2_dpo_stats.json").write_text(json.dumps(dpo_summary, indent=2), encoding="utf-8")
api.upload_file(path_or_fileobj=str(WORK / "phase2_dpo_stats.json"),
                path_in_repo="results/phase2_dpo_stats.json", repo_id=WORK_REPO, repo_type="dataset")
print(f"[DPO] Uploaded merged v2.0-1.8B to {TEACHER_REPO}", flush=True)
'''


def main():
    t0 = time.time()
    repo_tar = hf_hub_download(WORK_REPO, "code/repo_code.tar.gz", repo_type="dataset", token=TOKEN)
    with tarfile.open(repo_tar, "r:gz") as tf:
        tf.extractall(WORK / "repo")

    data_tar = hf_hub_download(WORK_REPO, "data/v2_base_data.tar.gz", repo_type="dataset", token=TOKEN)
    with tarfile.open(data_tar, "r:gz") as tf:
        tf.extractall(WORK / "data")

    dist_dir = WORK / "data" / "distilled"
    dist_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("classical_distill.jsonl", "term_distill.jsonl", "multilang_distill.jsonl"):
        p = hf_hub_download(WORK_REPO, f"data/distilled/{fn}", repo_type="dataset", token=TOKEN)
        shutil.copy2(p, dist_dir / fn)

    eval_dir = WORK / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("eval_holdout.jsonl", "eval_bwbtest.jsonl", "eval_own.jsonl",
               "ood_sample.json", "term_eval_v2.json", "multilang_prompts.json"):
        p = hf_hub_download(WORK_REPO, f"eval/{fn}", repo_type="dataset", token=TOKEN)
        shutil.copy2(p, eval_dir / fn)

    eval_suite_p = hf_hub_download(WORK_REPO, "scripts/eval_suite_v2.py", repo_type="dataset", token=TOKEN)

    # Setup 3 venvs + smoke test COMET before spending training compute
    subprocess.run(["uv", "venv", "/tmp/venv_tr"], check=True)
    subprocess.run([
        "uv", "pip", "install", "--python", "/tmp/venv_tr/bin/python",
        "torch", "transformers>=5.6", "peft", "safetensors", "accelerate", "pyarrow",
        "sacrebleu", "langdetect", "opencc-python-reimplemented", "huggingface_hub",
    ], check=True)
    subprocess.run(["uv", "pip", "install", "--python", "/tmp/venv_tr/bin/python", "--no-deps", "-e", str(WORK / "repo")], check=True)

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
        "print('COMET preflight OK:', m.predict([{'src':'你好','mt':'Hello','ref':'Hello'}], batch_size=1, gpus=1, num_workers=0, progress_bar=False).scores)",
    ], env=env_comet, check=True)

    gen_py = "/tmp/venv_tr/bin/python"
    try:
        subprocess.run(["uv", "venv", "/tmp/venv_vllm"], check=True)
        subprocess.run([
            "uv", "pip", "install", "--python", "/tmp/venv_vllm/bin/python",
            "vllm", "transformers>=5.6", "opencc-python-reimplemented", "huggingface_hub",
        ], check=True)
        subprocess.run(["uv", "pip", "install", "--python", "/tmp/venv_vllm/bin/python", "--no-deps", "-e", str(WORK / "repo")], check=True)
        gen_py = "/tmp/venv_vllm/bin/python"
    except Exception as e:
        print(f"vllm venv skipped ({e}); will use HF batched fallback", flush=True)

    (WORK / "s2a_sft.py").write_text(SFT_SCRIPT, encoding="utf-8")
    (WORK / "s2b_gen.py").write_text(DPO_GEN_SCRIPT, encoding="utf-8")
    (WORK / "s2b_score.py").write_text(DPO_SCORE_SCRIPT, encoding="utf-8")
    (WORK / "s2b_dpo.py").write_text(DPO_TRAIN_SCRIPT, encoding="utf-8")

    env_tr = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=str(WORK / "repo"), TEACHER_REPO=TEACHER_REPO)
    subprocess.run(["/tmp/venv_tr/bin/python", str(WORK / "s2a_sft.py")], env=env_tr, check=True)
    subprocess.run([gen_py, str(WORK / "s2b_gen.py")], env=env_tr, check=True)
    subprocess.run(["/tmp/venv_comet/bin/python", str(WORK / "s2b_score.py")], env=env_comet, check=True)
    subprocess.run(["/tmp/venv_tr/bin/python", str(WORK / "s2b_dpo.py")], env=env_tr, check=True)

    # Subprocess 5: Exact eval_suite_v2 benchmark on v2_18b_final reusing built venvs
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_suite_v2", eval_suite_p)
    es = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(es)
    (WORK / "eval_run_gen.py").write_text(es.GEN_SCRIPT, encoding="utf-8")
    (WORK / "eval_run_comet.py").write_text(es.COMET_SCRIPT, encoding="utf-8")

    eval_models = [{
        "name": "v2_18b_gloss",
        "repo": TEACHER_REPO,
        "resolved_repo": str(WORK / "v2_18b_final"),
        "mode": "gloss",
        "batch": 24,
    }]
    env_ev = dict(env_tr, EVAL_MODELS=json.dumps(eval_models))
    subprocess.run(["/tmp/venv_tr/bin/python", str(WORK / "eval_run_gen.py")], env=env_ev, check=True)
    subprocess.run(["/tmp/venv_comet/bin/python", str(WORK / "eval_run_comet.py")], env=env_comet, check=True)

    out_p = WORK / "out.json"
    out = json.loads(out_p.read_text(encoding="utf-8"))
    out["elapsed_secs"] = round(time.time() - t0, 1)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    HfApi(token=TOKEN).upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo="results/phase2_v2_18b_eval.json",
        repo_id=WORK_REPO,
        repo_type="dataset",
    )
    print(f"=== PHASE 2 COMPLETE in {out['elapsed_secs']}s ===", flush=True)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
