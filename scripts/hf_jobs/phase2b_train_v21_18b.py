"""Phase 2b HF Job: Train feishengmt v2.1-1.8B Super-Teacher (Hy-MT2/v1.2 LoRA r=64 SFT + mid-job upload + lean multi-obj DPO).

Runs on RTX PRO 6000 (96 GB) inside 4 isolated subprocesses (NO remote eval, NO redundant ML QE scoring):
1. /tmp/venv_tr    : LoRA r=64 SFT warm-started from hsilvosa/feishengmt -> merge & upload mid-job checkpoint
2. /tmp/venv_vllm  : 6x vLLM candidate generation (1800 EN + 900 unseen Classical + 900 Multilang) -> /tmp/work/dpo_cands.jsonl
3. /tmp/venv_comet : COMET (EN) & COMET-QE (Classical + Multilang) scoring -> /tmp/work/dpo_scored.jsonl
4. /tmp/venv_tr    : Strict single-\\n Multi-Objective Batched LoRA DPO + merge + upload -> hsilvosa/feishengmt-v2-18b
"""
import os
import pathlib
import shutil
import subprocess
import tarfile
import time

from huggingface_hub import hf_hub_download

WORK = pathlib.Path("/tmp/work")
WORK.mkdir(parents=True, exist_ok=True)
WORK_REPO = os.environ["WORK_REPO"]
TEACHER_REPO = os.environ.get("TEACHER_REPO", "hsilvosa/feishengmt-v2-18b")
TOKEN = os.environ["HF_TOKEN"]

SFT_SCRIPT = r'''
import json, math, os, pathlib, random, re, shutil, time
import pyarrow as pa
import torch
from huggingface_hub import HfApi, hf_hub_download
from opencc import OpenCC
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import glossary, perturb

assert torch.cuda.is_available(), "CUDA required"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

WORK = pathlib.Path("/tmp/work")
DATA = WORK / "data"
EVAL = WORK / "eval"
OUT_DIR = WORK / "v21_sft"
WORK_REPO = os.environ["WORK_REPO"]
TEACHER_REPO = os.environ["TEACHER_REPO"]
TOKEN = os.environ["HF_TOKEN"]
rng = random.Random(202621)
cc_t2s = OpenCC("t2s")

def norm(s):
    return re.sub(r"\s+", "", s)

def norm_nl(s):
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())

def para_count(s):
    return len([x for x in s.splitlines() if x.strip()])

# ---- Strict 20-char shingle + short-segment anti-leakage guard across ALL eval sets ----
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

NOVEL_GLOSS = json.loads((DATA / "novel_glossaries.json").read_text(encoding="utf-8"))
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
    target = norm_nl(en_target)
    if not target:
        return False
    pairs_text.append((content, target))
    return True

# 1) scale_train.jsonl: 35,000 random leak-free replay rows
scale_kept = []
with open(DATA / "scale_train.jsonl", encoding="utf-8") as f:
    for ln in f:
        if not ln.strip():
            continue
        r = json.loads(ln)
        if not leaks(r["zh_clean"]):
            scale_kept.append(r)
scale_sample = rng.sample(scale_kept, min(35000, len(scale_kept)))
n_scale = 0
for r in scale_sample:
    if add_en_row(r["zh"], r["zh_clean"], r["en"], novel=r.get("novel", ""), dropout=0.40, override_prob=0.10, distractor_prob=0.15):
        n_scale += 1
counts["scale_train_replay"] = n_scale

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
n_sent = 0
for r in s_drawn + s_boost:
    if add_en_row(r["zh"], r["zh"], r["en"], dropout=0.40, override_prob=0.0, distractor_prob=0.10):
        n_sent += 1
counts["sentences_plus_boost"] = n_sent

# 3) classical_distill.jsonl (1.5x upsampled, strict para_count + norm_nl)
cls_rows = [json.loads(ln) for ln in (DATA / "distilled/classical_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
cls_kept, cls_para_drop = [], 0
for r in cls_rows:
    if leaks(r["zh"]) or leaks(r["zh_clean"]):
        continue
    tgt = norm_nl(r["en"])
    if not tgt or para_count(r["zh"]) != para_count(tgt):
        cls_para_drop += 1
        continue
    cls_kept.append(dict(r, en=tgt))
cls_sample = cls_kept + rng.sample(cls_kept, len(cls_kept) // 2)
n_cls = 0
for r in cls_sample:
    if add_en_row(r["zh"], r["zh_clean"], r["en"], dropout=0.50, force_ents=r.get("ents", [])):
        n_cls += 1
counts["classical_distill_1.5x"] = n_cls
counts["classical_para_dropped"] = cls_para_drop

# 4) term_distill.jsonl (core 1x w/ 40% dropout, non-core presets 2.5x w/ 0% dropout, strict para_count + norm_nl)
td_rows = [json.loads(ln) for ln in (DATA / "distilled/term_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
td_core, td_preset, td_para_drop = [], [], 0
for r in td_rows:
    if leaks(r["zh_clean"]):
        continue
    tgt = norm_nl(r["en"])
    if not tgt or para_count(r["zh"]) != para_count(tgt):
        td_para_drop += 1
        continue
    r = dict(r, en=tgt)
    if r.get("preset", "core") == "core":
        td_core.append(r)
    else:
        td_preset.append(r)
n_td = 0
for r in td_core:
    if add_en_row(r["zh"], r["zh_clean"], r["en"], dropout=0.40, force_ents=r.get("ents", [])):
        n_td += 1
td_preset_25 = td_preset * 2 + rng.sample(td_preset, len(td_preset) // 2)
for r in td_preset_25:
    if add_en_row(r["zh"], r["zh_clean"], r["en"], dropout=0.0, force_ents=r.get("ents", [])):
        n_td += 1
counts["term_distill"] = n_td
counts["term_para_dropped"] = td_para_drop

# 5) multilang_distill_qe85.jsonl (1.5x upsampled, 25% script/quote perturbations, 50% gloss dropout, strict para_count + norm_nl)
ml_rows = [json.loads(ln) for ln in (DATA / "distilled/multilang_distill_qe85.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
ml_kept, ml_para_drop = [], 0
for r in ml_rows:
    if leaks(r["zh"]):
        continue
    tgt = norm_nl(r["target"])
    if not tgt or para_count(r["zh"]) != para_count(tgt):
        ml_para_drop += 1
        continue
    ml_kept.append(dict(r, target=tgt))
ml_sample = ml_kept + rng.sample(ml_kept, len(ml_kept) // 2)
for r in ml_sample:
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
    pairs_text.append((content, r["target"]))
counts["multilang_distill_1.5x"] = len(ml_sample)
counts["multilang_para_dropped"] = ml_para_drop
print(f"[SFT] Dataset breakdown: {counts} | TOTAL={len(pairs_text)}", flush=True)

# ---- Warm-start LoRA r=64 SFT from hsilvosa/feishengmt (Hy-MT2/v1.2) ----
BASE = "hsilvosa/feishengmt"
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map={"": 0},
    trust_remote_code=True, attn_implementation="sdpa",
)
eos = base_model.generation_config.eos_token_id
eos = eos[0] if isinstance(eos, list) else eos
pad = tok.pad_token_id if tok.pad_token_id is not None else eos

base_model.config.use_cache = False
model = get_peft_model(base_model, LoraConfig(
    r=64, lora_alpha=128, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
model.print_trainable_parameters()
causal = model.base_model.model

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
        ids = (pi + ai)[:2048]
        lab = ([-100] * len(pi) + ai)[:2048]
        enc.append((ids, lab))
del pairs_text
print(f"[SFT] Tokenized {len(enc)} examples in {time.time()-t_tok:.1f}s | mean_tok={sum(len(x[0]) for x in enc)/len(enc):.0f} | total_tok={sum(len(x[0]) for x in enc)/1e6:.2f}M", flush=True)

def make_batches(tok_budget=20480):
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

all_mb = make_batches(20480)
accum = 2
n_steps = max(1, len(all_mb) // accum)
print(f"[SFT] micro-batches={len(all_mb)}, accum={accum}, optimizer steps={n_steps}", flush=True)

grad_ckpt_enabled = False
model.train()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=8e-5, weight_decay=0.01, fused=True)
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
            print("[SFT] OOM without grad checkpointing -> enabling gradient checkpointing and retrying step", flush=True)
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
    if step % 25 == 0 or step == n_steps - 1:
        el = time.time() - t0
        eta = (n_steps - step - 1) * el / max(1, step + 1)
        print(f"[SFT] step {step+1}/{n_steps} loss={tot:.3f} lr={sched.get_last_lr()[0]:.2e} "
              f"real={real_tok/el:.0f} tok/s peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB elapsed={el:.0f}s ETA={eta:.0f}s", flush=True)

merged = model.merge_and_unload()
merged.config.use_cache = True
OUT_DIR.mkdir(parents=True, exist_ok=True)
merged.save_pretrained(str(OUT_DIR))
tok.save_pretrained(str(OUT_DIR))
for fn in ("chat_template.jinja", "generation_config.json"):
    p = hf_hub_download(BASE, fn)
    shutil.copy2(p, OUT_DIR / fn)
(WORK / "sft_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
print(f"[SFT] Saved merged SFT model (use_cache={merged.config.use_cache}) -> {OUT_DIR} in {time.time()-t0:.0f}s", flush=True)

# Mid-job checkpoint insurance: upload SFT checkpoint immediately
t_up = time.time()
api = HfApi(token=TOKEN)
api.upload_folder(
    folder_path=str(OUT_DIR),
    repo_id=TEACHER_REPO,
    repo_type="model",
    commit_message="v2.1-1.8B SFT mid-job checkpoint",
)
print(f"[SFT] Uploaded mid-job checkpoint to {TEACHER_REPO} in {time.time()-t_up:.1f}s", flush=True)
'''

DPO_GEN_SCRIPT = r'''
import json, pathlib, random, re, time, traceback
from opencc import OpenCC
from transformers import AutoTokenizer
from webnovel_mt import glossary

WORK = pathlib.Path("/tmp/work")
DATA = WORK / "data"
EVAL = WORK / "eval"
SFT_DIR = str(WORK / "v21_sft")
cc_t2s = OpenCC("t2s")
rng = random.Random(202622)

def norm(s):
    return re.sub(r"\s+", "", s)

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

novel_gloss = json.loads((DATA / "novel_glossaries.json").read_text(encoding="utf-8"))
pool_rows = [json.loads(ln) for ln in (DATA / "pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
pool_rows = [r for r in pool_rows if not leaks(r.get("zh_clean", r["zh"]))]
rng.shuffle(pool_rows)
en_pool = pool_rows[:1800]
ml_pool = pool_rows[1800:2700]

cls_distilled_ids = {json.loads(ln)["id"] for ln in (DATA / "distilled/classical_distill.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
cls_unseen = []
for ln in (DATA / "classical_src.jsonl").read_text(encoding="utf-8").splitlines():
    if not ln.strip():
        continue
    r = json.loads(ln)
    if r["id"] in cls_distilled_ids:
        continue
    zc = cc_t2s.convert(r["zh"])
    if leaks(r["zh"]) or leaks(zc):
        continue
    cls_unseen.append(dict(r, zh_clean=zc))
    if len(cls_unseen) >= 900:
        break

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

for idx, r in enumerate(cls_unseen):
    zc = r["zh_clean"]
    ents = glossary.entries_for(zc) if (idx % 10 < 7) else []
    prompt = glossary.build_prompt(r["zh"], ents) if ents else glossary.PLAIN.format(src=r["zh"])
    tasks.append({"kind": "classical", "zh": r["zh"], "zh_clean": zc, "en": "", "ents": ents, "prompt": prompt})

langs = ("fr", "pt", "es", "id", "ja", "ko")
for idx, r in enumerate(ml_pool):
    lg = langs[idx % 6]
    zc = r.get("zh_clean", r["zh"])
    lname = LANG_NAMES[lg][0] if ((idx // 6) % 2 == 0) else LANG_NAMES[lg][1]
    use_mg = (idx % 2 == 0)
    ents = glossary.entries_for(zc, glossary=MULTI_GLOSS[lg]) if use_mg else []
    tasks.append({
        "kind": "multilang", "lang": lg, "zh": zc, "zh_clean": zc, "en": "",
        "ents": ents, "prompt": glossary.build_prompt(zc, ents, target_lang=lname),
    })

print(f"[DPO-Gen] Prepared {len(tasks)} prompts (en={len(en_pool)}, cls={len(cls_unseen)}, ml={len(ml_pool)})", flush=True)

tok = AutoTokenizer.from_pretrained(SFT_DIR, trust_remote_code=True)
rendered = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], add_generation_prompt=True, tokenize=False) for t in tasks]

t0 = time.time()
try:
    from vllm import LLM, SamplingParams
    llm = LLM(model=SFT_DIR, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    sp_g = SamplingParams(temperature=0.0, max_tokens=700)
    sp_s = SamplingParams(n=5, temperature=0.85, top_p=0.95, max_tokens=700, seed=42)
    out_g = llm.generate(rendered, sp_g, use_tqdm=False)
    out_s = llm.generate(rendered, sp_s, use_tqdm=False)
    cands_all = [[og.outputs[0].text.strip()] + [o.text.strip() for o in os_.outputs] for og, os_ in zip(out_g, out_s)]
    print(f"[DPO-Gen] vLLM generated 6x candidates for {len(tasks)} prompts in {time.time()-t0:.1f}s", flush=True)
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
        mn = min(700, int(L * 1.7) + 40)
        with torch.no_grad():
            g = lm.generate(**enc, max_new_tokens=mn, do_sample=False)
            s = lm.generate(**enc, max_new_tokens=mn, do_sample=True, temperature=0.85, top_p=0.95, num_return_sequences=5)
        gs = [tok.decode(x[L:], skip_special_tokens=True).strip() for x in g]
        ss = [tok.decode(x[L:], skip_special_tokens=True).strip() for x in s]
        for k, i in enumerate(idx):
            cands_map[i] = [gs[k]] + ss[k * 5:(k + 1) * 5]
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
en_sc = ref_m.predict(en_data, batch_size=192, gpus=1, num_workers=0, progress_bar=False).scores
it = iter(en_sc)
for i in en_idx:
    rows[i]["scores"] = [round(float(next(it)), 4) for _ in rows[i]["cands"]]
del ref_m

qe_m = load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))
qe_data = [{"src": rows[i]["zh"], "mt": c} for i in qe_idx for c in rows[i]["cands"]]
qe_sc = qe_m.predict(qe_data, batch_size=192, gpus=1, num_workers=0, progress_bar=False).scores
it2 = iter(qe_sc)
for i in qe_idx:
    rows[i]["scores"] = [round(float(next(it2)), 4) for _ in rows[i]["cands"]]

with open(WORK / "dpo_scored.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[DPO-Score] Scored {len(rows)}x6 candidates in {time.time()-t0:.1f}s", flush=True)
'''

DPO_TRAIN_SCRIPT = r'''
import collections, json, os, pathlib, random, re, shutil, time
import torch
from huggingface_hub import HfApi
from langdetect import DetectorFactory, detect
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import perturb, windows

DetectorFactory.seed = 0
WORK = pathlib.Path("/tmp/work")
SFT_DIR = str(WORK / "v21_sft")
FINAL_DIR = WORK / "v21_18b_final"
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

def strict_nl(out: str, n_lines: int) -> bool:
    s = out.strip()
    return bool(s) and ("\n\n" not in s) and (s.count("\n") == n_lines - 1)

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
    grams = (
        collections.Counter(tuple(words[i:i + 6]) for i in range(max(0, len(words) - 5)))
        if lang not in ("ja", "ko")
        else collections.Counter(out[i:i + 16] for i in range(max(0, len(out) - 16)))
    )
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

tok = AutoTokenizer.from_pretrained(SFT_DIR, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    SFT_DIR, dtype=torch.bfloat16, device_map={"": 0},
    trust_remote_code=True, attn_implementation="sdpa",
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

def encode(prompt, answer):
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
        print(f"[DPO] step {step+1}/{n_steps} loss={acc['loss']:.3f} margin={acc['margin']:.2f} "
              f"win={acc['win']}/{total_pairs_step} ({time.time()-t0:.0f}s)", flush=True)

merged = model.merge_and_unload()
merged.config.use_cache = True
FINAL_DIR.mkdir(parents=True, exist_ok=True)
merged.save_pretrained(str(FINAL_DIR))
tok.save_pretrained(str(FINAL_DIR))
for fn in ("chat_template.jinja", "generation_config.json"):
    src = pathlib.Path(SFT_DIR) / fn
    if src.exists():
        shutil.copy2(src, FINAL_DIR / fn)

api = HfApi(token=TOKEN)
api.upload_folder(
    folder_path=str(FINAL_DIR), repo_id=TEACHER_REPO, repo_type="model",
    commit_message=f"feishengmt v2.1-1.8B final (SFT + {len(pairs)} strict multi-obj DPO pairs)",
)
summary = {
    "base": "hsilvosa/feishengmt",
    "sft_counts": json.loads((WORK / "sft_counts.json").read_text(encoding="utf-8")),
    "dpo_pairs": len(pairs),
    "dpo_steps": n_steps,
    "dpo_stats": dict(stats),
}
stats_p = WORK / "phase2b_v21_stats.json"
stats_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
api.upload_file(
    path_or_fileobj=str(stats_p),
    path_in_repo="results/phase2b_v21_stats.json",
    repo_id=WORK_REPO, repo_type="dataset",
)
print(f"[DPO] Uploaded final v2.1-1.8B to {TEACHER_REPO} (use_cache={merged.config.use_cache})", flush=True)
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
    for fn in ("classical_distill.jsonl", "term_distill.jsonl", "multilang_distill_qe85.jsonl"):
        p = hf_hub_download(WORK_REPO, f"data/distilled/{fn}", repo_type="dataset", token=TOKEN)
        shutil.copy2(p, dist_dir / fn)

    eval_dir = WORK / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("eval_holdout.jsonl", "eval_bwbtest.jsonl", "eval_own.jsonl",
               "ood_sample.json", "term_eval_v2.json", "multilang_prompts.json"):
        p = hf_hub_download(WORK_REPO, f"eval/{fn}", repo_type="dataset", token=TOKEN)
        shutil.copy2(p, eval_dir / fn)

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
        "q = load_from_checkpoint(download_model('Unbabel/wmt20-comet-qe-da')); "
        "print('COMET preflight OK:', "
        "m.predict([{'src':'你好','mt':'Hello','ref':'Hello'}], batch_size=1, gpus=1, num_workers=0, progress_bar=False).scores, "
        "q.predict([{'src':'你好','mt':'Hello'}], batch_size=1, gpus=1, num_workers=0, progress_bar=False).scores)",
    ], env=env_comet, check=True)

    subprocess.run(["uv", "venv", "/tmp/venv_tr"], check=True)
    subprocess.run([
        "uv", "pip", "install", "--python", "/tmp/venv_tr/bin/python",
        "torch", "transformers>=5.6", "peft", "safetensors", "accelerate", "pyarrow",
        "sacrebleu", "langdetect", "opencc-python-reimplemented", "huggingface_hub",
    ], check=True)
    subprocess.run(["uv", "pip", "install", "--python", "/tmp/venv_tr/bin/python", "--no-deps", "-e", str(WORK / "repo")], check=True)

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

    el = round(time.time() - t0, 1)
    print(f"=== PHASE 2B COMPLETE (NO REMOTE EVAL) in {el}s ===", flush=True)


if __name__ == "__main__":
    main()
