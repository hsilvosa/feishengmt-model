"""LoRA fine-tuning loop for ZH->EN translation (no trl). Trains on train splits only.

Usage: python train_lora.py hy --n_sent 5000 --n_para 1000 [--n_chap 100] --out ft_x [--steps N]
Leakage guard: any training example sharing a 20-char ZH shingle with the evaluation sample (sample.json) or the
evaluation chapters (eval_chapters.json, if present) is dropped before sampling.
Loss is computed only on answer tokens, in chunks (lm_head + CE under checkpointing) so 6k-token chapters fit in 12 GB.
The 2k/5k/10k/20k data-curve runs used earlier revisions of this script; they are equivalent to running it without --gloss/--boost.
"""
import argparse
import json
import os
import random
import re
import time

import pyarrow as pa
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from webnovel_mt import config, glossary, perturb

ROOT = str(config.corpus_root())
MT = str(config.WORK)
CONFIGS = {
    "hy": dict(repo="tencent/Hy-MT2-1.8B", think=None,
               prompt="将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"),
    "index": dict(repo="IndexTeam/Index-Translate-2B", think=False,
                  prompt="请将以下文本翻译为英语，直接输出翻译结果，不要进行任何解释。\n\n{src}"),
}


ap = argparse.ArgumentParser()
ap.add_argument("--gloss", action="store_true", help="inject glossary entries (respected by the reference) in the prompt")
ap.add_argument("--boost", action="store_true", help="add every remaining honorific segment from the train pool")
ap.add_argument("model")
ap.add_argument("--n_sent", type=int, default=5000)
ap.add_argument("--n_para", type=int, default=1000)
ap.add_argument("--n_chap", type=int, default=0)
ap.add_argument("--blocks", default="", help="JSONL of paragraph windows from scripts/prepare/build_dataset.py")
ap.add_argument("--multi", default="", help="JSONL of targets in other languages from scripts/prepare/build_multilang.py")
ap.add_argument("--init", default="", help="LoRA adapter to continue training from (instead of a fresh one)")
ap.add_argument("--zhname_share", type=float, default=0.0,
                help="share of ZH->EN prompts that name the language in Chinese (英语) instead of English")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--tok_budget", type=int, default=2048, help="max padded tokens per micro-batch")
ap.add_argument("--accum", type=int, default=6)
ap.add_argument("--out", default="")
args = ap.parse_args()
cfg = CONFIGS[args.model]
rng = random.Random(0)
K = 20


def read(p):
    return pa.ipc.open_stream(pa.memory_map(p)).read_all().to_pylist()


def norm(s):
    return re.sub(r"\s+", "", s)


def shingles(text):
    t = norm(text)
    return [hash(t[i:i + K]) for i in range(0, max(0, len(t) - K + 1))]


# ---- leakage guard -------------------------------------------------------------------------------------
eval_items = json.load(open(f"{MT}/sample.json", encoding="utf-8"))
if os.path.exists(f"{MT}/eval_chapters.json"):
    eval_items += json.load(open(f"{MT}/eval_chapters.json", encoding="utf-8"))
eval_sh, eval_short = set(), set()
for it in eval_items:
    eval_sh.update(shingles(it["zh"]))
    eval_short.add(norm(it["zh"]))
    eval_short.update(norm(s) for s in re.split(r"[.。]\s*", it["zh"]) if len(s) >= 8)


def leaks(zh):
    n = norm(zh)
    if n in eval_short or any(norm(s) in eval_short for s in re.split(r"[.。]\s*", zh) if len(s) >= 8):
        return True
    return any(h in eval_sh for h in shingles(zh))


def draw(rows, n, ok, name):
    rows = list(rows)
    rng.shuffle(rows)
    out, dropped = [], 0
    for r in rows:
        if len(out) >= n:
            break
        if not ok(r):
            continue
        if leaks(r["zh"]):
            dropped += 1
            continue
        out.append(r)
    print(f"{name}: drew {len(out)} (requested {n}), skipped {dropped} leaking", flush=True)
    return out


data = []
if args.n_sent:
    sent_rows = read(f"{ROOT}/wuxia_selected_100000_v2/train/data-00000-of-00001.arrow")
    data += draw(sent_rows, args.n_sent,
                 lambda r: 10 <= len(r["zh"]) <= 150 and r["en"].strip(), "sentences")
    if args.boost:  # all remaining honorific / address-term segments, so the rare terms get enough signal
        HON = ("前辈", "晚辈", "道友", "师兄", "师弟", "师姐", "师妹", "师叔", "贤侄", "贤弟")
        have = {r["zh"] for r in data}
        extra = [r for r in sent_rows if any(t in r["zh"] for t in HON) and r["zh"] not in have
                 and 10 <= len(r["zh"]) <= 150 and r["en"].strip() and not leaks(r["zh"])]
        print(f"boost: +{len(extra)} honorific segments", flush=True)
        data += extra
if args.n_para:
    data += draw(read(f"{ROOT}/chunk_data/train/data-00000-of-00001.arrow"), args.n_para,
                 lambda r: 150 <= len(r["zh"]) <= 400 and r["en"].strip(), "paragraphs")
if args.n_chap:
    data += draw(read(f"{ROOT}/chapter_data/train/data-00000-of-00001.arrow"), args.n_chap,
                 lambda r: 2000 <= len(r["zh"]) <= 4500 and r["en"].strip(), "chapters")
if args.blocks:
    # windows already carry perturbed sources; the leakage guard looks at the clean text (zh_clean)
    with open(args.blocks, encoding="utf-8") as f:
        win = [json.loads(line) for line in f]
    kept = [r for r in win if not leaks(r["zh_clean"])]
    print(f"windows: {len(kept)} of {len(win)} ({len(win) - len(kept)} dropped as leaking)", flush=True)
    data += kept
if args.multi:
    # targets in other languages made by the model itself; the Chinese side is perturbed like the ZH->EN windows
    LANG_NAMES = {"fr": ("法语", "French"), "pt": ("葡萄牙语", "Portuguese"), "es": ("西班牙语", "Spanish"),
                  "id": ("印尼语", "Indonesian"), "ja": ("日语", "Japanese"), "ko": ("韩语", "Korean")}
    with open(args.multi, encoding="utf-8") as f:
        multi = [json.loads(line) for line in f if line.strip()]
    kept_multi, per_lang = [], {}
    for r in multi:
        if leaks(r["zh"]):
            continue
        zh, roll = r["zh"], rng.random()
        if roll < 0.25:
            zh = perturb.to_script(zh, rng.choice(perturb.SCRIPTS))
        elif roll < 0.40:
            zh = perturb.to_quote_style(zh, "corner")
        kept_multi.append({"lang": r["lang"], "zh": zh, "zh_clean": r["zh"], "target": r["target"]})
        per_lang[r["lang"]] = per_lang.get(r["lang"], 0) + 1
    print(f"multilingual examples: {len(kept_multi)} of {len(multi)} {per_lang}", flush=True)
    data += kept_multi

tok = AutoTokenizer.from_pretrained(cfg["repo"], trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(cfg["repo"], dtype=torch.bfloat16, device_map={"": 0},
                                             trust_remote_code=True, attn_implementation="sdpa")
print("attention implementation:", model.config._attn_implementation, flush=True)
eos = model.generation_config.eos_token_id
eos = eos[0] if isinstance(eos, list) else eos
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
if args.init:
    model = PeftModel.from_pretrained(model, args.init, is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
causal = model.base_model.model  # the underlying *ForCausalLM


def encode(r):
    kw = dict(add_generation_prompt=True, tokenize=False)
    if cfg["think"] is False:
        kw["enable_thinking"] = False
    if "lang" in r:  # another target language: no glossary, the language named in Chinese or in English
        name = rng.choice(LANG_NAMES[r["lang"]])
        content = f"将以下文本翻译为{name}，注意只需要输出翻译后的结果，不要额外解释：\n\n{r['zh']}"
        en_target = r["target"]
    elif args.gloss:
        g = r.get("zh_clean", r["zh"])  # glossary terms are simplified: look them up in the clean text
        en_target = glossary.normalize_ref(g, r["en"])
        content = glossary.build_prompt(r["zh"], glossary.entries_for(g, ref=en_target))
    else:
        en_target = r["en"]
        content = cfg["prompt"].format(src=r["zh"])
    if "lang" not in r and args.zhname_share and rng.random() < args.zhname_share:
        content = content.replace("翻译为English", "翻译为英语", 1)
    prompt = tok.apply_chat_template([{"role": "user", "content": content}], **kw)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(en_target.strip(), add_special_tokens=False)["input_ids"] + [eos]
    ids, labels = p + a, [-100] * len(p) + a
    return ids[:8192], labels[:8192]


enc = [encode(r) for r in data]
if args.gloss:
    def gz(r):
        return r.get("zh_clean", r["zh"])

    en_rows = [r for r in data if "lang" not in r]
    n_ent = sum(1 for r in en_rows if glossary.entries_for(gz(r), ref=glossary.normalize_ref(gz(r), r["en"])))
    n_norm = sum(1 for r in en_rows if glossary.normalize_ref(gz(r), r["en"]) != r["en"])
    print(f"examples with glossary entries in the prompt: {n_ent}/{len(en_rows)}; references rewritten to the "
          f"school-term convention: {n_norm}", flush=True)
print("examples:", len(enc), "mean tokens/example:", round(sum(len(i) for i, _ in enc) / len(enc)),
      "total tokens:", sum(len(i) for i, _ in enc), "max:", max(len(i) for i, _ in enc), flush=True)


def batches():
    idx = list(range(len(enc)))
    rng.shuffle(idx)
    chunks = [sorted(idx[i:i + 256], key=lambda j: len(enc[j][0])) for i in range(0, len(idx), 256)]
    out = []
    for ch in chunks:
        cur = []
        for j in ch:
            if cur and (len(cur) + 1) * len(enc[j][0]) > args.tok_budget:
                out.append(cur)
                cur = []
            cur.append(j)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def collate(b):
    L = max(len(enc[j][0]) for j in b)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    ids = torch.full((len(b), L), pad)
    lab = torch.full((len(b), L), -100)
    att = torch.zeros((len(b), L), dtype=torch.long)
    for k, j in enumerate(b):
        i, l = enc[j]
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids.cuda(), lab.cuda(), att.cuda()


def ce_chunk(h, y):
    return torch.nn.functional.cross_entropy(causal.lm_head(h).float(), y, reduction="sum")


def loss_sum(ids, lab, att):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hid = causal.model(input_ids=ids, attention_mask=att).last_hidden_state
    m = lab[:, 1:] != -100
    h, y = hid[:, :-1][m], lab[:, 1:][m]
    tot = 0.0
    for s in range(0, h.size(0), 1024):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot = tot + checkpoint(ce_chunk, h[s:s + 1024], y[s:s + 1024], use_reentrant=False)
    return tot


params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
all_mb = [mb for _ in range(args.epochs) for mb in batches()]
n_steps = len(all_mb) // args.accum
if args.steps:
    n_steps = min(n_steps, args.steps)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * n_steps))) * max(0.0, 1 - s / max(1, n_steps)))
print(f"micro-batches: {len(all_mb)}, optimizer steps planned: {n_steps}", flush=True)

model.train()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
real_tok = pad_tok = 0
for step in range(n_steps):
    mbs = all_mb[step * args.accum:(step + 1) * args.accum]
    n_lab = sum(sum(1 for x in enc[j][1] if x != -100) for mb in mbs for j in mb)
    tot = 0.0
    for mb in mbs:
        ids, lab, att = collate(mb)
        loss = loss_sum(ids, lab, att) / n_lab
        loss.backward()
        tot += loss.item()
        real_tok += int(att.sum())
        pad_tok += ids.numel()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    el = time.time() - t0
    if step % 5 == 0 or step == n_steps - 1:
        print(f"step {step + 1}/{n_steps} loss {tot:.3f} elapsed {el:.0f}s real {real_tok / el:.0f} tok/s "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)

el = time.time() - t0
print(json.dumps(dict(model=args.model, steps=n_steps, seconds=round(el), real_tok_per_s=round(real_tok / el),
                      peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))))
if args.out:
    model.save_pretrained(args.out)
    print("saved adapter to", args.out)
