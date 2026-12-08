"""Phase 4 Step 1: Download verified v2.2-1.8B & v2-mini-1.2B checkpoints from private HF repos,
verify integrity (use_cache, layers, intermediate_size, tokenizer SHA256), and build
leak-free 300-sample imatrix calibration file (240 EN + 60 ML).
"""
import collections
import hashlib
import json
import os
import pathlib
import random
import re
import tarfile

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from webnovel_mt import glossary, perturb

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPORT = ROOT / "work" / "v2" / "export"
EVAL_DIR = ROOT / "work" / "v2" / "eval"
EXPECTED_TOK_SHA256 = "b475bbef1b0b2fd57dcb865332b546475bd1ede2deb3bb91bafd0c047a8a530a"
LANG_NAMES = {
    "fr": ("法语", "French"),
    "pt": ("葡萄牙语", "Portuguese"),
    "es": ("西班牙语", "Spanish"),
    "id": ("印尼语", "Indonesian"),
    "ja": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
}


def load_hf_token() -> str:
    env_p = ROOT / ".env"
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln.startswith("HF_TOKEN="):
                tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                if tok:
                    return tok
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN not found in .env or environment")
    return tok


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_leak_guard():
    def norm(s: str) -> str:
        return re.sub(r"\s+", "", s)

    texts = []
    for fn in ("eval_holdout.jsonl", "eval_bwbtest.jsonl", "eval_own.jsonl"):
        for ln in (EVAL_DIR / fn).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                texts.extend([r.get("zh", ""), r.get("zh_clean", "")])
    for it in json.loads((EVAL_DIR / "ood_sample.json").read_text(encoding="utf-8")):
        texts.append(it.get("zh", ""))
    for it in json.loads((EVAL_DIR / "term_eval_v2.json").read_text(encoding="utf-8"))["items"]:
        texts.append(it["zh"])
    for it in json.loads((EVAL_DIR / "multilang_prompts.json").read_text(encoding="utf-8")):
        texts.append(it["zh"])

    shingles, short = set(), set()
    for txt in texts:
        t = norm(txt)
        if not t:
            continue
        short.add(t)
        for s in re.split(r"[.。！？\n]+", txt):
            ns = norm(s)
            if len(ns) >= 8:
                short.add(ns)
        for i in range(0, max(0, len(t) - 19)):
            shingles.add(hash(t[i:i + 20]))

    def leaks(zh: str) -> bool:
        t = norm(zh)
        if not t or t in short:
            return True
        for s in re.split(r"[.。！？\n]+", zh):
            ns = norm(s)
            if len(ns) >= 8 and ns in short:
                return True
        return any(hash(t[i:i + 20]) in shingles for i in range(0, max(0, len(t) - 19)))

    return leaks


def verify_checkpoint(model_dir: pathlib.Path, expected_layers: int, expected_intermediate: int):
    req = ("config.json", "model.safetensors", "tokenizer.json", "chat_template.jinja", "generation_config.json")
    for fn in req:
        assert (model_dir / fn).exists(), f"Missing {fn} in {model_dir}"
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg.get("use_cache") is True, f"use_cache != True in {model_dir}: {cfg.get('use_cache')}"
    assert cfg.get("num_hidden_layers") == expected_layers, f"layers mismatch in {model_dir}: {cfg.get('num_hidden_layers')}"
    assert cfg.get("intermediate_size") == expected_intermediate, f"intermediate mismatch in {model_dir}: {cfg.get('intermediate_size')}"
    tok_hash = sha256_file(model_dir / "tokenizer.json")
    assert tok_hash == EXPECTED_TOK_SHA256, f"tokenizer.json sha256 mismatch in {model_dir}: {tok_hash}"
    print(
        f"[Verify] {model_dir.name}: layers={cfg['num_hidden_layers']} I={cfg['intermediate_size']} "
        f"use_cache={cfg['use_cache']} tok_sha256=OK ({(model_dir / 'model.safetensors').stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


def build_imatrix_cal(tok):
    leaks = build_leak_guard()
    rng = random.Random(202604)

    tar_p = ROOT / "work" / "v2" / "v2_base_data.tar.gz"
    pool_rows = []
    with tarfile.open(tar_p, "r:gz") as tf:
        mem = next(m for m in tf.getmembers() if m.name.endswith("pool.jsonl"))
        f = tf.extractfile(mem)
        for raw_ln in f:
            ln = raw_ln.decode("utf-8").strip()
            if not ln:
                continue
            r = json.loads(ln)
            zc = r.get("zh_clean", r["zh"])
            if 80 <= len(zc) <= 600 and not leaks(r["zh"]) and not leaks(zc):
                pool_rows.append(r)

    rng.shuffle(pool_rows)
    en_picked = pool_rows[:240]
    assert len(en_picked) == 240, f"Only {len(en_picked)} EN rows from pool.jsonl"

    ml_p = ROOT / "work" / "v2" / "multilang_distill_qe85.jsonl"
    ml_by_lang = collections.defaultdict(list)
    for ln in ml_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if not leaks(r["zh"]):
            ml_by_lang[r["lang"]].append(r)
    ml_picked = []
    for lg in ("fr", "pt", "es", "id", "ja", "ko"):
        grp = ml_by_lang[lg]
        rng.shuffle(grp)
        assert len(grp) >= 10, f"Too few ML rows for {lg}: {len(grp)}"
        ml_picked.extend(grp[:10])

    # Double-check zero leak across all 300 selected inputs
    assert not any(leaks(r["zh"]) for r in en_picked + ml_picked), "Leak detected in imatrix_cal!"

    chat_tpl = (EXPORT / "v22_18b_hf" / "chat_template.jinja").read_text(encoding="utf-8")
    tok.chat_template = chat_tpl

    rendered = []
    for idx, r in enumerate(en_picked):
        zc = r.get("zh_clean", r["zh"])
        ents = glossary.entries_for(zc, ref=r["en"]) if (idx % 2 == 0) else []
        p = glossary.build_prompt(r["zh"], ents)
        a = perturb.smart_quotes(r["en"].strip())
        txt = tok.apply_chat_template(
            [{"role": "user", "content": p}, {"role": "assistant", "content": a}],
            tokenize=False,
        )
        rendered.append(txt.strip())

    for idx, r in enumerate(ml_picked):
        lg = r["lang"]
        kind_idx = 0 if r.get("lang_name_kind", "zh") == "zh" else 1
        lname = LANG_NAMES[lg][kind_idx]
        ents = [tuple(x) for x in r.get("ents", [])] if (idx % 2 == 0) else []
        p = glossary.build_prompt(r["zh"], ents, target_lang=lname)
        a = r["target"].strip()
        txt = tok.apply_chat_template(
            [{"role": "user", "content": p}, {"role": "assistant", "content": a}],
            tokenize=False,
        )
        rendered.append(txt.strip())

    rng.shuffle(rendered)
    cal_p = EXPORT / "imatrix_cal.txt"
    cal_text = "\n\n".join(rendered) + "\n"
    cal_p.write_text(cal_text, encoding="utf-8")
    n_tokens = len(tok.encode(cal_text, add_special_tokens=False))
    print(f"[Cal] Wrote 300 leak-free examples (240 EN + 60 ML) -> {cal_p} (~{n_tokens:,} tokens, {cal_p.stat().st_size/1024:.1f} KB)", flush=True)


def main():
    EXPORT.mkdir(parents=True, exist_ok=True)
    token = load_hf_token()

    v22_dir = EXPORT / "v22_18b_hf"
    mini_dir = EXPORT / "v2_mini_hf"
    if not (v22_dir / "model.safetensors").exists():
        print("[DL] Downloading hsilvosa/feishengmt-v2-18b ...", flush=True)
        snapshot_download("hsilvosa/feishengmt-v2-18b", local_dir=str(v22_dir), token=token)
    if not (mini_dir / "model.safetensors").exists():
        print("[DL] Downloading hsilvosa/feishengmt-v2-mini ...", flush=True)
        snapshot_download("hsilvosa/feishengmt-v2-mini", local_dir=str(mini_dir), token=token)

    verify_checkpoint(v22_dir, expected_layers=32, expected_intermediate=6144)
    verify_checkpoint(mini_dir, expected_layers=24, expected_intermediate=4608)

    hymt_tok_dir = pathlib.Path.home() / ".cache/huggingface/hub/models--tencent--Hy-MT2-1.8B/snapshots/9a341cd1b679d3efd23b46e847b01745a71ed792"
    tok = AutoTokenizer.from_pretrained(str(hymt_tok_dir), trust_remote_code=True)
    build_imatrix_cal(tok)


if __name__ == "__main__":
    main()
