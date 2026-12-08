"""Build Phase 1 expanded source pools locally with strict 20-char shingle anti-leakage guard.

Outputs in work/v2/:
  - classical_src.jsonl     (~15,000 Traditional/classical windows from wuxia-library)
  - multilang_src.jsonl     (14,400 windows: 2,400 x 6 languages with multilang glossary matches)
  - term_distill_src.jsonl  (15,000 term- & dialogue-rich windows: 80% core+novel, 20% preset overrides)
Also audits unused BWB books in data/train/train outside scale_train pool & holdout.
"""
import collections
import json
import pathlib
import random
import re

from webnovel_mt import glossary, windows

ROOT = pathlib.Path(__file__).resolve().parents[2]
MT_EVAL = pathlib.Path(r"C:\Users\Usuario\mt-eval")
WUXIA_LIB = pathlib.Path(r"C:\Users\Usuario\Desktop\PORTFOLIO\wuxia-library\library")
WORK_V2 = ROOT / "work" / "v2"
WORK_V2.mkdir(parents=True, exist_ok=True)

CJK = re.compile(r"[\u4e00-\u9fff]")
CHAP_HEAD = re.compile(r"^\s*第[零一二三四五六七八九十百千万两\d]+\s*[章回卷节集篇]")


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def build_leak_shingles() -> tuple[set[str], set[str]]:
    texts = []
    for p in (
        MT_EVAL / "work_bwb" / "eval_holdout.jsonl",
        MT_EVAL / "work_bwb" / "eval_bwbtest.jsonl",
        MT_EVAL / "work_bwb" / "eval_own.jsonl",
    ):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                texts.extend([r.get("zh", ""), r.get("zh_clean", "")])
    for p in (
        MT_EVAL / "work_ood" / "sample.json",
        MT_EVAL / "sample.json",
        MT_EVAL / "eval_chapters.json",
    ):
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                texts.append(it.get("zh", ""))
    tv2 = ROOT / "results" / "term_eval_v2.json"
    if tv2.exists():
        for it in json.loads(tv2.read_text(encoding="utf-8"))["items"]:
            texts.append(it["zh"])
    mlp = WORK_V2 / "multilang_prompts.json"
    if mlp.exists():
        for it in json.loads(mlp.read_text(encoding="utf-8")):
            texts.append(it["zh"])
    for p in (ROOT / "data" / "test").rglob("*.chs.txt"):
        texts.extend(ln for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())

    shingles, exact_short = set(), set()
    for txt in texts:
        t = norm(txt)
        if not t:
            continue
        exact_short.add(t)
        for s in re.split(r"[.。！？\n]+", txt):
            ns = norm(s)
            if len(ns) >= 8:
                exact_short.add(ns)
        for i in range(0, max(0, len(t) - 19)):
            shingles.add(t[i:i + 20])
    return shingles, exact_short


def leaks(zh: str, sh: set[str], short: set[str]) -> bool:
    t = norm(zh)
    if t in short:
        return True
    for s in re.split(r"[.。！？\n]+", zh):
        ns = norm(s)
        if len(ns) >= 8 and ns in short:
            return True
    return any(t[i:i + 20] in sh for i in range(0, max(0, len(t) - 19)))


def clean_balanced_window(text: str) -> bool:
    if text.count("“") != text.count("”"):
        return False
    if text.count("「") != text.count("」"):
        return False
    if text.count("『") != text.count("』"):
        return False
    return True


def build_classical_pool(sh: set[str], short: set[str], target: int = 15000, cap_chars: int = 420):
    rng = random.Random(42)
    per_book = {}
    files = sorted(WUXIA_LIB.glob("*.json"))
    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        novel = data.get("work") or fp.stem
        book_wins = []
        for ch in data.get("chapters", []):
            raw = ch.get("text", "")
            paras = []
            for ln in raw.splitlines():
                ln = ln.replace("\u3000", " ").strip()
                if not ln or len(ln) < 6 or CHAP_HEAD.match(ln):
                    continue
                if len(CJK.findall(ln)) < 4:
                    continue
                paras.append(ln)
            cur = ""
            for p in paras:
                cand = f"{cur}\n{p}" if cur else p
                if cur and len(cand) > cap_chars:
                    if 80 <= len(cur) <= 450 and clean_balanced_window(cur) and not leaks(cur, sh, short):
                        book_wins.append((ch.get("index", 0), cur))
                    cur = p
                else:
                    cur = cand
            if cur and 80 <= len(cur) <= 450 and clean_balanced_window(cur) and not leaks(cur, sh, short):
                book_wins.append((ch.get("index", 0), cur))
        if book_wins:
            rng.shuffle(book_wins)
            per_book[novel] = book_wins

    selected = []
    active = list(per_book.keys())
    rng.shuffle(active)
    while len(selected) < target and active:
        for nv in list(active):
            if not per_book[nv]:
                active.remove(nv)
                continue
            ch_idx, txt = per_book[nv].pop()
            selected.append({
                "id": f"cls-{len(selected):05d}",
                "novel": nv,
                "chapter": str(ch_idx),
                "zh": txt,
                "trad": True,
            })
            if len(selected) >= target:
                break

    out_p = WORK_V2 / "classical_src.jsonl"
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in selected) + "\n", encoding="utf-8")
    print(f"[Pool A classical] {len(selected)} windows across {len(per_book)} books -> {out_p}")
    return len(selected)


def load_clean_src_windows(sh: set[str], short: set[str]):
    seen_zh = set()
    rows = []
    for src_p in (
        MT_EVAL / "work_blocks" / "dataset_final" / "final_train.jsonl",
        MT_EVAL / "work_bwb" / "scale_train.jsonl",
    ):
        with open(src_p, encoding="utf-8") as f:
            for idx, ln in enumerate(f):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                zh_c = r.get("zh_clean", r["zh"])
                if not (60 <= len(zh_c) <= 450):
                    continue
                k = norm(zh_c)
                if k in seen_zh or leaks(zh_c, sh, short):
                    continue
                seen_zh.add(k)
                rows.append({
                    "id": r.get("id", f"{r.get('novel', 'w')}-{idx}"),
                    "novel": r.get("novel", ""),
                    "chapter": str(r.get("chapter", "")),
                    "zh": r["zh"],
                    "zh_clean": zh_c,
                    "en": r.get("en", ""),
                })
    print(f"Loaded {len(rows)} unique leak-free source windows from final_train + scale_train")
    return rows


def build_multilang_pool(rows, per_lang: int = 2400):
    rng = random.Random(101)
    langs = ("fr", "pt", "es", "id", "ja", "ko")
    mg = {lg: glossary.load_multilang_glossary(lg) for lg in langs}
    all_mg_keys = set().union(*mg.values())

    rich = [r for r in rows if any(t in r["zh_clean"] for t in all_mg_keys) and 70 <= len(r["zh_clean"]) <= 380]
    plain = [r for r in rows if 70 <= len(r["zh_clean"]) <= 380]
    rng.shuffle(rich)
    rng.shuffle(plain)

    out = []
    counts = {}
    for li, lg in enumerate(langs):
        # Mix 60% term-bearing + 40% general windows across distinct offsets per language
        half = int(per_lang * 0.6)
        chosen = []
        used_ids = set()
        r_off = (li * half) % max(1, len(rich))
        for r in (rich[r_off:] + rich[:r_off]):
            ents = glossary.entries_for(r["zh_clean"], glossary=mg[lg])
            if ents:
                chosen.append((r, ents))
                used_ids.add(r["id"])
                if len(chosen) >= half:
                    break
        p_off = (li * per_lang) % max(1, len(plain))
        for r in (plain[p_off:] + plain[:p_off]):
            if r["id"] in used_ids:
                continue
            ents = glossary.entries_for(r["zh_clean"], glossary=mg[lg])
            chosen.append((r, ents))
            used_ids.add(r["id"])
            if len(chosen) >= per_lang:
                break
        counts[lg] = len(chosen)
        for k, (r, ents) in enumerate(chosen):
            out.append({
                "id": f"ml-{lg}-{k:04d}",
                "lang": lg,
                "novel": r["novel"],
                "zh": r["zh_clean"],
                "ents": ents,
            })

    out_p = WORK_V2 / "multilang_src.jsonl"
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print(f"[Pool B multilang] {len(out)} windows {counts} -> {out_p}")
    return len(out)


def build_term_distill_pool(rows, target: int = 15000):
    rng = random.Random(202)
    ng_p = ROOT / "work" / "v13" / "novel_glossaries.json"
    novel_gloss = json.loads(ng_p.read_text(encoding="utf-8")) if ng_p.exists() else {}
    presets = {name: glossary.load_glossary(name) for name in ("martial", "ri", "pinyin")}
    preset_diff_keys = {
        name: {k for k, v in pmap.items() if glossary.GLOSSARY.get(k) != v}
        for name, pmap in presets.items()
    }

    scored = []
    for r in rows:
        zc = r["zh_clean"]
        extra_raw = novel_gloss.get(r["novel"], {})
        extra = {k: v for k, v in extra_raw.items() if k in zc}
        ents = glossary.entries_for(zc, extra=extra or None)
        tu = glossary.time_units(zc)
        n_dial = 1 if ("“" in zc or "「" in zc) else 0
        n_para = min(2, zc.count("\n"))
        score = 2 * len(ents) + 3 * len(tu) + 2 * len(extra) + n_dial + n_para
        if score >= 3:
            scored.append((score, r, extra))

    # Diversify across novels (max 400 per novel)
    scored.sort(key=lambda x: (-x[0], x[1]["id"]))
    per_novel = collections.Counter()
    picked = []
    for sc, r, extra in scored:
        nv = r["novel"] or "unknown"
        if per_novel[nv] >= 400:
            continue
        per_novel[nv] += 1
        picked.append((r, extra))
        if len(picked) >= target:
            break

    preset_names = ("martial", "ri", "pinyin")
    out = []
    preset_counts = collections.Counter()
    for r, extra in picked:
        zc = r["zh_clean"]
        chosen_preset = "core"
        if rng.random() < 0.20:
            cands = [pn for pn in preset_names if any(k in zc for k in preset_diff_keys[pn])]
            if cands:
                chosen_preset = rng.choice(cands)
        gmap = glossary.GLOSSARY if chosen_preset == "core" else presets[chosen_preset]
        ents = glossary.entries_for(zc, extra=extra or None, glossary=gmap)
        preset_counts[chosen_preset] += 1
        out.append({
            "id": r["id"],
            "novel": r["novel"],
            "chapter": r["chapter"],
            "zh": r["zh"],
            "zh_clean": zc,
            "en": r["en"],
            "preset": chosen_preset,
            "ents": ents,
        })

    out_p = WORK_V2 / "term_distill_src.jsonl"
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print(f"[Pool C term_distill] {len(out)} windows presets={dict(preset_counts)} -> {out_p}")
    return len(out)


def audit_unused_bwb():
    bwb_sum = MT_EVAL / "work_bwb" / "build_summary.json"
    used_pool = set()
    holdout = {381, 33, 225, 310, 300, 15, 118, 16, 193, 181}
    ours = {143, 293, 370}
    if bwb_sum.exists():
        d = json.loads(bwb_sum.read_text(encoding="utf-8"))
        used_pool = set(d.get("pool", []))
        holdout = set(d.get("holdout", holdout))
    meta_p = ROOT / "data" / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else []
    genre_re = re.compile(r"Wuxia|Xianxia|Xuanhuan|Martial Arts")
    meta_by_id = {m.get("id"): m for m in meta if isinstance(m, dict) and "id" in m} if isinstance(meta, list) else {}

    tdir = ROOT / "data" / "train" / "train"
    total_chs = unused_all = unused_genre = 0
    for p in tdir.glob("*.chs"):
        if not p.stem.isdigit() or not p.with_suffix(".enu").exists():
            continue
        bid = int(p.stem)
        total_chs += 1
        if bid not in used_pool and bid not in holdout and bid not in ours:
            unused_all += 1
            m = meta_by_id.get(bid, {})
            if genre_re.search(str(m)):
                unused_genre += 1
    print(f"[BWB train audit] total={total_chs} books | used_pool={len(used_pool)} | unused_non_holdout={unused_all} (genre_meta_hits={unused_genre})")


def main():
    sh, short = build_leak_shingles()
    print(f"Leakage guard built: {len(sh)} 20-char shingles, {len(short)} exact short segments")
    build_classical_pool(sh, short, target=15000)
    rows = load_clean_src_windows(sh, short)
    build_multilang_pool(rows, per_lang=2400)
    build_term_distill_pool(rows, target=15000)
    audit_unused_bwb()


if __name__ == "__main__":
    main()
