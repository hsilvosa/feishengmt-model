"""Structural check on the public-domain library (no references): does the pipeline keep dialogue intact on real texts?

For hard excerpts of each work (the first chapters with the most paragraphs that open or close a quote without the other
mark) it translates with the paragraph-window pipeline (--model/--adapter) and, with --legacy, with today's docmt pipeline,
and reports per excerpt: quotes in the source vs the output, unbalanced output, Chinese left, paragraph count. It also
prints the full English of the excerpt the user first reported (the shopkeeper's quote that is left open at a paragraph end).

Usage: python library_check.py --name NAME --library 'GLOB' [--model DIR] [--adapter DIR] [--legacy DIR_OF_MERGED_MODEL]
"""
import argparse
import glob
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from webnovel_mt import config, docmt, glossary, perturb, windows

LIB = os.environ.get("WUXIA_LIBRARY", "")  # glob of the library JSON files (one per work: title_en or work, chapters[].text)
WORKS = ["Travels of Lao Can", "Dream of the Red Chamber", "Seven Heroes", "Tale of Heroic Sons", "Strange Tales"]
CJK = re.compile(r"[\u4e00-\u9fff]")
OPEN = "“「"


def lopsided(line):
    return sum(c in OPEN for c in line) != sum(c in "”」" for c in line)


def excerpts(chars=2500):
    out = []
    for path in sorted(glob.glob(LIB)):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        name = d.get("title_en") or d["work"]
        if not any(w in name for w in WORKS):
            continue
        best = (-1, 0, "")
        for ch in d["chapters"][:25]:
            lines = [x.replace("\u3000", " ").strip() for x in ch["text"].split("\n") if x.strip()]
            lines = [x for x in lines if not x.startswith("==")]
            text, acc = [], 0
            for x in lines[1:]:
                if acc + len(x) > chars:
                    break
                text.append(x)
                acc += len(x)
            score = sum(lopsided(x) for x in text)
            if score > best[0]:
                best = (score, ch["index"], "\n".join(text))
        out.append({"work": name, "chapter": best[1], "lopsided": best[0], "zh": best[2]})
    return out


def runner(model, adapter, batch=12):
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if adapter:
        from peft import PeftModel

        lm = PeftModel.from_pretrained(lm, adapter).merge_and_unload()
    lm.eval()

    def run(prompts):
        out = {}
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": prompts[i]}], add_generation_prompt=True,
                                             tokenize=False) for i in idx]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
            with torch.no_grad():
                gen = lm.generate(**enc, max_new_tokens=min(1400, int(enc["input_ids"].shape[1] * 1.7) + 40), do_sample=False)
            for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
                out[i] = tok.decode(g, skip_special_tokens=True).strip()
        return [out[i] for i in range(len(prompts))]

    return run


def legacy(text, run):
    plans = [docmt.pieces(line) if line.strip() else [] for line in text.split("\n")]
    outs = iter(run([glossary.build_prompt(p[0], glossary.entries_for(p[0])) for plan in plans for p in plan]))
    return "\n".join(docmt.assemble(plan, [next(outs) for _ in plan]) if plan else "" for plan in plans)


def report(label, src, hyp):
    o = perturb.smart_quotes(hyp)
    return {"label": label, "quotes_src": windows.count_open(src), "quotes_out": windows.count_open(o),
            "unbalanced": windows.net_open(o) != 0, "chinese_left": bool(CJK.search(hyp)),
            "lines_src": len([x for x in src.split("\n") if x.strip()]), "lines_out": len([x for x in hyp.split("\n") if x.strip()])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="tencent/Hy-MT2-1.8B")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--legacy", default="", help="merged model of the current release, run with today's pipeline")
    ap.add_argument("--chars", type=int, default=2500)
    ap.add_argument("--library", default="", help="glob of the library JSON files (or env WUXIA_LIBRARY)")
    args = ap.parse_args()
    global LIB
    LIB = args.library or LIB
    if not LIB:
        ap.error("give --library or set WUXIA_LIBRARY")
    items = excerpts(args.chars)
    shop = None
    for path in glob.glob(LIB):
        if "Lao Can" in path:
            with open(path, encoding="utf-8") as f:
                for ch in json.load(f)["chapters"]:
                    lines = [x.replace("\u3000", " ").strip() for x in ch["text"].split("\n") if x.strip()]
                    for i, x in enumerate(lines):
                        if "店夥道：「這事" in x:
                            shop = "\n".join(lines[i:i + 3])
    results = {"name": args.name, "excerpts": []}
    systems = [("windows", args.model, args.adapter)] + ([("legacy", args.legacy, "")] if args.legacy else [])
    for kind, model, adapter in systems:
        run = runner(model, adapter)
        for it in items + ([{"work": "REPORTED EXAMPLE (Lao Can)", "chapter": 0, "lopsided": 0, "zh": shop}] if shop else []):
            hyp = windows.translate_document_windows(it["zh"], run) if kind == "windows" else legacy(it["zh"], run)
            r = report(kind, it["zh"], hyp)
            results["excerpts"].append({"work": it["work"], "chapter": it["chapter"], "system": kind, **r, "zh": it["zh"], "en": hyp})
            print(f"{kind:8} {it['work'][:34]:34} ch{it['chapter']:<3} lopsided_lines={it['lopsided']:<3} quotes src/out="
                  f"{r['quotes_src']}/{r['quotes_out']} unbalanced={r['unbalanced']} chinese_left={r['chinese_left']} "
                  f"lines src/out={r['lines_src']}/{r['lines_out']}", flush=True)
        del run
        torch.cuda.empty_cache()
    (config.WORK / f"library_check_{args.name}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
