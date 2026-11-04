"""Export BLEU / chrF (and generation stats) for every system output found in the work directory to a JSON file that
contains no corpus text. Usage: python export_metrics.py <output.json>

Systems are the out_<tag>.json files written by eval_hf.py / eval_gguf.py. The mapping below only supplies readable
labels; unknown tags are exported under their tag.
"""
import json
import sys

import sacrebleu

from webnovel_mt import config

LABELS = {
    "qwen": "Qwen3.5-2B (base)", "gemma": "Gemma 4 E2B (base)", "hy": "Hy-MT2-1.8B (base)", "index": "Index-Translate-2B (base)",
    "hy_s2k": "LoRA 2k sent + 1k para", "hy_ft": "LoRA 5k sent + 1k para", "hy_s10k": "LoRA 10k sent + 1k para",
    "hy_s20k": "LoRA 20k sent + 1k para", "hy_p3k": "LoRA 5k sent + 3k para", "hy_s20k_g": "LoRA 20k + 1k, glossary prompt",
    "hy_gloss_p": "Final (20k + 3k, glossary-trained), plain prompt", "hy_gloss_g": "Final, glossary prompt",
    "gloss_q4g": "Final, GGUF Q4_K_M, glossary prompt", "gloss_q4p": "Final, GGUF Q4_K_M, plain prompt",
    "q_f16": "GGUF F16 (5k + 1k model)", "q_Q8_0": "GGUF Q8_0 (5k + 1k model)", "q_Q4_K_M": "GGUF Q4_K_M (5k + 1k model)",
}


def main():
    items = json.load(open(config.WORK / "sample.json", encoding="utf-8"))
    out = {}
    for path in sorted(config.WORK.glob("out_*.json")):
        tag = path.stem[len("out_"):]
        if tag.startswith("chap_"):
            continue
        data = json.load(open(path, encoding="utf-8"))
        row = {"label": LABELS.get(tag, tag), "gen_seconds": data["stats"]["gen_s"], "gen_tokens": data["stats"]["gen_tokens"]}
        for kind in ("sentence", "paragraph"):
            sub = [i for i in items if i["kind"] == kind]
            hyp = [data["hyp"][i["id"]] for i in sub]
            ref = [[i["en"] for i in sub]]
            row[kind] = {"n": len(sub), "bleu": round(sacrebleu.corpus_bleu(hyp, ref).score, 1),
                         "chrf": round(sacrebleu.corpus_chrf(hyp, ref).score, 1),
                         "untranslated_cjk": sum(1 for h in hyp if any("\u4e00" <= c <= "\u9fff" for c in h))}
        out[tag] = row
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(out)} systems -> {sys.argv[1]}")


if __name__ == "__main__":
    main()
