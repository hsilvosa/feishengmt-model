"""COMET (Unbabel/wmt22-comet-da) on every saved system output for sample.json. Source = Chinese source, mt = hypothesis,
ref = English reference. Writes comet_scores.json with per-segment scores and prints mean by kind."""
import json
import os
import sys

from comet import download_model, load_from_checkpoint
from webnovel_mt import config  # noqa: E402

MT = str(config.WORK)
items = json.load(open(f"{MT}/sample.json", encoding="utf-8"))
SYSTEMS = {
    "final + glossary": "hy_gloss_g", "final + glossary, GGUF Q4_K_M": "gloss_q4g", "LoRA 20k+1k": "hy_s20k",
    "LoRA 20k+1k + glossary": "hy_s20k_g", "base Hy-MT2-1.8B": "hy", "LoRA 5k+1k": "hy_ft",
    "final (20k+3k, gloss-trained) plain prompt": "hy_gloss_p", "GGUF F16 (5k+1k model)": "q_f16",
    "GGUF Q4_K_M (5k+1k model)": "q_Q4_K_M", "LoRA 2k+1k": "hy_s2k", "LoRA 10k+1k": "hy_s10k", "LoRA 5k+3k para": "hy_p3k",
    "Index-Translate-2B (base)": "index", "Gemma 4 E2B (base)": "gemma", "Qwen3.5-2B (base)": "qwen",
}
def main():
    model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    out = {}
    for name, tag in SYSTEMS.items():
        path = f"{MT}/out_{tag}.json"
        if not os.path.exists(path):
            print("missing", tag)
            continue
        hyp = json.load(open(path, encoding="utf-8"))["hyp"]
        data = [{"src": it["zh"], "mt": hyp[it["id"]], "ref": it["en"]} for it in items]
        scores = model.predict(data, batch_size=16, gpus=1, num_workers=1, progress_bar=False).scores
        out[name] = {it["id"]: s for it, s in zip(items, scores)}
        sent = [out[name][i["id"]] for i in items if i["kind"] == "sentence"]
        para = [out[name][i["id"]] for i in items if i["kind"] == "paragraph"]
        json.dump(out, open(f"{MT}/comet_scores.json", "w"), indent=1)
        print(f"{name:45} sentences {100 * sum(sent) / len(sent):5.1f}  paragraphs {100 * sum(para) / len(para):5.1f}", flush=True)
    json.dump(out, open(f"{MT}/comet_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
