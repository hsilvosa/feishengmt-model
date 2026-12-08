"""Translate a Chinese text file to English with the glossary + dialogue-aware pipeline.

Backends:
  llama-server  an OpenAI-compatible llama.cpp server running the GGUF model (default, works on CPU and GPU)
  hf            transformers, loading the merged model directory or the Hugging Face repo id

Examples:
  llama-server -m feishengmt-Q4_K_M.gguf -c 8192 -np 4 --jinja --port 8080
  webnovel-translate chapter.txt -o chapter.en.txt --backend llama-server --url http://127.0.0.1:8080
  webnovel-translate chapter.txt -o chapter.en.txt --backend hf --model ./merged_model
"""
import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from webnovel_mt import docmt, glossary, windows


def translate_document(text, translate_prompts, size=250, use_glossary=True, extra_glossary=None, glossary_map=None):
    """Translate `text` line by line (blank lines and paragraph breaks are kept).

    translate_prompts: callable taking a list of user prompts and returning a list of translations.
    """
    lines = text.split("\n")
    plans = [docmt.pieces(line, size) if line.strip() else [] for line in lines]
    srcs = [p[0] for plan in plans for p in plan]
    if use_glossary:
        prompts = [glossary.build_prompt(s, glossary.entries_for(s, extra=extra_glossary, glossary=glossary_map))
                   for s in srcs]
    else:
        prompts = [glossary.PLAIN.format(src=s) for s in srcs]
    outs = iter(translate_prompts(prompts))
    result = []
    for line, plan in zip(lines, plans):
        if not plan:
            result.append(line)
            continue
        result.append(docmt.assemble(plan, [next(outs) for _ in plan]))
    return "\n".join(result)


def llama_server_backend(url, workers=4, max_tokens=500):
    endpoint = url.rstrip("/") + "/v1/chat/completions"

    def one(prompt):
        body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                           "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(endpoint, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.load(r)["choices"][0]["message"]["content"].strip()

    def run(prompts):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, prompts))

    return run


def hf_backend(model_path, batch_size=16, max_new_tokens=500):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()

    def run(prompts):
        out = {}
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            texts = [tok.apply_chat_template([{"role": "user", "content": prompts[i]}], add_generation_prompt=True,
                                             tokenize=False) for i in idx]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            for i, o in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
                out[i] = tok.decode(o, skip_special_tokens=True).strip()
        return [out[i] for i in range(len(prompts))]

    return run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="UTF-8 text file with the Chinese source ('-' for stdin)")
    ap.add_argument("-o", "--output", help="output file (default: stdout)")
    ap.add_argument("--backend", choices=["llama-server", "hf"], default="llama-server")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    ap.add_argument("--model", help="merged model directory or HF repo id (hf backend)")
    ap.add_argument("--workers", type=int, default=4, help="parallel requests (llama-server backend)")
    ap.add_argument("--pipeline", choices=["windows", "pieces"], default="windows",
                    help="windows: paragraph windows (the v1.0 model); pieces: 250-character pieces (the v0.1 model)")
    ap.add_argument("--window", type=int, default=None,
                    help="maximum characters per window (default 400) or per piece (default 250)")
    ap.add_argument("--no-glossary", action="store_true", help="do not inject glossary entries")
    ap.add_argument("--glossary", help="optional novel/user glossary file (.json, .tsv, or .csv)")
    ap.add_argument("--glossary-preset", choices=["core", "ri", "martial", "pinyin", "legacy_v1"], default="core",
                    help="built-in terminology convention preset (default: core)")
    args = ap.parse_args(argv)

    text = sys.stdin.read() if args.input == "-" else open(args.input, encoding="utf-8").read()
    extra_glossary = glossary.load_extra_glossary(args.glossary) if args.glossary else None
    glossary_map = glossary.load_glossary(args.glossary_preset)
    if args.backend == "hf":
        if not args.model:
            ap.error("--model is required for the hf backend")
        backend = hf_backend(args.model)
    else:
        backend = llama_server_backend(args.url, args.workers)
    if args.pipeline == "windows":
        result = windows.translate_document_windows(
            text, backend, cap=args.window or 400, use_glossary=not args.no_glossary,
            extra_glossary=extra_glossary, glossary_map=glossary_map)
    else:
        result = translate_document(
            text, backend, size=args.window or 250, use_glossary=not args.no_glossary,
            extra_glossary=extra_glossary, glossary_map=glossary_map)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(result + "\n")
    else:
        sys.stdout.write(result + "\n")


if __name__ == "__main__":
    main()
