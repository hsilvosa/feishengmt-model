"""Quick multilingual adherence gate (6 languages x 10 prompts: 5 Chinese name + 5 English name) via llama-server."""
import argparse
import json
import os
import pathlib
import random
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from webnovel_mt import config

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
LANGS = {
    "fr": ("法语", "French"),
    "pt": ("葡萄牙语", "Portuguese"),
    "es": ("西班牙语", "Spanish"),
    "id": ("印尼语", "Indonesian"),
    "ja": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
}
STOP_WORDS = {
    "fr": (" le ", " la ", " les ", " de ", " un ", " une ", " et ", " est ", " pas ", " il ", " elle "),
    "pt": (" o ", " a ", " os ", " as ", " de ", " não ", " que ", " um ", " uma ", " para ", " com "),
    "es": (" el ", " la ", " los ", " las ", " de ", " que ", " un ", " una ", " no ", " y ", " en "),
    "id": (" yang ", " dan ", " di ", " tidak ", " ini ", " itu ", " dengan ", " untuk ", " dia "),
}


def check_lang(lang, out):
    if not out.strip():
        return False
    if lang != "ja" and CJK.search(out):
        return False
    if lang == "ja":
        return bool(KANA.search(out))
    if lang == "ko":
        return bool(HANGUL.search(out))
    low = " " + out.lower() + " "
    en_hits = sum(w in low for w in (" the ", " and ", " with ", " was ", " were ", " that ", " his ", " her "))
    lg_hits = sum(w in low for w in STOP_WORDS[lang])
    return lg_hits >= 1 and en_hits <= 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", default="results/glossary_v2_baked_multilang.json")
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()

    # Sample 10 held-out genre/modern windows from data/valid/
    rng = random.Random(7)
    wins = []
    for b in sorted(pathlib.Path("data/valid").iterdir()):
        if not b.is_dir():
            continue
        for f in sorted(b.glob("*.chs.txt"))[:2]:
            lines = [ln.strip() for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines() if 30 <= len(ln.strip()) <= 200]
            wins.extend(lines[:4])
    rng.shuffle(wins)
    wins = wins[:10]

    os.environ.setdefault(
        "LLAMA_CPP_BIN",
        r"C:\Users\Usuario\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe",
    )
    srv = subprocess.Popen(
        [config.llama_bin("llama-server"), "-m", args.gguf, "-ngl", "99", "-c", "4096", "-np", "4",
         "--port", str(args.port), "--jinja", "--no-webui"],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2)
                break
            except OSError:
                time.sleep(1)

        def one(p):
            body = json.dumps({"messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 500}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)["choices"][0]["message"]["content"].strip()

        jobs = []
        for lg, (zh_n, en_n) in LANGS.items():
            for i, w in enumerate(wins):
                lname = zh_n if i < 5 else en_n
                p = f"将以下文本翻译为{lname}，注意只需要输出翻译后的结果，不要额外解释：\n\n{w}"
                jobs.append((lg, "zh" if i < 5 else "en", w, p))

        with ThreadPoolExecutor(4) as pool:
            outs = list(pool.map(one, [j[3] for j in jobs]))
    finally:
        srv.kill()

    summary = {}
    samples = {}
    for lg in LANGS:
        sub = [(kind, w, o) for (l, kind, w, _), o in zip(jobs, outs) if l == lg]
        ok_zh = sum(check_lang(lg, o) for k, _, o in sub if k == "zh")
        ok_en = sum(check_lang(lg, o) for k, _, o in sub if k == "en")
        summary[lg] = {"zh_name": f"{ok_zh}/5", "en_name": f"{ok_en}/5", "total_pct": round(10 * (ok_zh + ok_en), 1)}
        samples[lg] = [{"zh": w, "out": o} for _, w, o in sub[:2]]

    res = {"gguf": args.gguf, "summary": summary, "samples": samples}
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Multilingual gate:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
