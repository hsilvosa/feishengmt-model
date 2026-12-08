"""Collect real verbatim translation examples from v2-1.8B & v2-1.2B across diverse cases:
  - Unseen novel dialogue + curly quotes + multi-paragraph (from cached gguf_hyps)
  - External BWB cultivation/modern dialogue (from cached gguf_hyps)
  - Older Traditional / classical Chinese OOD passage (from cached gguf_hyps)
  - Multilingual samples: es, fr, pt, id, ja, ko (from cached gguf_hyps)
  - Live TermEval v2 & glossary-preset probe via llama-server (plain vs v2_core vs dynamic override / presets)
Saves everything to `work/v2/export/sample_examples.json`.
"""
import json
import pathlib
import subprocess
import time
import urllib.request

from webnovel_mt import glossary

ROOT = pathlib.Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "work" / "v2" / "eval"
GGUF_DIR = ROOT / "work" / "v2" / "export" / "gguf"
HYPS_DIR = ROOT / "work" / "v2" / "export" / "gguf_hyps"
OUT_P = ROOT / "work" / "v2" / "export" / "sample_examples.json"


def ask_server(gguf_path: pathlib.Path, prompts: list[str], port: int = 8098) -> list[str]:
    srv = subprocess.Popen(
        ["llama-server", "-m", str(gguf_path), "-ngl", "99", "-c", "4096", "-np", "1", "--port", str(port), "--jinja", "--no-webui"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(90):
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({srv.returncode})")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("llama-server startup timeout")

        outs = []
        for p in prompts:
            body = json.dumps({"messages": [{"role": "user", "content": p}], "temperature": 0.0, "max_tokens": 350}).encode("utf-8")
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                r = json.load(resp)
            outs.append(r["choices"][0]["message"]["content"].strip())
        return outs
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()


def main():
    holdout = [json.loads(l) for l in (EVAL_DIR / "eval_holdout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    bwb = [json.loads(l) for l in (EVAL_DIR / "eval_bwbtest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ood = json.loads((EVAL_DIR / "ood_sample.json").read_text(encoding="utf-8"))
    mlp = json.loads((EVAL_DIR / "multilang_prompts.json").read_text(encoding="utf-8"))
    tv2 = json.loads((EVAL_DIR / "term_eval_v2.json").read_text(encoding="utf-8"))["items"]

    h_v2_iq4 = json.loads((HYPS_DIR / "v22_iq4_xs.json").read_text(encoding="utf-8"))["hyps"]
    h_v2_q4m = json.loads((HYPS_DIR / "v22_q4_k_m.json").read_text(encoding="utf-8"))["hyps"]
    h_mini_q4m = json.loads((HYPS_DIR / "mini_q4_k_m.json").read_text(encoding="utf-8"))["hyps"]
    h_mini_iq4 = json.loads((HYPS_DIR / "mini_iq4_xs.json").read_text(encoding="utf-8"))["hyps"]

    # Cached benchmark excerpts
    saved = {
        "holdout": [
            {
                "idx": i,
                "zh": holdout[i]["zh"],
                "ref": holdout[i]["en"],
                "v2_18b_iq4_xs": h_v2_iq4["holdout"][i],
                "v2_12b_q4_k_m": h_mini_q4m["holdout"][i],
            }
            for i in (0, 5, 12)
        ],
        "bwb": [
            {
                "idx": i,
                "zh": bwb[i]["zh"],
                "ref": bwb[i]["en"],
                "v2_18b_iq4_xs": h_v2_iq4["bwbtest"][i],
                "v2_12b_q4_k_m": h_mini_q4m["bwbtest"][i],
            }
            for i in (11, 14)
        ],
        "ood_classical": [
            {
                "idx": i,
                "zh": ood[i]["zh"],
                "v2_18b_q4_k_m": h_v2_q4m["ood"][i],
                "v2_18b_iq4_xs": h_v2_iq4["ood"][i],
                "v2_12b_q4_k_m": h_mini_q4m["ood"][i],
            }
            for i in (7, 13)
        ],
        "multilang": [],
    }

    # Pick prompt #4 (cultivation sentence 百里红妆...) for every language (idx 4, 14, 24, 34, 44, 54) + 1 modern dialogue prompt
    for lg in ("es", "fr", "pt", "id", "ja", "ko"):
        idxs = [i for i, x in enumerate(mlp) if x["lang"] == lg]
        pick = idxs[4]  # cultivation sentence
        saved["multilang"].append({
            "lang": lg,
            "zh": mlp[pick]["zh"],
            "v2_18b_q4_k_m": h_v2_q4m["multilang"][pick],
            "v2_12b_q4_k_m": h_mini_q4m["multilang"][pick],
        })

    # Live TermEval v2 showcase prompts
    tv_cases = [
        ("cultivation", tv2[2], "plain", glossary.PLAIN.format(src=tv2[2]["zh"])),
        ("cultivation", tv2[2], "v2_core", glossary.build_prompt(tv2[2]["zh"], glossary.entries_for(tv2[2]["zh"]))),
        ("honorifics", tv2[144], "plain", glossary.PLAIN.format(src=tv2[144]["zh"])),
        ("honorifics", tv2[144], "v2_core", glossary.build_prompt(tv2[144]["zh"], glossary.entries_for(tv2[144]["zh"]))),
        ("time_units", tv2[197], "plain", glossary.PLAIN.format(src=tv2[197]["zh"])),
        ("time_units", tv2[197], "v2_core", glossary.build_prompt(tv2[197]["zh"], glossary.entries_for(tv2[197]["zh"]))),
        ("fp_trap", tv2[219], "v2_core", glossary.build_prompt(tv2[219]["zh"], glossary.entries_for(tv2[219]["zh"]))),
        ("override_martial", tv2[244], "v2_core", glossary.build_prompt(tv2[244]["zh"], glossary.entries_for(tv2[244]["zh"]))),
        ("override_martial", tv2[244], "v2_extra", glossary.build_prompt(tv2[244]["zh"], glossary.entries_for(tv2[244]["zh"], extra=tv2[244].get("extra_glossary")))),
        ("override_pinyin", tv2[245], "v2_core", glossary.build_prompt(tv2[245]["zh"], glossary.entries_for(tv2[245]["zh"]))),
        ("override_pinyin", tv2[245], "v2_extra", glossary.build_prompt(tv2[245]["zh"], glossary.entries_for(tv2[245]["zh"], extra=tv2[245].get("extra_glossary")))),
    ]
    # Also test a corner-quote Traditional snippet directly
    trad_corner_zh = "「蕭師兄，一炷香後宗門大比便要開始，切莫誤了時辰。」"
    trad_ents = glossary.entries_for("萧师兄，一炷香后宗门大比便要开始，切莫误了时辰。")
    tv_cases.append(("trad_corner_quotes", {"zh": trad_corner_zh, "term": "師兄/一炷香/宗門"}, "v2_core", glossary.build_prompt(trad_corner_zh, trad_ents)))

    prompts = [c[3] for c in tv_cases]
    out_18b = ask_server(GGUF_DIR / "feishengmt-v2.2-1.8B-IQ4_XS-q4kemb.gguf", prompts)
    out_12b = ask_server(GGUF_DIR / "feishengmt-v2-mini-1.2B-Q4_K_M.gguf", prompts)

    saved["terminology_live"] = []
    for (label, it, mode, p), o18, o12 in zip(tv_cases, out_18b, out_12b):
        saved["terminology_live"].append({
            "case": label,
            "mode": mode,
            "term": it.get("term"),
            "extra": it.get("extra_glossary"),
            "zh": it["zh"],
            "v2_18b_iq4_xs": o18,
            "v2_12b_q4_k_m": o12,
        })

    OUT_P.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_P}", flush=True)


if __name__ == "__main__":
    main()
