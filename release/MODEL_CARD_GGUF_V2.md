---
license: apache-2.0
base_model: hsilvosa/feishengmt
base_model_relation: quantized
language:
- zh
- en
- fr
- pt
- es
- id
- ja
- ko
library_name: gguf
pipeline_tag: translation
tags:
- translation
- chinese
- english
- web-novel
- wuxia
- xianxia
- gguf
- llama.cpp
- imatrix
- hy-mt2
- feishengmt
---

# feishengmt-GGUF

Curated `llama.cpp` GGUF quantizations of **[hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt) (`v2.0`, 1.8B)** — a fine-tune of [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) for Chinese-to-English wuxia/xianxia translation, plus French, Portuguese, Spanish, Indonesian, Japanese, and Korean. Modified and quantized version; not endorsed by Tencent.

Read the [main model card](https://huggingface.co/hsilvosa/feishengmt) for full training details, competitor comparisons, legacy `v1.x` methods, and limitations. Need an even smaller / faster ZH→EN model? See **[hsilvosa/feishengmt-v2-1.2B-GGUF](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B-GGUF)** (`643 – 765 MB`, up to `270.3 tok/s` on RTX 3060).

## Included files (v2.0) — which one should I pick?

Only the three best quantizations are kept here (`Q8_0` and `Q3_K_M` were dropped as strictly dominated in size/quality trade-off):

* **`feishengmt-v2-1.8B-IQ4_XS.gguf` (`970.07 MB`, −14.4% vs legacy `v1.2` `Q4_K_M`)** — **Recommended compact default.** Uses a leak-free `imatrix` and `Q4_K` token embeddings. Matches `bf16` COMET across all three English benchmarks and delivers the fastest CPU speed (`33.5 tok/s`).
* **`feishengmt-v2-1.8B-Q4_K_S.gguf` (`1,083.67 MB`, −4.4%)** — **Fastest on GPU** (`187.0 tok/s` on RTX 3060) with `imatrix` and top Holdout COMET (`78.42`).
* **`feishengmt-v2-1.8B-Q4_K_M.gguf` (`1,133.08 MB`)** — **Standard reference / best multilingual & lowest CJK leak** (`100.0% / 19.43` ML QE including `fr 10.95`, `0` OOD CJK chars; plain quantization without `imatrix`).

## Benchmarks (RTX 3060 12 GB + Ryzen 7 5700X, 8 threads)

Speed measured with `llama-bench` (`-ngl 99 -p 512 -n 128` for GPU; `-ngl 0 -t 8 -p 256 -n 64` for CPU). Quality measured with `llama-server --jinja` (`temperature=0`, greedy, build `10615`), `Unbabel/wmt22-comet-da` (COMET), and `Unbabel/wmt20-comet-qe-da` (QE).

| File | Size (MB) | GPU `pp512` / `tg128` | CPU `tg64` | Unseen (chrF / BLEU / COMET) | BWB COMET | Own COMET | OOD QE | Paras (H/B/O) | CJK chars (H/B/O) | Term v2 (`cult/hon/time/fp/dyn`) | Multilang (`% / QE`) |
|---|---:|---|---:|---|---:|---:|---:|---|---|---|---:|
| *`bf16` reference* | *3,582.20* | *—* | *—* | *48.32 / 18.08 / 78.43* | *81.48* | *77.76* | *-35.48* | *99.2 / 98.1 / 99.4%* | *0 / 0 / 2* | *99.3 / 96.3 / 83.3 / 95.8 / 100%* | *100% / 19.85* |
| **`feishengmt-v2-1.8B-IQ4_XS.gguf`** | **970.07** | 5,112 / 152.1 tok/s | **33.5 tok/s** | 48.35 / 18.02 / **78.41** | **81.38** | **77.72** | -36.67 | 99.2 / 99.6 / 100% | 2 / 7 / 27 | 99.3 / 94.4 / **87.5** / **95.8** / 100% | 98.3% / 19.27 |
| **`feishengmt-v2-1.8B-Q4_K_S.gguf`**\* | 1,083.67 | 5,748 / **187.0 tok/s** | 30.9 tok/s | 48.08 / 17.91 / **78.42** | — | — | — | 99.2% *(H)* | 2 *(H)* | — | — |
| **`feishengmt-v2-1.8B-Q4_K_M.gguf`** | 1,133.08 | **5,831** / 183.0 tok/s | 29.1 tok/s | 48.13 / 18.23 / 78.35 | 81.35 | 77.63 | **-36.23** | 98.3 / 99.2 / 100% | **2 / 5 / 14** | **100** / 94.4 / 83.3 / 87.5 / 100% | **100% / 19.43** |

\* `Q4_K_S` was screened on `eval_holdout` (120 unseen windows) + `llama-bench`; `IQ4_XS` and `Q4_K_M` passed the full 6-benchmark evaluation. Note that `IQ4_XS` shows slightly more leftover CJK chars on `Own` (`27`) and `OOD` (`9` vs `0` for `Q4_K_M`) and lower `fr` QE (`1.78` vs `10.95` for `Q4_K_M`); pick `Q4_K_M` when translating French, older classical Chinese, or when minimizing residual characters matters most.

### Importance matrix (`imatrix`)

Computed with `llama-imatrix` over **300 leak-free examples** (`240` English web-novel windows + `60` multilingual windows, `10` per language across `fr/pt/es/id/ja/ko`; `~94,256` tokens, `46` chunks of `2,048` tokens, verified `0` 20-character Chinese shingle overlap with all 6 evaluation sets).

## Use it

The `pipeline/` folder includes **Glossary v2** (`175` core entries, `66` multilingual entries, presets `core`/`ri`/`martial`/`pinyin`, and `--glossary` per-novel overrides) and the paragraph-window CLI.

```bash
huggingface-cli download hsilvosa/feishengmt-GGUF \
  feishengmt-v2-1.8B-IQ4_XS.gguf --include "pipeline/*" --local-dir feishengmt

llama-server -m feishengmt/feishengmt-v2-1.8B-IQ4_XS.gguf -c 8192 -np 4 --jinja --port 8080

# in another terminal
cd feishengmt/pipeline
python -m webnovel_mt.translate chapter_zh.txt -o chapter_en.txt --url http://127.0.0.1:8080
# optional per-novel glossary (.json/.tsv/.csv) or preset:
python -m webnovel_mt.translate chapter_zh.txt -o chapter_en.txt --url http://127.0.0.1:8080 \
  --glossary novel_terms.tsv --glossary-preset core
```

`-np 4` with `-c 8192` gives each parallel slot 2,048 tokens of context. Tested with `llama.cpp` `llama-server` build `10615` (Vulkan/CPU); other runtimes (Ollama, LM Studio) were not tested. With a plain chat interface, use the prompt template in the [main model card](https://huggingface.co/hsilvosa/feishengmt).

## Legacy versions

Earlier single-file `feishengmt-Q4_K_M.gguf` builds (`1,133.08 MB`, plain quantization without `imatrix`) remain pinned under Git tags [`v1.2-glossary-v2`](https://huggingface.co/hsilvosa/feishengmt-GGUF/tree/v1.2-glossary-v2), [`v1.2`](https://huggingface.co/hsilvosa/feishengmt-GGUF/tree/v1.2), [`v1.1`](https://huggingface.co/hsilvosa/feishengmt-GGUF/tree/v1.1), and [`v1.0`](https://huggingface.co/hsilvosa/feishengmt-GGUF/tree/v1.0):

* **`v1.2` legacy metrics (BWB external test, original report):** `53.0 chrF / 22.7 BLEU`, `98.9%` exact paragraphs, `1.5%` leftover CJK windows, `1.73 s/window` single request and `1.06 s/window` with 4 parallel slots on RTX 3060 (`Index-Translate-2B Q4_K_M`: `2.02 s` / `1.17 s`).

```bash
huggingface-cli download hsilvosa/feishengmt-GGUF --revision v1.2-glossary-v2 --local-dir feishengmt-v1.2
```

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`.
