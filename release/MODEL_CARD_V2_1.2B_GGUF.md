---
license: apache-2.0
base_model: hsilvosa/feishengmt-v2-1.2B
base_model_relation: quantized
language:
- zh
- en
- ja
- ko
- fr
- pt
- es
- id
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
- pruned
- distilled
- feishengmt
---

# feishengmt-v2-1.2B-GGUF

Curated `llama.cpp` GGUF quantizations of [hsilvosa/feishengmt-v2-1.2B](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B) (24 layers, `1.18B` params, **34.2% smaller than 1.8B**), tailored for ultra-fast **Chinese-to-English** wuxia/xianxia translation on CPU or low-VRAM GPUs. Modified, pruned, and quantized from [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B); not endorsed by Tencent.

> **Multilingual note:** For `fr`, `es`, `pt`, or `id`, use the flagship 1.8B build at [hsilvosa/feishengmt-GGUF](https://huggingface.co/hsilvosa/feishengmt-GGUF) (`19.43` QE vs `8.8–9.8` here).

## Included files

* **`feishengmt-v2-1.2B-Q4_K_S.gguf` (`736.31 MB`, −35.0% vs v1.2 `Q4_K_M`)** — **Fastest GPU / balanced** (`270.3 tok/s` RTX 3060, `43.3 tok/s` CPU 8t, `78.16` Holdout COMET, `0` CJK, `99.2%` paras; `imatrix`).
* **`feishengmt-v2-1.2B-IQ4_XS.gguf` (`643.29 MB`, −43.2%)** — **Smallest & fastest CPU** (`46.7 tok/s` Ryzen 7 5700X, `217.3 tok/s` RTX 3060, `0` CJK; `imatrix` + `Q4_K` embeddings).
* **`feishengmt-v2-1.2B-Q4_K_M.gguf` (`764.69 MB`, −32.5%)** — **Standard reference** (plain quantization, `247.2 tok/s` RTX 3060, `77.38` In-Domain COMET, `0` Holdout/Own/OOD CJK).

## Benchmarks (RTX 3060 12 GB + Ryzen 7 5700X, 8 threads)

| File | Size (MB) | GPU `pp512` / `tg128` | CPU `tg64` | Unseen (chrF / BLEU / COMET) | BWB COMET | Own COMET | OOD QE | Paras (H/B/O) | CJK chars (H/B/O) | Term v2 (`cult/hon/time/fp/dyn`) | Multilang (`% / QE`) |
|---|---:|---|---:|---|---:|---:|---:|---|---|---|---:|
| *`bf16` reference* | *2,357.40* | *—* | *—* | *47.53 / 17.73 / 78.19* | *81.03* | *77.31* | *-35.90* | *99.2 / 98.9 / 98.9%* | *0 / 2 / 0* | *95.7 / 96.3 / 83.3 / 91.7 / 100%* | *100% / 10.48* |
| **`feishengmt-v2-1.2B-IQ4_XS.gguf`** | **643.29** | 7,401 / 217.3 tok/s | **46.7 tok/s** | 47.42 / 17.75 / 78.09 | 80.92 | 77.02 | -37.71 | 98.3 / 97.7 / 99.4% | **0 / 2 / 0** | **98.6** / 94.4 / **95.8** / 91.7 / 100% | 98.3% / 9.80 |
| **`feishengmt-v2-1.2B-Q4_K_S.gguf`**\* | 736.31 | **8,915 / 270.3 tok/s** | 43.3 tok/s | 47.30 / 17.39 / **78.16** | — | — | — | **99.2%** *(H)* | **0** *(H)* | — | — |
| **`feishengmt-v2-1.2B-Q4_K_M.gguf`** | 764.69 | 8,180 / 247.2 tok/s | 34.1 tok/s | 47.35 / 17.40 / 78.13 | **80.98** | **77.38** | **-37.50** | 97.5 / 97.3 / 100% | **0 / 2 / 0** | 97.1 / 94.4 / 91.7 / 91.7 / 100% | **100%** / 8.83 |

\* `Q4_K_S` was screened on `eval_holdout` (120 unseen windows) + `llama-bench`; `IQ4_XS` and `Q4_K_M` passed the full 6-benchmark evaluation. Calibrated using the same 300-sample leak-free `imatrix` (`~94,256` tokens).

## Use it

```bash
huggingface-cli download hsilvosa/feishengmt-v2-1.2B-GGUF \
  feishengmt-v2-1.2B-Q4_K_S.gguf --include "pipeline/*" --local-dir feishengmt-v2-1.2B

llama-server -m feishengmt-v2-1.2B/feishengmt-v2-1.2B-Q4_K_S.gguf -c 8192 -np 4 --jinja --port 8080

# in another terminal
cd feishengmt-v2-1.2B/pipeline
python -m webnovel_mt.translate chapter_zh.txt -o chapter_en.txt --url http://127.0.0.1:8080
```

Tested with `llama.cpp` `llama-server` build `10615`. See the [main 1.2B model card](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B) for details.

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`.
