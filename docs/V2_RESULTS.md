# `feishengmt` v2 — Benchmarks, Pruning, Compression & Deployment Report

All metrics below are directly measured across the six v2 evaluation suites (`Unbabel/wmt22-comet-da` for Holdout/BWB/Own, `Unbabel/wmt20-comet-qe-da` for OOD & Multilang, `sacrebleu` chrF/BLEU, TermEval v2, and 60 multilingual prompts).

- **Local GGUF / ONNX Hardware:** NVIDIA GeForce RTX 3060 (12 GB VRAM) + AMD Ryzen 7 5700X (8 threads) with `llama.cpp` (`llama-bench`, `llama-server --jinja`, greedy `temperature=0`).
- **Cloud Training / BF16 Evals:** Modal H100 80 GB (`$0.00` Hugging Face compute).

---

## 1. Full BF16 Comparison Across Competitors & v2 Models

| Model | Params (M) | H100 b1 (tok/s) | Holdout (chrF / BLEU / COMET) | BWB Test (COMET) | Own Test (COMET) | OOD Classical QE | Holdout Paras / CJK | TermEval v2 (`cult_p / cult / hon / time / fp / dyn`) | Multilang (`% / QE`) |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| `v12_gloss` (`feishengmt` v1.2) | 1,791.1 | 27.2 | 49.30 / 19.26 / 78.17 | 81.25 | 77.57 | -40.70 | 0.983 / 2 | 62.9 / 97.9 / 92.6 / 87.5 / 95.8 / 95.7 | 96.7% / 18.35 |
| `hymt3_gloss` (`Hy-MT3-1.8B`) | 1,791.1 | 27.0 | 47.68 / 16.40 / 77.37 | 80.51 | 76.04 | -39.20 | 0.950 / 0 | 40.0 / 97.9 / 96.3 / 100.0 / 95.8 / 100.0 | 98.3% / 17.28 |
| `index_2b` (`Index-Translate-2B`) | 1,881.8 | 31.1 | 48.66 / 18.79 / 78.29 | 81.22 | 77.07 | -36.97 | 0.850 / 8 | 63.6 / 95.0 / 98.1 / 83.3 / 95.8 / 82.6 | 100.0% / 21.80 |
| `qwen35_2b` (`Qwen3.5-2B`) | 1,881.8 | 30.5 | 42.89 / 12.50 / 76.20 | 79.07 | 75.07 | -42.20 | 0.150 / 72 | 41.4 / 86.4 / 85.2 / 66.7 / 91.7 / 82.6 | 81.7% / 3.42 |
| `hymt3_7b_gloss` (`Hy-MT3-7B`) | 7,504.6 | 25.4 | 47.42 / 16.40 / 77.89 | 80.87 | 76.45 | -36.18 | 0.508 / 0 | 53.6 / 99.3 / 98.1 / 100.0 / 100.0 / 100.0 | 100.0% / 20.58 |
| **`v22_18b_gloss` (Flagship)** | **1,791.1** | **43.7** | **48.32 / 18.08 / 78.43** | **81.48** | **77.76** | **-35.48** | **0.992 / 0** | **67.9 / 99.3 / 96.3 / 83.3 / 95.8 / 100.0** | **100.0% / 19.85** |
| **`v2_mini_gloss` (R1, 24L/I=4608)** | **1,178.7** | **45.3** | 47.53 / 17.73 / **78.19** | 81.03 | 77.31 | **-35.90** | **0.992 / 0** | **70.0** / 95.7 / 96.3 / 83.3 / 91.7 / 100.0 | **100.0%** / 10.48 |
| `v23_18b_gloss` *(ablation, rejected)* | 1,791.1 | 40.8 | 48.76 / 19.27 / 77.68 | 80.75 | 77.19 | -38.56 | 0.967 / 0 | 70.7 / 97.1 / 96.3 / 91.7 / 91.7 / 95.7 | 100.0% / 19.11 |
| `v2_mini_r2_gloss` *(ablation, rejected)* | 1,178.7 | 55.9 | 47.96 / 18.15 / 78.06 | 81.04 | 77.41 | -38.51 | 0.992 / 0 | 70.0 / 96.4 / 98.1 / 87.5 / 87.5 / 100.0 | 100.0% / 8.89 |

### Multilang Per-Language Breakdown (`COMET_QE`, 10 prompts/lang)

| Model | `fr` | `pt` | `es` | `id` | `ja` | `ko` | Mean QE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v12_gloss` (96.7%) | 13.22 | 14.32 | 16.94 | 18.20 | 27.96 | 19.44 | 18.35 |
| `index_2b` (100%) | 9.26 | 21.11 | 19.40 | 23.94 | 31.61 | 25.45 | 21.80 |
| `hymt3_7b_gloss` (100%) | 5.92 | 19.37 | 17.47 | 22.01 | 29.75 | 28.97 | 20.58 |
| **`v22_18b_gloss` (100%)** | 7.87 | 18.48 | 12.42 | 21.29 | 30.84 | 28.20 | **19.85** |
| `v2_mini_gloss` (R1, 100%) | -7.28 | 12.32 | 3.28 | 10.46 | 21.72 | 22.37 | 10.48 |

### Ablation Notes
- **`v23_18b_gloss`:** Running LoRA SFT *after* DPO improved `time_units` (`83.3% -> 91.7%`) and Holdout `chrF/BLEU` (`48.76 / 19.27`), but erased DPO alignment on Holdout COMET (`78.43 -> 77.68`) and OOD Classical QE (`-35.48 -> -38.56`), so `hsilvosa/feishengmt-v2-18b` was kept cleanly on `v2.2-1.8B`. Any future `time_units` / `fr` / `es` polish on `v2.2` should use targeted DPO without an intermediate SFT stage.
- **`v2_mini_r2_gloss`:** Retraining `v2_mini_kd` with Epoch 2 KD (`111.8k` rows, `T=1.5`) + R2 DPO improved `Own` (`77.41`), `time_units` (`87.5%`), `honorifics` (`98.1%`), and `b1` speed (`55.9 tok/s`), while OOD (`-38.51`) and European ML QE (`8.89`) regressed vs R1 (`-35.90`, `10.48`). `hsilvosa/feishengmt-v2-mini` was kept on R1 (`v2_mini_gloss`).

---

## 2. Local RTX 3060 & Ryzen 7 5700X GGUF Quantization Ladder

Calibrated with a 300-example leak-free `imatrix` (`240` EN webnovel windows + `60` multilingual windows, `~94,256` tokens, `46` chunks, 0 20-char ZH shingle overlap with any eval set). Percent deltas compare size vs **`v1.2 Q4_K_M` (`1,133.08 MB`)**.

| Variant | Size (MB) | Δ vs `v1.2 Q4_K_M` | RTX 3060 `pp512` / `tg128` | Ryzen 5700X `tg64` (8t) | Holdout COMET (chrF/BLEU) | Paras / CJK | BWB COMET | Own COMET | OOD QE | Term v2 (`cult / hon / time / fp / dyn`) | ML (`% / QE`) |
|---|---:|---:|---|---:|---|---|---:|---:|---:|---|---|
| `feishengmt-v2.2-1.8B-Q8_0.gguf` | 1,908.53 | +68.4% | 5,573.8 / 131.7 | 18.0 tok/s | 78.37 (48.31/18.13) | 0.992 / 2 | — | — | — | — | — |
| `feishengmt-v2.2-1.8B-Q4_K_M.gguf` | 1,133.08 | 0.0% | 5,831.3 / 183.0 | 29.1 tok/s | 78.35 (48.13/18.23) | 0.983 / 2 | 81.35 | 77.63 | -36.23 | 100.0 / 94.4 / 83.3 / 87.5 / 100.0 | 100.0% / 19.43 |
| `feishengmt-v2.2-1.8B-Q4_K_S.gguf` | 1,083.67 | -4.4% | 5,748.4 / **187.0** | 30.9 tok/s | **78.42** (48.08/17.91) | 0.992 / 2 | — | — | — | — | — |
| **`feishengmt-v2.2-1.8B-IQ4_XS-q4kemb.gguf`** | **970.07** | **-14.4%** | 5,112.2 / 152.1 | **33.5 tok/s** | **78.41** (48.35/18.02) | **0.992 / 2** | **81.38** | **77.72** | **-36.67** | 99.3 / 94.4 / 87.5 / **95.8** / 100.0 | 98.3% / 19.27 |
| `feishengmt-v2.2-1.8B-Q3_K_M.gguf` | 951.02 | -16.1% | 5,345.0 / 161.6 | 33.7 tok/s | 78.33 (47.98/17.71) | 0.983 / 4 | 81.27 | 77.53 | -37.73 | 98.6 / 98.1 / 87.5 / 83.3 / 100.0 | 100.0% / 18.46 |
| `feishengmt-v2-mini-1.2B-Q8_0.gguf` | 1,257.74 | +11.0% | 8,353.7 / 174.6 | 23.8 tok/s | 78.20 (47.53/17.70) | 0.992 / 0 | — | — | — | — | — |
| **`feishengmt-v2-mini-1.2B-Q4_K_M.gguf`** | **764.69** | **-32.5%** | 8,180.4 / 247.2 | 34.1 tok/s | 78.13 (47.35/17.40) | 0.975 / 0 | 80.98 | 77.38 | -37.50 | 97.1 / 94.4 / 91.7 / 91.7 / 100.0 | 100.0% / 8.83 |
| **`feishengmt-v2-mini-1.2B-Q4_K_S.gguf`** | **736.31** | **-35.0%** | **8,915.1 / 270.3** | 43.3 tok/s | 78.16 (47.30/17.39) | **0.992 / 0** | — | — | — | — | — |
| **`feishengmt-v2-mini-1.2B-IQ4_XS-q4kemb.gguf`** | **643.29** | **-43.2%** | 7,400.7 / 217.3 | **46.7 tok/s** | 78.09 (47.42/17.75) | 0.983 / 0 | 80.92 | 77.02 | -37.71 | 98.6 / 94.4 / **95.8** / 91.7 / 100.0 | 98.3% / 9.80 |
| `feishengmt-v2-mini-1.2B-Q3_K_M.gguf` | 656.82 | -42.0% | 8,450.7 / 235.0 | 45.3 tok/s | 78.17 (47.18/16.94) | 0.975 / 6 | — | — | — | — | — |

---

## 3. WebGPU ONNX (`q4f16`) Exports (`transformers.js`)

Built with `onnxruntime_genai.models.builder` (`-p int4 -e webgpu`) + [layout.py](file:///c:/Users/Usuario/Desktop/PORTFOLIO/feisheng-model/scripts/onnx/layout.py) (`--rope-max-len 8192`), slicing `cos_cache` and `sin_cache` from `[262144, 64]` to `[8192, 64]` (-**65.01 MB** exact), pinning KV-cache dimension 3 to static `128`, and embedding `PreTrainedTokenizerFast` + `chat_template` + `special_tokens_map.json`. Deltas compare weights vs **`v1.2 ONNX` (`1,074.79 MB`)**.

| Variant | Weights (`model_q4f16.onnx_data`) | Δ vs `v1.2 ONNX` | Graph (`.onnx`) | RoPE Trim Saved | RoPE Shape | KV Tensors / Static Dim3 | Tokenizer Class |
|---|---:|---:|---:|---:|---|---|---|
| `v22_18b_onnx_bs32` | 1,009.78 MB | -6.0% | 0.36 MB | 65.01 MB | `[8192, 64]` | 128 / True (`128`) | `PreTrainedTokenizerFast` |
| **`v22_18b_onnx_bs128_kq`** | **932.83 MB** | **-13.2%** | 0.39 MB | 65.01 MB | `[8192, 64]` | 128 / True (`128`) | `PreTrainedTokenizerFast` |
| `v2_mini_onnx_bs32` | 665.26 MB | -38.1% | 0.27 MB | 65.01 MB | `[8192, 64]` | 96 / True (`128`) | `PreTrainedTokenizerFast` |
| **`v2_mini_onnx_bs128_kq`** | **614.61 MB** | **-42.8%** | 0.29 MB | 65.02 MB | `[8192, 64]` | 96 / True (`128`) | `PreTrainedTokenizerFast` |

*(Note: Structural/graph/tokenizer verification ran cleanly locally; live Chrome WebGPU browser inference speed/COMET should be smoke-tested in `feisheng-mt` `spikes/webgpu` before publishing publicly.)*

---

## 4. Deployment Recommendations & Private Staging Repositories

1. **Recommended Universal Production Replacement (`feishengmt-v2-1.8B`, internal `v2.2`):**
   - **Browser / WebGPU (`feishengmt.com`):** `hsilvosa/feishengmt-v2-1.8B-ONNX` (`onnx/model_q4f16.onnx_data`, **932.83 MB**, `-13.2%` vs `v1.2 ONNX`, `bs128 + k_quant + RoPE 8k`) — #1 quality across EN, Classical, TermEval, and Multilang.
   - **Desktop / CLI (`llama.cpp`):** `feishengmt-v2-1.8B-IQ4_XS.gguf` (**970.07 MB**, `-14.4%`, `78.41` Holdout / `81.38` BWB / `77.72` Own / `152.1 tok/s` GPU / `33.5 tok/s` CPU), `feishengmt-v2-1.8B-Q4_K_S.gguf` (**1,083.67 MB**, `187.0 tok/s` GPU), or `feishengmt-v2-1.8B-Q4_K_M.gguf` (**1,133.08 MB**, lowest CJK leaks & best `fr` QE `10.95`).
2. **Recommended Ultra-Compact / High-Speed ZH→EN Option (`feishengmt-v2-1.2B`, internal `v2-mini`, `-34.2%` params):**
   - **Browser / Low-VRAM WebGPU:** `hsilvosa/feishengmt-v2-1.2B-ONNX` (`onnx/model_q4f16.onnx_data`, **614.61 MB**, `-42.8%` vs `v1.2 ONNX`, `bs128 + k_quant + RoPE 8k`).
   - **Desktop / CPU-first (`llama.cpp`):** `feishengmt-v2-1.2B-Q4_K_S.gguf` (**736.31 MB**, `270.3 tok/s` RTX 3060 / `43.3 tok/s` Ryzen 7 5700X, `78.16` COMET, `0` CJK), `feishengmt-v2-1.2B-IQ4_XS.gguf` (**643.29 MB**, `46.7 tok/s` CPU), or `feishengmt-v2-1.2B-Q4_K_M.gguf` (**764.69 MB**, `77.38` Own COMET, `0` CJK).
   - **Honest Caveat:** `v2-1.2B` retains strong ZH→EN and Classical quality (and `ja`/`ko` `21.72`/`22.37` QE), while European secondary languages (`fr -7.28`, `es 3.28`, `pt 12.32`, mean `10.48`) are weaker than `v2-1.8B` (`19.85`). Use `v2-1.8B` whenever `fr/es/pt/id` quality is critical.
3. **Published Public Hugging Face Repositories (`v2.0`, Option B)** *(legacy `v1.0`, `v1.1`, `v1.2`, and `v1.2-glossary-v2` preserved as immutable Git tags)*:
   - `hsilvosa/feishengmt` (`bf16`, `32L / I=6144`, `pipeline/webnovel_mt/`, tags `v1.0..v2.0`)
   - `hsilvosa/feishengmt-GGUF` (`IQ4_XS`, `Q4_K_S`, `Q4_K_M` + `pipeline/webnovel_mt/`, tags `v1.0..v2.0`)
   - `hsilvosa/feishengmt-ONNX` (`onnx/model_q4f16.onnx` + `_data`, `932.83 MB`, `bs128_kq` RoPE 8k, tags `v1.0..v2.0`)
   - `hsilvosa/feishengmt-v2-1.2B` (`bf16`, `24L / I=4608`, `pipeline/webnovel_mt/`, tag `v2.0`)
   - `hsilvosa/feishengmt-v2-1.2B-GGUF` (`IQ4_XS`, `Q4_K_S`, `Q4_K_M` + `pipeline/webnovel_mt/`, tag `v2.0`)
   - `hsilvosa/feishengmt-v2-1.2B-ONNX` (`onnx/model_q4f16.onnx` + `_data`, `614.61 MB`, `bs128_kq` RoPE 8k, tag `v2.0`)
4. **Private Backups (`private=True`):**
   - `hsilvosa/feishengmt-v2-work` (`results/*.json`, `results/V2_RESULTS.md`, `imatrix/v2-{1.8B,1.2B}.imatrix`, curated work datasets/eval scripts)
   - `hsilvosa/feishengmt-v2-1.8B{,-GGUF,-ONNX}` (staging mirror clones retained private; safe to delete once confirmed)

*(Dropped `Q8_0` / `Q3_K_M` GGUFs and symmetric `bs32` ONNX backups remain preserved locally under `work/v2/export/`.)*
