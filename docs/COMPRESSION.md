# Size Reduction & Quantization Study (`feishengmt` v1.2)

Can **feishengmt v1.2** (`Hy-MT2-1.8B`, 3.58 GB in `bf16`, 1.13 GB in GGUF `Q4_K_M`, 1.07 GB in ONNX `q4f16`) be shrunk further without losing translation quality, output formatting, multilingual compliance, or speed?

All benchmarks below were run on an NVIDIA GeForce RTX 3060 (12 GB VRAM) and Ryzen 7 5700X (8 cores / 16 threads) with greedy decoding (`temperature=0`, `do_sample=false`), using the exact v1.2 evaluation sets and `Unbabel/wmt22-comet-da`.

---

## 1. GGUF Compression Ladder (`llama.cpp` + `imatrix`)

An importance matrix (`imatrix`) was computed over 300 leak-free calibration examples (240 English paragraph windows + 60 multilingual windows across French, Portuguese, Spanish, Indonesian, Japanese, and Korean; ~90,665 tokens, 44 chunks of 2,048 tokens, final perplexity `16.816 ± 0.307`, zero 20-character shingle overlap with any evaluation set).

### Screening on Unseen Novels (`eval_holdout`, 120 windows, 10 unseen novels)

| Variant | Size (MB) | Δ vs `Q4_K_M` | VRAM (+MB) | Eval Speed (p=4, tok/s) | chrF | BLEU | COMET | Quotes as Ref | Paras as Ref | Chinese Left | Runaway |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (HF reference) | 3,582.20 | +216.1% | ~3,900 | — | 49.1 | 19.2 | 78.11 | 1.000 | 0.975 | 0.8% | 0.0% |
| `base_Q4_K_M` (no imatrix) | 1,133.08 | 0.0% | +2,205 | 235.2 | 48.9 | 18.9 | 77.94 | 1.000 | 0.992 | 0.8% | 0.0% |
| `Q4_K_M` + imatrix | 1,133.08 | 0.0% | +2,175 | 240.0 | 48.4 | 19.3 | 77.73 | 0.992 | 0.983 | 3.3% | 0.0% |
| `Q4_K_S` + imatrix | 1,083.67 | -4.4% | +2,134 | **265.6** | 48.3 | 19.2 | 77.87 | 0.992 | 0.975 | 2.5% | 0.0% |
| `IQ4_XS` + imatrix | 1,033.86 | -8.8% | +1,990 | 202.9 | 48.8 | 18.9 | 78.04 | 1.000 | 0.983 | 1.7% | 0.0% |
| `IQ4_XS` (`Q5_K` emb) + imatrix | 1,001.00 | -11.7% | +2,026 | 206.6 | **49.0** | 19.1 | **78.05** | 1.000 | 0.983 | 1.7% | 0.0% |
| **`IQ4_XS` (`Q4_K` emb) + imatrix** | **970.07** | **-14.4%** | +2,020 | 209.2 | **48.9** | **19.0** | **77.95** | **1.000** | 0.983 | 1.7% | 0.0% |
| **`Q3_K_M` + imatrix** | **951.02** | **-16.1%** | +1,941 | 231.1 | 48.7 | 18.5 | 77.93 | **1.000** | 0.983 | 2.5% | 0.0% |
| `IQ3_M` + imatrix | 900.82 | -20.5% | +1,934 | 134.1 | 48.1 | 18.4 | 77.66 | 0.992 | 0.975 | 2.5% | 0.0% |
| `IQ3_XS` + imatrix | 840.13 | -25.9% | +1,868 | 162.0 | 47.2 | 18.0 | 77.48 | 1.000 | 0.975 | 5.0% | 0.0% |
| `IQ3_XXS` + imatrix | 768.48 | -32.2% | +1,808 | 183.5 | 47.3 | 17.7 | 77.08 | 0.975 | 0.925 | 4.2% | 0.0% |
| `IQ2_M` + imatrix | 698.48 | -38.4% | +1,760 | 146.9 | 46.5 | 16.5 | 76.77 | 0.992 | 0.950 | 3.3% | 0.8% |

### Speed & VRAM Benchmark (24 BWB test windows on GPU; 6 windows on 8 CPU threads)

| Variant | Size (MB) | VRAM (+MB) | GPU p=1 (tok/s) | GPU p=4 (tok/s) | CPU 8t p=1 (tok/s) | s/window (GPU p=4) |
|---|---:|---:|---:|---:|---:|---:|
| `base_Q4_K_M` | 1,133.08 | +2,185 | 155.5 | 273.9 | 27.1 | 0.98 s |
| `Q4_K_S` + imatrix | 1,083.67 | +2,113 | **161.5** | **300.1** | 28.6 | **0.88 s** |
| `IQ4_XS` + imatrix | 1,033.86 | +2,054 | 133.0 | 227.1 | 30.2 | 1.18 s |
| **`IQ4_XS` (`Q4_K` emb) + imatrix** | **970.07** | +2,000 | 136.8 | 239.4 | **31.8** | 1.11 s |
| **`Q3_K_M` + imatrix** | **951.02** | +2,036 | 141.6 | **276.8** | **31.7** | **0.96 s** |
| `IQ3_M` + imatrix | 900.82 | +1,934 | 111.2 | 156.6 | 25.9 | 1.69 s |
| `IQ3_XS` + imatrix | 840.13 | +1,876 | 127.4 | 171.6 | 25.9 | 1.52 s |

### Full 3-Set & Multilingual Validation (60 prompts across `fr`, `pt`, `es`, `id`, `ja`, `ko`)

| System | Size (MB) | Unseen Novels (chrF / BLEU / COMET) | External BWB Test (chrF / BLEU / COMET) | In-Domain (chrF / BLEU / COMET) | Multilingual Adherence |
|---|---:|---|---|---|---|
| `bf16` (HF) | 3,582.20 | 49.1 / 19.2 / 78.11 | 53.0 / 22.6 / 81.25 | 55.2 / 23.1 / 77.57 | — |
| `base_Q4_K_M` | 1,133.08 | 48.9 / 18.9 / 77.94 | 53.0 / 22.7 / 81.12 | 55.0 / 22.5 / 77.62 | 60/60 (100%) |
| **`IQ4_XS` (`Q4_K` emb) + imatrix** | **970.07** | **48.9 / 19.0 / 77.95** | **52.8 / 22.3 / 81.18** | **55.0 / 21.9 / 77.60** | **60/60 (100%)** |
| **`Q3_K_M` + imatrix** | **951.02** | 48.7 / 18.5 / 77.93 | 52.3 / 21.7 / 80.95 | 54.5 / 21.5 / 77.54 | **60/60 (100%)** |
| `IQ3_M` + imatrix | 900.82 | 48.1 / 18.4 / 77.66 | 52.3 / 21.9 / 80.99 | 53.6 / 21.2 / 77.32 | 60/60 (100%) |

---

## 2. Browser ONNX (WebGPU) Compression

Inspecting `model_q4f16.onnx_data` (1,074.79 MB) revealed two direct sources of overhead:
1. **Oversized RoPE cache tables (`67.1 MB`)**: `cos_cache` and `sin_cache` are stored at `[262144, 64]` FP16 because `config.json` sets `max_position_embeddings: 262144`, even though translation windows fit well under 8,192 tokens. Slicing both tables to `[8192, 64]` saves **65 MB** with bit-identical math.
2. **Quantization block size (`111.9 MB` in FP16 scales)**: The default `block_size=32` allocates 0.5 bits/weight solely to FP16 scale tensors. Increasing `block_size` to `64`, `128`, or `256` (optionally with `algo_config=k_quant`) shrinks scale overhead significantly.

All variants were built with `onnxruntime_genai.models.builder` (`-p int4 -e webgpu`) and executed in **real Chrome WebGPU** (`transformers.js`) on the first 50 windows of `eval_holdout`:

| ONNX Variant | Weights (MB) | Δ vs Base | Load (s) | Speed (tok/s) | Exact Match vs Base | chrF | BLEU | COMET | Q_ref / P_ref | Chinese Left |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `onnx_base` (`bs=32`, RoPE 262k) | 1,074.79 | 0.0% | 4.1 | **61.4** | 100.0% | 48.4 | 16.2 | 77.66 | 1.000 / 0.960 | 0.0% |
| **`onnx_rope8k_bs32`** (RoPE 8k) | **1,009.77** | **-6.0%** | 4.4 | 56.2 | **100.0%** | **48.4** | **16.2** | **77.66** | 1.000 / 0.960 | 0.0% |
| `onnx_rope8k_bs64` | 953.80 | -11.3% | 3.8 | 54.8 | 0.0% | 48.0 | 16.6 | 77.50 | 0.980 / 0.980 | 0.0% |
| **`onnx_rope8k_bs128_kq`** (`k_quant`) | **932.81** | **-13.2%** | 3.6 | 53.3 | 0.0% | **48.4** | **16.3** | **77.81** | 0.980 / 0.940 | 0.0% |
| `onnx_rope8k_bs128` | 925.82 | -13.9% | 3.5 | 54.8 | 0.0% | 48.1 | 16.4 | 77.43 | 1.000 / 0.980 | 0.0% |
| `onnx_rope8k_bs256` | 911.82 | -15.2% | 3.7 | 51.0 | 0.0% | 48.0 | 16.5 | 77.39 | 1.000 / 0.960 | 2.0% |

Reference baselines on the exact same 50 windows: `bf16` chrF=48.9 / BLEU=17.0; `base_Q4_K_M` chrF=48.5 / BLEU=16.5 / COMET=77.76; `IQ4_XS (Q4_K emb) + imatrix` chrF=48.8 / BLEU=16.6 / COMET=77.80.

---

## 3. Takeaways

- **Zero-loss GGUF shrink:** `IQ4_XS` + `imatrix` + `--token-embedding-type Q4_K` (**970.07 MB**, **-14.4%**) matches `Q4_K_M` COMET across all three test sets (77.95 / 81.18 / 77.60 vs 77.94 / 81.12 / 77.62), keeps 100% multilingual adherence, reduces VRAM by ~185 MB, and runs **+17.3% faster on CPU** (31.8 vs 27.1 tok/s), with a minor GPU throughput trade-off (239.4 vs 273.9 tok/s at `p=4`).
- **Best GGUF size/speed balance:** `Q3_K_M` + `imatrix` (**951.02 MB**, **-16.1%**) preserves full GPU speed (276.8 tok/s at `p=4`) and +17.0% CPU speed (31.7 tok/s), with only -0.17 COMET on BWB (80.95 vs 81.12).
- **Quality cliff:** Below **900 MB** (`IQ3_XS` 840 MB, `IQ3_XXS` 768 MB, `IQ2_M` 698 MB), residual Chinese characters rise to 4–5% and paragraph/COMET scores degrade clearly.
- **Bit-exact WebGPU shrink:** Trimming `cos_cache`/`sin_cache` to 8,192 positions cuts **65 MB** (`1,009.77 MB`, **-6.0%**) with **100.0% exact output match**.
- **Best quality-preserving WebGPU shrink:** `block_size=128` + `algo_config=k_quant` + RoPE 8k (**932.81 MB**, **-13.2%**) ties chrF (48.4) and improves COMET (77.81 vs 77.66) over the baseline ONNX build, loading faster (3.6 s vs 4.1 s) at ~53.3 tok/s.
