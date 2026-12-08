# feishengmt (`feishengmt-model`)

> **Live deployment:** **feishengmt v2.0** powers **[feishengmt.com](https://feishengmt.com/)**, where chapters of Chinese web novels are translated client-side inside the reader's browser via WebGPU (`932.8 MB` ONNX) and by a background `llama.cpp` worker (`Q4_K_M`). Active model status and searchable Glossary v2: [feishengmt.com/translate/model/](https://feishengmt.com/translate/model/).
>
> **Links:** [HF Collection (`feishengmt`)](https://huggingface.co/collections/hsilvosa/feishengmt) · [Project Write-up (hsilvosa.com)](https://hsilvosa.com/projects/feishengmt/) · [Model v2.0 (`1.8B`)](https://huggingface.co/hsilvosa/feishengmt) · [Compact v2 (`1.2B`)](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B) · [GGUF](https://huggingface.co/hsilvosa/feishengmt-GGUF) · [ONNX (WebGPU)](https://huggingface.co/hsilvosa/feishengmt-ONNX) · [Origin Thesis (`MT Wuxia TFG`)](https://huggingface.co/collections/hsilvosa/mt-wuxia-tfg)

**feishengmt** is an open family of Chinese-to-English translation models (plus six secondary languages: French, Portuguese, Spanish, Indonesian, Japanese, and Korean) specialized in *wuxia*, *xianxia*, and web-novel fiction, derived from [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) (Apache-2.0, not endorsed by Tencent). This repository contains the multi-stage training, distillation, preference-tuning, structured pruning, evaluation, `imatrix` GGUF quantization, RoPE-trimmed WebGPU ONNX export, and inference pipeline (`webnovel_mt`) behind it.

This project is a **practical expansion of [hsc-mtl-wuxia](https://github.com/hsilvosa/hsc-mtl-wuxia)**, an undergraduate thesis (TFG) on machine translation for wuxia literature whose main result was that **domain adaptation matters far more than parameter scale** (e.g., QLoRA lifted Gemma 3 27B from `10.6` to `26.3` SacreBLEU while scaling base models from 12B to 27B plateaued). **feishengmt** pushes that insight to consumer hardware and browser tabs: **`v2.0` (1.8B)** beats `Index-Translate-2B` and `Hy-MT3-7B` across all three English benchmarks and older Traditional Chinese (`−35.48` QE, `+5.22` over `v1.2`), drops leftover Chinese characters from `71` to **`2`**, shrinks the WebGPU download to **`932.83 MB`** (`−13.2%`), and ships alongside a pruned/distilled **`1.2B`** sibling (`614.61 MB` WebGPU ONNX, up to **`270.3 tok/s`** on an RTX 3060).

---

## Published Model Family (`v2.0`)

All six public repositories live in the **[`feishengmt` Hugging Face collection](https://huggingface.co/collections/hsilvosa/feishengmt)** (earlier releases `v1.0`, `v1.1`, `v1.2`, and `v1.2-glossary-v2` remain pinned as immutable Git tags on the three main repos):

| Repository | Format | Size | Role |
|---|---|---:|---|
| **[hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt)** | `bf16` (`transformers`) | `3.58 GB` | Flagship `1.8B` (32L, `I=6144`) merged checkpoint + `pipeline/` |
| **[hsilvosa/feishengmt-GGUF](https://huggingface.co/hsilvosa/feishengmt-GGUF)** | GGUF (`llama.cpp`) | `970 MB – 1.13 GB` | Desktop/CLI `1.8B` (`IQ4_XS`, `Q4_K_S`, `Q4_K_M` + leak-free `imatrix`) |
| **[hsilvosa/feishengmt-ONNX](https://huggingface.co/hsilvosa/feishengmt-ONNX)** | ONNX `q4f16` (WebGPU) | **`932.83 MB`** | In-browser `1.8B` (`bs128 k_quant`, RoPE 8k) — **live on `feishengmt.com`** |
| **[hsilvosa/feishengmt-v2-1.2B](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B)** | `bf16` (`transformers`) | `2.36 GB` | Pruned/distilled `1.2B` (24L, `I=4608`, `−34.2%` params) — fast ZH→EN |
| **[hsilvosa/feishengmt-v2-1.2B-GGUF](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B-GGUF)** | GGUF (`llama.cpp`) | `643 – 765 MB` | Ultra-fast ZH→EN (`IQ4_XS`, `Q4_K_S`, `Q4_K_M`, up to `270 tok/s` GPU) |
| **[hsilvosa/feishengmt-v2-1.2B-ONNX](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B-ONNX)** | ONNX `q4f16` (WebGPU) | **`614.61 MB`** | Ultra-light ZH→EN browser build (`−42.8%` vs `v1.2` ONNX) |

---

## Version History (`v0.1` → `v2.0`)

| Version | Training Data & Method | Key Milestones |
|---|---|---|
| **v0.1** | LoRA (`r=16`, `α=32`) on 3 novels (`docmt.py` piece splitter) | Fixed genre vocabulary; required code-level quote splitting. |
| **v0.2** | Rebuilt aligned paragraph windows (60–600 chars) with script/quote perturbations | Learned paragraph structure and English curly quotes natively (`windows.py`, 96–98% cross-paragraph quotes). |
| **v1.0** | v0.2 + 1,018 self-generated multilingual examples (`fr/pt/es/id/ja/ko`) | First public HF & site release; 97–100% target language adherence. |
| **v1.1** | Scaled Stage 1 across ~200 novels (~112k windows, ~29M tokens) + multilingual top-up | +1.1 COMET unseen, +0.9 BWB over `v1.0`. |
| **v1.2** *(legacy)* | Single-teacher COMET DPO (`8,039` pairs, RTX 3060) + **Glossary v2** (`v1.2-glossary-v2`) | Tied `Index-Translate-2B` on unseen COMET (`78.17`); upgraded prompt layer to 175 curated terms (`TermEval v2`: `98.6%` cult, `87.5%` FP clean vs `41.7%` v1). |
| **v2.0** *(current)* | **Multi-objective SFT (`133,393` rows, multi-teacher oracle) + strict multi-teacher DPO (`5,257` pairs, H100)** + pruned/distilled **`1.2B`** sibling | Beats `v1.2`, `Index-Translate-2B`, `Hy-MT3-1.8B/7B`, and `Qwen3.5-2B` on all 3 English sets & OOD classical (`+5.22` QE); drops CJK leaks `71 → 2`; `100%` multilingual adherence; cuts WebGPU ONNX `−13.2%` (`1.8B`) / `−42.8%` (`1.2B`). |

---

## v2.0 Training, Pruning & Compression

Full experiment log and phase tables are documented in [docs/V2_RESULTS.md](docs/V2_RESULTS.md) (legacy `v1.x` logs stay in [docs/RESULTS.md](docs/RESULTS.md) and [docs/ITERATIONS.md](docs/ITERATIONS.md)). Every stage enforces a strict **20-character Chinese shingle exclusion filter** against all six evaluation suites.

* **Flagship `1.8B` (`v2.0`, internal `v2.2` — `scripts/modal_jobs/phase2c_oracle_v22.py`):**
  1. *Multi-teacher oracle pooling:* Ranked structurally clean outputs from `tencent/Hy-MT3-30B-A3B-FP8` and `IndexTeam/Index-Translate-2B` per window using `Unbabel/wmt20-comet-qe-da` (`6,000` classical passages: `3,227` 30B / `2,773` Index-2B; `12,000` multilingual windows, 2k per language).
  2. *Stage 1 SFT (`133,393` examples):* `107,437` gold English windows (script/quote perturbations + reference-filtered Glossary v2 + dropout + distractors), `4,392` sentences, `2,064` preset override rows (`2×`), `1,500` sparse core term examples, `6,000` classical oracle passages, and `12,000` multilingual oracle windows.
  3. *Stage 2 Strict Multi-Teacher DPO (`5,257` pairs, `328` steps):* `3,511` EN (`wmt22-comet-da`), `547` classical, and `1,199` multilingual (`wmt20-comet-qe-da`) pairs combining on-policy samples and `Index-Translate-2B`. Any candidate with wrong paragraph count, newline drift, leftover CJK, or glossary/language failure is disqualified from the chosen side.
* **Compact `1.2B` (`feishengmt-v2-1.2B` — `scripts/modal_jobs/phase3_v2_mini.py`):**
  1. Greedy CE layer pruning (`32 → 24` layers, protecting `{0, 1, 30, 31}`, dropping `[13, 23, 27, 14, 5, 24, 15, 16]`).
  2. Activation-weighted SwiGLU MLP pruning (`6144 → 4608`, ranked by `mean(|act|) · ||W_down||_2`) → **`1,178.68M` params** (`−34.2%` total, `−39.6%` non-embedding weights, identical 120,818-token vocabulary and tokenizer).
  3. Full-vocabulary forward-KL logit distillation (`146,844` rows, `T=1.5`) + tri-teacher DPO (`5,139` pairs, `321` steps).
* **Rejected ablations (`scripts/modal_jobs/phase3b_polish.py`):** Post-DPO LoRA SFT (`v2.3`) lifted `time_units` (`83.3 → 91.7%`) and `chrF`/`BLEU`, but erased DPO's semantic gains (`78.43 → 77.68` unseen COMET, `−35.48 → −38.56` OOD QE); a second KD epoch (`v2-mini R2`) dropped multilingual QE (`10.48 → 8.89`). Both failed automated gates and were discarded.
* **Local quantization (`scripts/quantize/`, `scripts/onnx/`):**
  * **GGUF:** Calibrated `llama-imatrix` over 300 leak-free windows (`240` EN + `60` ML, `~94,256` tokens, `0` 20-char shingle overlap). Kept only `IQ4_XS` (`Q4_K` embeddings), `Q4_K_S`, and `Q4_K_M` (`Q8_0` and `Q3_K_M` dropped as dominated).
  * **WebGPU ONNX (`q4f16`):** `onnxruntime_genai.models.builder` (`block_size=128`, `algo_config=k_quant`) + `scripts/onnx/layout.py --rope-max-len 8192` slicing `cos_cache`/`sin_cache` from `[262144, 64]` to `[8192, 64]` (**−65.01 MB** bit-exact for ≤8k context), static KV head dim `128`, and `PreTrainedTokenizerFast` + `special_tokens_map.json` for `transformers 4/5`, `llama.cpp`, and `transformers.js` compatibility.

---

## Results (`v2.0`, Unified Six-Suite Harness)

Greedy decoding (`do_sample=False`), single run, whole window as one prompt (`wmt22-comet-da` for COMET, `wmt20-comet-qe-da` for OOD classical & multilingual QE).

### Translation quality (`bf16`)

| System | Params | Unseen (`n=120`) | BWB (`n=263`) | In-domain (`n=180`) | Classical QE (`n=22`) | Paras (H/B/O) | CJK chars | ML `% / QE` |
|---|---:|---|---|---|---:|---|---:|---:|
| **`feishengmt v2.0` (1.8B)** | **1.79B** | 48.32 / 18.08 / **78.43** | 52.03 / 21.16 / **81.48** | 53.93 / 20.23 / **77.76** | **−35.48** | **99.2 / 98.1 / 99.4%** | **2** | **100%** / 19.85 |
| `feishengmt-v2-1.2B` | 1.18B | 47.53 / 17.73 / 78.19 | 50.83 / 19.84 / 81.03 | 52.83 / 19.74 / 77.31 | −35.90 | **99.2 / 98.9 / 98.9%** | **2** | **100%** / 10.48 |
| `feishengmt v1.2` *(legacy)* | 1.79B | **49.30** / **19.26** / 78.17 | **53.03** / **22.54** / 81.25 | **55.23** / **22.93** / 77.57 | −40.70 | 98.3 / 98.9 / 99.4% | 71 | 96.7% / 18.35 |
| `Index-Translate-2B` | 1.88B | 48.66 / 18.79 / 78.29 | 51.87 / 21.31 / 81.22 | 50.30 / 15.51 / 77.07 | −36.97 | 85.0 / 92.4 / 79.4% | 54 | **100% / 21.80** |
| `Hy-MT3-1.8B` | 1.79B | 47.68 / 16.40 / 77.37 | 50.91 / 18.92 / 80.51 | 48.26 / 12.82 / 76.04 | −39.20 | 95.0 / 95.1 / 90.0% | 5 | 98.3% / 17.28 |
| `Hy-MT3-7B` | 7.50B | 47.42 / 16.40 / 77.89 | 51.32 / 19.79 / 80.87 | 48.43 / 13.17 / 76.45 | −36.18 | 50.8 / 64.3 / 61.1% | 0 | **100%** / 20.58 |
| `Qwen3.5-2B` | 1.88B | 42.89 / 12.50 / 76.20 | 45.94 / 15.58 / 79.07 | 44.37 / 11.41 / 75.07 | −42.20 | 15.0 / 12.6 / 20.6% | 759 | 81.7% / 3.42 |

### Terminology (`TermEval v2`, 265 held-out segments, `bf16`)

* **`feishengmt v2.0` (1.8B):** Cultivation `67.9%` plain / **`99.3%`** Glossary v2 · Honorifics `61.1%` / **`96.3%`** · Time units `41.7%` / `83.3%` · FP traps clean **`95.8%`** · Dynamic per-novel overrides **`100.0%`** (vs `82.6%` `Index-Translate-2B`).
* **`feishengmt-v2-1.2B`:** Cultivation **`70.0%`** plain / `95.7%` Glossary v2 · Honorifics **`63.0%`** / `96.3%` · Time units **`50.0%`** / `83.3%` · FP traps `91.7%` · Dynamic overrides **`100.0%`**.

### Local GGUF & WebGPU ONNX speed / footprint (RTX 3060 12 GB + Ryzen 7 5700X, 8t)

| Artifact | Size (MB) | Δ vs `v1.2` | GPU `tg128` | CPU 8t `tg64` | Unseen COMET | ML `% / QE` |
|---|---:|---:|---:|---:|---:|---:|
| `1.8B IQ4_XS` (`imatrix`) | **970.07** | **−14.4%** | 152.1 tok/s | **33.5 tok/s** | **78.41** | 98.3% / 19.27 |
| `1.8B Q4_K_S` (`imatrix`)\* | 1,083.67 | −4.4% | **187.0 tok/s** | 30.9 tok/s | **78.42** | — |
| `1.8B Q4_K_M` (plain) | 1,133.08 | 0.0% | 183.0 tok/s | 29.1 tok/s | 78.35 | **100% / 19.43** |
| `1.8B ONNX q4f16` (WebGPU) | **932.83** | **−13.2%** | browser | — | verified live | — |
| `1.2B IQ4_XS` (`imatrix`) | **643.29** | **−43.2%** | 217.3 tok/s | **46.7 tok/s** | 78.09 | 98.3% / 9.80 |
| `1.2B Q4_K_S` (`imatrix`)\* | 736.31 | −35.0% | **270.3 tok/s** | 43.3 tok/s | **78.16** | — |
| `1.2B Q4_K_M` (plain) | 764.69 | −32.5% | 247.2 tok/s | 34.1 tok/s | 78.13 | **100%** / 8.83 |
| `1.2B ONNX q4f16` (WebGPU) | **614.61** | **−42.8%** | browser | — | ORT tested | — |

*\* `Q4_K_S` was screened on Unseen (`n=120`) + `llama-bench`; `IQ4_XS` and `Q4_K_M` completed all 6 benchmarks.*

---

## Install & Translate

```bash
pip install -e .            # library and CLI (zero dependencies for llama-server mode)
pip install -e ".[hf]"      # adds PyTorch + transformers backend
pip install -e ".[train]"   # adds training and evaluation dependencies
```

### CLI with `llama.cpp` (GGUF)

```bash
huggingface-cli download hsilvosa/feishengmt-GGUF \
  feishengmt-v2-1.8B-IQ4_XS.gguf --local-dir models
llama-server -m models/feishengmt-v2-1.8B-IQ4_XS.gguf -c 8192 -np 4 --jinja --port 8080
webnovel-translate chapter_zh.txt -o chapter_en.txt --url http://127.0.0.1:8080 \
  --glossary novel_terms.tsv --glossary-preset core
```

### Python (`transformers`)

```python
from webnovel_mt import glossary
from webnovel_mt.translate import hf_backend
from webnovel_mt.windows import translate_document_windows

backend = hf_backend("hsilvosa/feishengmt")  # pin revision="v1.2-glossary-v2" for legacy v1.2
extra = glossary.load_extra_glossary("novel_terms.json")  # optional per-novel overrides
text = open("chapter_zh.txt", encoding="utf-8").read()
print(translate_document_windows(text, backend, extra_glossary=extra))
```

### Browser (`transformers.js` + WebGPU)

```js
import { pipeline } from "@huggingface/transformers";

const gen = await pipeline("text-generation", "hsilvosa/feishengmt-ONNX", {
  revision: "v2.0",
  dtype: "q4f16",
  device: "webgpu",
});
const prompt = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n他拱手道：“前辈请留步。”";
const out = await gen([{ role: "user", content: prompt }], { max_new_tokens: 500, do_sample: false });
console.log(out[0].generated_text.at(-1).content);
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `webnovel_mt/` | Core package: `windows.py` (paragraph-window planner, quote carry-over & validation), `glossary.py` (Glossary v2 span matching, presets, `时辰`/`一炷香`/`一盏茶`/`一刻钟` time rules), `docmt.py` (legacy v0.1 piece pipeline), `perturb.py`, `translate.py` (CLI), `data/` (`glossary_core.json` 175 terms, `glossary_multilang.json` 66, `glossary_presets.json`, `glossary_legacy_v1.json`) |
| `scripts/hf_jobs/` | Cloud H100 evaluation & early v2 distillation/training jobs (`eval_suite_v2.py`, `phase1_distill.py`, `phase2*.py`) |
| `scripts/modal_jobs/` | Modal H100 v2.0 pipeline: multi-teacher oracle & DPO (`phase2c_oracle_v22.py`), 1.2B pruning + KD + DPO (`phase3_v2_mini.py`), rejected ablations (`phase3b_polish.py`) |
| `scripts/prepare/` | Dataset builders, source pools, multilingual QE filtering, DPO pair builders, overlap audits |
| `scripts/glossary/` | Core BWB audit & per-novel glossary extraction |
| `scripts/train/` | Local LoRA SFT (`train_lora.py`), DPO (`train_dpo.py`), glossary distillation, adapter merge |
| `scripts/quantize/` | Local Phase 4 GGUF + leak-free `imatrix` pipeline (`prepare_phase4.py`, `build_phase4_gguf.py`, `upload_phase4.py`) and legacy `make_gguf.sh` |
| `scripts/onnx/` | WebGPU ONNX export (`build_phase4_onnx.py`, `layout.py` with `--rope-max-len` slicing & offset repacking) |
| `scripts/eval/` | Local GGUF benchmark runner (`bench_phase4_gguf.py`), `TermEval v2` builder/evaluator, example sampler (`sample_v2_examples.py`), COMET scoring |
| `scripts/hf/` | Release staging (`stage_v2_release.py`), Option B publication (`publish_v2_option_b.py`), legacy `prepare_release.py` / `upload.py` |
| `release/` | Published Hugging Face model cards (`MODEL_CARD_{MAIN,GGUF,ONNX}_V2.md`, `MODEL_CARD_V2_1.2B*.md`, legacy v1 cards) |
| `docs/`, `results/` | [V2_RESULTS.md](docs/V2_RESULTS.md), [RESULTS.md](docs/RESULTS.md), [ITERATIONS.md](docs/ITERATIONS.md), [ONNX.md](docs/ONNX.md), [COMPRESSION.md](docs/COMPRESSION.md), and aggregate metric JSONs (no corpus text) |
| `tests/` | Unit tests for glossary, perturbation, quote-splitting, and window validation (`pytest`) |

> **Note on data:** No copyrighted training corpora, held-out parallel text sets, or model weights are hosted in this repository. Point `WUXIA_CORPUS_ROOT` / `WUXIA_RAW_ROOT` to your local corpus and `WEBNOVEL_WORK` to a working directory to reproduce training.

---

## Known Limitations

* **Multilingual trade-offs:** `v2.0` (1.8B) hits `100%` language adherence (`19.85` mean QE), while `Index-Translate-2B` still leads on mean QE (`21.80`, mainly `es`/`pt`) and legacy `v1.2` edged out `v2.0` on the 10-prompt `fr` slice (`13.22` vs `7.87`). The pruned **`1.2B`** sibling drops European secondary languages (`10.48` mean QE; `fr −7.28`, `es 3.28`) — use `1.8B` whenever `fr/es/pt/id` matter.
* **GGUF `IQ4_XS` vs `Q4_K_M`:** `1.8B IQ4_XS` (`970 MB`) wins size, CPU speed, and EN COMET (`78.41`), while `Q4_K_M` (`1,133 MB`) wins residual CJK cleanliness (`0` OOD CJK vs `9`) and French QE (`10.95` vs `1.78`).
* **Time units in `bf16`:** `TermEval v2` `time_units` is `83.3%` in `bf16` (`87.5%` in `IQ4_XS`), below `Hy-MT3`'s `100%`.
* **Evaluation scope:** Single greedy run per benchmark; non-English and OOD classical metrics are reference-free; COMET is used in both DPO selection and evaluation.

---

## License & Attribution

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). **feishengmt** is a fine-tuned derivative of [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) (Apache-2.0, Tencent) and is not endorsed by Tencent.

```bibtex
@misc{zheng2026hymt2,
  title={Hy-MT2: A Family of Fast, Efficient and Powerful Multilingual Translation Models in the Wild},
  author={Mao Zheng and Zheng Li and Tao Chen and Bo Lv and Mingrui Sun and Mingyang Song and Jinlong Song and Hong Huang and Decheng Wu and Hai Wang and Yifan Song and Yanfeng Chen and Guanwei Zhang},
  year={2026},
  eprint={2605.22064},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```
