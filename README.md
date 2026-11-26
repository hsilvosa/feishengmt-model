# feishengmt (`feishengmt-model`)

> **Live deployment:** **feishengmt** powers **[feishengmt.com](https://feishengmt.com/)**, where chapters of Chinese web novels are translated client-side directly inside the reader's browser via WebGPU — with zero server-side inference.
>
> **Links:** [feishengmt.com](https://feishengmt.com/) · [Project Write-up (hsilvosa.com)](https://hsilvosa.com/projects/feishengmt/) · [HF Model (`v1.2`)](https://huggingface.co/hsilvosa/feishengmt) · [HF GGUF](https://huggingface.co/hsilvosa/feishengmt-GGUF) · [HF ONNX (WebGPU)](https://huggingface.co/hsilvosa/feishengmt-ONNX) · [Origin Thesis (`hsc-mtl-wuxia`)](https://github.com/hsilvosa/hsc-mtl-wuxia)

**feishengmt** is a 1.8-billion-parameter Chinese-to-English translation model (plus six secondary target languages) specialized in *wuxia* and *xianxia* web fiction, built as a multi-stage LoRA + DPO fine-tune of [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) (Apache-2.0). This repository contains the training, preference-tuning, evaluation, quantization, ONNX WebGPU export, and inference pipeline (`webnovel_mt`) behind it.

This project is a **practical expansion of [hsc-mtl-wuxia](https://github.com/hsilvosa/hsc-mtl-wuxia)**, an undergraduate thesis on machine translation for wuxia literature whose key finding was that **domain adaptation matters far more than parameter scale** (e.g., a QLoRA adapter lifted Gemma 3 27B from 10.6 to 26.3 SacreBLEU, while scaling base models from 12B to 27B plateaued). While the thesis models were too heavy for consumer devices, **feishengmt** takes that insight to the opposite extreme: a ~1.1 GB quantized 1.8B model (1.13 GB GGUF `Q4_K_M`, 1.07 GB WebGPU ONNX `q4f16`) that trains on a single 12 GB RTX 3060, preserves paragraph structure and dialogue quotation marks, follows a genre terminology glossary, and matches larger 2B baselines on unseen novels.

---

## Model & Base Selection

* **Architecture:** `HunYuanDenseV1ForCausalLM` (`tencent/Hy-MT2-1.8B`, 1.79B parameters, 32 layers, `hidden_size=2048`, `intermediate_size=6144`, GQA 16 query / 4 KV heads, tied word embeddings, Apache-2.0).
* **Why Hy-MT2-1.8B:** Among small consumer-runnable candidates (`Hy-MT2-1.8B`, `Index-Translate-2B`, `Gemma 4 E2B`, `Qwen3.5-2B`), Hy-MT2-1.8B was the smallest, had a native terminology prompt (`参考下面的翻译：X 翻译成 Y`), left almost no untranslated Chinese characters zero-shot (1/150 vs 10/150 for Gemma 4 E2B and Qwen3.5-2B), and carries a standard Apache-2.0 license with full redistribution rights.

---

## Version History (`v0.1` → `v1.2`)

| Version | Training Data & Method | Key Capabilities & Milestones |
|---|---|---|
| **v0.1** | LoRA (`r=16`, `α=32`) on 20k sentences + 268 honorifics + 3k paragraphs from 3 novels, with glossary prompt (`docmt.py` piece splitter) | Fixed genre vocabulary & honorific compliance (85% → 97% via glossary); sentence chrF 38.6 → 47.9; exported 1.13 GB GGUF & 1.07 GB WebGPU ONNX. Required code-level quote splitting. |
| **v0.2** | Rebuilt aligned paragraph windows (60–600 chars) with source perturbations (Traditional Chinese, `「」` corner quotes, split quotes across paragraphs); 7.4M tokens | Learned paragraph structure and English curly quotes natively (`windows.py`); cross-paragraph quote accuracy jumped from 0–2% to 96–98%; Traditional script penalty eliminated. |
| **v1.0** | v0.2 + Stage 2 multilingual top-up (1,018 self-generated, LaBSE/form-filtered examples across `fr`, `pt`, `es`, `id`, `ja`, `ko`) | First public Hugging Face & site release; restored 97–100% target language adherence across all 6 secondary languages without regressing English quality. |
| **v1.1** | Scaled Stage 1 across ~200 genre novels (~112k filtered paragraph windows, ~29M tokens + 4.4k sentences) + Stage 2 multilingual top-up | Closed the out-of-domain gap: +1.1 COMET on unseen novels and +0.9 COMET on the external BWB test set over v1.0. |
| **v1.2** | **Stage 3 COMET-guided DPO** on 8,039 preference pairs (`β=0.1`, `nll_weight=0.2`, 502 steps, 85 min on RTX 3060) | **Current release:** +0.7 to +1.0 COMET and +1.4 to +1.9 chrF over v1.1; ties `Index-Translate-2B` & `Hy-MT2-1.8B` on unseen-novel COMET while leading on chrF, BLEU, and paragraph/quote fidelity. |

---

## Training Stages (v1.2)

All three stages run on a **single RTX 3060 (12 GB VRAM)** in `bf16` using LoRA (`r=16`, `alpha=32`, all attention and MLP projections), PyTorch SDPA attention, and chunked answer-token-only cross-entropy / log-prob computation (`scripts/train/train_lora.py`, `scripts/train/train_dpo.py`). Every stage applies a strict 20-character Chinese shingle filter against all evaluation sets.

1. **Stage 1 — English Paragraph-Window LoRA SFT (`~11h 25m`, `2,750` steps, `lr=2e-4`):**
   * ~112,000 filtered paragraph windows (~29M tokens) + 4,400 sentences across ~200 novels.
   * Automated quality filters removed misaligned quote pairs, LaBSE similarity `< 0.5`, implausible length ratios, and leftover web navigation/notes.
   * Random source perturbations (Traditional Chinese via OpenCC, `「」` corner brackets, split dialogue boundaries) teach robustness to messy real-world inputs while keeping clean English targets; curated glossary entries (`webnovel_mt/data/`) are injected into the prompt when respected by the reference.
2. **Stage 2 — Multilingual Top-Up (`15m`, `82` steps, `lr=1e-4`):**
   * 1,018 self-translated examples in French, Portuguese, Spanish, Indonesian, Japanese, and Korean generated by Stage 1 (`scripts/prepare/build_multilang.py`) and filtered for paragraph parity, language detection, zero English/Chinese leakage, and LaBSE similarity `≥ 0.72`.
   * Mixed with 1,500 English windows and 300 English sentences to preserve the primary ZH→EN direction.
3. **Stage 3 — COMET-Guided DPO Preference Tuning (`85m`, `502` steps, `lr=5e-6`, `4.9 GB` VRAM):**
   * On 9,869 held-out training windows (~8,400 from unseen-stage-1 chapters + 1,500 earlier corpus windows), v1.1 generated 8 candidates per window (1 greedy + 7 sampled), scored against references with `Unbabel/wmt22-comet-da`.
   * For each window, the highest-COMET candidate that **preserved source paragraph count and quote marks** was paired with the lowest-scoring candidate (8,039 pairs, mean gap 6.2 COMET points).
   * Optimized with DPO (`β=0.1`) plus an RPO-style chosen-answer NLL regularizer (`nll_weight=0.2`) against cached reference log-probs (`scripts/train/train_dpo.py`).

---

## Implementation Highlights

* **Paragraph-Window Pipeline (`webnovel_mt/windows.py`):** Groups paragraphs into windows up to 400 characters, tracks quotes that stay open across paragraph boundaries (`carry_quote`), validates every output for paragraph parity, balanced/matching quotes, absence of leftover Chinese, and absence of repetition loops, and automatically splits and retries any failing window.
* **Native Terminology Glossary (`webnovel_mt/glossary.py`, `webnovel_mt/data/`):** Injects matching entries from 44 curated genre terms (enforcing the Senior/Junior convention for `师兄`/`师弟`/`前辈`/`贤侄`) and 32 recurring names/titles via Hy-MT2's native prompt, plus automatic `时辰` time-unit conversion (`三个时辰` → `six hours`).
* **Legacy Piece Pipeline (`webnovel_mt/docmt.py`):** Quote-aware 250-character piece splitter and punctuation restorer preserved via `--pipeline pieces` for `v0.1`.
* **GGUF & WebGPU ONNX Export (`scripts/quantize/make_gguf.sh`, `scripts/onnx/`):** Merges LoRA into `bf16`, quantizes to `Q4_K_M` (1.13 GB) for `llama.cpp`, and builds a fused `MatMulNBits` + `GroupQueryAttention` ONNX (`q4f16`, 1.07 GB) via `onnxruntime_genai.models.builder` patched by `scripts/onnx/layout.py` for `transformers.js` (external data naming, static KV-cache head dim 128, and embedded chat template).

---

## Results (v1.2)

Evaluated with greedy decoding across three test suites (zero training overlap): **Unseen novels** (10 novels left out of all training), **External test** (official BWB test set, Jiang et al., 2022), and **In-domain** (held-out chapters of training novels). Detailed logs and v0.1 benchmarks are in [docs/RESULTS.md](docs/RESULTS.md) and [docs/ITERATIONS.md](docs/ITERATIONS.md).

### Translation Quality (`chrF / BLEU / COMET`)

| System | Unseen Novels | External BWB Test | In-Domain |
|---|---|---|---|
| **feishengmt 1.2** | **49.1** / **19.2** / 78.1 | **53.0** / **22.6** / **81.2** | **55.2** / **23.1** / **77.6** |
| feishengmt 1.1 | 47.7 / 19.1 / 77.3 | 51.6 / 21.8 / 80.6 | 53.3 / 22.3 / 76.6 |
| feishengmt 1.0 | 43.2 / 15.2 / 76.2 | 48.2 / 18.6 / 79.6 | 52.9 / 21.6 / 76.8 |
| Hy-MT2-1.8B (base) | 45.9 / 15.9 / 78.0 | 49.0 / 18.7 / 81.0 | 45.9 / 13.2 / 76.5 |
| Index-Translate-2B | 48.7 / 18.8 / **78.3** | 51.8 / 21.3 / **81.2** | 50.3 / 15.5 / 77.1 |

### Output Structure, Terminology & Robustness

* **Paragraph & quote fidelity** (range across the 3 sets): **98–99%** paragraph match (vs 51–57% for `Hy-MT2-1.8B` and 79–93% for `Index-Translate-2B`), **99–100%** dialogue quote-count match (vs 84–89% and 95–97%), and **0.4–1.7%** windows with leftover Chinese (vs 1.1–3.9% and 1.7–4.2%).
* **Name consistency with glossary** (BWB test, 647 occurrences): **98.8%** rendered in the reference form (81.1% without glossary), consistent across every window in a chapter for **219 of 225** names.
* **Multilingual adherence:** **100%** target-language compliance across French, Portuguese, Spanish, Indonesian, Japanese, and Korean under both Chinese and English language names (quality on par with the base model; no reference translations).
* **Source perturbation robustness** (in-domain pipeline, chrF): `64.8` clean, `64.8` with `「」` quotes, `64.3` Traditional script, `64.0` both, `62.3` split quotes across paragraphs (**100%** quote-mark match in every variant).

### Speed, Footprint & Further Compression

* **GGUF `Q4_K_M` (1.13 GB, `llama.cpp` on RTX 3060):** `1.73 s/window` (`p=1`) and `1.06 s/window` (`p=4`) vs `2.02 s` and `1.17 s` for `Index-Translate-2B Q4_K_M` (1.31 GB), scoring `53.0` chrF / `22.7` BLEU / `81.1` COMET on BWB (matching `bf16` at `53.0` / `22.6` / `81.2`).
* **Browser ONNX `q4f16` (1.07 GB, Chrome WebGPU on RTX 3060):** ~`61–62 tok/s` after a one-time cached download.
* **Further compression study ([docs/COMPRESSION.md](docs/COMPRESSION.md)):** Tested `imatrix` GGUF quants down to 698 MB and WebGPU ONNX RoPE-trimmed / larger-block variants down to 912 MB:
  * **Zero-loss GGUF:** `IQ4_XS` + `imatrix` + `Q4_K` embeddings reaches **970.1 MB (-14.4%)** with identical COMET across all 3 sets (`78.0` / `81.2` / `77.6`), -185 MB VRAM, and +17% CPU speed; `Q3_K_M` + `imatrix` reaches **951.0 MB (-16.1%)** with full GPU speed (`276.8 tok/s` at `p=4`).
  * **Bit-exact WebGPU ONNX:** Trimming `cos_cache`/`sin_cache` from 262k to 8,192 positions cuts **65 MB** (`1,009.8 MB`, **-6.0%**) with 100% exact output match; `block_size=128` + `k_quant` + RoPE 8k reaches **932.8 MB (-13.2%)** with slightly higher COMET (`77.8` vs `77.7`).

---

## Install & Translate

```bash
pip install -e .            # library and CLI (zero dependencies for llama-server mode)
pip install -e ".[hf]"      # adds PyTorch + transformers backend
pip install -e ".[train]"   # adds training and evaluation dependencies
```

*(Training requires `transformers>=5.6`; GGUF conversion via `scripts/quantize/make_gguf.sh` and `unbabel-comet` use separate environments with `transformers<5`.)*

### CLI with `llama.cpp` (GGUF)

```bash
llama-server -m feishengmt-Q4_K_M.gguf -c 8192 -np 4 --jinja --port 8080
webnovel-translate chapter_zh.txt -o chapter_en.txt --url http://127.0.0.1:8080
```

### Python (`transformers`)

```python
from webnovel_mt.translate import hf_backend
from webnovel_mt.windows import translate_document_windows

backend = hf_backend("hsilvosa/feishengmt")
text = open("chapter_zh.txt", encoding="utf-8").read()
print(translate_document_windows(text, backend))
```

### Browser (`transformers.js` + WebGPU)

```js
import { pipeline } from "@huggingface/transformers";

const gen = await pipeline("text-generation", "hsilvosa/feishengmt-ONNX", {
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
| `webnovel_mt/` | Core package: `windows.py` (paragraph-window planner, quote carry-over & validation), `glossary.py` (terminology prompting + `时辰` rule), `docmt.py` (legacy v0.1 piece pipeline), `perturb.py` (source perturbations), `translate.py` (CLI), `data/` (curated & auto-cleaned glossaries) |
| `scripts/prepare/` | Dataset builders (`build_blocks.py`, `build_dataset.py`, `build_multilang.py`), `make_sample.py`, overlap audit (`chapter_overlap.py`) |
| `scripts/glossary/` | Candidate extraction from training splits and glossary assembly |
| `scripts/train/` | Stage 1 & 2 LoRA SFT (`train_lora.py`), Stage 3 COMET-DPO (`train_dpo.py`), and `merge_adapter.py` |
| `scripts/quantize/` | GGUF conversion/quantization (`make_gguf.sh`) and `eval_gguf.py` |
| `scripts/onnx/` | Browser WebGPU export (`build_onnx.sh`, `layout.py`) and legacy `optimum` scripts |
| `scripts/eval/` | `eval_blocks.py`, `eval_hf.py`, `comet_score.py`, `term_eval.py`, `chapter_eval.py`, `bench_chapter.py`, `library_check.py` |
| `scripts/hf/` | Hugging Face staging (`prepare_release.py`) and pre-flight checked upload (`upload.py`) |
| `experiments/` | Reproduction scripts and legacy iteration chains |
| `release/` | Hugging Face model cards (`MODEL_CARD.md`, `MODEL_CARD_GGUF.md`, `MODEL_CARD_ONNX.md`) and release checklist |
| `docs/`, `results/` | [ITERATIONS.md](docs/ITERATIONS.md), [RESULTS.md](docs/RESULTS.md), [ONNX.md](docs/ONNX.md), [COMPRESSION.md](docs/COMPRESSION.md), [glossary_proposal.md](docs/glossary_proposal.md), and evaluation metrics/logs (no corpus data) |
| `tests/` | Unit tests for perturbation, quote-splitting, and window validation (`pytest`) |

> **Note on data:** No copyrighted training corpora, datasets, or model weights are hosted in this repository. Point `WUXIA_CORPUS_ROOT` / `WUXIA_RAW_ROOT` to your local corpus and `WEBNOVEL_WORK` to a working directory to reproduce training.

---

## Known Limitations

* **English-first:** The six secondary languages were taught only to follow the target-language instruction; their translation quality stays close to the base model, and `windows.py` quote checks follow English conventions.
* **Older / classical Chinese:** Ming and Qing fiction in Traditional characters still trails `Index-Translate-2B` on reference-free QE (`-40.5` vs `-36.7`).
* **Domain scope:** Tuned for *wuxia* and *xianxia* fiction; modern technical prose is unmeasured, and the glossary encodes the Senior/Junior convention.
* **Known edge cases:** Rare character names can occasionally remain untranslated in Chinese (`0.4–1.7%` of windows), and malformed source quotes can drop or add a mark.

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
