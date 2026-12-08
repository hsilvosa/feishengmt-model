---
license: apache-2.0
base_model: tencent/Hy-MT2-1.8B
base_model_relation: finetune
language:
- zh
- en
- fr
- pt
- es
- id
- ja
- ko
library_name: transformers
pipeline_tag: translation
tags:
- translation
- chinese
- english
- web-novel
- wuxia
- xianxia
- dpo
- hy-mt2
- feishengmt
---

# feishengmt

Chinese-to-English translation of wuxia, xianxia, and web-novel fiction (**Version 2.0**, 32 layers, 1.79B parameters, `bf16`). Built on [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) (Apache-2.0, merged weights; modified version, not endorsed by Tencent).

It is designed primarily for **English** web-novel chapters, and also translates into **French, Portuguese, Spanish, Indonesian, Japanese, and Korean** when requested in the prompt. For earlier `v1.x` development history, see [this blog post](https://hsilvosa.com/projects/feishengmt/) and the [Legacy versions and previous methods](#legacy-versions-and-previous-methods) section below.

### What improved in v2.0 over v1.2

* **Higher translation quality across all three English sets** — beats `feishengmt v1.2`, `Hy-MT3-1.8B`, `Qwen3.5-2B`, `Index-Translate-2B` (1.88B), and `Hy-MT3-7B` (7.5B) on Unseen Novels (`78.43` COMET), External BWB Test (`81.48`), and In-Domain (`77.76`).
* **Major leap on older Traditional / classical Chinese** — OOD `COMET-QE` improves from `-40.70` (`v1.2`) to **`-35.48`** (`+5.22`), beating both `Index-Translate-2B` (`-36.97`) and `Hy-MT3-7B` (`-36.18`).
* **Near-zero leftover Chinese characters** — total leftover CJK characters across all 563 evaluation windows drops from `71` (`v1.2`) and `54` (`Index-Translate-2B`) down to **`2`** (`0 / 0 / 2`), while keeping **98–99% exact paragraph parity** and balanced curly quotes (including when the source uses `「」`, Traditional characters, or multi-paragraph quotes).
* **Stronger built-in & glossary terminology** — `67.9%` cultivation accuracy without a glossary (`+5.0` over `v1.2`), **`99.3%`** with **Glossary v2**, and **`100.0%`** compliance on dynamic per-novel overrides.
* **100% multilingual adherence** — improves from `96.7% / 18.35` QE (`v1.2`) to **`100.0% / 19.85` QE** across `fr`, `pt`, `es`, `id`, `ja`, and `ko`.
* **Smaller browser & desktop artifacts** — companion WebGPU ONNX drops **−13.2%** (`1,074.79 MB` → **`932.83 MB`**) and `IQ4_XS` GGUF drops **−14.4%** (`1,133.08 MB` → **`970.07 MB`**), plus a new pruned/distilled **1.2B** sibling (`−34.2%` params).

### Model family (v2.0)

| Repo | Format | Size | Role |
|---|---|---:|---|
| **[hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt)** *(this repo)* | `bf16` (`transformers`) | 3.58 GB | Flagship 1.8B merged checkpoint + pipeline |
| [hsilvosa/feishengmt-GGUF](https://huggingface.co/hsilvosa/feishengmt-GGUF) | GGUF (`llama.cpp`) | 970 MB – 1.13 GB | Desktop / CLI 1.8B (`IQ4_XS`, `Q4_K_S`, `Q4_K_M`) |
| [hsilvosa/feishengmt-ONNX](https://huggingface.co/hsilvosa/feishengmt-ONNX) | ONNX `q4f16` (WebGPU) | 932.8 MB | Browser 1.8B (`transformers.js`, RoPE 8k + `k_quant`) |
| [hsilvosa/feishengmt-v2-1.2B](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B) | `bf16` (`transformers`) | 2.36 GB | Pruned 24L compact ZH→EN sibling (−34.2% params) |
| [hsilvosa/feishengmt-v2-1.2B-GGUF](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B-GGUF) | GGUF (`llama.cpp`) | 643 – 765 MB | Ultra-fast ZH→EN (`IQ4_XS`, `Q4_K_S`, `Q4_K_M`) |
| [hsilvosa/feishengmt-v2-1.2B-ONNX](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B-ONNX) | ONNX `q4f16` (WebGPU) | 614.6 MB | Ultra-light browser build (−42.8% vs `v1.2` ONNX) |

---

## Use it with the included pipeline

The model works best through the `pipeline/` folder shipped in this repository. It packs whole paragraphs into windows (up to 400 characters, or a single paragraph when longer), injects matching entries from **Glossary v2** (`175` curated cultivation, honorific, sect, and item terms with no novel-specific names baked in; `66` multilingual entries; non-overlapping span matching; time-unit rules for `时辰`/`一炷香`/`一盏茶`/`一刻钟`; convention presets `core`, `ri`, `martial`, `pinyin`; and optional per-novel `--glossary` overrides), validates paragraph and quotation-mark parity, and splits windows on mismatch.

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("hsilvosa/feishengmt")
sys.path.insert(0, f"{path}/pipeline")
from webnovel_mt import glossary
from webnovel_mt.translate import hf_backend
from webnovel_mt.windows import translate_document_windows

backend = hf_backend(path)  # requires torch and transformers>=5.6
chinese = open("chapter.txt", encoding="utf-8").read()
extra = glossary.load_extra_glossary("novel_terms.json")  # optional per-novel overrides
print(translate_document_windows(chinese, backend, extra_glossary=extra))
```

Or via CLI with a custom glossary or convention preset:

```bash
python -m webnovel_mt.translate chapter.txt -o chapter.en.txt --glossary novel_terms.tsv --glossary-preset core
```

### Direct prompt (without the pipeline)

The target language can be written in Chinese or English (`英语` or `English`):

```text
将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：

<Chinese text: one or more paragraphs, up to about 400 characters>
```

For the six secondary languages, replace `English` with `法语` (`French`), `葡萄牙语` (`Portuguese`), `西班牙语` (`Spanish`), `印尼语` (`Indonesian`), `日语` (`Japanese`), or `韩语` (`Korean`). The window validation pipeline targets English conventions; for other languages, translate one paragraph or short window at a time.

---

## Benchmarks (v2.0)

All systems below were evaluated on the exact same six-suite benchmark (`bf16`, single run, greedy decoding `do_sample=False`, whole window as one prompt). `COMET` uses `Unbabel/wmt22-comet-da`; reference-free `COMET-QE` uses `Unbabel/wmt20-comet-qe-da`; `chrF` and `BLEU` use `sacrebleu`.

* **Unseen novels** (`n=120`): held-out genre novels completely absent from training.
* **External test** (`n=263`): public BWB web-novel test windows (Jiang et al., 2022); zero overlap with training.
* **In-domain** (`n=180`): held-out chapters from training novels.
* **OOD classical** (`n=22`): older novels in Traditional characters (no reference translations; `COMET-QE`).

### Translation quality (`bf16`)

| System | Params | Unseen novels (chrF / BLEU / COMET) | External BWB (chrF / BLEU / COMET) | In-domain (chrF / BLEU / COMET) | OOD Classical QE |
|---|---:|---|---|---|---:|
| **`feishengmt v2.0` (1.8B)** | **1.79B** | 48.32 / 18.08 / **78.43** | 52.03 / 21.16 / **81.48** | 53.93 / 20.23 / **77.76** | **-35.48** |
| `feishengmt-v2-1.2B` | 1.18B | 47.53 / 17.73 / 78.19 | 50.83 / 19.84 / 81.03 | 52.83 / 19.74 / 77.31 | -35.90 |
| `feishengmt v1.2` *(legacy)* | 1.79B | **49.30** / **19.26** / 78.17 | **53.03** / **22.54** / 81.25 | **55.23** / **22.93** / 77.57 | -40.70 |
| `Index-Translate-2B` | 1.88B | 48.66 / 18.79 / 78.29 | 51.87 / 21.31 / 81.22 | 50.30 / 15.51 / 77.07 | -36.97 |
| `Hy-MT3-1.8B` | 1.79B | 47.68 / 16.40 / 77.37 | 50.91 / 18.92 / 80.51 | 48.26 / 12.82 / 76.04 | -39.20 |
| `Qwen3.5-2B` | 1.88B | 42.89 / 12.50 / 76.20 | 45.94 / 15.58 / 79.07 | 44.37 / 11.41 / 75.07 | -42.20 |
| `Hy-MT3-7B` | 7.50B | 47.42 / 16.40 / 77.89 | 51.32 / 19.79 / 80.87 | 48.43 / 13.17 / 76.45 | -36.18 |

*(Note: slight `chrF`/`BLEU` dips relative to `v1.2` are typical of semantic COMET-guided preference optimization, which favors natural English phrasing over literal n-gram overlap.)*

### Output structure & CJK cleanliness (Unseen / BWB / In-domain)

| System | Exact paragraphs as ref | Balanced curly quotes | Leftover CJK windows (%) | Total CJK chars |
|---|---|---|---|---:|
| **`feishengmt v2.0` (1.8B)** | **99.2 / 98.1 / 99.4 %** | 100 / 90.1 / 100 % | **0.0 / 0.0 / 0.56 %** | **2** |
| `feishengmt-v2-1.2B` | **99.2 / 98.9 / 98.9 %** | 100 / 89.0 / 100 % | **0.0 / 0.38 / 0.0 %** | **2** |
| `feishengmt v1.2` *(legacy)* | 98.3 / 98.9 / 99.4 % | 100 / 88.2 / 100 % | 0.83 / 0.38 / 1.67 % | 71 |
| `Index-Translate-2B` | 85.0 / 92.4 / 79.4 % | 100 / 97.7 / 100 % | 1.67 / 4.56 / 3.33 % | 54 |
| `Hy-MT3-1.8B` | 95.0 / 95.1 / 90.0 % | 99.2 / 96.6 / 100 % | 0.0 / 0.38 / 0.56 % | 5 |
| `Hy-MT3-7B` | 50.8 / 64.3 / 61.1 % | 100 / 97.3 / 99.4 % | 0.0 / 0.0 / 0.0 % | 0 |
| `Qwen3.5-2B` | 15.0 / 12.6 / 20.6 % | 99.2 / 97.3 / 100 % | 15.8 / 17.1 / 19.4 % | 759 |

### Terminology (`TermEval v2`, 265 held-out segments, `bf16`)

| Block (`n`) | Metric | Plain (no glossary) | Glossary v2 (`core`) | Glossary v2 + `extra` |
|---|---|---:|---:|---:|
| Cultivation & terms (`140`) | Canonical hit rate | **67.9 %** | **99.3 %** | — |
| Honorifics & titles (`54`) | Canonical hit rate | 61.1 % | 96.3 % | — |
| Cultural time units (`24`) | Canonical hit rate | 41.7 % | 83.3 % | — |
| False-positive traps (`24`) | Clean rate (uncorrupted) | 91.7 % | 95.8 % | — |
| Dynamic overrides (`23`) | Forced term adherence | 30.4 % | 26.1 % | **100.0 %** |

### Other languages (60 prompts: 5 Chinese-named + 5 English-named per language, no references)

| System | Lang adherence | `fr` | `pt` | `es` | `id` | `ja` | `ko` | Mean `COMET-QE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `feishengmt v1.2` *(legacy)* | 96.7 % | **13.22** | 14.32 | 16.94 | 18.20 | 27.96 | 19.44 | 18.35 |
| **`feishengmt v2.0` (1.8B)** | **100.0 %** | 7.87 | 18.48 | 12.42 | 21.29 | 30.84 | 28.20 | **19.85** |
| `Index-Translate-2B` | **100.0 %** | 9.26 | **21.11** | **19.40** | **23.94** | **31.61** | 25.45 | **21.80** |
| `Hy-MT3-7B` | **100.0 %** | 5.92 | 19.37 | 17.47 | 22.01 | 29.75 | **28.97** | 20.58 |
| `Hy-MT3-1.8B` | 98.3 % | 8.82 | 19.30 | 8.66 | 18.15 | 29.77 | 18.98 | 17.28 |

### Quantized local sizes & speed (RTX 3060 12 GB + Ryzen 7 5700X, 8 threads)

| Artifact | Size | Δ vs `v1.2` | GPU `tg128` | CPU 8t `tg64` | Unseen COMET |
|---|---:|---:|---:|---:|---:|
| GGUF `IQ4_XS` (`imatrix`, `Q4_K` emb) | **970.07 MB** | **−14.4 %** | 152.1 tok/s | **33.5 tok/s** | **78.41** |
| GGUF `Q4_K_S` (`imatrix`) | 1,083.67 MB | −4.4 % | **187.0 tok/s** | 30.9 tok/s | **78.42** |
| GGUF `Q4_K_M` (base) | 1,133.08 MB | 0.0 % | 183.0 tok/s | 29.1 tok/s | 78.35 |
| WebGPU ONNX `q4f16` (RoPE 8k, `k_quant`) | **932.83 MB** | **−13.2 %** | browser | — | — |

---

## Training (v2.0)

* **Base model:** `tencent/Hy-MT2-1.8B` (starting from the merged `feishengmt v1.2` initialization), trained on H100 (`bf16`) with strict 20-character Chinese shingle anti-leakage filtering against every evaluation set.
* **Stage 1 — Multi-objective SFT (`133,393` examples):**
  * `107,437` gold English paragraph windows (`scale_train`) with random script (`Traditional`/`Simplified`) and quote (`「」`/`“”`) perturbations, reference-filtered glossary injection, glossary dropout, dynamic override examples, and distractor entries.
  * `4,392` short English web-novel sentences (with honorific boost).
  * `2,064` convention-preset override rows (`2x`) + `1,500` sparse core term examples.
  * `6,000` classical/Traditional Chinese passages curated via a multi-teacher oracle ensemble ranked by `wmt20-comet-qe-da`.
  * `12,000` multilingual examples (`2,000` per language across `fr`, `pt`, `es`, `id`, `ja`, `ko`) curated via the same multi-teacher oracle ensemble with strict language-ID, script, repetition, newline, and quote filters.
* **Stage 2 — Strict multi-teacher DPO (`5,257` pairs, `328` steps):**
  * `3,511` English pairs (scored with `wmt22-comet-da`), `547` classical pairs, and `1,199` multilingual pairs (scored with `wmt20-comet-qe-da`), selecting candidates from on-policy samples and `Index-Translate-2B` greedy outputs that satisfy strict paragraph count, quote validity, zero CJK leak, language ID, and glossary compliance.
  * Training data is not redistributed.

---

## Limitations

* **English is the primary target.** Secondary-language compliance is `100%` (`19.85` mean QE), with strong `ja` (`30.84`), `ko` (`28.20`), and `id` (`21.29`), while `Index-Translate-2B` still scores higher on mean multilingual QE (`21.80`, notably on `es` and `pt`) and legacy `v1.2` scored higher on the 10-prompt `fr` slice (`13.22` vs `7.87`).
* **Cultural time units in `bf16`:** `TermEval v2` `time_units` hits `83.3%` in `bf16` (`87.5%` in `IQ4_XS` GGUF), below `Hy-MT3`'s `100%`. (An ablation applying post-DPO SFT lifted `time_units` to `91.7%` but erased DPO COMET/OOD gains and was discarded.)
* **COMET optimization caveat:** Stage 2 DPO uses `wmt22-comet-da` / `wmt20-comet-qe-da` as preference signals, so COMET gains should be read alongside `chrF`, `BLEU`, paragraph parity, CJK leak, and `TermEval v2`.
* **Domain & scale:** Built for wuxia, xianxia, and Chinese web fiction; not validated for technical, legal, or medical translation. At 1.8B parameters, occasional rare-name errors or awkward phrasing still occur — do not use where an error carries high stakes.
* **Single greedy run per benchmark:** Differences under ~0.3 COMET are near run-to-run noise; non-English and OOD metrics are reference-free.

---

## Legacy versions and previous methods

Every earlier release remains permanently pinned as a Git tag on this repository (and on `feishengmt-GGUF` and `feishengmt-ONNX`). To pin a legacy release:

```python
from huggingface_hub import snapshot_download

path = snapshot_download("hsilvosa/feishengmt", revision="v1.2-glossary-v2")
```

| Tag | Status | Summary |
|---|---|---|
| [`v2.0`](https://huggingface.co/hsilvosa/feishengmt/tree/v2.0) (`main`) | **Current** | Multi-objective SFT (`133k` rows incl. classical & multilingual oracle) + strict multi-teacher DPO (`5,257` pairs) + Glossary v2 (`175` entries) |
| [`v1.2-glossary-v2`](https://huggingface.co/hsilvosa/feishengmt/tree/v1.2-glossary-v2) | Legacy | `v1.2` merged weights + separate `adapter/` LoRA (`r=16, alpha=32`), upgraded with **Glossary v2** (`pipeline/`) |
| [`v1.2`](https://huggingface.co/hsilvosa/feishengmt/tree/v1.2) | Legacy | First preference-tuned release (single-teacher self-sampled DPO, `8,039` pairs on RTX 3060) + legacy v1 glossary |
| [`v1.1`](https://huggingface.co/hsilvosa/feishengmt/tree/v1.1) | Legacy | Two-stage LoRA SFT (English + self-generated secondary languages, before DPO) |
| [`v1.0`](https://huggingface.co/hsilvosa/feishengmt/tree/v1.0) | Legacy | Initial English-focused LoRA fine-tune of `Hy-MT2-1.8B` |

### Legacy `v1.x` training & glossary methods (superseded by `v2.0`)

* **Legacy `v1.x` training (single RTX 3060, LoRA `r=16, alpha=32`):**
  * *Stage 1 (English, `v1.0`/`v1.1`):* ~112,000 Chinese paragraph windows (29M tokens) + 4,400 sentences from ~200 novels filtered by LaBSE similarity and quote consistency, with random Traditional / `「」` / cut-border perturbations (`lr=2e-4`, 1 epoch, 2,750 steps, 11 h 25 min).
  * *Stage 2 (other languages, `v1.1`):* 1,018 self-generated examples across `fr/pt/es/id/ja/ko` filtered only for form and LaBSE similarity, mixed with 1,500 EN windows and 300 sentences (`lr=1e-4`, 82 steps, 15 min). Replaced in `v2.0` by `12,000` multi-teacher oracle examples.
  * *Stage 3 (preference tuning, `v1.2`):* 8 self-samples per prompt on 9,869 windows scored with COMET against reference (`8,039` best-vs-worst pairs), trained with DPO (`beta=0.1` + NLL, `lr=5e-6`, 502 steps, 85 min). Replaced in `v2.0` by multi-teacher EN + classical + multilingual DPO with strict structural, CJK, and glossary gating.
* **Legacy v1 glossary (76 entries, superseded by Glossary v2):** Naive substring matching with 76 entries (`pipeline/webnovel_mt/data/glossary_legacy_v1.json`, kept for reproducibility). On `v1.2` GGUF `Q4_K_M` (`TermEval v2`, 265 segments), upgrading from Legacy v1 to **Glossary v2** (175 entries, non-overlapping spans, time-unit rules, presets) improved cultivation hits `61.4% → 98.6%`, honorifics `79.6% → 90.7%`, cultural time units `54.2% → 91.7%`, false-positive clean rate `41.7% → 87.5%`, and per-novel override adherence `47.8% → 100.0%`.
* **Standalone LoRA `adapter/`:** Shipped alongside merged weights in `v1.2` / `v1.2-glossary-v2` tags; removed from `main` in `v2.0` because `v2.0` merges multi-stage SFT + DPO updates directly into `model.safetensors`.

### Historical `v1.x` progression (original `v1` evaluation report)

| Version *(original v1 harness)* | Unseen novels (chrF / BLEU / COMET) | External BWB (chrF / BLEU / COMET) | In-domain (chrF / BLEU / COMET) | OOD Classical QE |
|---|---:|---:|---:|---:|
| `Hy-MT2-1.8B` (base) | 45.9 / 15.9 / 78.0 | 49.0 / 18.7 / 81.0 | 45.9 / 13.2 / 76.5 | — |
| `feishengmt v1.0` | 43.2 / 15.2 / 76.2 | 48.2 / 18.6 / 79.6 | 52.9 / 21.6 / 76.8 | — |
| `feishengmt v1.1` | 47.7 / 19.1 / 77.3 | 51.6 / 21.8 / 80.6 | 53.3 / 22.3 / 76.6 | -42.7 |
| `feishengmt v1.2` | 49.1 / 19.2 / 78.1 | 53.0 / 22.6 / 81.2 | 55.2 / 23.1 / 77.6 | -40.5 |

*(In `v1.2`, paired bootstrap COMET deltas vs `v1.1` were `+0.9` Unseen, `+0.7` BWB, `+1.0` In-domain; `v1.2` re-evaluated under the unified `v2.0` harness is shown in the main table above. In-domain robustness chrF in `v1.2` pipeline: `64.8` clean, `64.8` `「」`, `64.3` Traditional, `64.0` both, `62.3` cut quote; glossary name consistency on BWB: `98.8%` over 647 occurrences, `219/225` consistent across chapter.)*

---

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`. Files were modified (fine-tuning, preference optimization, weight merge).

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
