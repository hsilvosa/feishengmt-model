---
license: apache-2.0
base_model: tencent/Hy-MT2-1.8B
base_model_relation: finetune
language:
- zh
- en
- ja
- ko
- fr
- pt
- es
- id
library_name: transformers
pipeline_tag: translation
tags:
- translation
- chinese
- english
- web-novel
- wuxia
- xianxia
- pruned
- distilled
- dpo
- hy-mt2
- feishengmt
---

# feishengmt-v2-1.2B

Ultra-compact, high-speed Chinese-to-English translator for wuxia, xianxia, and web-novel fiction (**24 layers, `intermediate_size=4608`, 1.18B parameters — 34.2% fewer parameters than 1.8B**).

It is created by structured pruning + full-vocabulary logit distillation + tri-teacher DPO from [hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt) (`v2.0`, 1.8B — derived from [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B), Apache-2.0; modified version, not endorsed by Tencent).

### Highlights

* **34.2% smaller (`1,178.7M` vs `1,791.1M` params)** and **+35–52% faster locally** (`270.3 tok/s` GPU / `46.7 tok/s` CPU in GGUF vs `183–187` / `29–33 tok/s` for 1.8B).
* **Still beats legacy `feishengmt v1.2` (1.79B)** on Unseen Novels (`78.19` vs `78.17` COMET), OOD classical Chinese (`-35.90` vs `-40.70`, **`+4.80`**), leftover CJK (`2` vs `71` chars across all 563 windows), plain cultivation terms (`70.0%` vs `62.9%`), honorifics (`96.3%` vs `92.6%`), and dynamic overrides (`100.0%` vs `95.7%`).
* **Beats `Index-Translate-2B` (1.88B)** on In-Domain COMET (`77.31` vs `77.07`), OOD classical (`-35.90` vs `-36.97`), exact paragraphs (`99.2%` vs `85.0%`), CJK leak (`2` vs `54`), and dynamic overrides (`100%` vs `82.6%`).
* **Important trade-off:** Use this model for **fast, lightweight ZH→EN** (and `ja`/`ko`). For **French, Spanish, Portuguese, or Indonesian**, use the flagship [hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt) (`v2.0`, 1.8B).

### Companion artifacts

* **GGUF (`llama.cpp`, `643 – 765 MB`):** [hsilvosa/feishengmt-v2-1.2B-GGUF](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B-GGUF)
* **ONNX WebGPU (`q4f16`, `614.61 MB`):** [hsilvosa/feishengmt-v2-1.2B-ONNX](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B-ONNX)
* **Flagship universal 1.8B (`v2.0`):** [hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt) ([GGUF](https://huggingface.co/hsilvosa/feishengmt-GGUF) · [ONNX](https://huggingface.co/hsilvosa/feishengmt-ONNX))

---

## Usage

Works identically to `feishengmt v2.0` (1.8B) (exact same 120,818-token vocabulary, `chat_template`, and `pipeline/`):

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("hsilvosa/feishengmt-v2-1.2B")
sys.path.insert(0, f"{path}/pipeline")
from webnovel_mt.translate import hf_backend
from webnovel_mt.windows import translate_document_windows

backend = hf_backend(path)  # requires torch and transformers>=5.6
chinese = open("chapter.txt", encoding="utf-8").read()
print(translate_document_windows(chinese, backend))
```

Direct prompt without the pipeline:

```text
将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：

<Chinese text: one or more paragraphs, up to about 400 characters>
```

---

## Benchmarks (`bf16`, single greedy run)

| System | Params | Unseen novels (chrF / BLEU / COMET) | External BWB (chrF / BLEU / COMET) | In-domain (chrF / BLEU / COMET) | OOD Classical QE | Paras (H/B/O) | CJK chars |
|---|---:|---|---|---|---:|---|---:|
| **`feishengmt-v2-1.2B`** | **1.18B** | 47.53 / 17.73 / **78.19** | 50.83 / 19.84 / 81.03 | 52.83 / 19.74 / 77.31 | **-35.90** | **99.2 / 98.9 / 98.9%** | **2** |
| `feishengmt v2.0` (1.8B) | 1.79B | 48.32 / 18.08 / **78.43** | 52.03 / 21.16 / **81.48** | 53.93 / 20.23 / **77.76** | **-35.48** | 99.2 / 98.1 / 99.4% | 2 |
| `feishengmt v1.2` | 1.79B | 49.30 / 19.26 / 78.17 | 53.03 / 22.54 / 81.25 | 55.23 / 22.93 / 77.57 | -40.70 | 98.3 / 98.9 / 99.4% | 71 |
| `Index-Translate-2B` | 1.88B | 48.66 / 18.79 / 78.29 | 51.87 / 21.31 / 81.22 | 50.30 / 15.51 / 77.07 | -36.97 | 85.0 / 92.4 / 79.4% | 54 |
| `Hy-MT3-1.8B` | 1.79B | 47.68 / 16.40 / 77.37 | 50.91 / 18.92 / 80.51 | 48.26 / 12.82 / 76.04 | -39.20 | 95.0 / 95.1 / 90.0% | 5 |
| `Hy-MT3-7B` | 7.50B | 47.42 / 16.40 / 77.89 | 51.32 / 19.79 / 80.87 | 48.43 / 13.17 / 76.45 | -36.18 | 50.8 / 64.3 / 61.1% | 0 |

### Terminology (`TermEval v2`, 265 held-out segments, `bf16`)

| Block (`n`) | Plain (no glossary) | Glossary v2 (`core`) | Glossary v2 + `extra` |
|---|---:|---:|---:|
| Cultivation & terms (`140`) | **70.0 %** | 95.7 % | — |
| Honorifics & titles (`54`) | **63.0 %** | 96.3 % | — |
| Cultural time units (`24`) | **50.0 %** | 83.3 % | — |
| False-positive traps (`24`, clean %) | 87.5 % | 91.7 % | — |
| Dynamic overrides (`23`) | 26.1 % | 26.1 % | **100.0 %** |

### Secondary languages (60 prompts, `COMET-QE`, no references)

| Model | Adherence | `fr` | `pt` | `es` | `id` | `ja` | `ko` | Mean QE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `feishengmt-v2-1.2B` | 100.0 % | -7.28 | 12.32 | 3.28 | 10.46 | 21.72 | 22.37 | 10.48 |
| `feishengmt v2.0` (1.8B) | 100.0 % | 7.87 | 18.48 | 12.42 | 21.29 | 30.84 | 28.20 | **19.85** |

### Architecture & compression recipe

1. **Greedy CE layer pruning (`32 -> 24` layers):** Protected layers `{0, 1, 30, 31}`; iteratively dropped the 8 least sensitive layers (`[13, 23, 27, 14, 5, 24, 15, 16]`) measured on a 48-window calibration set (`CE 1.074 -> 2.163`).
2. **Activation-weighted SwiGLU MLP pruning (`6144 -> 4608`):** Ranked MLP channels by `mean(|act|) * ||W_down||_2` on 128 calibration windows, yielding `266` clean `HunYuanDenseV1` tensors (`1,178.68M` params; `tied` embeddings preserved intact, removing `39.6%` of non-embedding transformer weights).
3. **Full-vocabulary logit distillation (`146,844` rows):** Forward KL (`T=1.5`) + gold CE from `feishengmt v2.0` (1.8B) across `scale_train` (`107,437`), arrow sentences (`4,403`), `term_distill` preset/time/sparse (`5,004`), classical oracle (`6,000`), and multilang oracle (`24,000`).
4. **Tri-Teacher DPO (`5,139` pairs, `321` steps):** Strict structural + glossary + CJK preference tuning combining on-policy samples, `feishengmt v2.0` (1.8B), and `Index-Translate-2B` candidates (`3,388` EN + `552` classical + `1,199` multilang).

---

## Limitations

* **Secondary European languages are weaker than 1.8B:** Removing ~40% of non-embedding transformer block weights preserves ZH→EN and Classical quality (and keeps `ja`/`ko` functional), while reducing fluency on `fr`, `es`, `pt`, and `id` (`10.48` vs `19.85` mean `COMET-QE`). Always use [hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt) (`v2.0`, 1.8B) when translating into European languages.
* **Slight runaway tail in `bf16`:** `0.83 / 0.38 / 0.56 %` on Holdout / BWB / Own in raw `bf16` (`0.0%` on Holdout in tested `Q4_K_M`, `Q4_K_S`, and `IQ4_XS` GGUFs); use the included window pipeline with retries.
* Same domain (wuxia/xianxia web fiction) and small-model caveats as [hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt) (`v2.0`).

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`.
