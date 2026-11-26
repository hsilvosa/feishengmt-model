# Results

All numbers come from a single run per configuration (greedy decoding, no sampling), so differences below roughly 0.3 COMET or 1 chrF point are within noise. Where a bootstrap confidence interval was computed it is given.

---

## v1.2 Evaluation (Release Model)

Evaluated across three non-overlapping sets:
* **Unseen novels:** 10 genre novels held out from all training stages.
* **External test:** the official test set of BWB (Jiang et al., 2022), a public Chinese-English web-novel corpus (none of its novels is in training).
* **In-domain:** held-out chapters of training novels.

### 1. Translation quality (`chrF / BLEU / COMET`)

| System | Unseen novels chrF / BLEU / COMET | External BWB test chrF / BLEU / COMET | In-domain chrF / BLEU / COMET |
|---|---|---|---|
| **feishengmt 1.2** | **49.1** / **19.2** / 78.1 | **53.0** / **22.6** / **81.2** | **55.2** / **23.1** / **77.6** |
| feishengmt 1.1 | 47.7 / 19.1 / 77.3 | 51.6 / 21.8 / 80.6 | 53.3 / 22.3 / 76.6 |
| feishengmt 1.0 | 43.2 / 15.2 / 76.2 | 48.2 / 18.6 / 79.6 | 52.9 / 21.6 / 76.8 |
| Hy-MT2-1.8B (base) | 45.9 / 15.9 / 78.0 | 49.0 / 18.7 / 81.0 | 45.9 / 13.2 / 76.5 |
| Index-Translate-2B | 48.7 / 18.8 / **78.3** | 51.8 / 21.3 / **81.2** | 50.3 / 15.5 / 77.1 |

Paired bootstrap COMET differences for **feishengmt 1.2** (95% CI):
* vs v1.1: **+0.9** (+0.6 to +1.1) unseen, **+0.7** (+0.6 to +0.8) BWB, **+1.0** (+0.5 to +1.7) in-domain.
* vs v1.0: **+1.9** (+1.5 to +2.3) unseen, **+1.6** (+1.3 to +2.1) BWB, **+0.8** (+0.5 to +1.1) in-domain.
* vs `Hy-MT2-1.8B`: +0.1 (-0.2 to +0.4) unseen, **+0.3** (+0.1 to +0.4) BWB, **+1.1** (+0.8 to +1.5) in-domain.
* vs `Index-Translate-2B`: -0.2 (-0.5 to +0.0) unseen, +0.0 (-0.1 to +0.2) BWB, **+0.5** (+0.2 to +0.8) in-domain.

### 2. Output structure, names, multilingual & speed (v1.2)

| System | Paragraphs as reference | Dialogue marks as reference (count) | Chinese left in output |
|---|---|---|---|
| **feishengmt 1.2** | **98–99%** | **99–100%** | **0.4–1.7%** |
| feishengmt 1.1 | 97–99% | 98–100% | 0.0–0.8% |
| feishengmt 1.0 | 99–99% | 99–99% | 0.8–2.8% |
| Hy-MT2-1.8B (base) | 51–57% | 84–89% | 1.1–3.9% |
| Index-Translate-2B | 79–93% | 95–97% | 1.7–4.2% |

* **Name consistency (BWB test, 647 occurrences):** `98.8%` with glossary (`81.1%` without); consistent across every window in a chapter for `219/225` names.
* **Multilingual adherence:** `100%` target-language adherence across French, Portuguese, Spanish, Indonesian, Japanese, and Korean under both Chinese and English language names.
* **Source perturbation robustness (in-domain, chrF):** `64.8` clean, `64.8` `「」` quotes, `64.3` Traditional script, `64.0` both, `62.3` split quotes across paragraphs (`100%` quote-mark match in every variant).
* **Older Chinese (22 Traditional passages, reference-free `wmt20-comet-qe-da`):** `-40.5` (up from `-42.7` in v1.1, behind `Index-Translate-2B` at `-36.7`).
* **GGUF `Q4_K_M` (1.13 GB, `llama.cpp` on RTX 3060):** `1.73 s/window` (`p=1`) and `1.06 s/window` (`p=4`) vs `2.02 s` and `1.17 s` for `Index-Translate-2B Q4_K_M` (1.31 GB). On BWB: chrF `53.0`, BLEU `22.7`, COMET `81.1` (vs `bf16` `53.0` / `22.6` / `81.2`).
* For post-v1.2 size reduction experiments (GGUF down to 951–970 MB and WebGPU ONNX down to 933–1,010 MB), see [COMPRESSION.md](COMPRESSION.md).

---

## Historical v0.1 Development Benchmarks

The sections below record the initial v0.1 base-model comparison, data curve, terminology ablation, chapter-level experiments, and resource benchmarks on the small held-out sample (150 sentences, 20 paragraphs, 4 chapters).

## Setup

* Base model: `tencent/Hy-MT2-1.8B` (Apache-2.0). Fine-tuning: LoRA r=16, alpha=32, all attention and MLP projections,
  learning rate 2e-4, one epoch, bf16, RTX 3060 12 GB.
* Training data: the training splits of a Chinese-English web-novel corpus (sentence-level
  segments, 100-400 character paragraphs). The corpus is not redistributed.
* Evaluation sample: 150 sentences (10-150 characters) and 20 paragraphs (150-400 characters) drawn with a fixed seed
  from held-out splits, plus 4 held-out chapters (~3,200 Chinese characters each). `scripts/prepare/make_sample.py`
  regenerates the sample.
* Leakage control: the paragraph-level data overlaps the sentence-level test split, so every training example sharing a
  20-character source shingle with the evaluation sample or the evaluation chapters is dropped before sampling
  (`train_lora.py`). The 5k+1k model (`LoRA 5k sent + 1k para`) was trained with an earlier sentence-level filter only.
* Metrics: SacreBLEU, chrF, and COMET (`Unbabel/wmt22-comet-da`, Chinese source). References have
  their own conventions and noise, which depresses BLEU; chrF and COMET are more reliable here.

## 1. Base models, zero-shot

| Model | Sentences BLEU / chrF | Paragraphs BLEU / chrF | COMET sent. / para. |
|---|---|---|---|
| Qwen3.5-2B | 9.2 / 36.3 | 7.9 / 41.8 | 70.0 / 73.7 |
| Gemma 4 E2B | 12.0 / 40.3 | 10.0 / 44.7 | 71.8 / 74.2 |
| Hy-MT2-1.8B | 10.5 / 38.6 | 8.9 / 43.4 | 72.4 / 74.9 |
| Index-Translate-2B | 10.6 / 41.0 | 10.5 / 45.2 | 73.6 / 75.0 |

Paired bootstrap on sentence-level chrF (2,000 resamples): Index-Translate is better than Hy-MT2 with probability 99.6%,
Hy-MT2 is better than Qwen3.5-2B with 99.9%, and Index-Translate versus Gemma 4 E2B is not distinguishable (75%).
Qwen3.5-2B and Gemma 4 E2B leave Chinese characters untranslated in 10 of 150 sentences each, Hy-MT2 in 1.
Gemma 4 E2B ran partly on CPU (6 GiB GPU cap), so its speed is not comparable. COMET for Qwen, Gemma and Index comes
from an earlier run whose per-segment scores were not saved.

Hy-MT2-1.8B was chosen as the base for the fine-tune because it is the smallest, has native terminology prompting and an
Apache-2.0 license. Index-Translate-2B is slightly better zero-shot; it was not fine-tuned (without the optional `flash-linear-attention` and
`causal_conv1d` kernels its Gated DeltaNet layers use slow reference code, and a short LoRA benchmark peaked at 14.9 GB,
above the 12 GB card).

## 2. Data curve (LoRA on Hy-MT2-1.8B, plain prompt)

| Training data | Sent. BLEU / chrF | Para. BLEU / chrF | COMET sent. / para. | Train time |
|---|---|---|---|---|
| none (base) | 10.5 / 38.6 | 8.9 / 43.4 | 72.4 / 74.9 | - |
| 2k sent + 1k para | 18.0 / 43.3 | 12.6 / 45.0 | 74.4 / 74.8 | 8.5 min |
| 5k sent + 1k para | 19.5 / 44.6 | 13.7 / 45.4 | 75.0 / 74.7 | 19 min |
| 10k sent + 1k para | 21.5 / 46.4 | 15.1 / 45.7 | 75.5 / 74.9 | 18 min |
| 20k sent + 1k para | 22.5 / 47.2 | 14.8 / 45.9 | 75.9 / 75.2 | 30 min |
| 5k sent + 3k para | 20.8 / 45.9 | 15.3 / 46.7 | n/a | 23 min |

Sentence-level chrF difference to the 5k+1k model (bootstrap 95% CI): 2k -1.5 [-2.6, -0.5]; 10k +1.6 [+0.3, +2.9];
20k +2.5 [+1.3, +3.7]; 20k versus 10k +0.9 [-0.2, +1.9] (not significant); 5k+3k paragraphs +0.5 [-0.7, +1.7] on
sentences and +1.4 [+0.4, +2.3] on paragraphs. COMET gains flatten earlier than BLEU/chrF: base to final is +3.4
[+2.3, +4.5] on sentences but only +0.6 [-0.2, +1.3] on paragraphs. Training times are for the RTX 3060.

## 3. Terminology and the glossary

The corpus is inconsistent for school-relative address terms (`师兄`, `师弟`, `贤侄` ...). `docs/glossary_proposal.md`
lists, for each curated term, what the training split does. The glossary (`webnovel_mt/data`, 76 entries: 44 curated
terms and 32 names/titles) follows the Senior/Junior convention for those terms.

Hy-MT2's native prompt `参考下面的翻译：X 翻译成 Y` makes the model follow the glossary without any retraining.
Rate at which the output contains the glossary rendering (137 test segments, 119 with a checked term):

| Term | n | 20k model, plain prompt | 20k model + glossary | Final, plain | Final + glossary |
|---|---|---|---|---|---|
| 前辈 Senior | 13 | 69% | 92% | 38% | 92% |
| 晚辈 Junior | 3 | 0% | 33% | 0% | 67% |
| 道友 Fellow Daoist | 3 | 100% | 100% | 67% | 100% |
| 师兄 Senior Brother | 4 | 25% | 100% | 0% | 75% |
| 师弟 Junior Brother | 4 | 0% | 100% | 0% | 100% |
| 师姐 Senior Sister | 2 | 0% | 100% | 0% | 100% |
| 贤侄 Junior | 1 | 0% | 100% | 0% | 100% |
| 魔道, 蛊师, 蛊仙 | 89 | 97-100% | 100% | 93-100% | 100% |
| **Total** | **119** | **85%** | **97%** | **78%** | **97%** |

Honorific samples are tiny (1-13 per term). A model trained with glossary prompts is worse than the earlier one when the
glossary is not injected (78% against 85%), so the glossary must always be injected at inference time. The `时辰` rule
(`三个时辰` becomes "six hours") works in ordinary sentences but is ignored on very short fragments.

## 4. Final model

20k sentences + 268 honorific segments + 3k paragraphs, glossary in the prompt, school-term references rewritten to the
Senior/Junior convention, 242 optimizer steps, 55 minutes.

| System | Sent. BLEU / chrF | Para. BLEU / chrF | COMET sent. / para. |
|---|---|---|---|
| 20k+1k, plain prompt | 22.5 / 47.2 | 14.8 / 45.9 | 75.9 / 75.2 |
| 20k+1k, glossary prompt | 22.6 / 46.9 | 15.0 / 46.1 | 75.7 / 75.5 |
| **Final, glossary prompt** | **22.9 / 47.9** | **16.1 / 47.1** | 75.8 / 75.5 |
| Final, plain prompt | 21.5 / 46.4 | 15.7 / 47.0 | 75.1 / 75.5 |
| Final, GGUF Q4_K_M, glossary prompt | 22.1 / 47.0 | 15.2 / 46.9 | 75.5 / 75.9 |

The final model is not significantly better than the 20k+1k model on chrF (+0.8 [-0.5, +2.1] sentences,
+1.2 [-0.3, +2.6] paragraphs) or COMET (-0.08 [-0.65, +0.50]); part of the difference may come from the extra
paragraphs rather than the glossary. Its value is terminology control.

## 5. Quantization

| Version | Size | Sent. BLEU / chrF | Para. BLEU / chrF |
|---|---|---|---|
| bf16 (transformers), 5k+1k model | 3.6 GB | 19.5 / 44.6 | 13.7 / 45.4 |
| GGUF F16 | 3.6 GB | 19.1 / 44.2 | 13.9 / 45.6 |
| GGUF Q8_0 | 1.9 GB | 19.2 / 44.2 | 14.3 / 46.1 |
| GGUF Q4_K_M | 1.1 GB | 19.0 / 44.1 | 12.8 / 45.2 |

Q4_K_M costs -0.7 sentence chrF against bf16 (CI [-1.5, +0.2]) and -0.3 COMET on the final model (CI [-0.8, +0.2]);
neither is distinguishable from noise. GGUF F16 is already 0.45 chrF below transformers bf16, so part of the gap is
engine difference and not quantization.

## 6. Chapters (4 held-out chapters, ~3,200 characters each)

| Mode | BLEU | chrF | Notes |
|---|---|---|---|
| Base model, 250-character windows | 18.5 | 57.7 | |
| 5k+1k model, 250-character windows | 26.4 | 62.6 | |
| Final, 250-character windows | 29.8 | 65.3 | dialogue quotes missing |
| Final, windows split at quotation marks | 29.0 | 65.1 | quote marks match the source in all 4 chapters |
| **Final, windows at quotes + punctuation restored** | **31.8** | **65.7** | `webnovel_mt.docmt` |
| Final, whole chapter in one generation | 19.6 | 55.9 | 2 of 4 chapters loop; no quotes |

The model was trained without quotation marks and without final punctuation, so `docmt.py` splits the source at
quotation marks, translates dialogue and narration separately, and restores the marks and the final punctuation.
Single-pass chapter translation is unreliable: 8-gram repetitions of 1,546 and 109 occurrences in two chapters, output up
to 1.9x the expected length, and about 8x slower. Chapter-level scores are from 4 chapters only.

## 7. Resource use (GGUF Q4_K_M, 1.13 GB)

Measured with llama.cpp (Vulkan build) on a Ryzen 7 5700X (8 cores / 16 threads), RTX 3060 and 32 GB RAM, translating
whole chapters with the final pipeline (`scripts/eval/bench_chapter.py`).

| Configuration | Time per chapter | Speed | Extra VRAM | Process RAM |
|---|---|---|---|---|
| GPU, 4 parallel requests (4 chapters) | 12.7 s | 207 tok/s | 1.9 GB | 2.7 GB |
| GPU, 1 request (2 chapters) | 20.2 s | 131 tok/s | 1.7 GB | 2.2 GB |
| CPU only, 8 threads, 4 parallel (1 chapter) | 56.9 s | 43 tok/s | 0 | 2.0 GB |
| CPU only, 8 threads, 1 request (1 chapter) | 101.7 s | 24 tok/s | 0 | 1.7 GB |

For comparison, the unquantized model in transformers needs 3.9 GB of VRAM and about 32 s per chapter. These are single
measurements on one machine; weaker CPUs will be slower.

## 8. In the browser (ONNX int4, WebGPU)

Same evaluation sample, RTX 3060, Chrome. Details in [ONNX.md](ONNX.md).

| Version | Sent. BLEU / chrF | Para. BLEU / chrF |
|---|---|---|
| Unquantized | 22.9 / 47.9 | 16.1 / 47.1 |
| GGUF Q4_K_M | 22.1 / 47.0 | 15.2 / 46.9 |
| ONNX int4 (WebGPU) | 22.3 / 46.3 | 15.6 / 47.3 |

A 3,215-character chapter (109 pieces) takes 50 s at 62 tokens/s; the first visit downloads 1.07 GB, cached afterwards.

## Known limitations

* Evaluation is small (170 segments, 4 chapters), single-seed, and in-domain. It does not measure generalization to
  novels absent from the training corpus; the corpus carries no novel identifiers, so a held-out-novel split could not be
  built.
* The corpus mixes novels with different conventions; terms such as `师兄` have no single correct rendering.
* The raw model neither writes quotation marks nor final punctuation; the `webnovel_mt` pipeline does.
* Single-pass translation of chapter-length input is not supported.
* Honorific compliance is measured on very few segments.
* The GGUF was only exercised with `llama-server`.
