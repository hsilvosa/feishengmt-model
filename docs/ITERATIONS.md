# Iteration log

What was tried, in order, what each step showed and what was decided. Numbers are in [RESULTS.md](RESULTS.md); this file
is the narrative and the reasons. All runs: one RTX 3060 12 GB, Ryzen 7 5700X, 32 GB RAM, greedy decoding, one run each.
Script names in the original work directory differ from the ones in this repository:

| Original | Repository |
|---|---|
| `train_lora_v1.py` | `experiments/legacy/train_lora_v1.py` |
| `train_lora2.py` | `experiments/legacy/train_lora2.py` |
| `train_lora3.py` | `scripts/train/train_lora.py` |
| `run_mt.py`, `quant_eval.py`, `chap_eval.py`, `term_eval3.py`, `prep.py` | `scripts/eval/eval_hf.py`, `scripts/quantize/eval_gguf.py`, `scripts/eval/chapter_eval.py`, `scripts/eval/term_eval.py`, `scripts/prepare/make_sample.py` |
| `chain2.sh`, `chain3.sh` | `experiments/legacy/`; reconstructed as `experiments/run_data_curve.sh` and `run_final.sh` |

## 1. Choosing a base model

Candidates released in the previous months and small enough to run on a user's machine: Hy-MT2-1.8B (Apache-2.0),
Index-Translate-2B, Qwen3.5-2B, Gemma 4 E2B. Zero-shot on a sample of 150 sentences and 20 paragraphs from held-out
splits, sentence chrF was Index-Translate 41.0, Gemma 4 E2B 40.3, Hy-MT2 38.6 and Qwen3.5-2B 36.3; Qwen3.5-2B and Gemma 4
E2B left Chinese characters untranslated in 10 of 150 sentences each, Hy-MT2 in 1. Hy-MT2-1.8B was chosen as the base: it is the smallest, a dedicated translation model
with a native terminology prompt, and its license (standard Apache-2.0, no territorial addendum) was checked in
`LICENSE.txt` of the repository and in the metadata of the Hugging Face models.

Typical zero-shot errors in this genre: `蛊` as "Bug", `福地` as a place name, `外门弟子`, `贤侄`, `一个时辰` as "2 hours".

## 2. Data leakage found and fixed

The paragraph-level split (`chunk_data/train`) contained 109 of the 150 evaluation sentences. A filter was added to the
training script: any example sharing a 20-character source shingle with the evaluation sample is dropped (15 sentences
and 59 paragraphs removed). The sentence-level split (`wuxia_selected_100000_v2/train`) was clean (0/150). Every number
in RESULTS.md comes from runs with the filter, except where noted for the first 5k+1k model (sentence-level filter only).

## 3. First fine-tune: 5k sentences + 1k paragraphs

LoRA r=16, one epoch, 19.4 minutes. Sentence BLEU 10.5 to 19.5, chrF 38.6 to 44.6 (bootstrap +6.8 [4.8, 9.0], better on
101 of 150 sentences, worse on 46). Fixed: `福地`, `火衣蛊`, `储物袋`. Not fixed: `一个时辰`, `贤侄`, omissions in long
paragraphs. Conclusion: a small fine-tune fixes vocabulary and style, not factual knowledge.

## 4. Quantization

GGUF F16, Q8_0 and Q4_K_M of the 5k+1k model evaluated through `llama-server`: Q4_K_M costs about 0.7 sentence chrF,
within noise. Two problems on the way:
* installing the converter's dependencies downgraded transformers to 4.57 and broke Hy-MT2 (needs >= 5.6): the converter
  now lives in its own virtual environment;
* the first conversion failed on the tokenizer (`TokenizersBackend`): the original tokenizer files are copied into the
  merged directory before converting (`scripts/quantize/make_gguf.sh`).

## 5. Whole chapters

Chapter-level data (1,867 / 233 / 233 train / validation / test chapters) overlapped the other splits (about 21% with
the paragraph-level training split, 3% with the sentence-level selection, 0.6% within the chapter data itself), so four test chapters with the least
overlap were selected. Training on whole chapters did not fit in 12 GB (103 s per step, then no progress for six
minutes). `train_lora2.py` introduced a chunked loss on the answer tokens only and SDPA attention (about 1,030 tokens/s,
5.7 GB), which the final training script keeps.

At inference, a whole chapter in one generation is worse and slower than 250-character windows: base model BLEU 14.9
against 18.5, output length 0.77 of the reference; fine-tuned model 20.2/56.5 against 26.4/62.6, and the one-pass output
loops in chapter 135. With the final model, two of the four chapters loop in one pass (an 8-gram repeated 1,546 and 109
times). Decision: translate in windows.

## 6. Data curve

2k, 5k, 10k and 20k sentences (plus 1k paragraphs) and 5k + 3k paragraphs. Gains flatten: 20k against 10k is +0.9 chrF
[-0.2, +1.9], not significant; more paragraphs help paragraph chrF (+1.4 [+0.4, +2.3]). COMET flattens earlier than BLEU.

## 7. Terminology and the glossary

The corpus is inconsistent for school-relative address terms: `师兄` appears as "Senior Brother", "Martial Brother" and
more, depending on the novel. A glossary proposal (44 curated entries and 218 auto-extracted names, 11 explicit
decisions) fixed the Senior/Junior convention. Hy-MT2's native prompt `参考下面的翻译：X 翻译成 Y` follows glossary entries
without retraining (term compliance 85% to 97% on the checked segments). The final model was trained with glossary
entries in the prompt, only when the reference respects the entry, plus 268 segments containing honorifics, and with
school-term references rewritten to the convention. A model trained this way is worse without the glossary (78% against
85%): the glossary must always be injected at inference.

## 8. Quotation marks and punctuation

The output had no dialogue quotation marks and no final punctuation (training targets contained neither). Instead of
retraining, `webnovel_mt.docmt` splits the source at quotation marks, translates dialogue and narration separately,
re-inserts the marks and restores the final punctuation from the Chinese. The number of quotes in the output now equals
the source in all four chapters (108 / 72 / 96 / 38), and chapter BLEU went from 29.8 to 31.8. Training with quotes was
considered (8,214 aligned windows had been prepared) and postponed: the preprocessing fix was enough for now.

## 9. COMET and resource use

COMET (`wmt22-comet-da`, Chinese source) for every system: fine-tuning gain +3.4 [+2.3, +4.5] on sentences, Q4_K_M cost
-0.3 [-0.8, +0.2]. The COMET figures in the Hy-MT2 report are not comparable with these. Resource use of the Q4_K_M model
on GPU and CPU is in RESULTS.md section 7.

## 10. Release

The merged model and the Q4_K_M GGUF were published as `hsilvosa/feishengmt` and `hsilvosa/feishengmt-GGUF` with the
Apache-2.0 license and attribution to Tencent (`scripts/hf`). The release folders were tested with the cards' own commands:
GGUF through `llama-server` and the merged model through transformers give the same translation.

## 11. In the browser (ONNX, WebGPU)

Question: can the model run in the user's browser, with nothing to install? Yes. See [ONNX.md](ONNX.md): the plain
`optimum` export works but is about six times slower; the ONNX Runtime GenAI builder gives a fused graph with quality
equal to GGUF Q4_K_M and a 3.2k-character chapter in about 50 s on the RTX 3060.

## 12. Paragraph windows and robust dialogue (candidate v0.2)

Problem: on texts the model never saw (classical novels in traditional Chinese with corner-bracket quotes, quotes that
continue over several paragraphs) the `docmt` pipeline loses dialogue or leaves quote marks out, because the model was
trained without quotes and the pipeline only knows quotes that open and close on one line. The processed corpus cannot fix
this by itself: it has no paragraph breaks, and the alignment files have no quotes.

**Data.** `scripts/prepare/build_blocks.py` rebuilds paragraph blocks, with quotes, from the original chapters of the three
novels (GU, AWE, Condor). The LaBSE alignment is used as anchors: each pair is located in order inside the original ZH and EN
chapter (letters only), and consecutive pairs that fall in one ZH paragraph form a block. Located pairs: GU 99.9 %, AWE 99.7 %,
Condor 98.6 %. Three details were needed: the alignment numbering skips a chapter in GU (1213 to 1215), the Condor alignment had
expanded contractions and dropped possessive `'s`, and AWE had 177 chapters whose tag stands alone. `chapter_data` turned out to
be one novel only (GU).
`scripts/prepare/build_dataset.py` then groups consecutive paragraphs into windows (cap drawn per window, 60 to 600 characters),
cleans stray spaces, rejoins words the source split (`dow n`), unifies English quotes to curly, and keeps only blocks whose
quotes agree between the languages. The English target is always the same; the Chinese source is perturbed in part of the
windows: traditional script (OpenCC `s2t`, `s2tw`, `s2hk`), corner-bracket, mixed or straight quotes, indentation, and a quote
split over two paragraphs at a sentence boundary both languages share (the Chinese may or may not repeat the opening mark; the
English always does). Held out: the last chapters of every novel (`valid_in`), and for the experiments Condor as a whole.

**Training.** Same recipe as before (LoRA r=16, glossary in the prompt, one epoch), on windows only for the experiments.
Pilot 1.5 M tokens (31 min), full 5.8 M tokens (97 min), final 7.4 M tokens (132 min, 715 steps, final loss about 1.3: windows
with Condor at 30 % of the tokens, 4,000 sentences and every honorific segment). Measured speed 770 to 1,000 tok/s on the RTX 3060.

**Results** (`scripts/eval/eval_blocks.py`; chrF, 28 to 50 windows per variant, one run).
Variants: clean source, traditional, corner quotes, both. The baseline is the release of section 10 with the `docmt` pipeline.
The baseline saw sentences and paragraphs of every novel in training, so both comparisons favour it.

| Held-out chapters | Baseline | Pilot | Full | Final |
|---|---|---|---|---|
| GU and AWE, direct, clean / traditional | 61.7 / 59.5 | 60.6 / 60.8 | 64.9 / 64.4 | 63.9 / 63.8 |
| Condor, final model saw the rest of the novel | 44.8 / 44.4 | | | 47.8 / 47.3 (pipeline) |
| Condor, absent from the pilot and full training (the baseline had seen it) | 47.0 / 46.2 | 46.1 / 45.7 | 45.8 / 45.3 | |

* Four times more data (pilot to full) did not help on a novel absent from training (46.1 to 45.8) but helped in-domain
  (60.6 to 64.9). That is why the final model includes Condor.
* A quote split over two paragraphs, the form the old pipeline cannot produce: the output has the quotes of the reference in
  0 to 2 % (baseline), 87.5 % (pilot), 98 % (full, direct) and 96 % (final, with the pipeline) of the windows.
* Traditional script no longer costs quality (final: +0.1 to -0.5 chrF; baseline: -0.4 to -2.2). Chinese left in the output:
  baseline 2.5 to 4 % of the windows, final 0 % on Condor and 3 to 6 % on GU and AWE (names the model does not translate).
* Real texts of the library (hardest excerpt of each of five works, no reference; 38 paragraphs with quote marks, counting
  `「」『』“”‘’` as quotes and comparing opening and closing marks per paragraph): the old pipeline writes the same number of
  marks as the source in 19 paragraphs and writes none in 5; the new one matches in 26 and never writes none. Paragraphs that
  start with an opening mark keep an English opening mark in 13 of 13 (old: 6 of 13). The reported Lao Can example now opens
  its quote and repeats the mark in the next two paragraphs.

**Pipeline** (`webnovel_mt/windows.py`). Windows of up to 400 characters; a window that starts inside a quote the previous one
left open gets the opening mark put back; each answer is checked (paragraph count, same closing marks, opening marks of the
source plus the repeats the English makes, no Chinese, no repetition) and a window that fails is split and translated again.
Three bugs of its first versions are worth remembering. Counting net open quotes rejected correct answers (the English repeats
the opening mark where the Chinese does not), which made split quotes come out at 47 % until it was fixed. Carrying an open
quote into the next paragraph without checking that it goes on put an opening mark in front of narration: Lao Can opens
every paragraph of a long speech again and closes only at the end, and the Seven Heroes text has a missing closing mark, so
the state stayed open for several paragraphs. A quote is now carried only if the next mark in the text is its closer. And
`--limit` on the evaluation files silently took only the first novel.

**Limits.** On the library excerpts 12 of 38 paragraphs still differ from the number of marks in the source. Most of them are
source problems the model repairs or rewrites: stray closing marks, a missing closer, book titles in `《》` that the English
puts in quotes, names or titles in single quotes. A paragraph that leaves a quote open for the next one is closed by the
model sometimes; the pipeline removes that closing mark. Some sources write quotes with the same mark inside each other (`「…「…」…」`); that
case was not measured separately. Strange Tales (classical Chinese, not web-novel Chinese) was measured on one excerpt
only. All figures are single runs on 28 to 50 windows; differences of one chrF point are within noise. The windows of the
split variant are not the windows of the clean variant, so their chrF is not comparable.

## 13. Export of the final model

The final adapter was merged into Hy-MT2-1.8B (`scripts/train/merge_adapter.py`, bf16, 3.6 GB), converted to GGUF and
quantized (`scripts/quantize/make_gguf.sh`, Q4_K_M, 1.13 GB) and built for the browser (`scripts/onnx/build_onnx.sh`, int4
weights and fp16 activations, graph 0.36 MB plus 1.07 GB of weights, same layout as the published build).

GGUF Q4_K_M against the unquantized model, same pipeline and the 40 held-out Condor windows per variant (`eval_blocks.py
--gguf`): chrF clean 47.5 (47.8), traditional 46.5 (47.3), corner quotes 47.9 (48.0), split quote 47.0 (47.7); the share of
windows with the quote marks of the reference is equal or higher in all variants (clean 100 % against 97.5 %). The ONNX build was not run: the graph
needs WebGPU, and it has to be checked in a browser as the previous one was.

## 14. Other target languages (multilingual top-up)

Problem: the final adapter of section 12 only learned to write English. Asked for French, Portuguese, Spanish,
Indonesian, Japanese or Korean it answered in the requested language in 48 to 92 % of 60 held-out windows when the
language is named in Chinese (as the base model card does) and in 0 to 20 % when it is named in English (as the adapter
was trained). The rest came out in English, and part of the answers mixed English or Chinese into the other language.
The base model, Hy-MT2-1.8B, writes the five of them that were tested (100 % in the same test; Spanish was not tested).

**Data.** `scripts/prepare/build_multilang.py` makes the targets with the final adapter itself (no other model): it
translates Chinese training windows with the Chinese language name in the prompt and keeps an answer only if it has the
same number of paragraphs, is detected as the requested language (kana for Japanese, hangul for Korean), has no English
function words or English lines, no Chinese characters (a long run of kanji without kana for Japanese), no repetition, a
LaBSE similarity with the source of at least 0.72, and quote marks or dashes when the source has quotes. A pilot of 100
windows per language gave 25 to 93 % accepted with greedy decoding; two sampled retries added only 3 to 10 points, and a
stronger instruction in the prompt recovered 5 to 11 % of the windows that had failed, so neither is used. The yield
depends on the novel: in the pilot, GU and AWE gave 33 and 37 % against 87 % for Condor (all languages but Japanese). The
collection therefore draws windows until each language has a quota per novel (45 % GU, 25 % AWE, 30 % Condor, 200 per
language) and stops a novel after six times its quota. Result: French 200, Japanese 200, Indonesian 186, Spanish 178,
Korean 172, Portuguese 86 (GU 13 of 90 and AWE 13 of 50: the model almost never writes Portuguese for those two). 1,022
examples in total; the Chinese side comes from the training windows of the corpus, so the file is kept out of the
repository like the corpus.

**Training.** `train_lora.py` got `--multi` (the file above, source perturbed like the ZH to EN windows: 25 % traditional
script, 15 % corner quotes), `--init` (continue from an adapter) and `--zhname_share` (a share of the ZH to EN prompts name
the language as 英语). Continued from `ft_final`, learning rate 1e-4 (half), one epoch over 2,816 examples: 1,498 ZH to EN
windows and 300 sentences repeated from the original mix plus 1,018 multilingual ones (the leakage guard dropped 4). The
language is named in Chinese or in English at random, no glossary. 99 steps, 18 minutes, 1.0 M tokens.

**Results** (60 held-out windows: 30 of the web novels, 30 of the classical library; one run; no references, so only
language adherence and LaBSE similarity can be measured):

| Language | `ft_final`, Chinese name | `ft_final`, English name | `ft_multi`, Chinese name | `ft_multi`, English name |
|---|---|---|---|---|
| French | 72 % | 15 % | 98 % | 100 % |
| Portuguese | 48 % | 0 % | 97 % | 95 % |
| Spanish | not measured | not measured | 97 % | 100 % |
| Indonesian | 67 % | 20 % | 97 % | 100 % |
| Japanese | 92 % | 0 % | 98 % | 85 % |
| Korean | 75 % | 0 % | 100 % | 100 % |

(The English-name columns of `ft_multi` use 20 windows.) Answers with English function words in French, Portuguese and
Indonesian: 28, 53 and 33 % before, 2, 3 and 3 % now. The windows that `ft_final` answered in English (17, 31 and 20 in
those three languages) are now answered in the right language in 16, 29 and 18. The LaBSE similarity with the source is
the one of the base model (differences of -0.02 to +0.01).

ZH to EN gate (windows mode, same held-out windows as section 12): Condor mean chrF +0.08 (worst variant -0.2), GU -0.36
(worst -0.5, all five variants slightly lower); share of answers with the quote marks of the reference unchanged except
one Condor window in the two traditional-script variants. The gate was: mean chrF not more than 0.5 below, no variant more than 1.0
below, quotes not more than 0.03 below.

**Limits.** The translations in the other languages are about as good as the base model's (they were made by this model
and filtered for form, not for meaning): names and some words come out wrong, and a title or a name is sometimes left in
English. Portuguese has the fewest examples and none of the GU style beyond 13. `windows.py` still checks quotes with
English conventions, so for other languages it would reject correct answers (French guillemets, Spanish dashes): use it
only for English until it is made language-aware. The glossary is English only. One run on 60 windows; the GU drop of
0.36 chrF is inside the noise of such a run but is negative in every variant.

## 15. Release v1.0

The release is the adapter of section 14 (`ft_multi`): it passes the ZH to EN gate and answers in the requested language.
Exported as in section 13 (merge, GGUF Q4_K_M, ONNX q4f16). Measured on the GGUF (Condor held-out windows, 40 per variant,
28 for the split quote): chrF 47.6, 47.7, 47.1, 47.0 and 47.0 against 47.9, 48.1, 48.3, 47.1 and 47.1 for the bf16
checkpoint (-0.1 to -1.2); quote marks as the reference 93 to 95 % against 95 to 97.5 %. The ONNX build was run in Chrome
(WebGPU) through the window pipeline of the website: one chapter of 30 paragraphs in 18 windows, translated and published
in about 2 minutes, quotes well formed. The other languages were not measured on the GGUF or the ONNX.

Three private repositories on the Hub (model with adapter and pipeline, GGUF, ONNX), built by
`scripts/hf/prepare_release.py` and uploaded by `scripts/hf/upload.py`. The cards say that the model is trained on wuxia
text, fine-tuned from the original model, mainly for English and adapted to other languages, and do not name the novels of
the corpus (`upload.py` checks the names). The v0.1 results files are no longer shipped. The command line of the pipeline
(`python -m webnovel_mt.translate`) and the website use the window pipeline by default; `--pipeline pieces` keeps the old
one for the v0.1 model.

## What a next iteration should address

* More windows with quotes split over paragraphs and closing marks in unusual places, and some classical-Chinese text, to
  fix the closers and nested quotes above.
* Make `windows.py` language-aware (quote conventions) and add more Portuguese in the style of GU and AWE.
* Clean Wikisource leftovers on import (navigation tails, `==` headings, notes). The site uses the window pipeline
  (ported to `static/js/segment.js`); the window-trained model expects paragraphs, not 250-character pieces. When a
  paragraph still fails after splitting it is accepted as it is: split it by sentences before accepting.
* Batching several pieces per call in the browser worker.
* More than one convention for school-relative terms, selectable per novel.

## 16. Version 1.1: scaling to ~200 novels and out-of-domain evaluation

**Problem.** External evaluation of v1.0 showed a split picture: on held-out chapters of the three original novels it led on surface metrics and form, but on complete unseen novels of the genre it trailed its own base model by ~1.6 COMET points. Three novels had taught the model their translators' habits rather than general wuxia/xianxia style.

**Data and evaluation.** About 200 additional paragraph-aligned novels were filtered before training (dropping 20,335 windows for inconsistent quote marks, 4,033 for LaBSE similarity below 0.5, 3,295 for implausible length ratio, and 2,783 for leftover web navigation/translator notes). To measure generalization properly, every run from v1.1 onward is evaluated on three non-overlapping sets: **Unseen novels** (10 complete novels excluded from all training), **External test** (the public BWB test set), and **In-domain** (held-out chapters of training novels).

**Training and result.** Replacing half of the 7M-token pilot budget with the expanded corpus yielded +0.9 COMET on unseen novels and +0.7 on BWB with no in-domain loss; scaling Stage 1 to ~112,000 paragraph windows (~29M tokens) plus 4,400 sentences (`lr=2e-4`, 2,750 steps, 11h 25m on one RTX 3060) followed by the Stage 2 multilingual top-up (1,018 examples, 82 steps, 15m) produced **v1.1** (+1.1 COMET on unseen novels and +0.9 on BWB over v1.0, 100% language adherence across all 6 secondary languages). Still, v1.1 remained 0.4–0.8 COMET behind Hy-MT2-1.8B and 0.5–1.1 behind Index-Translate-2B on unseen novels.

## 17. Version 1.2: COMET-guided DPO preference tuning

**Method.** Supervised fine-tuning never shows the model its own mistakes. On a pool of 9,869 training windows (~8,400 from chapters unused in Stage 1 and 1,500 from the earlier corpus, disjoint from all evaluation sets), v1.1 generated 8 translations per window (1 greedy + 7 sampled, ~79k generations) and scored each with `Unbabel/wmt22-comet-da`. Pairing the highest-COMET translation that **preserved the source paragraph count and quote marks** against the lowest-COMET one yielded 8,039 preference pairs (mean gap 6.2 COMET points).

**Training (`scripts/train/train_dpo.py`).** One epoch over the 8,039 pairs with DPO (`beta=0.1`) plus a chosen-answer NLL regularizer (`nll_weight=0.2`, `lr=5e-6`, effective batch 16, cached reference log-probs, chunked `lm_head` checkpointing): 502 optimizer steps in 85 minutes at 4.9 GB peak VRAM.

**Result.** Over v1.1, **v1.2** gained +0.9 COMET on unseen novels (`78.1`), +0.7 on BWB (`81.2`), and +1.0 in-domain (`77.6`), while chrF (unused in training) rose by +1.4 to +1.9 points (`49.1` / `53.0` / `55.2`). It now ties `Index-Translate-2B` and `Hy-MT2-1.8B` on unseen-novel and BWB COMET while leading on chrF, BLEU, paragraph match (98–99%), and quote-mark preservation (99–100%). On older Traditional-script fiction (22 passages, reference-free QE), it improved from -42.7 to -40.5, still behind `Index-Translate-2B` (-36.7).

## 18. Size-reduction benchmark (GGUF `imatrix` + WebGPU ONNX)

Post-v1.2 experiments ([COMPRESSION.md](COMPRESSION.md)) tested whether the 1.13 GB GGUF and 1.07 GB WebGPU ONNX exports could be shrunk without quality loss:
* **GGUF (`imatrix` over 300 leak-free EN+multilingual samples):** `IQ4_XS` + `--token-embedding-type Q4_K` drops to **970.07 MB (-14.4%)** with identical COMET across all 3 sets (`77.95` / `81.18` / `77.60`), 60/60 multilingual adherence, -185 MB VRAM, and +17.3% CPU speed; `Q3_K_M` + `imatrix` reaches **951.02 MB (-16.1%)** with full GPU speed (`276.8 tok/s` at `p=4`). Below 900 MB (`IQ3_XS` / `IQ3_XXS` / `IQ2_M`), residual Chinese and paragraph errors increase sharply.
* **WebGPU ONNX (real Chrome WebGPU):** Slicing `cos_cache` and `sin_cache` from 262,144 to 8,192 positions saves **65 MB** (`1,009.77 MB`, **-6.0%**) with 100.0% exact output match. Raising `block_size=128` with `algo_config=k_quant` + RoPE 8k reaches **932.81 MB (-13.2%)** with `77.81` COMET vs `77.66` baseline.
