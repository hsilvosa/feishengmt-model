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

## What a next iteration should address

* Evaluation on novels absent from the training corpus (the corpus has no novel identifiers, so this split could not be built).
* Training with quotation marks and final punctuation, to drop the preprocessing dependency.
* Batching several pieces per call in the browser worker.
* More than one convention for school-relative terms, selectable per novel.
