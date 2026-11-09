# feisheng-model

This is where feishengmt is trained, evaluated and exported. The Python package is called `webnovel_mt`; the web
site that uses the model is a separate repository (`feisheng-mt`).

Chinese-to-English web-novel translation around a LoRA fine-tune of
[Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B). The fine-tune learns the vocabulary and conventions of the
genre (cultivation terms, honorifics, recurring names); this repository adds the pieces that make it usable on whole
chapters: a glossary injected through Hy-MT2's native terminology prompt, dialogue-aware segmentation that keeps
quotation marks and punctuation, a CLI, and the scripts used to train, quantize and evaluate the model.

The quantized model is 1.1 GB and translates a ~3,200-character chapter in about 13-20 s on a mid-range GPU or about
1-2 minutes on 8 CPU threads (see [docs/RESULTS.md](docs/RESULTS.md) for the measurements and their limits).

## Results in brief

On a small held-out sample (150 sentences, 20 paragraphs; one run, greedy decoding):

| System | Sentences BLEU / chrF / COMET | Paragraphs BLEU / chrF / COMET |
|---|---|---|
| Hy-MT2-1.8B, zero-shot | 10.5 / 38.6 / 72.4 | 8.9 / 43.4 / 74.9 |
| Fine-tuned (LoRA, 20k sentences + 3k paragraphs) + glossary | 22.9 / 47.9 / 75.8 | 16.1 / 47.1 / 75.5 |
| Same, GGUF Q4_K_M | 22.1 / 47.0 / 75.5 | 15.2 / 46.9 / 75.9 |

Glossary injection raises the share of honorific/term renderings that follow the chosen convention from 85% to 97%
(119 checked segments). Translating a chapter in 250-character pieces split at quotation marks reaches chrF 65.7 on four
held-out chapters, against 55.9 for a single pass, which also loops in two of the four. Limitations (in-domain only,
small samples, no held-out novels) are listed in [docs/RESULTS.md](docs/RESULTS.md).

## Install

```bash
pip install -e .            # library and CLI (no dependencies)
pip install -e ".[hf]"      # adds the transformers backend
pip install -e ".[train]"   # adds what the training and evaluation scripts need
```

Training needs `transformers>=5.6` (Hy-MT2 architecture). GGUF conversion needs a separate environment with
`transformers<5` (see `scripts/quantize/make_gguf.sh`). COMET (`unbabel-comet`) also needs `transformers<5`, so use
another environment for it.

## Translate

With the GGUF model served by llama.cpp:

```bash
llama-server -m feishengmt-Q4_K_M.gguf -c 8192 -np 4 --jinja --port 8080
webnovel-translate chapter_zh.txt -o chapter_en.txt --url http://127.0.0.1:8080
```

With transformers and the merged checkpoint:

```bash
webnovel-translate chapter_zh.txt -o chapter_en.txt --backend hf --model ./merged_model
```

The CLI keeps blank lines and paragraph breaks, splits each line at quotation marks and sentence ends into pieces of at
most 250 characters, adds the glossary entries found in each piece to the prompt, and rebuilds the text with quotation
marks and final punctuation. `--no-glossary` disables the glossary. The raw model, used without this pipeline, writes
no quotation marks and no final punctuation, and does not follow the glossary conventions.

## Layout

| Path | Contents |
|---|---|
| `webnovel_mt/` | Library: `glossary.py` (prompt construction, `时辰` rule), `docmt.py` (segmentation, quote and punctuation restoration), `windows.py` (paragraph-window pipeline for the window-trained model), `perturb.py` (source perturbations used to build training windows), `translate.py` (CLI), `data/` (the glossary) |
| `scripts/prepare/` | Evaluation sample, chapter-overlap audit, aligned dialogue windows, `build_blocks.py` (paragraph blocks with quotes from the original chapters) and `build_dataset.py` (training and evaluation windows) and `build_multilang.py` (targets in other languages made by the model itself, filtered) |
| `scripts/glossary/` | Candidate extraction from the training split and glossary assembly |
| `scripts/train/` | LoRA training (`train_lora.py`) and adapter merge |
| `scripts/quantize/` | GGUF conversion/quantization and llama-server evaluation |
| `scripts/eval/` | BLEU/chrF/COMET, terminology tests, chapter tests, resource benchmark, metric export, `eval_blocks.py` (paragraph windows: chrF and dialogue structure per variant) and `library_check.py` (public-domain texts, no reference) |
| `scripts/onnx/` | Browser (WebGPU) build: GenAI builder wrapper, `layout.py`, and the superseded `optimum` path in `legacy/` |
| `scripts/hf/` | Preparation of the Hugging Face release (no upload without `--yes`) |
| `experiments/` | Commands that reproduce the data curve and the final model; `legacy/` has the earlier scripts and original execution chains |
| `release/` | Model cards for the Hugging Face repositories |
| `docs/`, `results/` | `ITERATIONS.md` (what was tried and why), `RESULTS.md`, `ONNX.md`, glossary proposal; metrics, timings and training/evaluation logs (no corpus text) |

## Reproduce

The corpus is not included. Point the scripts to it and to a working directory:

```bash
export WUXIA_CORPUS_ROOT=/path/to/processed_data   # contains chapter_data, chunk_data, wuxia_selected_100000_v2
export WEBNOVEL_WORK=$PWD/work                     # adapters, merged weights, GGUF files, outputs
export LLAMA_CPP_BIN=/path/to/llama.cpp/bin        # optional if llama-server is on PATH
bash experiments/run_data_curve.sh
bash experiments/run_final.sh
```

`scripts/prepare/make_sample.py` regenerates the evaluation sample deterministically. Files containing corpus text
(samples, chapters, model outputs) are git-ignored on purpose.

## Hugging Face release

`scripts/hf/prepare_release.py` assembles the upload folders under `dist/`, and `scripts/hf/upload.py` lists them and only
uploads with `--yes`. See `release/README.md` for the checklist.

## License

Apache-2.0 (see `LICENSE` and `NOTICE`). The model is a modified version of Hy-MT2-1.8B (Apache-2.0, Tencent) and is
not endorsed by Tencent. The training corpus is not redistributed.
