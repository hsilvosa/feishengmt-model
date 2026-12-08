# feishengmt v1.3 Training & Release Guide

This document describes the end-to-end **v1.3** training recipe prepared in [experiments/run_v13.ps1](file:///C:/Users/Usuario/Desktop/PORTFOLIO/feisheng-model/experiments/run_v13.ps1). It integrates **Glossary v2** cleanly across all three training stages instead of running post-DPO SFT.

## Pipeline overview

1. **Stage 0 — Per-novel entity extraction (`scripts/glossary/extract_novel_glossaries.py`)**
   - Extracts recurring character/sect names (`2–4` ZH chars → `Title Case` EN) per training novel with 20-char shingle anti-leakage against `data/test/` and `results/term_eval_v2.json`.
   - Output: `work/v13/novel_glossaries.json`.

2. **Stage 1 — English SFT with Glossary Dropout & Overrides (`scripts/train/train_lora.py`)**
   - `--gloss --gloss_dropout 0.40`: drops core glossary entries on 40% of windows so the weights internalize `v2_core` natively without prompt dependency.
   - `--novel_gloss`: injects per-novel entities matched in the reference.
   - `--override_prob 0.10`: when a novel's reference uses an alternative rendering (e.g. `Martial Brother`, `Gold Core`, `bag of holding`), injects that exact target instead of normalizing away, teaching strict glossary obedience.
   - `--distractor_prob 0.15`: injects 1 unused entry from the same novel/core so the model learns not to hallucinate glossary terms absent from the source.

3. **Stage 2 — Multilingual Top-Up with `glossary_multilang.json` (`scripts/prepare/build_multilang.py`, `scripts/train/train_lora.py`)**
   - Uses `--use-glossary` / `--multi_gloss` with `webnovel_mt/data/glossary_multilang.json` (~66 genre terms across `es`, `fr`, `pt`, `id`, `ja`, `ko`).

4. **Stage 3 — Terminology & Zero-CJK COMET-DPO (`scripts/prepare/build_dpo_prefs_v13.py`, `scripts/train/train_dpo.py`)**
   - Generates 8 candidates per window, scores with `Unbabel/wmt22-comet-da` (`num_workers=0`).
   - Hard requirements for `chosen`: `windows.valid` + **0 CJK chars** + **100% glossary compliance**.
   - Prioritizes `rejected` candidates containing CJK leakage or glossary violations.

5. **Validation Gate**
   - Runs `scripts/eval/eval_glossary_v2.py` (BWB Test + `TermEval v2` + COMET) and `scripts/eval/eval_multilang_quick.py`.
   - Target gates vs `v1.2`: `plain` cultivation `>= 85%`, `v2_core` cultivation `>= 98%`, `v2_extra` overrides `100%`, BWB COMET `>= 77.32` with `<= 3` CJK chars, and `>= 95%` multilingual adherence.
