#!/usr/bin/env bash
# Final model: 20k sentences + 268 honorific segments + 3k paragraphs, glossary in the prompt, one epoch.
# Then evaluation (plain and glossary prompts), terminology test, merge, GGUF Q4_K_M and its evaluation.
# Needs the variables of scripts/quantize/make_gguf.sh. Run from the repository root.
set -euo pipefail
export WEBNOVEL_WORK="${WEBNOVEL_WORK:-$PWD/work}"
mkdir -p "$WEBNOVEL_WORK"; cd "$WEBNOVEL_WORK"
REPO="$OLDPWD"
PY="${PY:-python}"

$PY "$REPO/scripts/train/train_lora.py" hy --gloss --boost --n_sent 20000 --n_para 3000 --out ft_gloss
$PY "$REPO/scripts/eval/eval_hf.py" hy 8 ft_gloss gloss_p                 # plain prompt
GLOSS=1 $PY "$REPO/scripts/eval/eval_hf.py" hy 8 ft_gloss gloss_g         # glossary prompt
$PY "$REPO/scripts/eval/term_items.py"                                    # builds the terminology test items
$PY "$REPO/scripts/eval/term_eval.py" ft_gloss gloss

$PY "$REPO/scripts/train/merge_adapter.py" ft_gloss merged_model
"$REPO/scripts/quantize/make_gguf.sh" merged_model hy-mt2-wuxia Q4_K_M
GLOSS=1 $PY "$REPO/scripts/quantize/eval_gguf.py" "$WEBNOVEL_WORK/hy-mt2-wuxia-Q4_K_M.gguf" q4_gloss

# chapter-level tests (windowed mode with dialogue-aware segmentation, glossary on)
MODES=windowed GLOSS=1 QUOTES=1 $PY "$REPO/scripts/eval/chapter_eval.py" final ft_gloss
