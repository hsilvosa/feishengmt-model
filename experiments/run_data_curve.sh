#!/usr/bin/env bash
# Data curve: LoRA fine-tunes of Hy-MT2-1.8B with different amounts of sentence and paragraph data, one epoch each,
# evaluated on the same sample (see docs/RESULTS.md). Run from the repository root.
#   WEBNOVEL_WORK      working directory (adapters and outputs end up here)
#   WUXIA_CORPUS_ROOT  corpus processed_data directory
set -euo pipefail
export WEBNOVEL_WORK="${WEBNOVEL_WORK:-$PWD/work}"
mkdir -p "$WEBNOVEL_WORK"; cd "$WEBNOVEL_WORK"
REPO="$OLDPWD"
PY="${PY:-python}"

$PY "$REPO/scripts/prepare/make_sample.py" 150 20        # 150 sentences + 20 paragraphs from the held-out splits

run() {  # name n_sent n_para
  $PY "$REPO/scripts/train/train_lora.py" hy --n_sent "$2" --n_para "$3" --out "ft_$1"
  $PY "$REPO/scripts/eval/eval_hf.py" hy 8 "ft_$1" "$1"
}
$PY "$REPO/scripts/eval/eval_hf.py" hy 8              # base model
run s2k   2000  1000
run s5k   5000  1000
run s10k  10000 1000
run s20k  20000 1000
run p3k   5000  3000
$PY "$REPO/scripts/eval/score.py" hy hy_s2k hy_s5k hy_s10k hy_s20k hy_p3k
