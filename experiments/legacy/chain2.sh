#!/bin/bash
# LEGACY: the original execution chain of one experiment batch (script names are the original ones, see
# docs/ITERATIONS.md for the repository names). Timings it produced are in results/timing_*.txt.
# Sequential GPU chain: chapter inference tests, then the data/paragraph curve. Each step logs to log_<name>.txt.
cd "${WEBNOVEL_WORK:?set WEBNOVEL_WORK}"
export HF_HOME="${HF_HOME:-$WEBNOVEL_WORK/hf}" HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
PY=venv/Scripts/python.exe
step() { echo "$(date +%H:%M:%S) START $1" >> chain2.txt; }
done_() { echo "$(date +%H:%M:%S) END   $1 (exit $2)" >> chain2.txt; }

step chap_base;  $PY chap_eval.py base none      > log_chap_base.txt 2>&1;  done_ chap_base $?
step chap_ft_hy; $PY chap_eval.py ft_hy ft_hy    > log_chap_ft_hy.txt 2>&1; done_ chap_ft_hy $?

run() {  # name n_sent n_para
  step train_$1; $PY train_lora2.py hy --n_sent $2 --n_para $3 --out ft_$1 > log_train_$1.txt 2>&1; done_ train_$1 $?
  step eval_$1;  $PY run_mt.py hy 8 ft_$1 $1 > log_eval_$1.txt 2>&1; done_ eval_$1 $?
}
run p3k  5000 3000
run s2k  2000 1000
run s10k 10000 1000
run s20k 20000 1000
echo "$(date +%H:%M:%S) ALL DONE" >> chain2.txt
