#!/bin/bash
# LEGACY: the original execution chain of one experiment batch (script names are the original ones, see
# docs/ITERATIONS.md for the repository names). Timings it produced are in results/timing_*.txt.
# Glossary-augmented training (20k sentences + honorific boost + 3k paragraphs), evaluation, quantization.
cd "${WEBNOVEL_WORK:?set WEBNOVEL_WORK}"
export HF_HOME="${HF_HOME:-$WEBNOVEL_WORK/hf}" HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
PY=venv/Scripts/python.exe
D="${LLAMA_CPP_BIN:?set LLAMA_CPP_BIN}"
step() { echo "$(date +%H:%M:%S) START $1" >> chain3.txt; }
done_() { echo "$(date +%H:%M:%S) END   $1 (exit $2)" >> chain3.txt; }

step train_gloss
$PY train_lora3.py hy --gloss --boost --n_sent 20000 --n_para 3000 --out ft_gloss > log_train_gloss.txt 2>&1; done_ train_gloss $?
step eval_gloss_plain;  $PY run_mt.py hy 8 ft_gloss gloss_p > log_eval_gloss_p.txt 2>&1; done_ eval_gloss_plain $?
step eval_gloss_gloss;  GLOSS=1 $PY run_mt.py hy 8 ft_gloss gloss_g > log_eval_gloss_g.txt 2>&1; done_ eval_gloss_gloss $?
step term_eval;         $PY term_eval3.py ft_gloss gloss > log_term3_gloss.txt 2>&1; done_ term_eval $?
step term_eval_s20k;    $PY term_eval3.py ft_s20k s20k > log_term3_s20k.txt 2>&1; done_ term_eval_s20k $?
step quantize
$PY merge.py ft_gloss merged_hy_gloss > log_merge_gloss.txt 2>&1
S=$(ls -d hf/hub/models--tencent--Hy-MT2-1.8B/snapshots/*)
for f in tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja; do [ -f $S/$f ] && cp -L $S/$f merged_hy_gloss/$f; done
venv_conv/Scripts/python.exe llama.cpp/convert_hf_to_gguf.py merged_hy_gloss --outfile hy_gloss_f16.gguf --outtype f16 > log_convert_gloss.txt 2>&1
"$D/llama-quantize.exe" hy_gloss_f16.gguf hy_gloss_Q4_K_M.gguf Q4_K_M >> log_convert_gloss.txt 2>&1; done_ quantize $?
step eval_q4_gloss; GLOSS=1 $PY quant_eval.py $WEBNOVEL_WORK/hy_gloss_Q4_K_M.gguf gloss_q4g > log_evalq4g.txt 2>&1; done_ eval_q4_gloss $?
step eval_q4_plain; $PY quant_eval.py $WEBNOVEL_WORK/hy_gloss_Q4_K_M.gguf gloss_q4p > log_evalq4p.txt 2>&1; done_ eval_q4_plain $?
echo "$(date +%H:%M:%S) ALL DONE" >> chain3.txt
