# Pipeline completo para entrenar y validar feishengmt v1.3 (NO ejecutar hasta tener el corpus completo).
# Requisitos:
#   - WUXIA_CORPUS_ROOT apuntando a processed_data/
#   - WEBNOVEL_WORK apuntando a directorio de trabajo (ej. ./work/v13)
#   - Entorno de entrenamiento (transformers >= 5.6, CUDA) en $TRAIN_PY
#   - Entorno de conversión GGUF (transformers < 5) en $CONVERT_PY + $LLAMA_CPP_SRC

$ErrorActionPreference = "Stop"

$TRAIN_PY = if ($env:TRAIN_PY) { $env:TRAIN_PY } else { "C:\Users\Usuario\mt-eval\venv\Scripts\python.exe" }
$EVAL_PY  = if ($env:EVAL_PY)  { $env:EVAL_PY }  else { "C:\Users\Usuario\miniconda3\envs\wuxia\python.exe" }
$CONV_PY  = if ($env:CONV_PY)  { $env:CONV_PY }  else { "C:\Users\Usuario\mt-eval\venv_conv\Scripts\python.exe" }
$LLAMA_SRC = if ($env:LLAMA_CPP_SRC) { $env:LLAMA_CPP_SRC } else { "C:\Users\Usuario\mt-eval\llama.cpp" }
$LLAMA_BIN = if ($env:LLAMA_CPP_BIN) { $env:LLAMA_CPP_BIN } else { "C:\Users\Usuario\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe" }
$BASE_SNAPSHOT = if ($env:BASE_SNAPSHOT) { $env:BASE_SNAPSHOT } else { "$env:USERPROFILE\.cache\huggingface\hub\models--tencent--Hy-MT2-1.8B\snapshots\9a341cd1b679d3efd23b46e847b01745a71ed792" }

$WORK = if ($env:WEBNOVEL_WORK) { $env:WEBNOVEL_WORK } else { "work/v13" }
$BLOCKS_TRAIN = if ($env:V13_BLOCKS_TRAIN) { $env:V13_BLOCKS_TRAIN } else { "$WORK/train_blocks.jsonl" }
$DPO_POOL     = if ($env:V13_DPO_POOL)     { $env:V13_DPO_POOL }     else { "$WORK/dpo_pool.jsonl" }

$env:PYTHONPATH = "."
New-Item -ItemType Directory -Force -Path $WORK | Out-Null

Write-Host "=== Stage 0: Extracting per-novel entity glossaries ==="
& $EVAL_PY scripts/glossary/extract_novel_glossaries.py --blocks $BLOCKS_TRAIN --out "$WORK/novel_glossaries.json"

Write-Host "=== Stage 1: English SFT with Glossary v2 + dropout + novel entities + overrides ==="
& $TRAIN_PY scripts/train/train_lora.py hy `
  --blocks $BLOCKS_TRAIN `
  --n_sent 4400 --n_para 0 `
  --gloss --gloss_dropout 0.40 `
  --novel_gloss "$WORK/novel_glossaries.json" `
  --override_prob 0.10 --distractor_prob 0.15 `
  --lr 2e-4 --out "$WORK/ft_v13_s1"

Write-Host "=== Stage 2: Multilingual generation with glossary_multilang.json + top-up ==="
& $TRAIN_PY scripts/prepare/build_multilang.py `
  --target-per-lang 200 --use-glossary `
  --adapter "$WORK/ft_v13_s1" --out "$WORK/multilang_v13"

& $TRAIN_PY scripts/train/train_lora.py hy `
  --init "$WORK/ft_v13_s1" `
  --multi "$WORK/multilang_v13/accepted.jsonl" --multi_gloss `
  --n_sent 300 --n_para 0 --blocks $BLOCKS_TRAIN `
  --gloss --gloss_dropout 0.40 --zhname_share 0.30 `
  --lr 1e-4 --steps 90 --out "$WORK/ft_v13_s2"

Write-Host "=== Intermediate Merge + GGUF for fast 8x DPO sampling ==="
& $TRAIN_PY scripts/train/merge_adapter.py "$WORK/ft_v13_s2" "$WORK/merged_v13_s2"
foreach ($f in @("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")) {
  if (Test-Path "$BASE_SNAPSHOT/$f") { Copy-Item "$BASE_SNAPSHOT/$f" "$WORK/merged_v13_s2/$f" -Force }
}
& $CONV_PY "$LLAMA_SRC/convert_hf_to_gguf.py" "$WORK/merged_v13_s2" --outfile "$WORK/s2-F16.gguf" --outtype f16
& "$LLAMA_BIN/llama-quantize.exe" "$WORK/s2-F16.gguf" "$WORK/s2-Q4_K_M.gguf" Q4_K_M
Remove-Item "$WORK/s2-F16.gguf" -Force

Write-Host "=== Stage 3: Terminology & zero-CJK DPO ==="
& $EVAL_PY scripts/prepare/build_dpo_prefs_v13.py `
  --data $DPO_POOL --gguf "$WORK/s2-Q4_K_M.gguf" `
  --novel-gloss "$WORK/novel_glossaries.json" --out "$WORK/prefs_v13.jsonl"

& $TRAIN_PY scripts/train/train_dpo.py `
  --prefs "$WORK/prefs_v13.jsonl" --init "$WORK/ft_v13_s2" --out "$WORK/ft_v13_dpo"

Write-Host "=== Final Merge + GGUF Q4_K_M + Evaluation Gate ==="
& $TRAIN_PY scripts/train/merge_adapter.py "$WORK/ft_v13_dpo" "$WORK/merged_v13"
foreach ($f in @("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")) {
  if (Test-Path "$BASE_SNAPSHOT/$f") { Copy-Item "$BASE_SNAPSHOT/$f" "$WORK/merged_v13/$f" -Force }
}
& $CONV_PY "$LLAMA_SRC/convert_hf_to_gguf.py" "$WORK/merged_v13" --outfile "$WORK/feishengmt-v13-F16.gguf" --outtype f16
& "$LLAMA_BIN/llama-quantize.exe" "$WORK/feishengmt-v13-F16.gguf" "$WORK/feishengmt-v13-Q4_K_M.gguf" Q4_K_M
Remove-Item "$WORK/feishengmt-v13-F16.gguf" -Force

& $EVAL_PY scripts/eval/eval_glossary_v2.py --gguf "$WORK/feishengmt-v13-Q4_K_M.gguf" --out "results/v13_glossary_eval.json"
& $EVAL_PY scripts/eval/eval_multilang_quick.py --gguf "$WORK/feishengmt-v13-Q4_K_M.gguf" --out "results/v13_multilang.json"
