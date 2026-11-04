#!/usr/bin/env bash
# Convert a merged Hugging Face checkpoint to GGUF (F16) and quantize it.
#
# Usage: scripts/quantize/make_gguf.sh <merged_model_dir> <output_prefix> [quant ...]
#   e.g. scripts/quantize/make_gguf.sh work/merged_model work/hy-mt2-wuxia Q8_0 Q4_K_M
#
# Environment:
#   LLAMA_CPP_SRC   llama.cpp source checkout (provides convert_hf_to_gguf.py); use the same revision as the binaries
#   CONVERT_PY      Python with `gguf`, `sentencepiece`, `protobuf` and transformers < 5 (convert_hf_to_gguf.py failed
#                   with transformers 5 on this model); a separate virtualenv is advisable
#   BASE_SNAPSHOT   local snapshot directory of tencent/Hy-MT2-1.8B (tokenizer files are copied from it)
#   LLAMA_CPP_BIN   directory with llama-quantize (default: PATH)
set -euo pipefail
MERGED="${1:?merged model dir}"; PREFIX="${2:?output prefix}"; shift 2
QUANTS=("${@:-Q4_K_M}")
: "${LLAMA_CPP_SRC:?}"; : "${CONVERT_PY:?}"; : "${BASE_SNAPSHOT:?}"
QUANTIZE="${LLAMA_CPP_BIN:+$LLAMA_CPP_BIN/}llama-quantize"

# transformers 5 writes tokenizer_class=TokenizersBackend, which the converter cannot load: use the original files.
for f in tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja; do
  [ -f "$BASE_SNAPSHOT/$f" ] && cp -L "$BASE_SNAPSHOT/$f" "$MERGED/$f"
done

"$CONVERT_PY" "$LLAMA_CPP_SRC/convert_hf_to_gguf.py" "$MERGED" --outfile "${PREFIX}-F16.gguf" --outtype f16
for q in "${QUANTS[@]}"; do
  "$QUANTIZE" "${PREFIX}-F16.gguf" "${PREFIX}-${q}.gguf" "$q"
done
ls -l "${PREFIX}"-*.gguf
