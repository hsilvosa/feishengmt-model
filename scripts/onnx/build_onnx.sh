#!/usr/bin/env bash
# Build the browser (WebGPU) ONNX version of the merged model with the ONNX Runtime GenAI model builder.
#
# Usage: scripts/onnx/build_onnx.sh <merged_model_dir> <output_model_dir> [q4f16|q4]
#   e.g. scripts/onnx/build_onnx.sh work/merged_model work/feishengmt-onnx
#
# Needs: pip install onnxruntime-genai onnx   (the builder needs transformers >= 5)
# Output folder = what is uploaded to Hugging Face for transformers.js (dtype "q4f16", device "webgpu").
# The result is validated in a browser (spikes/webgpu of the feisheng-mt site repo: quality on the evaluation sample and
# speed); there is no CPU validation step for this path.
# Do not export with plain `optimum`: it works but is about six times slower in the browser (see scripts/onnx/legacy
# and docs/ONNX.md).
set -euo pipefail
MERGED="${1:?merged model dir}"; OUT="${2:?output model dir}"; DTYPE="${3:-q4f16}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python}"
TMP="${OUT%/}.builder"

"$PY" -m onnxruntime_genai.models.builder -i "$MERGED" -o "$TMP" -p int4 -e webgpu
"$PY" "$HERE/layout.py" "$TMP" "$OUT" "$DTYPE" --merged "$MERGED"
ls -l "$OUT" "$OUT/onnx"
