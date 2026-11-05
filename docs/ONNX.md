# Browser build (ONNX, WebGPU)

Question: can feishengmt run inside a browser tab with transformers.js and WebGPU, with no install for the user?
Answer: yes. Published as [`hsilvosa/feishengmt-ONNX`](https://huggingface.co/hsilvosa/feishengmt-ONNX) (int4 weights, fp16
activations, 1.07 GB). The page that uses it lives in the `feisheng-mt` site repository (`spikes/webgpu` and the chapter
page).

## Measurements

RTX 3060 12 GB, Chrome, Windows, greedy decoding, one run, the held-out sample of this repository (in-domain).

| Check | Result |
|---|---|
| 150 sentences, BLEU / chrF | ONNX int4 22.3 / 46.3; GGUF Q4_K_M 22.1 / 47.0; unquantized 22.9 / 47.9 |
| 20 paragraphs, BLEU / chrF | ONNX int4 15.6 / 47.3; GGUF Q4_K_M 15.2 / 46.9; unquantized 16.1 / 47.1 |
| 3,215-character chapter, 109 pieces, one piece at a time | 50 s, 62 tokens/s |
| First download (then cached by the browser) | 1.07 GB |

The chapter used for speed is classical Chinese with many short dialogue lines.

## How it is built

```bash
pip install onnxruntime-genai onnx          # the builder needs transformers >= 5
scripts/onnx/build_onnx.sh work/merged_model work/feishengmt-onnx q4f16
# then upload work/feishengmt-onnx to the Hub (library_name: transformers.js)
```

`build_onnx.sh` runs `onnxruntime_genai.models.builder -p int4 -e webgpu` and `scripts/onnx/layout.py`, which fixes three
details transformers.js needs: the weights file is renamed `model_q4f16.onnx_data` (and the graph updated), the KV-cache
head dimension is made static (128; otherwise the first forward pass fails with "past_key dimension 3 ... got 0"), and
the chat template is copied into `tokenizer_config.json`. Running `layout.py` on the builder output reproduced the
published files byte for byte (SHA-256 of the graph, weights, config and tokenizer files).

## What did not work

An `optimum` export (`scripts/onnx/legacy/export_optimum.py`, registering `hunyuan_v1_dense` as a Qwen3-like decoder,
then `quant_optimum.py`) matches torch exactly in fp32 (`validate_fp32.py`) but gives an unfused graph that is about six
times slower in the browser. The GenAI builder's fused graph (GroupQueryAttention, MatMulNBits) is also faster than the
published HY-MT1.5 ONNX. The architecture `hunyuan_v1_dense` is supported by transformers.js since January 2026.

## Limits

One GPU, one browser, one run, in-domain sample. Other GPUs and browsers were not measured. WebGPU availability and the
1 GB first download depend on the user's browser and connection.
