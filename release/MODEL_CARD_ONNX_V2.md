---
license: apache-2.0
base_model: hsilvosa/feishengmt
base_model_relation: quantized
language:
- zh
- en
- fr
- pt
- es
- id
- ja
- ko
library_name: transformers.js
pipeline_tag: translation
tags:
- translation
- chinese
- english
- onnx
- webgpu
- transformers.js
- q4f16
- wuxia
- xianxia
- feishengmt
---

# feishengmt-ONNX

Compressed WebGPU ONNX export (**Version 2.0**, `q4f16`: int4 weights, fp16 activations, **`932.83 MB` weights — −13.2% smaller than legacy `v1.2`'s `1,074.79 MB`**) of [hsilvosa/feishengmt](https://huggingface.co/hsilvosa/feishengmt), built for in-browser translation with [transformers.js](https://github.com/huggingface/transformers.js) and `onnxruntime-web` (each release is also pinned as a Git tag, e.g. `revision: "v2.0"`).

Modified and quantized version of [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B); not endorsed by Tencent. Read the [main model card](https://huggingface.co/hsilvosa/feishengmt) for full training details, benchmarks, legacy `v1.x` history, and limitations. Need an even smaller browser download (`614.61 MB`, −42.8% vs `v1.2`, best for ZH→EN)? See **[hsilvosa/feishengmt-v2-1.2B-ONNX](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B-ONNX)**.

## Export details (v2.0)

| Property | Value |
|---|---|
| Builder | `onnxruntime_genai.models.builder` (`-p int4 -e webgpu`) |
| Quantization | `block_size=128`, `algo_config=k_quant` (`q4f16`, asymmetric `MatMulNBits` with zero-points) |
| Weights (`onnx/model_q4f16.onnx_data`) | **932.83 MB** (`889.61 MiB`, down from `997.84 MB` before RoPE trim) |
| Graph (`onnx/model_q4f16.onnx`) | `0.39 MB` (`518` external tensors, `0` missing references) |
| RoPE cache tables (`cos_cache`, `sin_cache`) | Trimmed `[262144, 64] -> [8192, 64]` (**−65.01 MB** bit-exact for ≤8k context) |
| KV cache head dim | Static `128` (`128` KV input/output tensors, `fp16`) |
| Tokenizer | `PreTrainedTokenizerFast` with embedded `chat_template` + `special_tokens_map.json` |

## Usage (`transformers.js` + WebGPU)

```js
import { pipeline } from "@huggingface/transformers";

const gen = await pipeline("text-generation", "hsilvosa/feishengmt-ONNX", {
  revision: "v2.0",
  dtype: "q4f16",
  device: "webgpu",
});

const prompt = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n包公便说：“你好。”";
const out = await gen([{ role: "user", content: prompt }], {
  max_new_tokens: 500,
  do_sample: false,
});
console.log(out[0].generated_text.at(-1).content);
```

Send whole paragraphs (up to ~400 Chinese characters per window) and keep the original quotation marks. For secondary languages, replace `English` with `法语` (`French`), `葡萄牙语` (`Portuguese`), `西班牙语` (`Spanish`), `印尼语` (`Indonesian`), `日语` (`Japanese`), or `韩语` (`Korean`).

## Verification note

Verified locally and in-browser: full graph schema parity with `v1.2` (`config.json`, `generation_config.json`, `special_tokens_map.json`, 67 inputs / 65 outputs, 16 ONNX ops), `0` missing external tensor references, static KV head dim `128`, RoPE `[8192, 64]` slicing, tied `lm_head` initializers, greedy decoding via `onnxruntime 1.32.0`, and **live WebGPU end-to-end translation in `feishengmt.com`'s browser engine (`onnxruntime-web@1.31.0-dev.20260914-8d85527a0`, `en` + `es`, Glossary v2 `三个时辰 -> six hours`, 0 shader errors)**. Requires a browser with WebGPU (`shader-f16` support); unlike legacy `v1.x` (symmetric `block_size=32`), `v2.0` uses `k_quant` `block_size=128` with zero-points (`MatMulNBits` 4 inputs). Full 6-suite COMET was measured on `bf16` and GGUF rather than separately inside the browser.

## Legacy versions

Earlier `v1.x` WebGPU exports used symmetric `block_size=32` int4 quantization without RoPE cache trimming (`1,074.79 MB` weights, `0.36 MB` graph) and remain pinned as immutable Git tags:

| Tag | Status | Weights (`onnx_data`) | Export method |
|---|---|---:|---|
| [`v2.0`](https://huggingface.co/hsilvosa/feishengmt-ONNX/tree/v2.0) (`main`) | **Current** | **932.83 MB** | `q4f16`, `block_size=128`, `k_quant`, RoPE `[8192, 64]` |
| [`v1.2-glossary-v2`](https://huggingface.co/hsilvosa/feishengmt-ONNX/tree/v1.2-glossary-v2) | Legacy | 1,074.79 MB | `v1.2` weights, `q4f16`, `block_size=32` symmetric, full RoPE `[262144, 64]` |
| [`v1.2`](https://huggingface.co/hsilvosa/feishengmt-ONNX/tree/v1.2) | Legacy | 1,074.79 MB | `v1.2` weights, `q4f16`, `block_size=32` symmetric |
| [`v1.1`](https://huggingface.co/hsilvosa/feishengmt-ONNX/tree/v1.1) | Legacy | 1,074.79 MB | `v1.1` weights, `q4f16`, `block_size=32` symmetric |
| [`v1.0`](https://huggingface.co/hsilvosa/feishengmt-ONNX/tree/v1.0) | Legacy | 1,074.79 MB | `v1.0` weights, `q4f16`, `block_size=32` symmetric |

Pin a legacy tag with `revision: "v1.2-glossary-v2"` (or `"v1.2"` / `"v1.1"`).

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`.
