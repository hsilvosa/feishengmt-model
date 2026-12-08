---
license: apache-2.0
base_model: hsilvosa/feishengmt-v2-1.2B
base_model_relation: quantized
language:
- zh
- en
- ja
- ko
- fr
- pt
- es
- id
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
- pruned
- distilled
- wuxia
- xianxia
- feishengmt
---

# feishengmt-v2-1.2B-ONNX

Ultra-light WebGPU ONNX export (`q4f16`: int4 weights, fp16 activations, **`614.61 MB` weights — −42.8% smaller than v1.2's `1,074.79 MB`**) of [hsilvosa/feishengmt-v2-1.2B](https://huggingface.co/hsilvosa/feishengmt-v2-1.2B) (`24L / I=4608`), built for fast browser-tab translation with [transformers.js](https://github.com/huggingface/transformers.js).

Modified, pruned, and quantized from [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B); not endorsed by Tencent. Best suited for **Chinese→English** on laptops, integrated GPUs, or bandwidth-constrained devices. For maximum quality or European secondary languages (`fr`, `es`, `pt`, `id`), use the flagship 1.8B export at [hsilvosa/feishengmt-ONNX](https://huggingface.co/hsilvosa/feishengmt-ONNX) (`932.83 MB`).

## Export details

| Property | Value |
|---|---|
| Builder | `onnxruntime_genai.models.builder` (`-p int4 -e webgpu`) |
| Quantization | `block_size=128`, `algo_config=k_quant` (`q4f16`) |
| Weights (`onnx/model_q4f16.onnx_data`) | **614.61 MB** (`586.14 MiB`, down from `679.63 MB` before RoPE trim) |
| Graph (`onnx/model_q4f16.onnx`) | `0.29 MB` (`390` external tensors, `0` missing references) |
| RoPE cache tables (`cos_cache`, `sin_cache`) | Trimmed `[262144, 64] -> [8192, 64]` (**−65.02 MB** bit-exact for ≤8k context) |
| KV cache head dim | Static `128` (`96` KV input/output tensors, `fp16`) |
| Tokenizer | `PreTrainedTokenizerFast` with embedded `chat_template` |

## Usage (`transformers.js` + WebGPU)

```js
import { pipeline } from "@huggingface/transformers";

const gen = await pipeline("text-generation", "hsilvosa/feishengmt-v2-1.2B-ONNX", {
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

## Verification note

Verified locally: full graph structure (`51` inputs / `49` outputs, same 16 ONNX ops as `hsilvosa/feishengmt-ONNX`), external tensor offsets (`0` missing references), static KV-cache head dim (`128`), RoPE `[8192, 64]` slicing, tied `lm_head` initializers, `transformers.js` config/tokenizer fields, and live greedy decoding via `onnxruntime 1.32.0`. Requires a WebGPU-capable browser (`shader-f16` support); uses `k_quant` `block_size=128` (`MatMulNBits` 4 inputs with zero-points), so live WebGPU throughput/COMET should be smoke-tested in your target `onnxruntime-web` build before pinning to production.

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`.
