---
license: apache-2.0
base_model: {{MODEL_REPO}}
base_model_relation: quantized
language:
- zh
- en
library_name: gguf
pipeline_tag: translation
tags:
- translation
- chinese
- english
- web-novel
- gguf
- llama.cpp
- hy-mt2
---

# {{GGUF_NAME}}

GGUF **Q4_K_M** (1.1 GB) of [{{MODEL_REPO}}](https://huggingface.co/{{MODEL_REPO}}), a LoRA fine-tune of
[tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) for Chinese-to-English web-novel translation. v0.1
preview; not endorsed by Tencent. Read the main model card for training data, evaluation and limitations.

## Quality and cost

Quantization changes the scores very little on the held-out sample (150 sentences, 20 paragraphs, one run, glossary
prompt):

| Version | Size | Sentences BLEU / chrF / COMET | Paragraphs BLEU / chrF / COMET |
|---|---|---|---|
| bf16 (merged checkpoint) | 3.6 GB | 22.9 / 47.9 / 75.8 | 16.1 / 47.1 / 75.5 |
| **GGUF Q4_K_M (this file)** | **1.1 GB** | 22.1 / 47.0 / 75.5 | 15.2 / 46.9 / 75.9 |

The Q4_K_M difference is within the noise of the sample. Time and memory for a ~3,200-character chapter, measured with
llama.cpp (Vulkan) on a Ryzen 7 5700X and an RTX 3060:

| Setup | Time per chapter | Memory |
|---|---|---|
| GPU, 4 parallel requests | 12.7 s | 1.9 GB VRAM extra, 2.7 GB RAM |
| GPU, 1 request | 20.2 s | 1.7 GB VRAM extra, 2.2 GB RAM |
| CPU only, 8 threads | 57-102 s | 1.7-2.0 GB RAM |

## Use it

The `pipeline/` folder contains the glossary and the translation CLI. The raw model writes no quotation marks or final
punctuation and follows the glossary only when the entries are in the prompt, so use the pipeline.

```bash
huggingface-cli download {{GGUF_REPO}} --local-dir feishengmt
llama-server -m feishengmt/{{GGUF_FILE}} -c 8192 -np 4 --jinja --port 8080

# in another terminal
cd feishengmt/pipeline
python -m webnovel_mt.translate chapter_zh.txt -o chapter_en.txt --url http://127.0.0.1:8080
```

`-np 4` with `-c 8192` gives each of the four parallel slots 2,048 tokens of context, enough for one 250-character
piece plus the glossary lines. Tested with `llama-server` only (build 10615); other runtimes such as Ollama or LM Studio
were not tested. With a plain chat interface, use the prompt format given in the main model card.

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`. This is a modified, quantized version of the original
model.
