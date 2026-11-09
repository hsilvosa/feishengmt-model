---
license: apache-2.0
base_model: {{MODEL_REPO}}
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
library_name: gguf
pipeline_tag: translation
tags:
- translation
- chinese
- english
- web-novel
- wuxia
- gguf
- llama.cpp
- hy-mt2
---

# {{GGUF_NAME}}

GGUF **Q4_K_M** (1.1 GB) of [{{MODEL_REPO}}](https://huggingface.co/{{MODEL_REPO}}), a fine-tune of
[tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) for Chinese-to-English translation of wuxia and xianxia
fiction, mainly English and adapted to answer also in French, Portuguese, Spanish, Indonesian, Japanese and Korean.
Version 1.0; not endorsed by Tencent. Read the main model card for the training, the evaluation and the limits.

## Quality

Quantization changes the scores little. Held-out windows of one set of chapters (set 2 of the main card), 40 windows per
variant (28 for the split quote), pipeline in windows mode, greedy decoding, one run:

| Variant of the source | bf16 (merged checkpoint, 3.6 GB) chrF | **GGUF Q4_K_M (this file)** chrF | Quote marks as the reference, bf16 / GGUF |
|---|---|---|---|
| Clean | 47.9 | 47.6 | 97.5 % / 95 % |
| Corner quotes `「」` | 48.1 | 47.7 | 95 % / 95 % |
| Quote cut across paragraphs | 48.3 | 47.1 | 96 % / 93 % |
| Traditional characters | 47.1 | 47.0 | 97.5 % / 95 % |
| Traditional and `「」` | 47.1 | 47.0 | 95 % / 95 % |

The loss is 0.1 to 1.2 chrF, on the order of the noise of one run. The other languages were not measured on the GGUF.

## Use it

The `pipeline/` folder contains the glossary and the translation CLI. It cuts the text into windows of paragraphs and
checks the answer, so use it for English.

```bash
huggingface-cli download {{GGUF_REPO}} --local-dir feishengmt
llama-server -m feishengmt/{{GGUF_FILE}} -c 8192 -np 4 --jinja --port 8080

# in another terminal
cd feishengmt/pipeline
python -m webnovel_mt.translate chapter_zh.txt -o chapter_en.txt --url http://127.0.0.1:8080
```

`-np 4` with `-c 8192` gives each of the four parallel slots 2,048 tokens of context: enough for a window of up to 400
characters, the glossary lines and the answer. Tested with `llama-server` only (build 10615); other runtimes such as
Ollama or LM Studio were not tested. With a plain chat interface use the prompt of the main model card, where the way to
ask for another language is also described.

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`. This is a modified, quantized version of the original
model.
