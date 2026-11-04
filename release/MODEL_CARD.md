---
license: apache-2.0
base_model: tencent/Hy-MT2-1.8B
base_model_relation: finetune
language:
- zh
- en
library_name: transformers
pipeline_tag: translation
tags:
- translation
- chinese
- english
- web-novel
- xianxia
- wuxia
- lora
- hy-mt2
---

# {{MODEL_NAME}}

Chinese-to-English translation of web novels (xianxia / wuxia), fine-tuned from
[tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) with LoRA (merged into the weights). It learns the
vocabulary and conventions of the genre: cultivation terms, honorifics (Senior / Junior Brother ...), recurring names.

This is a **v0.1 preview** with a small evaluation. It is a modified version of Hy-MT2-1.8B and is not endorsed by
Tencent. A quantized GGUF version (1.1 GB) is available at [{{GGUF_REPO}}](https://huggingface.co/{{GGUF_REPO}}).

## Use it with the included pipeline

The model works best through the pipeline in the `pipeline/` folder of this repository. The raw model does not write
quotation marks or final punctuation, and it follows the glossary conventions only when the glossary entries are in the
prompt. The pipeline splits text at quotation marks and sentence ends, adds the glossary entries found in each piece, and
rebuilds the text with quotes and punctuation.

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("{{MODEL_REPO}}")
sys.path.insert(0, f"{path}/pipeline")
from webnovel_mt.translate import hf_backend, translate_document

backend = hf_backend(path)                       # needs transformers>=5.6 and torch
chinese = open("chapter.txt", encoding="utf-8").read()
print(translate_document(chinese, backend))
```

Without the pipeline, use the prompt below. Glossary lines are optional; add them for the terms found in the text.

```
参考下面的翻译：
师弟 翻译成 Junior Brother
储物袋 翻译成 bag of holding
将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：

<Chinese text, at most ~250 characters>
```

Keep inputs short (a sentence or a paragraph of up to about 250 characters). Translating a whole chapter in one
generation is not reliable (repetition loops in 2 of 4 test chapters).

## Results

Held-out sample of 150 sentences and 20 paragraphs, greedy decoding, one run. Full tables, confidence intervals and
caveats are in [RESULTS.md](RESULTS.md); raw metrics are in `results/metrics.json`.

| System | Sentences BLEU / chrF / COMET | Paragraphs BLEU / chrF / COMET |
|---|---|---|
| Hy-MT2-1.8B, zero-shot | 10.5 / 38.6 / 72.4 | 8.9 / 43.4 / 74.9 |
| **This model + glossary prompt** | **22.9 / 47.9 / 75.8** | **16.1 / 47.1 / 75.5** |
| This model, plain prompt | 21.5 / 46.4 / 75.1 | 15.7 / 47.0 / 75.5 |

* Honorific and term renderings that follow the glossary convention: 97% with the glossary in the prompt, 78% without
  (119 checked segments; the honorific counts per term are 1-13).
* Four held-out chapters through the pipeline: BLEU 31.8, chrF 65.7 (single pass: 19.6 / 55.9).
* BLEU is depressed by the references, which follow their own conventions.

## Training

* Base: Hy-MT2-1.8B. LoRA r=16, alpha=32, all attention and MLP projections, learning rate 2e-4, one epoch, bf16, one
  RTX 3060 (55 minutes).
* Data: 20,000 sentence-level segments, 268 extra segments containing honorific terms, and 3,000 paragraph-level
  segments (100-400 characters) from a Chinese-English web-novel corpus. Examples sharing text with
  the evaluation sample were removed. The corpus is not redistributed.
* The glossary (76 entries: honorifics, cultivation vocabulary, recurring names) is in the prompt during training, only
  for entries that the reference translation respects. School-relative terms (师兄, 师弟, 师姐, 师妹, 师叔) in the
  references were rewritten to the Senior/Junior convention.

## Limitations

* In-domain only. The evaluation uses random held-out segments of the same corpus; generalization to unseen novels was
  not measured. The glossary encodes one convention (Senior/Junior); other translators use Martial Brother or Elder
  Brother.
* Small evaluation (170 segments, 4 chapters, one run). Differences below about 1 chrF point are noise.
* Known errors: omitted honorifics in short fragments, occasional literal renderings of titles, invented words for rare
  terms, and unit conversions for `时辰` only through the glossary rule.
* Only Chinese to English.

## License and attribution

Apache-2.0. Based on Hy-MT2 by Tencent (Apache-2.0); see `NOTICE`. Files were modified (fine-tuning, weight merge).

```bibtex
@misc{zheng2026hymt2,
  title={Hy-MT2: A Family of Fast, Efficient and Powerful Multilingual Translation Models in the Wild},
  author={Mao Zheng and Zheng Li and Tao Chen and Bo Lv and Mingrui Sun and Mingyang Song and Jinlong Song and Hong Huang and Decheng Wu and Hai Wang and Yifan Song and Yanfeng Chen and Guanwei Zhang},
  year={2026},
  eprint={2605.22064},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```
