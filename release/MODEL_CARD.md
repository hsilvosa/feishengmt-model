---
license: apache-2.0
base_model: tencent/Hy-MT2-1.8B
base_model_relation: finetune
language:
- zh
- en
- fr
- pt
- es
- id
- ja
- ko
library_name: transformers
pipeline_tag: translation
tags:
- translation
- chinese
- english
- web-novel
- wuxia
- xianxia
- lora
- hy-mt2
---

# {{MODEL_NAME}}

Chinese-to-English translation of wuxia and xianxia fiction. The model is a fine-tune of
[tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) (LoRA, merged into the weights), trained on wuxia
text. It is built mainly for **English**; a short second stage adapted it so that it also answers in French,
Portuguese, Spanish, Indonesian, Japanese and Korean when one of them is asked for.

What it learned beyond the base model:

* The vocabulary and conventions of the genre: cultivation terms, honorifics (Senior / Junior Brother ...), recurring
  names.
* To work on paragraphs, not on short pieces. It writes the quotation marks by itself, also when the Chinese uses
  `「」` or Traditional characters, when a quote runs over several paragraphs, and when the input starts or ends in the
  middle of a quote.

Version 1.1. It is a modified version of Hy-MT2-1.8B and is not endorsed by Tencent. A quantized GGUF version (1.1 GB) is
at [{{GGUF_REPO}}](https://huggingface.co/{{GGUF_REPO}}) and a WebGPU (ONNX) version for the browser is at
[{{ONNX_REPO}}](https://huggingface.co/{{ONNX_REPO}}).

## Use it with the included pipeline

The model works best through the pipeline in the `pipeline/` folder of this repository. It cuts the text into windows of
whole paragraphs (up to 400 characters, or one paragraph when it is longer), adds the glossary entries found in each
window, checks that the answer has the same paragraphs and the same quote marks as the source, and translates again in
smaller parts when it does not.

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("{{MODEL_REPO}}")
sys.path.insert(0, f"{path}/pipeline")
from webnovel_mt.translate import hf_backend
from webnovel_mt.windows import translate_document_windows

backend = hf_backend(path)                       # needs transformers>=5.6 and torch
chinese = open("chapter.txt", encoding="utf-8").read()
print(translate_document_windows(chinese, backend))
```

Without the pipeline, use this prompt. The language name goes in Chinese or in English (`英语` or `English`).

```
将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：

<Chinese text: one or more paragraphs, up to about 400 characters>
```

## Other languages

Replace the language name in the prompt: `法语` (French), `葡萄牙语` (Portuguese), `西班牙语` (Spanish), `印尼语`
(Indonesian), `日语` (Japanese), `韩语` (Korean). The pipeline above is for English only: its checks of quote marks follow
English conventions and its glossary is English. For the other languages, send one paragraph or a short window at a time
and check the result yourself.

## Results

Version 1.1 was trained on far more data than 1.0: about 112,000 paragraph windows (29 million tokens) from about 200
novels, against 23,000 windows (7.4 million tokens) from 3 novels. It was evaluated on three sets, one run, greedy
decoding, the whole window as one prompt. feishengmt uses its glossary prompt in every run; the other models use their
own standard prompt.

- **Unseen novels**: 120 windows from 10 novels of the genre that were left out of training entirely.
- **External test**: 263 windows from a public Chinese-English web-novel test set (6 novels, not in training).
- **In-domain**: 180 windows of held-out chapters of novels that are in the training data.

| System             | Unseen novels chrF / BLEU / COMET | External test chrF / BLEU / COMET | In-domain chrF / BLEU / COMET |
| ------------------ | --------------------------------- | --------------------------------- | ----------------------------- |
| **feishengmt 1.1** | 47.7 / **19.1** / 77.3            | 51.6 / **21.8** / 80.6            | **53.3** / **22.3** / 76.6    |
| feishengmt 1.0     | 43.2 / 15.2 / 76.2                | 48.2 / 18.6 / 79.6                | 52.9 / 21.6 / 76.8            |
| Hy-MT2-1.8B (base) | 45.9 / 15.9 / 78.0                | 49.0 / 18.7 / 81.0                | 45.9 / 13.2 / 76.5            |
| Index-Translate-2B | **48.7** / 18.8 / **78.3**        | **51.8** / 21.3 / **81.2**        | 50.3 / 15.5 / **77.1**        |

- **Against version 1.0**: +1.0 COMET on unseen novels (95 % interval +0.6 to +1.5) and +0.9 on the external test
  (+0.6 to +1.4), +3.4 to +4.5 chrF, and no loss in-domain.
- **Against the base model**: higher chrF and BLEU on all three sets (+1.8 to +7.4 chrF). COMET is the same in-domain and
  0.4 to 0.8 lower on unseen novels: the fine-tune adapts names, terms and form to the genre more than it changes meaning.
- **Against Index-Translate-2B**: higher chrF and BLEU in-domain (+3.0 chrF, +6.8 BLEU), equal chrF and slightly higher
  BLEU on the external test; Index-Translate-2B has the higher COMET (0.5 to 1.1).

**Form of the output**, same windows (share of windows):

|                    | Same paragraphs as the source | Curly quotes `“ ”` in dialogue  | Chinese left in the output |
| ------------------ | ----------------------------- | ------------------------------- | -------------------------- |
| **feishengmt 1.1** | **97-99 %**                   | **98-100 %**                    | **0-0.8 %**                |
| Hy-MT2-1.8B (base) | 51-57 %                       | 98-100 %                        | 1.1-3.9 %                  |
| Index-Translate-2B | 79-93 %                       | 7-11 % (straight `"` otherwise) | 1.7-4.2 %                  |

The base model merges paragraphs (26-42 % of the windows); Index-Translate-2B splits them (6-21 %).

**Robustness to the form of the source** (in-domain, 40 windows per variant, pipeline): chrF 63.4 clean, 63.3 with
`「」` quotes, 63.0 in Traditional characters, 62.9 with both, 60.9 with a quote cut across paragraphs; the quote marks
match the reference in 100 % of the windows in every variant.

**Names with a glossary** (external test, 647 name occurrences, the glossary gives the reference's rendering of each name):
feishengmt writes the given name in 98.9 % of the cases (79.3 % without glossary), and the same way in every window of
the chapter for 220 of 225 names.

**Other languages**, 60 windows per language, no references: the answer is in the requested language in 100 % of the
windows for French, Portuguese, Spanish, Indonesian, Japanese and Korean, with the language named in Chinese and in
English (version 1.0: 97-100 % and 85-100 %). LaBSE similarity to the source is the same as version 1.0 (differences
of -0.01 to +0.01).

**Speed** (RTX 3060, GGUF Q4_K_M with llama.cpp, the same 24 windows): 1.67 s per window with one request and
0.97 s with four in parallel; Index-Translate-2B Q4_K_M: 2.02 s and 1.17 s. The GGUF file is 1.13 GB (Index-Translate-2B 1.31 GB).
The GGUF loses no quality on the external test (chrF 51.9, BLEU 22.0, against 51.6 and 21.8 in bf16).

## Training

- Base: Hy-MT2-1.8B. LoRA r=16, alpha=32, all attention and MLP projections, bf16, one RTX 3060.
- **Stage 1, English.** About 112,000 examples (29 million tokens) of Chinese paragraph windows with their English
  translation, plus 4,400 sentences. Pairs were filtered for alignment (LaBSE similarity, length ratio, consistent quote
  marks, no leftover web text). The Chinese side was perturbed at random (Traditional characters, `「」` quotes, cut
  borders) while the English side kept clean double quotes. A glossary is in the prompt during training. Learning rate
  2e-4, one epoch, 2,750 steps, 11 h 25 min.
- **Stage 2, other languages.** 1,018 examples in the six other languages (made by the model and filtered for form and
  LaBSE similarity), mixed with 1,500 English windows and 300 sentences; learning rate 1e-4, 82 steps, 15 minutes.
- The training data is not redistributed.

## Limitations

* **English is the priority.** The other languages were only taught to follow the request, and their quality is about the
  one of the base model: they were made by this model and filtered for form, not for meaning. Names and some terms come
  out wrong or stay in English. Portuguese had the fewest training examples.
* COMET (a learned measure of meaning) is 0.4 to 0.8 below the base model and 0.5 to 1.1 below Index-Translate-2B on
  novels outside the training data. The gains are in names, terms, form and n-gram agreement with the references.
* Domain: wuxia and xianxia. Modern text, technical text and literary or classical Chinese were not trained or measured,
  apart from the robustness variants above. The glossary encodes one convention (Senior/Junior); other translators use Martial Brother or
  Elder Brother.
* One run per system on 120 to 263 windows per set. Differences below about 0.3 COMET or 1 chrF point are noise.
  The non-English results have no reference translations.
* Known errors: dropped or repeated sentences in very long dialogues, characters left in Chinese when a name is rare,
  and a quote mark that is lost or added when the source has a typo in its quotes.
* A model of 1.8 billion parameters: do not use it where an error matters.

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
