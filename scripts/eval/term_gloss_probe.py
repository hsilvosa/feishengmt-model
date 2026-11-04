"""Does Hy-MT2's native terminology prompt fix honorifics without retraining?
Compares plain prompt vs glossary prompt on the term test items (term_eval.json), for base and ft_s20k."""
import json
import re

import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from webnovel_mt import config  # noqa: E402

repo = "tencent/Hy-MT2-1.8B"
d = json.load(open(f"{config.WORK.as_posix()}/term_eval.json", encoding="utf-8"))
items = d["items"]
GLOSS = {"前辈": "Senior", "晚辈": "Junior", "道友": "Fellow Daoist", "魔道": "demonic path", "蛊师": "Gu Master",
         "蛊仙": "Gu Immortal", "师兄": "Senior Brother", "师弟": "Junior Brother", "师姐": "Senior Sister",
         "师妹": "Junior Sister", "贤侄": "Junior"}
CANON = {"前辈": r"[Ss]enior", "晚辈": r"[Jj]unior", "道友": r"Fellow Daoist", "魔道": r"[Dd]emonic", "蛊师": r"Gu Master",
         "蛊仙": r"Gu Immortal", "师兄": r"Senior Brother", "师弟": r"Junior Brother", "师姐": r"Senior Sister",
         "贤侄": r"Junior"}
PLAIN = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
tok.padding_side = "left"


def prompt(src):
    ents = [f"{k} 翻译成 {v}" for k, v in GLOSS.items() if k in src]
    if not ents:
        return PLAIN.format(src=src)
    return "参考下面的翻译：\n" + "\n".join(ents) + "\n" + PLAIN.format(src=src)


def translate(model, srcs, use_gloss):
    out = {}
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    for b in range(0, len(order), 16):
        idx = order[b:b + 16]
        ps = [tok.apply_chat_template([{"role": "user", "content": prompt(srcs[i]) if use_gloss else PLAIN.format(src=srcs[i])}],
                                      add_generation_prompt=True, tokenize=False) for i in idx]
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=200, do_sample=False)
        for i, o in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            out[i] = tok.decode(o, skip_special_tokens=True).strip()
    return [out[i] for i in range(len(srcs))]


res = {}
for name, adapter in [("base", None), ("20k", "ft_s20k")]:
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()
    if adapter:
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()
    for g in (False, True):
        res[f"{name}|{'gloss' if g else 'plain'}"] = translate(m, [i["zh"] for i in items], g)
        print(name, g, "done", flush=True)
    del m
    torch.cuda.empty_cache()

rows = {}
for t, pat in CANON.items():
    idx = [k for k, i in enumerate(items) if i["term"] == t]
    if idx:
        rows[t] = {"n": len(idx), **{k: round(100 * sum(bool(re.search(pat, v[j])) for j in idx) / len(idx)) for k, v in res.items()}}
chrf = {k: round(sacrebleu.corpus_chrf(v, [[i["en"] for i in items]]).score, 1) for k, v in res.items()}
print(json.dumps({"canonical-rendering hit rate (%)": rows, "chrF on these items": chrf}, ensure_ascii=False, indent=1))
json.dump({"hyp": res, "rows": rows, "chrf": chrf}, open(f"{config.WORK.as_posix()}/term_gloss.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
