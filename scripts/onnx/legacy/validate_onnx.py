"""SUPERSEDED (validates the optimum path). Greedy decode with raw onnxruntime (CPU) against the torch reference.

Usage: python validate_onnx.py <model.onnx> [fp16]    ("fp16" for a KV cache in half precision, i.e. the q4f16 graph)
"""
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from webnovel_mt import config

P = config.WORK / "onnx" / "hf_patched"
tok = AutoTokenizer.from_pretrained(str(P))
PROMPTS = [
    "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n老者笑道：“你这孩子好生奇怪，为何半夜里在此？”",
    "参考下面的翻译：\n师兄 翻译成 Senior Brother\n将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n师兄，请随我来。",
]


def ort_generate(sess, ids, n_new=48, kv_dtype=np.float32, eos=120020):
    names = [i.name for i in sess.get_inputs()]
    layers = sum(1 for n in names if n.endswith(".key"))
    past = {f"past_key_values.{l}.{kv}": np.zeros((1, 4, 0, 128), kv_dtype) for l in range(layers) for kv in ("key", "value")}
    cur = np.array([ids], dtype=np.int64)
    out_ids, total = [], 0
    for _ in range(n_new):
        total += cur.shape[1]
        feed = {"input_ids": cur, "attention_mask": np.ones((1, total), np.int64),
                "position_ids": np.arange(total - cur.shape[1], total, dtype=np.int64)[None]}
        feed.update(past)
        outs = sess.run(None, feed)
        nxt = int(outs[0][0, -1].astype(np.float32).argmax())
        if nxt == eos:
            break
        out_ids.append(nxt)
        names_out = [o.name for o in sess.get_outputs()][1:]
        past = {n.replace("present", "past_key_values"): v for n, v in zip(names_out, outs[1:])}
        cur = np.array([[nxt]], dtype=np.int64)
    return out_ids


if __name__ == "__main__":
    model_path = sys.argv[1]
    kv = np.float16 if len(sys.argv) > 2 and sys.argv[2] == "fp16" else np.float32
    ref = AutoModelForCausalLM.from_pretrained(str(P), dtype=torch.float32).eval()
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    for pr in PROMPTS:
        text = tok.apply_chat_template([{"role": "user", "content": pr}], add_generation_prompt=True, tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            a = ref.generate(torch.tensor([ids]), max_new_tokens=48, do_sample=False, repetition_penalty=1.0)
        ta = tok.decode(a[0, len(ids):], skip_special_tokens=True)
        t = time.time()
        tb = tok.decode(ort_generate(sess, ids, kv_dtype=kv), skip_special_tokens=True)
        print("TORCH:", ta)
        print("ONNX :", tb, f"({time.time() - t:.1f}s)")
        print("IDENTICAL:", ta == tb)
