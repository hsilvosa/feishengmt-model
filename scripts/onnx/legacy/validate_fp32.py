"""SUPERSEDED (validates export_optimum.py). Greedy decode with torch and with the fp32 ONNX export must be identical.

Needs the transformers 4.x environment of export_optimum.py and its outputs in $WEBNOVEL_WORK/onnx.
"""
import time

import optimum.exporters.tasks as tasks
import torch
from optimum.exporters.onnx import model_configs  # noqa: F401  (registers configs)
from optimum.exporters.onnx.model_configs import COMMON_TEXT_GENERATION_TASKS
from optimum.onnxruntime import ORTModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer

from webnovel_mt import config

tasks.TasksManager._SUPPORTED_MODEL_TYPE["hunyuan_v1_dense"] = {
    "onnx": {t: tasks.TasksManager._SUPPORTED_MODEL_TYPE["qwen3"]["onnx"][t] for t in COMMON_TEXT_GENERATION_TASKS}
}
P = config.WORK / "onnx"
tok = AutoTokenizer.from_pretrained(str(P / "hf_patched"))
PROMPTS = [
    "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n老者笑道：“你这孩子好生奇怪，为何半夜里在此？”",
    "参考下面的翻译：\n师兄 翻译成 Senior Brother\n将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n师兄，请随我来。",
]

t = time.time()
ref = AutoModelForCausalLM.from_pretrained(str(P / "hf_patched"), dtype=torch.float32).eval()
print("torch loaded", round(time.time() - t), "s")
ort = ORTModelForCausalLM.from_pretrained(str(P / "onnx_fp32"), use_cache=True, use_io_binding=False)
print("ort loaded")

for pr in PROMPTS:
    text = tok.apply_chat_template([{"role": "user", "content": pr}], add_generation_prompt=True, tokenize=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False)
    with torch.no_grad():
        a = ref.generate(**enc, max_new_tokens=48, do_sample=False, repetition_penalty=1.0)
        b = ort.generate(**enc, max_new_tokens=48, do_sample=False, repetition_penalty=1.0)
    ta = tok.decode(a[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tb = tok.decode(b[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print("TORCH:", ta)
    print("ONNX :", tb)
    print("IDENTICAL:", ta == tb)
