"""SUPERSEDED. Quantize the fp32 `optimum` export (export_optimum.py) to 4-bit MatMulNBits and an fp16 variant.

Usage: python quant_optimum.py <merged_model_dir> <output_model_dir> [block_size]
Reads $WEBNOVEL_WORK/onnx/onnx_fp32. Writes model_q4.onnx and model_q4f16.onnx (+ _data) and the companion files.
See scripts/onnx/build_onnx.sh for the path that is used.
"""
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from onnxruntime.transformers.float16 import convert_float_to_float16

from webnovel_mt import config

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
BLOCK = int(sys.argv[3]) if len(sys.argv) > 3 else 32
(OUT / "onnx").mkdir(parents=True, exist_ok=True)

t = time.time()
model = onnx.load(str(config.WORK / "onnx" / "onnx_fp32" / "model.onnx"))  # loads external data
print("loaded", round(time.time() - t), "s", flush=True)
cfg = DefaultWeightOnlyQuantConfig(block_size=BLOCK, is_symmetric=True, accuracy_level=4, bits=4)
quant = MatMulNBitsQuantizer(model, algo_config=cfg)
quant.process()
print("quantized", round(time.time() - t), "s", flush=True)
q4 = quant.model.model


def save(m, name):
    for f in (OUT / "onnx").glob(name + "*"):
        f.unlink()
    onnx.save_model(m, str(OUT / "onnx" / name), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=name + "_data", size_threshold=1024)
    print("saved", name, round(sum(f.stat().st_size for f in (OUT / "onnx").glob(name + "*")) / 1e6), "MB", flush=True)


fp16 = convert_float_to_float16(copy.deepcopy(q4), keep_io_types=False, disable_shape_infer=True)
save(fp16, "model_q4f16.onnx")
save(q4, "model_q4.onnx")

cfgj = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
cfgj["vocab_size"] = cfgj.get("vocab_size", cfgj["org_vocab_size"])
cfgj["transformers.js_config"] = {"use_external_data_format": {"model_q4.onnx": 1, "model_q4f16.onnx": 1},
                                  "kv_cache_dtype": {"q4f16": "float16"}}
(OUT / "config.json").write_text(json.dumps(cfgj, indent=2, ensure_ascii=False), encoding="utf-8")
for name in ["generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]:
    shutil.copy(SRC / name, OUT / name)
print("all done", round(time.time() - t), "s")
