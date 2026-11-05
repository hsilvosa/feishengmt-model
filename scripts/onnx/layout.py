"""Lay out an ONNX Runtime GenAI builder export for transformers.js.

Usage: python scripts/onnx/layout.py <builder_output_dir> <model_repo_dir> <dtype> --merged <merged_hf_model_dir>

  builder_output_dir  directory with model.onnx + model.onnx.data from onnxruntime_genai.models.builder
  model_repo_dir      output: onnx/model_<dtype>.onnx(+_data), config.json, tokenizer files (the folder to upload)
  dtype               q4f16 (int4 weights, fp16 activations; the WebGPU build) or q4
  --merged            the merged Hugging Face checkpoint (source of config, tokenizer and chat template)

Three details transformers.js needs and the builder does not give:
  1. the weights file must be called model_<dtype>.onnx_data, and the graph must point to that name;
  2. the KV-cache head dimension must be static (128), otherwise the first forward pass fails with
     "past_key dimension 3 ... got 0";
  3. the chat template must live inside tokenizer_config.json.
"""
import argparse
import json
import shutil
from pathlib import Path

import onnx

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("dtype", choices=["q4f16", "q4"])
ap.add_argument("--merged", type=Path, required=True)
args = ap.parse_args()
src, out, dtype, merged = args.src, args.out, args.dtype, args.merged

(out / "onnx").mkdir(parents=True, exist_ok=True)
name = f"model_{dtype}.onnx"
m = onnx.load(str(src / "model.onnx"), load_external_data=False)
new_loc = name + "_data"
n = 0
for t in list(m.graph.initializer) + [a.t for node in m.graph.node for a in node.attribute if a.HasField("t")]:
    for e in t.external_data:
        if e.key == "location":
            e.value = new_loc
            n += 1
for vi in list(m.graph.input) + list(m.graph.output):
    if vi.name.startswith(("past_key_values", "present")):
        d = vi.type.tensor_type.shape.dim[3]
        d.ClearField("dim_param")
        d.dim_value = 128
onnx.save(m, str(out / "onnx" / name))
shutil.copy(src / "model.onnx.data", out / "onnx" / new_loc)
print("rewrote", n, "tensor locations;", len(m.graph.input), "graph inputs")

cfg = json.loads((merged / "config.json").read_text(encoding="utf-8"))
cfg["vocab_size"] = cfg.get("vocab_size", cfg["org_vocab_size"])
js = {"use_external_data_format": {name: 1}}
if dtype == "q4f16":
    js["kv_cache_dtype"] = {"q4f16": "float16"}
cfg["transformers.js_config"] = js
(out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
for f in ["generation_config.json", "tokenizer.json", "special_tokens_map.json"]:
    shutil.copy(merged / f, out / f)
tc = json.loads((merged / "tokenizer_config.json").read_text(encoding="utf-8"))
tc["chat_template"] = (merged / "chat_template.jinja").read_text(encoding="utf-8")
(out / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok:", out)
