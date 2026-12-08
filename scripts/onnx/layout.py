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
import math
import shutil
from pathlib import Path

import onnx

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("dtype", choices=["q4f16", "q4"])
ap.add_argument("--merged", type=Path, required=True)
ap.add_argument("--rope-max-len", type=int, default=0, help="If >0, slice cos_cache/sin_cache dim[0] to this length")
args = ap.parse_args()
src, out, dtype, merged, rope_max = args.src, args.out, args.dtype, args.merged, args.rope_max_len

(out / "onnx").mkdir(parents=True, exist_ok=True)
name = f"model_{dtype}.onnx"
m = onnx.load(str(src / "model.onnx"), load_external_data=False)
new_loc = name + "_data"
tensors = list(m.graph.initializer) + [a.t for node in m.graph.node for a in node.attribute if a.HasField("t")]


def _set_ext(tensor, kv_map):
    seen = set()
    for e in tensor.external_data:
        if e.key in kv_map:
            e.value = kv_map[e.key]
            seen.add(e.key)
    for k, v in kv_map.items():
        if k not in seen:
            entry = tensor.external_data.add()
            entry.key = k
            entry.value = v


n = 0
trimmed = []
if rope_max > 0:
    cur_off = 0
    with open(src / "model.onnx.data", "rb") as sf, open(out / "onnx" / new_loc, "wb") as df:
        for t in tensors:
            ext = {e.key: e.value for e in t.external_data}
            if t.data_location == onnx.TensorProto.EXTERNAL or "location" in ext:
                off = int(ext.get("offset", 0))
                length = (
                    int(ext["length"])
                    if "length" in ext
                    else int(onnx.helper.tensor_dtype_to_np_dtype(t.data_type).itemsize * math.prod(t.dims))
                )
                sf.seek(off)
                raw = sf.read(length)
                assert len(raw) == length, f"Short read for {t.name}: {len(raw)} != {length}"
                if ("cos_cache" in t.name or "sin_cache" in t.name) and len(t.dims) == 2 and t.dims[0] > rope_max:
                    row_bytes = length // t.dims[0]
                    assert length == t.dims[0] * row_bytes
                    orig_rows = t.dims[0]
                    raw = raw[: rope_max * row_bytes]
                    t.dims[0] = rope_max
                    trimmed.append((t.name, orig_rows, rope_max, length - len(raw)))
                df.write(raw)
                _set_ext(t, {"location": new_loc, "offset": str(cur_off), "length": str(len(raw))})
                cur_off += len(raw)
                n += 1
            elif ("cos_cache" in t.name or "sin_cache" in t.name) and len(t.dims) == 2 and t.dims[0] > rope_max and t.raw_data:
                row_bytes = len(t.raw_data) // t.dims[0]
                orig_rows = t.dims[0]
                t.raw_data = t.raw_data[: rope_max * row_bytes]
                t.dims[0] = rope_max
                trimmed.append((t.name, orig_rows, rope_max, 0))
    assert (out / "onnx" / new_loc).stat().st_size == cur_off
else:
    for t in tensors:
        for e in t.external_data:
            if e.key == "location":
                e.value = new_loc
                n += 1
    shutil.copy(src / "model.onnx.data", out / "onnx" / new_loc)

for vi in list(m.graph.input) + list(m.graph.output):
    if vi.name.startswith(("past_key_values", "present")):
        d = vi.type.tensor_type.shape.dim[3]
        d.ClearField("dim_param")
        d.dim_value = 128
onnx.save(m, str(out / "onnx" / name))
print("rewrote", n, "tensor locations;", len(m.graph.input), "graph inputs; trimmed:", trimmed)

cfg = json.loads((merged / "config.json").read_text(encoding="utf-8"))
cfg["vocab_size"] = cfg.get("vocab_size", cfg["org_vocab_size"])
js = {"use_external_data_format": {name: 1}}
if dtype == "q4f16":
    js["kv_cache_dtype"] = {"q4f16": "float16"}
cfg["transformers.js_config"] = js
(out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
for f in ["generation_config.json", "tokenizer.json", "special_tokens_map.json"]:
    if (merged / f).exists():
        shutil.copy(merged / f, out / f)
tc = json.loads((merged / "tokenizer_config.json").read_text(encoding="utf-8"))
tc["chat_template"] = (merged / "chat_template.jinja").read_text(encoding="utf-8")
(out / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok:", out)
