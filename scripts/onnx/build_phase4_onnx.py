"""Phase 4 Step 4: Build & verify 4 WebGPU (q4f16) ONNX exports using onnxruntime_genai.models.builder + layout.py --rope-max-len 8192.

Outputs in work/v2/export/onnx/:
  - v22_18b_onnx_bs32       (bit-exact RoPE-8k, block_size=32)
  - v22_18b_onnx_bs128_kq   (RoPE-8k, block_size=128, algo_config=k_quant)
  - v2_mini_onnx_bs32       (24L/I=4608 RoPE-8k, block_size=32)
  - v2_mini_onnx_bs128_kq   (24L/I=4608 RoPE-8k, block_size=128, algo_config=k_quant)
Writes structural validation report to results/phase4_onnx_report.json.
"""
import json
import pathlib
import subprocess
import sys
import time

import onnx

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPORT = ROOT / "work" / "v2" / "export"
ONNX_ROOT = EXPORT / "onnx"
LAYOUT_PY = ROOT / "scripts" / "onnx" / "layout.py"
VENV_PY = ROOT / "work" / "v2" / ".venv_tr" / "Scripts" / "python.exe"
REPORT_P = ROOT / "results" / "phase4_onnx_report.json"

SPECS = [
    ("v22_18b_onnx_bs32", EXPORT / "v22_18b_hf", EXPORT / "v22_18b_hf_gguf", []),
    ("v22_18b_onnx_bs128_kq", EXPORT / "v22_18b_hf", EXPORT / "v22_18b_hf_gguf", ["--extra_options", "block_size=128", "algo_config=k_quant"]),
    ("v2_mini_onnx_bs32", EXPORT / "v2_mini_hf", EXPORT / "v2_mini_hf_gguf", []),
    ("v2_mini_onnx_bs128_kq", EXPORT / "v2_mini_hf", EXPORT / "v2_mini_hf_gguf", ["--extra_options", "block_size=128", "algo_config=k_quant"]),
]


def validate_export(out_dir: pathlib.Path) -> dict:
    onnx_p = out_dir / "onnx" / "model_q4f16.onnx"
    data_p = out_dir / "onnx" / "model_q4f16.onnx_data"
    assert onnx_p.exists(), f"Missing {onnx_p}"
    assert data_p.exists(), f"Missing {data_p}"
    data_size = data_p.stat().st_size

    m = onnx.load(str(onnx_p), load_external_data=False)
    kv_dims_ok = True
    kv_count = 0
    for vi in list(m.graph.input) + list(m.graph.output):
        if vi.name.startswith(("past_key_values", "present")):
            kv_count += 1
            d = vi.type.tensor_type.shape.dim[3]
            if d.HasField("dim_param") or d.dim_value != 128:
                kv_dims_ok = False
                raise AssertionError(f"Bad KV dim in {vi.name}: dim_value={d.dim_value} dim_param={d.dim_param!r}")

    rope_shapes = {}
    ext_count = 0
    tensors = list(m.graph.initializer) + [a.t for node in m.graph.node for a in node.attribute if a.HasField("t")]
    for t in tensors:
        ext = {e.key: e.value for e in t.external_data}
        if t.data_location == onnx.TensorProto.EXTERNAL or "location" in ext:
            ext_count += 1
            assert ext.get("location") == "model_q4f16.onnx_data", f"Bad external location in {t.name}: {ext}"
            off = int(ext.get("offset", 0))
            length = int(ext["length"])
            assert 0 <= off and off + length <= data_size, f"Out-of-bounds offset in {t.name}: {off}+{length} > {data_size}"
        if "cos_cache" in t.name or "sin_cache" in t.name:
            rope_shapes[t.name] = list(t.dims)
            assert list(t.dims) == [8192, 64], f"Unexpected RoPE shape for {t.name}: {list(t.dims)}"
    assert len(rope_shapes) >= 2, f"Expected cos_cache/sin_cache in {out_dir}, got {rope_shapes}"

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    tjs = cfg.get("transformers.js_config", {})
    assert tjs.get("use_external_data_format") == {"model_q4f16.onnx": 1}, f"Bad tjs_config: {tjs}"
    assert tjs.get("kv_cache_dtype") == {"q4f16": "float16"}, f"Bad kv_cache_dtype: {tjs}"

    tc = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert tc.get("tokenizer_class") == "PreTrainedTokenizerFast", f"Unexpected tokenizer_class in {out_dir}: {tc.get('tokenizer_class')}"
    assert tc.get("chat_template"), f"Missing chat_template in {out_dir / 'tokenizer_config.json'}"
    for fn in ("generation_config.json", "tokenizer.json", "special_tokens_map.json"):
        assert (out_dir / fn).exists(), f"Missing {fn} in {out_dir}"

    return {
        "onnx_graph_mb": round(onnx_p.stat().st_size / 1e6, 2),
        "weights_mb": round(data_size / 1e6, 2),
        "weights_mib": round(data_size / (1024 * 1024), 2),
        "total_mb": round((onnx_p.stat().st_size + data_size) / 1e6, 2),
        "kv_tensors": kv_count,
        "kv_dim3_static_128": kv_dims_ok,
        "ext_tensors": ext_count,
        "rope_shapes": rope_shapes,
        "tokenizer_class": tc.get("tokenizer_class"),
    }


def main():
    t0 = time.time()
    ONNX_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_P.parent.mkdir(parents=True, exist_ok=True)

    report = {"variants": {}}
    for name, hf_dir, merged_dir, extra_flags in SPECS:
        out_dir = ONNX_ROOT / name
        builder_dir = ONNX_ROOT / f"{name}.builder"
        data_p = out_dir / "onnx" / "model_q4f16.onnx_data"

        if not (data_p.exists() and (out_dir / "tokenizer_config.json").exists() and (out_dir / "special_tokens_map.json").exists()):
            t_v = time.time()
            if not (builder_dir / "model.onnx").exists():
                cmd_b = [
                    str(VENV_PY), "-m", "onnxruntime_genai.models.builder",
                    "-i", str(hf_dir),
                    "-o", str(builder_dir),
                    "-p", "int4",
                    "-e", "webgpu",
                    *extra_flags,
                ]
                print(f"[ONNX-Build] {name}: {' '.join(cmd_b)}", flush=True)
                subprocess.run(cmd_b, check=True)
            else:
                print(f"[ONNX-Build] Reusing cached builder output {builder_dir}", flush=True)

            cmd_l = [
                str(VENV_PY), str(LAYOUT_PY),
                str(builder_dir), str(out_dir), "q4f16",
                "--merged", str(merged_dir),
                "--rope-max-len", "8192",
            ]
            print(f"[ONNX-Layout] {name}: {' '.join(cmd_l)}", flush=True)
            subprocess.run(cmd_l, check=True)
            secs = round(time.time() - t_v, 1)
        else:
            print(f"[ONNX-Skip] Reusing existing {out_dir}", flush=True)
            secs = 0.0

        chk = validate_export(out_dir)
        chk["build_secs"] = secs
        if builder_dir.exists() and (builder_dir / "model.onnx.data").exists():
            raw_mb = round((builder_dir / "model.onnx.data").stat().st_size / 1e6, 2)
            chk["pre_rope_trim_weights_mb"] = raw_mb
            chk["rope_saved_mb"] = round(raw_mb - chk["weights_mb"], 2)
        report["variants"][name] = chk
        print(f"[ONNX-OK] {name}: weights={chk['weights_mb']} MB | rope={list(chk['rope_shapes'].values())[0]} | kv={chk['kv_tensors']}", flush=True)

    report["total_secs"] = round(time.time() - t0, 1)
    REPORT_P.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Wrote {REPORT_P}", flush=True)


if __name__ == "__main__":
    main()
