"""SUPERSEDED. Export the merged model to fp32 ONNX with `optimum` (transformers 4.x environment).

It works and matches torch exactly in fp32 (see validate_fp32.py), but the unfused graph is about six times slower in
the browser than the ONNX Runtime GenAI build (scripts/onnx/build_onnx.sh). Kept as the record of the first attempt and
as an fp32 reference for validation.

Usage: python export_optimum.py <merged_model_dir>
Output: $WEBNOVEL_WORK/onnx/hf_patched (config rewritten for transformers 4.x) and $WEBNOVEL_WORK/onnx/onnx_fp32
"""
import json
import os
import sys
from pathlib import Path

from webnovel_mt import config

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else None
WORK = config.WORK / "onnx"
PATCHED = WORK / "hf_patched"
FP32 = WORK / "onnx_fp32"


def patch_config():
    PATCHED.mkdir(parents=True, exist_ok=True)
    for f in SRC.iterdir():
        if f.is_file() and f.name != "config.json" and f.suffix != ".md":
            dst = PATCHED / f.name
            if not dst.exists():
                os.link(f, dst)  # same volume: no 3.6 GB copy
    cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    rp = cfg.pop("rope_parameters")
    cfg["rope_theta"] = rp.pop("rope_theta")
    rp.pop("rope_type", None)
    cfg["rope_scaling"] = rp  # transformers 4.x name; contains type=dynamic, alpha=1000
    cfg["vocab_size"] = cfg.get("vocab_size", cfg["org_vocab_size"])
    cfg["torch_dtype"] = cfg.pop("dtype", "bfloat16")
    (PATCHED / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")


def export():
    patch_config()
    import optimum.exporters.tasks as tasks
    from optimum.exporters.onnx import main_export
    from optimum.exporters.onnx.model_configs import COMMON_TEXT_GENERATION_TASKS

    # Register the architecture (hunyuan_v1_dense) as a Qwen3-like decoder: GQA + q/k norm + rope.
    tasks.TasksManager._SUPPORTED_MODEL_TYPE["hunyuan_v1_dense"] = {
        "onnx": {task: tasks.TasksManager._SUPPORTED_MODEL_TYPE["qwen3"]["onnx"][task] for task in COMMON_TEXT_GENERATION_TASKS}
    }
    main_export(str(PATCHED), output=str(FP32), task="text-generation-with-past", opset=18, do_validation=False,
                no_post_process=False, device="cpu", dtype="fp32", trust_remote_code=False)


if __name__ == "__main__":
    if SRC is None:
        sys.exit(__doc__)
    export()
