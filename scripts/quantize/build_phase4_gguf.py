"""Phase 4 Step 2: Convert v2.2-1.8B & v2-mini-1.2B to F16 GGUF, compute imatrix on RTX 3060,
and build the full 10-variant quantization ladder (Q8_0, Q4_K_M, Q4_K_S, IQ4_XS+Q4_K_emb, Q3_K_M).
"""
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPORT = ROOT / "work" / "v2" / "export"
GGUF_DIR = EXPORT / "gguf"
HYMT_TOK = pathlib.Path.home() / ".cache/huggingface/hub/models--tencent--Hy-MT2-1.8B/snapshots/9a341cd1b679d3efd23b46e847b01745a71ed792"
CONVERT_PY = pathlib.Path(r"C:\Users\Usuario\mt-eval\llama.cpp\convert_hf_to_gguf.py")
WUXIA_PY = pathlib.Path(r"C:\Users\Usuario\miniconda3\envs\wuxia\python.exe")


def run_cmd(cmd: list[str], desc: str):
    t0 = time.time()
    print(f"[Run] {desc}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[Done] {desc} in {time.time() - t0:.1f}s", flush=True)


def prepare_gguf_staging(src_dir: pathlib.Path, dst_dir: pathlib.Path):
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "generation_config.json"):
        shutil.copy2(src_dir / fn, dst_dir / fn)
    ms_src = src_dir / "model.safetensors"
    ms_dst = dst_dir / "model.safetensors"
    try:
        os.link(ms_src, ms_dst)
    except OSError:
        shutil.copy2(ms_src, ms_dst)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        cand = HYMT_TOK / fn
        if not cand.exists():
            cand = src_dir / fn
        if cand.exists():
            shutil.copy2(cand, dst_dir / fn)
    print(f"[Stage] Prepared GGUF HF staging at {dst_dir}", flush=True)


def main():
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    cal_file = EXPORT / "imatrix_cal.txt"
    assert cal_file.exists(), f"Missing {cal_file}"

    specs = [
        ("v22_18b", "feishengmt-v2.2-1.8B", EXPORT / "v22_18b_hf", EXPORT / "v22_18b_hf_gguf"),
        ("v2_mini", "feishengmt-v2-mini-1.2B", EXPORT / "v2_mini_hf", EXPORT / "v2_mini_hf_gguf"),
    ]

    out_files = []
    for tag, prefix, hf_src, hf_stage in specs:
        f16_p = GGUF_DIR / f"{prefix}-F16.gguf"
        if not f16_p.exists():
            prepare_gguf_staging(hf_src, hf_stage)
            run_cmd(
                [str(WUXIA_PY), str(CONVERT_PY), str(hf_stage), "--outfile", str(f16_p), "--outtype", "f16"],
                f"convert {prefix} F16",
            )
        else:
            print(f"[Skip] Existing {f16_p} ({f16_p.stat().st_size / 1e6:.2f} MB)", flush=True)

        ima_p = GGUF_DIR / f"{tag}.imatrix"
        if not ima_p.exists():
            run_cmd(
                [
                    "llama-imatrix",
                    "-m", str(f16_p),
                    "-f", str(cal_file),
                    "-ngl", "99",
                    "-c", "2048",
                    "--chunks", "48",
                    "--parse-special",
                    "-o", str(ima_p),
                ],
                f"imatrix {prefix}",
            )
        else:
            print(f"[Skip] Existing {ima_p} ({ima_p.stat().st_size / 1e6:.2f} MB)", flush=True)

        quants = [
            (f"{prefix}-Q8_0.gguf", ["Q8_0"], []),
            (f"{prefix}-Q4_K_M.gguf", ["Q4_K_M"], []),
            (f"{prefix}-Q4_K_S.gguf", ["Q4_K_S"], ["--imatrix", str(ima_p)]),
            (f"{prefix}-IQ4_XS-q4kemb.gguf", ["IQ4_XS"], ["--imatrix", str(ima_p), "--token-embedding-type", "Q4_K"]),
            (f"{prefix}-Q3_K_M.gguf", ["Q3_K_M"], ["--imatrix", str(ima_p)]),
        ]
        for fname, qtype, extra_flags in quants:
            q_p = GGUF_DIR / fname
            if not q_p.exists():
                run_cmd(
                    ["llama-quantize", *extra_flags, str(f16_p), str(q_p), *qtype],
                    f"quantize {fname}",
                )
            else:
                print(f"[Skip] Existing {q_p}", flush=True)
            out_files.append(q_p)

    print("\n=== GGUF Quantization Ladder Summary ===", flush=True)
    for p in out_files:
        assert p.exists(), f"Missing output {p}"
        print(f"  {p.name:40s} | {p.stat().st_size / (1024 * 1024):8.2f} MiB | {p.stat().st_size / 1e6:8.2f} MB", flush=True)


if __name__ == "__main__":
    main()
