"""Merge a LoRA adapter into Hy-MT2-1.8B and save a plain HF checkpoint (for GGUF conversion)."""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter, out = sys.argv[1], sys.argv[2]
repo = "tencent/Hy-MT2-1.8B"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map={"": "cpu"}, trust_remote_code=True)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
tok.save_pretrained(out)
print("merged model saved to", out)
