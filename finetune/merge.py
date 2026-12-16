"""Merge a LoRA adapter into its base model for serving (or to stack the next stage on).

    python finetune/merge.py --base Qwen/Qwen2.5-7B-Instruct --adapter out/kirdaar-sft --out out/kirdaar-sft-merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
PeftModel.from_pretrained(model, a.adapter).merge_and_unload().save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
print("merged ->", a.out)
