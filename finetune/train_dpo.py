"""DPO on top of the SFT adapter, using on-policy pairs from make_dpo.py.

    python finetune/train_dpo.py --base Qwen/Qwen2.5-7B-Instruct --sft-adapter out/kirdaar-sft \
        --data data/dpo.jsonl --out out/kirdaar-dpo

beta=0.1 is the usual start. Watch rewards/margins rise and eval in_character /
narrative_pull with kirdaar.evals.runner: if replies get longer and 'flowery'
(a known DPO failure: length exploitation), lower beta or add length-normalised pairs.
"""
import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--sft-adapter", required=True)
    ap.add_argument("--data", default="data/dpo.jsonl")
    ap.add_argument("--out", default="out/kirdaar-dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base)
    base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="auto")
    # Merge the SFT adapter into the weights, then train a *fresh* LoRA on top.
    # With a PEFT model and ref_model=None, TRL uses the adapter-disabled model as the
    # reference policy -> here that is exactly the SFT model, which is what DPO assumes.
    model = PeftModel.from_pretrained(base, a.sft_adapter).merge_and_unload()
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                          target_modules="all-linear", task_type="CAUSAL_LM")

    ds = load_dataset("json", data_files=a.data, split="train")
    cfg = DPOConfig(output_dir=a.out, beta=a.beta, learning_rate=2e-5, num_train_epochs=1,
                    per_device_train_batch_size=1, gradient_accumulation_steps=16,
                    gradient_checkpointing=True, bf16=True, max_length=2048,
                    logging_steps=10, report_to="none")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out)  # DPO adapter; serve on top of the merged SFT model


if __name__ == "__main__":
    main()
