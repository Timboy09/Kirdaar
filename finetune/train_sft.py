"""LoRA SFT on persona conversations. Runs on a single free Colab T4 for a 3-4B
model in 4-bit, or on one A10G/L4/A100 for 7-8B.

    pip install "transformers>=4.46" "trl>=0.12" "peft>=0.13" datasets bitsandbytes accelerate
    python finetune/train_sft.py --base Qwen/Qwen2.5-7B-Instruct --data data/sft.jsonl --out out/kirdaar-sft

Design choices worth being able to defend in an interview:
- Loss only on assistant tokens (assistant_only_loss): we teach the voice, not the user.
- System prompt kept in training data: the model learns to *follow* persona cards,
  so new characters work without retraining (one adapter, many personas).
- LoRA r=16 on all linear layers: cheap, mergeable, and swappable per-request in vLLM.
"""
import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", default="data/sft.jsonl")
    ap.add_argument("--out", default="out/kirdaar-sft")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16) if a.four_bit else None
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16,
                                                 quantization_config=quant, device_map="auto")

    ds = load_dataset("json", data_files=a.data, split="train").select_columns(["messages"])
    ds = ds.train_test_split(test_size=0.05, seed=0)

    cfg = SFTConfig(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        bf16=True,
        max_length=a.max_len,
        assistant_only_loss=True,  # needs a chat template with generation markers; else drop this
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=200,
        report_to="none",
    )
    peft_cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                          target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["test"],
                         processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out)  # saves the LoRA adapter only (~50-150 MB)
    tok.save_pretrained(a.out)


if __name__ == "__main__":
    main()
