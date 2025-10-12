import sys

class FilterStream:
    def __init__(self, stream):
        self.stream = stream
    def write(self, msg):
        if "Caching is incompatible with gradient checkpointing" not in msg:
            self.stream.write(msg)
    def flush(self):
        self.stream.flush()

sys.stdout = FilterStream(sys.__stdout__)
sys.stderr = FilterStream(sys.__stderr__)


import os
import argparse
import torch

from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoProcessor, 
    AutoModelForImageTextToText, 
)
from reward import (
    format_reward_func,
    diversity_reward_func,
    language_reward_func,
)


def build_datasets(dataset_path, num_proc=4):
    data_files = {
        "train": os.path.join(dataset_path, "grpo_train.jsonl"),
        "test":  os.path.join(dataset_path, "grpo_eval.jsonl"),
    }
    ds = load_dataset("json", data_files=data_files)

    def to_text(ex):
        msgs = [
            {"role": "user", "content": ex["prompt"]},
        ]
        return {
            "prompt": msgs,
            "keywords": ex.get("keywords", []),
            "keyphrases": ex.get("keyphrases", [])
        }

    col = "metadata"
    ds = ds.map(to_text, remove_columns=col, num_proc=num_proc, desc="formatting")

    return ds["train"], ds["test"]


def load_model_and_processor(model_name: str):
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    prc = AutoProcessor.from_pretrained(
        model_name, 
        trust_remote_code=True, 
        use_fast=True
    )
    mdl = AutoModelForImageTextToText.from_pretrained(
        model_name,
        dtype=torch_dtype,
        trust_remote_code=True,
        device_map="auto",
    )
    mdl.config.use_cache = False

    return mdl, prc


def apply_adapters(model, use_lora: bool):
    if not use_lora:
        return model

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj","k_proj","v_proj","o_proj",
            "gate_proj","up_proj","down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    return model


def auto_defaults():
    train_bsz = 4; eval_bsz = 4; lr = 5e-5; 
    grad_acc = 4; eval_steps = 145;
    return dict(
        train_bsz=train_bsz, 
        eval_bsz=eval_bsz, 
        lr=lr,
        grad_acc=grad_acc,
        eval_steps=eval_steps
    )
    
    
    
def train_grpo(model_name: str, dataset_path: str, use_lora: bool):
    model, processor = load_model_and_processor(model_name)
    model = apply_adapters(model, use_lora)

    hp = auto_defaults()
    train_ds, eval_ds = build_datasets(dataset_path)
    
    if use_lora:
        out_dir = "./results_grpo/grpo-4b-lora"
        run_name = "gemma3-4b-grpo-lora"
    else:
        out_dir = "./results_grpo/grpo-4b-full"
        run_name = "gemma3-4b-grpo-full"
        
    cfg = GRPOConfig(
        output_dir=out_dir,
        max_prompt_length=4500,
        max_completion_length=2000,
        num_generations=4,
        per_device_train_batch_size=hp["train_bsz"],
        per_device_eval_batch_size=hp["eval_bsz"],
        gradient_accumulation_steps=hp["grad_acc"],
        gradient_checkpointing=True, 
        num_train_epochs=1,
        num_iterations=3,
        warmup_ratio=0.1,
        beta=0.05,
        loss_type="dr_grpo",
        learning_rate=hp["lr"],
        lr_scheduler_type="cosine",
        save_strategy="epoch",
        logging_steps=1,
        do_eval=True,
        eval_strategy="steps",
        eval_steps=hp["eval_steps"],
        report_to="mlflow",
        run_name=run_name,
        generation_kwargs={
            "bos_token_id": 2,
            "cache_implementation": "hybrid",
            "do_sample": True,
            "eos_token_id": [
                1,
                106
            ],
            "pad_token_id": 0,
            "top_k": 64,
            "top_p": 0.95,
            "temperature": 0.7
        }
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=processor.tokenizer,
        reward_funcs=[
            format_reward_func,
            diversity_reward_func,
            language_reward_func,
        ],
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=cfg,
    )
    trainer.train()

    save_dir = os.path.join(out_dir, "grpo-final")
    os.makedirs(save_dir, exist_ok=True)

    if use_lora:
        merged = model.merge_and_unload()
        merged.save_pretrained(save_dir)
    else:
        trainer.model.save_pretrained(save_dir)
    
    processor.save_pretrained(save_dir)
    print(f"Saved to {save_dir}")
    
    
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--use_lora", action="store_true")
    args = ap.parse_args()

    train_grpo(args.model, args.dataset_path, args.use_lora)


if __name__ == "__main__":
    main()
