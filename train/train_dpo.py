import os
import argparse
import torch

from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForImageTextToText, AutoTokenizer
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig, get_peft_model


def load_datasets(dataset_path):
    data_files = {
        "train": os.path.join(dataset_path, "dpo_train.jsonl"),
        "test":  os.path.join(dataset_path, "dpo_eval.jsonl"),
    }
    ds = load_dataset("json", data_files=data_files)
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
        # device_map="auto"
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

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    return model


def auto_defaults(use_lora: bool):
    if use_lora:
        train_bsz = 4; eval_bsz = 4; grad_acc = 8; lr = 1e-5
        eval_steps = 10; num_train_epochs = 2;
    else:
        train_bsz = 1; eval_bsz = 1; grad_acc = 1; lr = 5e-5
        eval_steps = 120; num_train_epochs = 2;
    return dict(
        train_bsz=train_bsz, 
        eval_bsz=eval_bsz, 
        grad_acc=grad_acc, 
        lr=lr, 
        eval_steps=eval_steps,
        num_train_epochs=num_train_epochs
    )


def train_dpo(model_name: str, dataset_path: str, use_lora: bool):
    model, processor = load_model_and_processor(model_name)
    model = apply_adapters(model, use_lora)

    hp = auto_defaults(use_lora)
    train_ds, eval_ds = load_datasets(dataset_path)

    if use_lora:
        output_dir = "./results_dpo/dpo-4b-lora"
        run_name = "gemma3-4b-dpo-lora"
    else:
        output_dir = "./results_dpo/dpo-4b-full"
        run_name = "gemma3-4b-dpo-full"

    cfg = DPOConfig(
        output_dir=output_dir,
        eval_strategy="steps",
        eval_steps=hp["eval_steps"],
        save_strategy="epoch",
        max_prompt_length=4500,
        max_completion_length=2000,
        logging_steps=1,
        num_train_epochs=hp["num_train_epochs"],
        learning_rate=hp["lr"],
        per_device_train_batch_size=hp["train_bsz"],
        per_device_eval_batch_size=hp["eval_bsz"],
        gradient_accumulation_steps=hp["grad_acc"],
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        bf16=torch.cuda.is_available(),
        
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=True,
        ddp_backend="nccl",
        
        report_to="mlflow",
        run_name=run_name,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        processing_class=processor.tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=cfg,
    )
    trainer.train()

    save_dir = os.path.join(output_dir, "dpo-final")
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

    train_dpo(args.model, args.dataset_path, args.use_lora)


if __name__ == "__main__":
    main()
