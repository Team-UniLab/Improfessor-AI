import os
import argparse
import torch

from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForImageTextToText
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, get_peft_model


def build_datasets(dataset_path, num_proc=4):
    data_files = {
        "train": os.path.join(dataset_path, "sft_train.jsonl"),
        "test":  os.path.join(dataset_path, "sft_eval.jsonl"),
    }
    ds = load_dataset("json", data_files=data_files)

    def to_text(ex):
        msgs = [
            {"role": "user", "content": ex["prompt"]},
            {"role": "assistant", "content": ex["response"]},
        ]
        return {"messages": msgs}

    cols = list(ds["train"].features)
    ds = ds.map(to_text, remove_columns=cols, num_proc=num_proc, desc="formatting")
    return ds["train"], ds["test"]


def load_model_and_processor(model_name: str):
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    prc = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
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
        train_bsz = 2; eval_bsz = 2; grad_acc = 2; lr = 1e-5
        eval_steps = 160; num_train_epochs = 2;
    else:
        train_bsz = 2; eval_bsz = 2; grad_acc = 2; lr = 5e-5
        eval_steps = 160; num_train_epochs = 3;
    return dict(
        train_bsz=train_bsz, 
        eval_bsz=eval_bsz, 
        grad_acc=grad_acc, 
        lr=lr, 
        eval_steps=eval_steps,
        num_train_epochs=num_train_epochs
    )


def train_sft(model_name: str, dataset_path: str, use_lora: bool):
    model, processor = load_model_and_processor(model_name)
    model = apply_adapters(model, use_lora)

    hp = auto_defaults(use_lora)
    train_ds, eval_ds = build_datasets(dataset_path)

    if use_lora:
        out_dir = "./results_sft/sft-4b-lora"
        run_name = "gemma3-4b-sft-lora"
    else:
        out_dir = "./results_sft/sft-4b-full"
        run_name = "gemma3-4b-sft-full"

    cfg = SFTConfig(
        output_dir=out_dir,
        eval_strategy="steps",
        eval_steps=hp["eval_steps"],
        save_strategy="epoch",
        max_length=5000,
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
        report_to="mlflow",
        run_name=run_name,
        # remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=processor.tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=cfg,
    )
    trainer.train()

    save_dir = os.path.join(out_dir, "sft-final")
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

    train_sft(args.model, args.dataset_path, args.use_lora)


if __name__ == "__main__":
    main()
