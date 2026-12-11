import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from customer_llm.models.qlora import build_qlora_model


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_epoch_losses(log_history: list[dict]) -> list[dict]:
    by_epoch: dict[int, dict] = {}
    for entry in log_history:
        if "epoch" not in entry:
            continue
        ep = int(round(entry["epoch"]))
        rec = by_epoch.setdefault(ep, {"epoch": ep})
        if "loss" in entry:
            rec["train_loss"] = entry["loss"]
        if "eval_loss" in entry:
            rec["val_loss"] = entry["eval_loss"]
    return [by_epoch[k] for k in sorted(by_epoch)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B-Instruct with 4-bit QLoRA.")
    parser.add_argument("--config", type=str, default="configs/qlora.yaml")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    processed_dir = Path(data_cfg["dataset"]["processed_dir"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = build_qlora_model(model_cfg, lora_cfg)

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(processed_dir / "train.jsonl"),
            "validation": str(processed_dir / "val.jsonl"),
        },
    )

    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = bool(train_cfg.get("bf16", True)) and torch.cuda.is_available()
    use_fp16 = bool(train_cfg.get("fp16", False)) and torch.cuda.is_available() and not use_bf16

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=float(train_cfg.get("num_train_epochs", 10)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 4)),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 4)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 4)),
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=int(train_cfg.get("logging_steps", 50)),
        eval_strategy=train_cfg.get("eval_strategy", "epoch"),
        save_strategy=train_cfg.get("save_strategy", "epoch"),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        load_best_model_at_end=bool(train_cfg.get("load_best_model_at_end", True)),
        dataset_text_field="text",
        max_length=int(data_cfg["tokenizer"].get("max_length", 1024)),
        seed=int(train_cfg.get("seed", 42)),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=sft_args,
    )

    start_time = time.perf_counter()
    train_result = trainer.train()
    elapsed_sec = time.perf_counter() - start_time

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "method": "qlora",
        "base_model": model_cfg["name"],
        "epochs": int(train_cfg.get("num_train_epochs", 10)),
        "quantization": {
            "load_in_4bit": model_cfg.get("load_in_4bit", True),
            "bnb_4bit_quant_type": model_cfg.get("bnb_4bit_quant_type", "nf4"),
            "bnb_4bit_use_double_quant": model_cfg.get("bnb_4bit_use_double_quant", True),
        },
        "lora_config": lora_cfg,
        "training_time_sec": round(elapsed_sec, 2),
        "peak_vram_gb": peak_vram_gb,
        "metrics": train_result.metrics,
        "epoch_losses": extract_epoch_losses(trainer.state.log_history),
        "log_history": trainer.state.log_history,
    }

    history_path = output_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"QLoRA training finished in {elapsed_sec:.1f}s (peak VRAM: {peak_vram_gb} GB)")
    print(f"Saved adapter -> {adapter_dir}")


if __name__ == "__main__":
    main()