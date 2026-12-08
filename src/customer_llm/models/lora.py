from pathlib import Path

import torch 
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase


def build_lora_model(model: PreTrainedModel, lora_config: dict) -> PreTrainedModel:
    peft_config = LoraConfig(
        r=int(lora_config["r"]),
        lora_alpha=int(lora_config["lora_alpha"]),
        lora_dropout=float(lora_config["lora_dropout"]),
        bias=lora_config.get("bias", "none"),
        task_type=TaskType[lora_config.get("task_type", "CAUSAL_LM")],
        target_modules=lora_config["target_modules"],
    )

    peft_model = get_peft_model(model, peft_config)
    