import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, PreTrainedModel


def resolve_compute_dtype(dtype_str: str | None) -> torch.dtype:
    if dtype_str and dtype_str.lower() in {"float16", "fp16"}:
        return torch.float16
    return torch.bfloat16


def build_qlora_model(model_cfg: dict, lora_cfg: dict) -> PreTrainedModel:
    """Load base model in 4-bit NF4 with double quantization and attach LoRA adapters."""
    compute_dtype = resolve_compute_dtype(model_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=lora_cfg.get("bias", "none"),
        task_type=TaskType[lora_cfg.get("task_type", "CAUSAL_LM")],
        target_modules=lora_cfg["target_modules"],
    )
    qlora_model = get_peft_model(model, peft_config)
    qlora_model.print_trainable_parameters()
    return qlora_model