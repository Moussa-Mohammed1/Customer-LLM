import argparse
import json
from pathlib import Path

import yaml

from customer_llm.models.loader import generate_response
from customer_llm.models.lora import load_lora_model_and_tokenizer


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test trained LoRA adapter on sample prompts.")
    parser.add_argument("--config", type=str, default="configs/lora.yaml")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument("--eval-config", type=str, default="configs/eval.yaml")
    parser.add_argument("--num-samples", type=int, default=10)
    args = parser.parse_args()

    lora_cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)
    eval_cfg = load_yaml(args.eval_config)["evaluation"]

    base_model_name = lora_cfg["model"]["name"]
    adapter_path = Path(lora_cfg["training"]["output_dir"]) / "adapter"
    system_prompt = data_cfg["tokenizer"]["system_prompt"]
    test_path = Path(data_cfg["dataset"]["processed_dir"]) / "test.jsonl"

    out_dir = Path(eval_cfg["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "lora_sample_outputs.json"

    model, tokenizer = load_lora_model_and_tokenizer(base_model_name, adapter_path)

    samples = []
    with open(test_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= args.num_samples:
                break
            samples.append(json.loads(line))

    results = []
    for i, item in enumerate(samples, 1):
        pred = generate_response(
            model=model,
            tokenizer=tokenizer,
            user_prompt=item["instruction"],
            system_prompt=system_prompt,
            max_new_tokens=int(eval_cfg.get("max_new_tokens", 256)),
            temperature=float(eval_cfg.get("temperature", 0.2)),
            top_p=float(eval_cfg.get("top_p", 0.9)),
        )
        results.append(
            {
                "intent": item.get("intent"),
                "category": item.get("category"),
                "instruction": item["instruction"],
                "reference": item["response"],
                "lora_prediction": pred,
            }
        )
        print(f"--- Sample {i} [{item.get('intent')}] ---")
        print("User:", item["instruction"])
        print("LoRA:", pred)
        print()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved LoRA test outputs -> {out_path}")


if __name__ == "__main__":
    main()