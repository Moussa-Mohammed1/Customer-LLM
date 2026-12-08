import argparse
import json
from pathlib import Path

import yaml
from datasets import DatasetDict, concatenate_datasets, load_dataset
from transformers import AutoTokenizer

from customer_llm.data.formatting import attach_formatted_text
from customer_llm.data.preprocessing import (
    clean_text,
    find_data_quality_issues,
    split_dataset_80_10_10,
)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_and_merge_hf_dataset(dataset_name: str):
    """Load dataset from Hugging Face and merge splits if multiple exist."""
    loaded = load_dataset(dataset_name)
    if isinstance(loaded, DatasetDict):
        split_names = list(loaded.keys())
        print(f"Found Hugging Face splits: {split_names}")
        if len(split_names) > 1:
            return concatenate_datasets([loaded[name] for name in split_names])
        return loaded[split_names[0]]
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Bitext customer support dataset with an 80/10/10 split."
    )
    parser.add_argument("--config", type=str, default="configs/data.yaml")
    parser.add_argument(
        "--skip-chat-template",
        action="store_true",
        help="Skip loading the Hugging Face tokenizer if running offline without weights.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    split_cfg = cfg["split"]
    tok_cfg = cfg["tokenizer"]

    raw_dir = Path(ds_cfg["raw_dir"])
    processed_dir = Path(ds_cfg["processed_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {ds_cfg['name']}")
    raw_ds = load_and_merge_hf_dataset(ds_cfg["name"])
    df = raw_ds.to_pandas()

    # Save merged raw snapshot locally for reproducibility
    raw_snapshot_path = raw_dir / "bitext_raw.parquet"
    df.to_parquet(raw_snapshot_path, index=False)
    print(f"Saved raw snapshot ({len(df)} rows) -> {raw_snapshot_path}")

    inst_col = ds_cfg["instruction_col"]
    resp_col = ds_cfg["response_col"]
    cat_col = ds_cfg.get("category_col")
    intent_col = ds_cfg.get("intent_col")

    print("\n--- Data Quality Audit (Before Cleaning) ---")
    issues = find_data_quality_issues(
        df,
        instruction_col=inst_col,
        response_col=resp_col,
    )
    for k, v in issues.items():
        print(f"  {k}: {v}")

    if cat_col and cat_col in df.columns:
        print("\nTop Categories:")
        print(df[cat_col].value_counts().head(10).to_string())

    if intent_col and intent_col in df.columns:
        print("\nTop Intents:")
        print(df[intent_col].value_counts().head(10).to_string())

    # Clean text, drop missing/empty pairs, and remove exact duplicate pairs
    df[inst_col] = df[inst_col].apply(clean_text)
    df[resp_col] = df[resp_col].apply(clean_text)
    df = df[(df[inst_col] != "") & (df[resp_col] != "")].copy()
    df = df.drop_duplicates(subset=[inst_col, resp_col]).reset_index(drop=True)

    print(f"\nRows after cleaning & deduplication: {len(df)}")

    # Perform fresh 80 / 10 / 10 split after cleaning/deduplication
    splits = split_dataset_80_10_10(
        df,
        seed=split_cfg["seed"],
        stratify_by=split_cfg.get("stratify_by"),
    )

    if not args.skip_chat_template:
        print(f"\nLoading tokenizer & applying chat template: {tok_cfg['model_name']}")
        tokenizer = AutoTokenizer.from_pretrained(tok_cfg["model_name"])
        for split_name in splits:
            splits[split_name] = splits[split_name].map(
                attach_formatted_text,
                fn_kwargs={
                    "tokenizer": tokenizer,
                    "system_prompt": tok_cfg["system_prompt"],
                    "instruction_col": inst_col,
                    "response_col": resp_col,
                },
            )
            lengths = splits[split_name]["token_length"]
            over_limit = sum(1 for x in lengths if x > tok_cfg["max_length"])
            print(
                f"  [{split_name}] rows={len(splits[split_name])} | "
                f"avg_tokens={sum(lengths) / len(lengths):.1f} | "
                f"max_tokens={max(lengths)} | "
                f"exceeding_{tok_cfg['max_length']}={over_limit}"
            )

    file_map = {
        "train": processed_dir / "train.jsonl",
        "validation": processed_dir / "val.jsonl",
        "test": processed_dir / "test.jsonl",
    }

    for split_name, out_path in file_map.items():
        with open(out_path, "w", encoding="utf-8") as f:
            for row in splits[split_name]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Saved {split_name} -> {out_path}")


if __name__ == "__main__":
    main()