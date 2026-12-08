import re
import unicodedata
from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict


def clean_text(text: str | None) -> str:
    """Normalize unicode, strip excess whitespace, and keep readable punctuation."""
    if not text or not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    # Collapse repeated spaces/tabs while preserving single newlines
    normalized = re.sub(r"[^\S\r\n]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def find_data_quality_issues(
    df: pd.DataFrame,
    instruction_col: str = "instruction",
    response_col: str = "response",
) -> dict[str, Any]:
    """Identify missing values, empty strings, and duplicate pairs/instructions."""
    missing_instruction = int(df[instruction_col].isna().sum())
    missing_response = int(df[response_col].isna().sum())

    empty_instruction = int(
        df[instruction_col].fillna("").astype(str).str.strip().eq("").sum()
    )
    empty_response = int(
        df[response_col].fillna("").astype(str).str.strip().eq("").sum()
    )

    duplicate_pairs = int(df.duplicated(subset=[instruction_col, response_col]).sum())
    duplicate_instructions = int(df.duplicated(subset=[instruction_col]).sum())

    return {
        "total_rows": len(df),
        "missing_instruction": missing_instruction,
        "missing_response": missing_response,
        "empty_instruction": empty_instruction,
        "empty_response": empty_response,
        "duplicate_pairs": duplicate_pairs,
        "duplicate_instructions": duplicate_instructions,
    }


def split_dataset_80_10_10(
    df: pd.DataFrame,
    seed: int = 42,
    stratify_by: str | None = "intent",
) -> DatasetDict:
    """Split a DataFrame into 80% train, 10% validation, and 10% test."""
    stratify_col = (
        df[stratify_by]
        if stratify_by and stratify_by in df.columns and df[stratify_by].notna().all()
        else None
    )

    # Check if every stratum has at least 2 samples for stratified splitting
    if stratify_col is not None and (stratify_col.value_counts() < 2).any():
        stratify_col = None

    ds = Dataset.from_pandas(df.reset_index(drop=True), preserve_index=False)
    if stratify_col is not None:
        ds = ds.class_encode_column(stratify_by)

    # First split: 80% train, 20% temp (val + test)
    train_test = ds.train_test_split(
        test_size=0.20,
        seed=seed,
        stratify_by_column=stratify_by if stratify_col is not None else None,
    )

    # Second split: split the 20% temp evenly into 10% val and 10% test
    val_test = train_test["test"].train_test_split(
        test_size=0.50,
        seed=seed,
        stratify_by_column=stratify_by if stratify_col is not None else None,
    )

    return DatasetDict(
        {
            "train": train_test["train"],
            "validation": val_test["train"],
            "test": val_test["test"],
        }
    )