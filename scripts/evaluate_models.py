import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import bert_score
import sacrebleu
import torch
import yaml
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_test_samples(test_path: Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with open(test_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_samples is not None and idx >= max_samples:
                break
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def get_preferred_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


@torch.inference_mode()
def generate_batch_or_single(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    instruction: str,
    system_prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    do_sample = temperature > 0.0

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def run_model_inference(
    model_id: str,
    samples: list[dict[str, Any]],
    system_prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[list[str], float, float]:
    """Generate predictions for all samples and return (predictions, avg_latency_sec, peak_vram_gb)."""
    dtype = get_preferred_dtype()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"\nLoading model for evaluation: {model_id} (dtype={dtype})")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()

    predictions: list[str] = []
    latencies: list[float] = []

    for i, row in enumerate(samples, 1):
        start_t = time.perf_counter()
        pred = generate_batch_or_single(
            model=model,
            tokenizer=tokenizer,
            instruction=row["instruction"],
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        latencies.append(time.perf_counter() - start_t)
        predictions.append(pred)
        if i % 25 == 0 or i == len(samples):
            print(f"  Generated {i}/{len(samples)} predictions...")

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    avg_latency_sec = round(sum(latencies) / max(len(latencies), 1), 4)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions, avg_latency_sec, peak_vram_gb


def compute_metrics(
    predictions: list[str],
    references: list[str],
    bert_model_type: str = "roberta-large",
    bert_batch_size: int = 32,
) -> dict[str, Any]:
    bleu = sacrebleu.corpus_bleu(predictions, [references])

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1_f1, r2_f1, rl_f1 = [], [], []
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        r1_f1.append(scores["rouge1"].fmeasure)
        r2_f1.append(scores["rouge2"].fmeasure)
        rl_f1.append(scores["rougeL"].fmeasure)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, f1 = bert_score.score(
        predictions,
        references,
        lang="en",
        model_type=bert_model_type,
        batch_size=bert_batch_size,
        device=device,
        verbose=False,
    )

    n = max(len(references), 1)
    return {
        "bleu": round(float(bleu.score), 4),
        "rouge1_f1": round(sum(r1_f1) / n, 4),
        "rouge2_f1": round(sum(r2_f1) / n, 4),
        "rougeL_f1": round(sum(rl_f1) / n, 4),
        "bertscore_f1": round(float(f1.mean().item()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Base vs. LoRA vs. QLoRA on test.jsonl using BLEU, ROUGE, and BERTScore."
    )
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument("--eval-config", type=str, default="configs/eval.yaml")
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
    )
    parser.add_argument(
        "--lora-model",
        type=str,
        default="Moussa-Mohammed/qwen2.5-1.5b-customer-support",
    )
    parser.add_argument(
        "--qlora-model",
        type=str,
        default="Moussa-Mohammed/qwen2.5-1.5b-customer-support-qlora",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Number of test.jsonl rows to evaluate (use -1 for full test set).",
    )
    parser.add_argument(
        "--predictions-json",
        type=str,
        default=None,
        help="Optional existing predictions JSON to score without re-running generation.",
    )
    parser.add_argument(
        "--bert-model-type",
        type=str,
        default="roberta-large",
        help="Hugging Face encoder used for BERTScore.",
    )
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    eval_cfg = load_yaml(args.eval_config).get("evaluation", {})

    test_path = Path(data_cfg["dataset"]["processed_dir"]) / "test.jsonl"
    system_prompt = data_cfg["tokenizer"]["system_prompt"]
    max_new_tokens = int(eval_cfg.get("max_new_tokens", 256))
    temperature = float(eval_cfg.get("temperature", 0.2))
    top_p = float(eval_cfg.get("top_p", 0.9))

    out_dir = Path(eval_cfg.get("results_dir", "data/evaluations"))
    out_dir.mkdir(parents=True, exist_ok=True)

    max_samples = None if args.max_samples < 0 else args.max_samples
    samples = load_test_samples(test_path, max_samples=max_samples)
    references = [row["response"] for row in samples]

    models_to_eval = {
        "base": args.base_model,
        "lora": args.lora_model,
        "qlora": args.qlora_model,
    }

    summary_rows: list[dict[str, Any]] = []
    detailed_records: list[dict[str, Any]] = [
        {
            "index": idx,
            "intent": row.get("intent"),
            "category": row.get("category"),
            "instruction": row["instruction"],
            "reference": row["response"],
        }
        for idx, row in enumerate(samples)
    ]

    if args.predictions_json:
        with open(args.predictions_json, "r", encoding="utf-8") as f:
            cached = json.load(f)
        preds_by_model = cached["predictions_by_model"]
        runtime_stats = cached.get("runtime_stats", {})
        for rec, base_rec in zip(detailed_records, cached.get("samples", [])):
            for key in ["base_prediction", "lora_prediction", "qlora_prediction"]:
                if key in base_rec:
                    rec[key] = base_rec[key]
    else:
        preds_by_model = {}
        runtime_stats = {}
        for alias, model_id in models_to_eval.items():
            preds, avg_lat, peak_vram = run_model_inference(
                model_id=model_id,
                samples=samples,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            preds_by_model[alias] = preds
            runtime_stats[alias] = {
                "model_id": model_id,
                "avg_latency_sec": avg_lat,
                "peak_vram_gb": peak_vram,
            }
            for rec, pred in zip(detailed_records, preds):
                rec[f"{alias}_prediction"] = pred

    for alias, model_id in models_to_eval.items():
        metrics = compute_metrics(
            predictions=preds_by_model[alias],
            references=references,
            bert_model_type=args.bert_model_type,
        )
        stats = runtime_stats.get(alias, {})
        row_summary = {
            "model_alias": alias,
            "model_id": model_id,
            "num_samples": len(samples),
            **metrics,
            "avg_latency_sec": stats.get("avg_latency_sec"),
            "peak_vram_gb": stats.get("peak_vram_gb"),
        }
        summary_rows.append(row_summary)

    report_json_path = out_dir / "model_comparison_metrics.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary_rows,
                "runtime_stats": runtime_stats,
                "predictions_by_model": preds_by_model,
                "samples": detailed_records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    report_csv_path = out_dir / "model_comparison_metrics.csv"
    if summary_rows:
        with open(report_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print("\n=== Base vs. LoRA vs. QLoRA Evaluation Summary ===")
    for r in summary_rows:
        print(
            f"{r['model_alias'].upper():6s} | BLEU={r['bleu']:.4f} | "
            f"ROUGE-1={r['rouge1_f1']:.4f} | ROUGE-2={r['rouge2_f1']:.4f} | "
            f"ROUGE-L={r['rougeL_f1']:.4f} | BERTScore-F1={r['bertscore_f1']:.4f}"
        )
    print(f"\nSaved metrics JSON -> {report_json_path}")
    print(f"Saved metrics CSV  -> {report_csv_path}")


if __name__ == "__main__":
    main()