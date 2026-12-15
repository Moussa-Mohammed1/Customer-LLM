import argparse
import asyncio
import json
import subprocess
import threading
import time
from pathlib import Path

import aiohttp
import pandas as pd
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_gpu_memory_gb() -> float:
    """Query current GPU memory usage in GB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            encoding="utf-8",
        )
        return round(float(out.strip().splitlines()[0]) / 1024.0, 3)
    except Exception:
        return 0.0


def load_prompts(test_path: Path, n: int) -> list[str]:
    prompts = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            if len(prompts) >= n:
                break
            prompts.append(json.loads(line)["instruction"])
    return prompts


def benchmark_transformers(
    model_id: str,
    prompts: list[str],
    system_prompt: str,
    max_tokens: int = 200,
) -> dict:
    """Benchmark standard Hugging Face Transformers inference (latency, TTFT, throughput, VRAM)."""
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto",
    )
    model.eval()

    latencies, ttfts = [], []
    total_tokens = 0
    wall_start = time.perf_counter()

    for user_prompt in prompts:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

        req_start = time.perf_counter()
        thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()

        first_token_time = None
        chunks = []
        for chunk in streamer:
            if first_token_time is None and chunk:
                first_token_time = time.perf_counter() - req_start
            chunks.append(chunk)
        thread.join()

        req_latency = time.perf_counter() - req_start
        output_text = "".join(chunks)
        out_tokens = len(tokenizer.encode(output_text, add_special_tokens=False))

        latencies.append(req_latency)
        ttfts.append(first_token_time if first_token_time is not None else req_latency)
        total_tokens += out_tokens

    total_wall = time.perf_counter() - wall_start
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "engine": "transformers",
        "concurrency": 1,
        "num_requests": len(prompts),
        "avg_latency_sec": round(sum(latencies) / len(latencies), 4),
        "avg_ttft_sec": round(sum(ttfts) / len(ttfts), 4),
        "throughput_tok_per_sec": round(total_tokens / total_wall, 2),
        "throughput_req_per_sec": round(len(prompts) / total_wall, 2),
        "vram_gb": peak_vram,
    }


async def _send_vllm_stream_request(
    session: aiohttp.ClientSession,
    url: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    semaphore: asyncio.Semaphore,
) -> tuple[float, float, int]:
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    async with semaphore:
        req_start = time.perf_counter()
        ttft = None
        completion_tokens = 0

        async with session.post(url, json=payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[len("data: ") :]
                if data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                if chunk.get("usage"):
                    completion_tokens = int(chunk["usage"].get("completion_tokens", 0))
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta", {})
                    if delta.get("content") and ttft is None:
                        ttft = time.perf_counter() - req_start

        latency = time.perf_counter() - req_start
        return latency, (ttft if ttft is not None else latency), completion_tokens


async def benchmark_vllm(
    base_url: str,
    model_id: str,
    prompts: list[str],
    system_prompt: str,
    concurrency: int,
    max_tokens: int = 200,
) -> dict:
    """Benchmark vLLM OpenAI-compatible streaming endpoint at a given concurrency level."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    semaphore = asyncio.Semaphore(concurrency)

    wall_start = time.perf_counter()
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [
            _send_vllm_stream_request(
                session, url, model_id, system_prompt, p, max_tokens, semaphore
            )
            for p in prompts
        ]
        results = await asyncio.gather(*tasks)

    total_wall = time.perf_counter() - wall_start
    latencies = [r[0] for r in results]
    ttfts = [r[1] for r in results]
    total_tokens = sum(r[2] for r in results)

    return {
        "engine": "vllm",
        "concurrency": concurrency,
        "num_requests": len(prompts),
        "avg_latency_sec": round(sum(latencies) / len(latencies), 4),
        "avg_ttft_sec": round(sum(ttfts) / len(ttfts), 4),
        "throughput_tok_per_sec": round(total_tokens / total_wall, 2),
        "throughput_req_per_sec": round(len(prompts) / total_wall, 2),
        "vram_gb": get_gpu_memory_gb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Transformers vs vLLM.")
    parser.add_argument("--serving-config", type=str, default="configs/serving.yaml")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["transformers", "vllm"],
        required=True,
        help="Run 'transformers' first (no vLLM server running), then start vLLM and run 'vllm'.",
    )
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", type=str, default="data/evaluations")
    args = parser.parse_args()

    serving_cfg = load_yaml(args.serving_config)
    data_cfg = load_yaml(args.data_config)

    model_id = serving_cfg["vllm"]["model"]
    bench_cfg = serving_cfg["benchmark"]
    num_requests = int(bench_cfg.get("num_requests", 50))
    max_tokens = int(bench_cfg.get("max_tokens", 200))
    concurrency_levels = bench_cfg.get("concurrency_levels", [1, 4, 8, 16])

    system_prompt = data_cfg["tokenizer"]["system_prompt"]
    test_path = Path(data_cfg["dataset"]["processed_dir"]) / "test.jsonl"
    prompts = load_prompts(test_path, num_requests)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "serving_benchmark.json"
    csv_path = out_dir / "serving_benchmark.csv"

    existing: list[dict] = []
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    # Replace previous rows for the selected mode so re-runs stay clean
    results = [r for r in existing if r.get("engine") != args.mode]

    if args.mode == "transformers":
        res = benchmark_transformers(model_id, prompts, system_prompt, max_tokens)
        results.append(res)
    else:
        for conc in concurrency_levels:
            res = asyncio.run(
                benchmark_vllm(
                    args.vllm_url, model_id, prompts, system_prompt, int(conc), max_tokens
                )
            )
            results.append(res)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    print("\n=== Serving Benchmark Results ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()