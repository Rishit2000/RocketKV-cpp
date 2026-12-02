#!/usr/bin/env python3
"""NVlabs/RocketKV efficiency workload adapted to the llama.cpp/Metal runner.

Reference: https://github.com/NVlabs/RocketKV/blob/main/gpt-fast/generate.py
Synthetic prompts are raw uniform token IDs in [0, 1024), without BOS. A single
runner keeps the model/context loaded for warmup and all measured repetitions.
The upstream numerator is N generated tokens over N-1 timed decode forwards.
CUDA compilation, BF16 kernels and CUDA allocator peaks are backend-specific;
KV estimates here must never be presented as peak device memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.runner_backend import resolve_model_path, resolve_runner_path
from mac_metrics import run_process

LENGTHS = [16384, 31744, 65536, 96256]


def run_benchmark(*, length, model_name, method, token_budget=1024,
                  num_samples=3, max_new_tokens=50, warmup=True, seed=1234,
                  top_k=200, temperature=0.8, checkpoint_path=None, measure_memory=True):
    if length <= 0 or num_samples <= 0 or max_new_tokens < 2:
        raise ValueError("Require positive prompt length/sample count and at least 2 new tokens")
    if method not in ("baseline", "rocket") or token_budget <= 0:
        raise ValueError("Require baseline/rocket and a positive token budget")
    if top_k <= 0 or temperature <= 0:
        raise ValueError("Require positive top_k and temperature")
    model = (Path(checkpoint_path) if checkpoint_path else resolve_model_path({"model_name": model_name})).resolve()
    runner = resolve_runner_path().resolve()
    for path in (model, runner):
        if not path.is_file():
            raise FileNotFoundError(path)
    # Upstream generates the random prompt before setting its sampling seed.
    # Fix a local seed so both methods receive exactly the same workload.
    rng = random.Random(seed)
    ids = [rng.randrange(1024) for _ in range(length)]
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    samples = [dict(sample_id=i + 1, prompt_token_ids=ids,
                    max_tokens=max_new_tokens, seed=seed + i,
                    top_k=top_k, temperature=temperature)
               for i in range(num_samples + int(warmup))]
    with tempfile.TemporaryDirectory(prefix="rocketkv_efficiency_") as directory:
        inp, out = Path(directory) / "input.json", Path(directory) / "output.json"
        inp.write_text(json.dumps(samples))
        cmd = [str(runner), "--model", str(model), "--kv-type", "f16",
               "--rocket", str(int(method == "rocket")),
               "--hsa", str(int(method == "rocket")), "--hsa-skip", "0",
               "--budget", str(token_budget), "--window-size", "32",
               "--kernel-size", "63", "--n-ctx", str(length + max_new_tokens),
               "--context-len", str(length), "--ignore-eos", "--efficiency",
               "--batch", str(inp), "--output", str(out)]
        if measure_memory:
            cmd.append("--measure-memory")
        env = {k: v for k, v in os.environ.items()
               if k not in {"ROCKET_HSA", "ROCKET_HSA_SKIP"}}
        resources = run_process(cmd, env)
        results = json.loads(out.read_text())
    if len(results) != len(samples):
        raise RuntimeError("Runner returned an incomplete benchmark")
    measured = []
    for i, result in enumerate(results):
        m = result["metrics"]
        if (m.get("prompt_tokens") != length or m.get("decode_tokens") != max_new_tokens
                or not m.get("ignore_eos") or not m.get("efficiency_mode")
                or m.get("timed_decode_forwards") != max_new_tokens - 1
                or m.get("decode_ms", 0) <= 0
                or m.get("rocket_enabled") != (method == "rocket")
                or (measure_memory and sys.platform == "darwin" and not all(
                    (m.get("memory") or {}).get(phase, {}).get("available")
                    for phase in ("prefill", "eviction", "decode")))):
            raise RuntimeError("Runner did not execute the requested efficiency workload; rebuild runner")
        if i == 0 and warmup:
            print(f"Warmup: {m['decode_ms']/1000:.02f} sec decode (discarded)", flush=True)
        else:
            measured.append(m)
            print(f"Time for decoding {len(measured)}: {m['decode_ms']/1000:.02f} sec total, "
                  f"{m['tokens_per_sec']:.02f} tokens/sec", flush=True)
    def peaks(phase):
        return [(m.get("memory") or {}).get(phase, {}).get("peak_phys_footprint_bytes") for m in measured]

    def mean_peak(phase):
        values = peaks(phase)
        return statistics.mean(values) if all(v is not None for v in values) else None

    def mean_counter(phase, counter):
        values = [(m.get("memory") or {}).get(phase, {}).get(counter) for m in measured]
        return statistics.mean(values) if all(v is not None for v in values) else None

    summary = {
        "protocol": "NVlabs/RocketKV gpt-fast efficiency workload",
        "reference": "https://github.com/NVlabs/RocketKV/blob/main/gpt-fast/generate.py",
        "backend": "llama.cpp; model precision and device depend on local GGUF/backend",
        "model_name": model_name, "model_path": str(model), "method": method,
        "prompt_length": length, "prompt_sha256": digest, "prompt_seed": seed,
        "prompt_distribution": "uniform integer token IDs [0, 1024); no BOS",
        "batch_size": 1, "max_new_tokens": max_new_tokens,
        "timed_decode_forwards": max_new_tokens - 1,
        "throughput_numerator": max_new_tokens,
        "sampling": {"top_k": top_k, "temperature": temperature,
                     "seed": seed, "rng": "llama.cpp (not PyTorch)"},
        "num_samples": num_samples, "warmup_runs": int(warmup),
        "token_budget": token_budget if method == "rocket" else None,
        "avg_tokens_per_sec": statistics.mean(m["tokens_per_sec"] for m in measured),
        "avg_decode_ms": statistics.mean(m["decode_ms"] for m in measured),
        "avg_decode_forward_ms": statistics.mean(m["decode_ms"] / (max_new_tokens - 1) for m in measured),
        "avg_ttft_ms": statistics.mean(m["ttft_ms"] for m in measured),
        "avg_prefill_ms": statistics.mean(m["prefill_ms"] for m in measured),
        "avg_evict_ms": statistics.mean(m["evict_ms"] for m in measured),
        "avg_inference_ms": statistics.mean(m.get("inference_ms", m["ttft_ms"] + m["decode_ms"]) for m in measured),
        "decode_latency_stdev_ms": statistics.stdev(m["decode_ms"] for m in measured) if len(measured) > 1 else 0,
        "avg_kv_cache_mb": statistics.mean(m["kv_cache_mb"] for m in measured),
        "avg_uncompressed_kv_cache_mb": statistics.mean(m["uncompressed_kv_cache_mb"] for m in measured),
        "peak_prefill_memory_bytes": mean_peak("prefill"),
        "peak_decode_memory_bytes": mean_peak("decode"),
        "peak_eviction_memory_bytes": mean_peak("eviction"),
        "peak_prefill_resident_bytes": mean_counter("prefill", "peak_resident_bytes"),
        "peak_decode_resident_bytes": mean_counter("decode", "peak_resident_bytes"),
        "peak_decode_compressed_bytes": mean_counter("decode", "peak_compressed_bytes"),
        "max_decode_memory_bytes": max(peaks("decode")) if mean_peak("decode") is not None else None,
        "memory_measurement": "Mach TASK_VM_INFO phys_footprint sampled every 10 ms plus phase boundaries; mean of measured per-run peaks",
        "memory_note": "Process footprint is macOS unified-memory accounting, not CUDA allocated bytes or system-wide usage. RSS, compressed bytes and footprint overlap: do not add them. Sampled peaks may miss short spikes. Full KV buffers remain allocated after eviction; live KV estimates are not memory savings. Warmup allocations may remain resident.",
        "process_resources": resources,
        "provenance": {"runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
                       "model_bytes": model.stat().st_size, "model_mtime_ns": model.stat().st_mtime_ns,
                       "recorded_unix_time": time.time()},
        "samples": measured,
    }
    print("Summary ==========", flush=True)
    for label, value in [("Batch Size", 1), ("Prompt Length", length),
                         ("Generated tokens", max_new_tokens),
                         ("Average tokens/sec", f"{summary['avg_tokens_per_sec']:.2f}"),
                         ("Average prefill latency (ms)", f"{summary['avg_prefill_ms']:.2f}"),
                         ("Average eviction latency (ms)", f"{summary['avg_evict_ms']:.2f}"),
                         ("Average decode latency (ms)", f"{summary['avg_decode_ms']:.2f}"),
                         ("Average inference latency (ms)", f"{summary['avg_inference_ms']:.2f}"),
                         ("Peak Memory usage for prefill", f"{mean_peak('prefill') / 1e9:.3f} GB" if mean_peak('prefill') is not None else "unavailable"),
                         ("Peak Memory usage for decoding", f"{mean_peak('decode') / 1e9:.3f} GB" if mean_peak('decode') is not None else "unavailable"),
                         ("Memory metric", "sampled process physical footprint; clean mapped model pages can be excluded"),
                         ("Peak resident memory for decoding", f"{summary['peak_decode_resident_bytes'] / 1e9:.3f} GB" if summary['peak_decode_resident_bytes'] is not None else "unavailable"),
                         ("Estimated live prompt KV (MiB)", f"{summary['avg_kv_cache_mb']:.2f}")]:
        print(f"{label}: {value}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=int, default=16384, help="Synthetic prompt token count")
    parser.add_argument("--batch_size", type=int, choices=[1], default=1)
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--compile", action="store_true", help="Discard one warmup run, matching upstream --compile; no torch compilation")
    parser.add_argument("--rocket", action="store_true")
    parser.add_argument("--token_budget", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--model_name", default=os.environ.get("ROCKETKV_MODEL_NAME", "meta-llama/Llama-3.2-3B-Instruct"))
    parser.add_argument("--checkpoint_path", type=Path, help="Local GGUF checkpoint (Mac equivalent of upstream model.pth)")
    parser.add_argument("--no-measure-memory", action="store_true", help="Disable phase sampling for a latency-only control run")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run_benchmark(length=args.prompt, model_name=args.model_name,
                           method="rocket" if args.rocket else "baseline",
                           token_budget=args.token_budget, num_samples=args.num_samples,
                           max_new_tokens=args.max_new_tokens, warmup=args.compile,
                           seed=args.seed, top_k=args.top_k, temperature=args.temperature,
                           checkpoint_path=args.checkpoint_path, measure_memory=not args.no_measure_memory)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
