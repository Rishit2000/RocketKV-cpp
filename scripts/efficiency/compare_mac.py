#!/usr/bin/env python3
"""Compare full KV and RocketKV using the upstream efficiency workload on Mac.

Defaults match the upstream length sweep, three measured samples, one discarded
warmup and 50 generated tokens. See generate.py for backend differences.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from generate import LENGTHS, ROOT, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--token-budget", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--model-name", default=os.environ.get("ROCKETKV_MODEL_NAME", "meta-llama/Llama-3.2-3B-Instruct"))
    parser.add_argument("--checkpoint-path", type=Path, help="Override model with a local GGUF")
    parser.add_argument("--no-measure-memory", action="store_true", help="Latency-only control without the memory sampler")
    parser.add_argument("--output", type=Path, default=ROOT / "results/efficiency_mac/summary.json")
    args = parser.parse_args()
    summary = {"hardware_note": "Local GGUF/Metal backend; paper uses FP16 Llama-3.1-8B on CUDA",
               "rows": [], "comparisons": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for length in args.lengths:
        pair = {}
        for method in ("baseline", "rocket"):
            print(f"Prompt length: {length}; method: {method}", flush=True)
            row = run_benchmark(length=length, model_name=args.model_name,
                                method=method, token_budget=args.token_budget,
                                num_samples=args.num_samples, max_new_tokens=args.max_new_tokens,
                                warmup=True, seed=args.seed, checkpoint_path=args.checkpoint_path,
                                measure_memory=not args.no_measure_memory)
            pair[method] = row
            summary["rows"].append(row)
            # Preserve completed measurements, but never reuse them as fresh samples.
            args.output.write_text(json.dumps(summary, indent=2) + "\n")
        base, rocket = pair["baseline"], pair["rocket"]
        if base["prompt_sha256"] != rocket["prompt_sha256"]:
            raise RuntimeError("Baseline and RocketKV prompts differ")
        comp = {"prompt_length": length,
                "baseline_tok_s": base["avg_tokens_per_sec"],
                "rocket_tok_s": rocket["avg_tokens_per_sec"],
                "decode_speedup": rocket["avg_tokens_per_sec"] / base["avg_tokens_per_sec"],
                "decode_latency_speedup": base["avg_decode_ms"] / rocket["avg_decode_ms"],
                "inference_speedup": base["avg_inference_ms"] / rocket["avg_inference_ms"],
                "baseline_decode_ms": base["avg_decode_ms"],
                "rocket_decode_ms": rocket["avg_decode_ms"],
                "baseline_inference_ms": base["avg_inference_ms"],
                "rocket_inference_ms": rocket["avg_inference_ms"],
                "baseline_peak_decode_memory_bytes": base["peak_decode_memory_bytes"],
                "rocket_peak_decode_memory_bytes": rocket["peak_decode_memory_bytes"],
                "baseline_peak_decode_resident_bytes": base["peak_decode_resident_bytes"],
                "rocket_peak_decode_resident_bytes": rocket["peak_decode_resident_bytes"],
                "decode_resident_save_pct": (100 * (1 - rocket["peak_decode_resident_bytes"] / base["peak_decode_resident_bytes"]))
                    if base["peak_decode_resident_bytes"] and rocket["peak_decode_resident_bytes"] else None,
                "decode_memory_save_pct": (100 * (1 - rocket["peak_decode_memory_bytes"] / base["peak_decode_memory_bytes"]))
                    if base["peak_decode_memory_bytes"] and rocket["peak_decode_memory_bytes"] else None,
                "baseline_kv_mb": base["avg_kv_cache_mb"],
                "rocket_kv_mb": rocket["avg_kv_cache_mb"],
                "memory_note": base["memory_note"]}
        summary["comparisons"].append(comp)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Length {length}: decode speedup {comp['decode_speedup']:.3f}x", flush=True)
        if comp["decode_memory_save_pct"] is not None:
            print(f"Measured decode process-footprint saving: {comp['decode_memory_save_pct']:.2f}%", flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
