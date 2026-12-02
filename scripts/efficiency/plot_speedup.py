#!/usr/bin/env python3
"""Plot RocketKV speedup over full KV, in the style of paper Figure 7(a).

Reads results/efficiency_<prompt_tokens>/*/summary.json. The y value is decode
throughput (avg_tokens_per_sec) divided by the full-KV throughput at the same
prompt length. That is the paper's end-to-end decode speedup: 50 generated
tokens over the timed decode forwards, with prefill and eviction left out.
Pass --metric inference to use total prefill+eviction+decode time instead.

Sequence tick labels use 1024-token units when the length divides evenly.
16384 is 16k. 31744 is 31k.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Same order and colors as Figure 7(a): small budgets sit above large ones.
BUDGET_COLORS = {
    256: "#d62728",
    512: "#1f77b4",
    1024: "#2ca02c",
    2048: "#e377c2",
    4096: "#ffbf00",
}
FALLBACK_COLORS = ("#9467bd", "#8c564b", "#17becf", "#7f7f7f")


def format_length(n: int) -> str:
    if n % 1024 == 0:
        return f"{n // 1024}k"
    return f"{n:,}"


def load_runs(results_root: Path, model: str | None = None, batch_size: int | None = None):
    """Return measurement rows and human-readable skip notes."""
    runs = []
    notes = []
    if not results_root.is_dir():
        raise FileNotFoundError(results_root)
    for directory in sorted(p for p in results_root.iterdir() if p.is_dir()):
        suffix = directory.name.removeprefix("efficiency_")
        if suffix == directory.name or not suffix.isdigit():
            continue
        found = 0
        for path in sorted(directory.glob("**/summary.json")):
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError:
                notes.append(f"skip unreadable summary: {path}")
                continue
            row, note = _row_from_summary(directory, path, data)
            if note:
                notes.append(note)
            if row is None:
                continue
            if model is not None and row["model"] != model:
                continue
            if batch_size is not None and row["batch_size"] != batch_size:
                continue
            runs.append(row)
            found += 1
        if found == 0:
            notes.append(f"{directory.name}: no summary.json")
    if model is None:
        models = sorted({row["model"] for row in runs})
        if len(models) > 1:
            raise SystemExit(f"Multiple models {models}; pass --model")
    if batch_size is None:
        batches = sorted({row["batch_size"] for row in runs})
        if len(batches) > 1:
            raise SystemExit(f"Multiple batch sizes {batches}; pass --batch-size")
    return runs, notes


def _row_from_summary(length_dir: Path, path: Path, data: dict):
    parts = path.relative_to(length_dir).parts
    if len(parts) == 4 and parts[0] == "baseline":
        method, budget_path, model, batch_name = "baseline", None, parts[1], parts[2]
    elif len(parts) == 5 and parts[0] == "rocket" and parts[1].isdigit():
        method, budget_path, model, batch_name = "rocket", int(parts[1]), parts[2], parts[3]
    else:
        return None, f"skip unrecognized layout: {path}"
    if not batch_name.startswith("BS_") or not batch_name.removeprefix("BS_").isdigit():
        return None, f"skip unrecognized batch directory: {path}"
    required = ("method", "prompt_length", "avg_tokens_per_sec", "avg_inference_ms")
    if any(key not in data for key in required):
        return None, f"skip incomplete summary: {path}"
    if data["method"] != method:
        return None, f"skip method mismatch: {path}"
    budget = data.get("token_budget")
    if method == "rocket":
        if not isinstance(budget, int):
            return None, f"skip rocket summary without token_budget: {path}"
        if budget_path is not None and budget != budget_path:
            return None, f"skip budget mismatch: {path}"
    length = int(data["prompt_length"])
    named = int(length_dir.name.removeprefix("efficiency_"))
    note = None
    if length != named:
        note = f"prompt_length {length} disagrees with {length_dir.name}; using the summary"
    return {
        "length": length,
        "method": method,
        "budget": None if method == "baseline" else int(budget),
        "model": model,
        "batch_size": int(batch_name.removeprefix("BS_")),
        "tokens_per_sec": float(data["avg_tokens_per_sec"]),
        "inference_ms": float(data["avg_inference_ms"]),
        "prompt_sha256": data.get("prompt_sha256"),
        "path": str(path),
    }, note


def pair_speedups(runs, metric="decode"):
    """Pair each RocketKV summary with the full-KV summary at the same length."""
    if metric not in ("decode", "inference"):
        raise ValueError("metric must be decode or inference")
    baselines = {}
    rockets = {}
    for row in runs:
        if row["method"] == "baseline":
            key = (row["model"], row["batch_size"], row["length"])
            if key in baselines:
                raise ValueError(f"duplicate baseline for length {row['length']}: {row['path']}")
            baselines[key] = row
        elif row["method"] == "rocket":
            key = (row["model"], row["batch_size"], row["length"], row["budget"])
            if key in rockets:
                raise ValueError(
                    f"duplicate RocketKV-{row['budget']} for length {row['length']}: {row['path']}")
            rockets[key] = row
        else:
            raise ValueError(f"unknown method {row['method']}")

    notes = []
    series = {}
    for (model, batch_size, length, budget), rocket in sorted(rockets.items()):
        base = baselines.get((model, batch_size, length))
        if base is None:
            notes.append(f"skip RocketKV-{budget} at {length}: no baseline summary")
            continue
        if base["tokens_per_sec"] <= 0 or rocket["tokens_per_sec"] <= 0:
            notes.append(f"skip RocketKV-{budget} at {length}: non-positive throughput")
            continue
        if base["inference_ms"] <= 0 or rocket["inference_ms"] <= 0:
            notes.append(f"skip RocketKV-{budget} at {length}: non-positive inference time")
            continue
        if (base.get("prompt_sha256") and rocket.get("prompt_sha256")
                and base["prompt_sha256"] != rocket["prompt_sha256"]):
            notes.append(f"prompt hash differs at {length} for RocketKV-{budget}")
        if metric == "decode":
            speedup = rocket["tokens_per_sec"] / base["tokens_per_sec"]
            rocket_value, base_value = rocket["tokens_per_sec"], base["tokens_per_sec"]
        else:
            speedup = base["inference_ms"] / rocket["inference_ms"]
            rocket_value, base_value = rocket["inference_ms"], base["inference_ms"]
        series.setdefault(budget, []).append({
            "length": length,
            "budget": budget,
            "speedup": speedup,
            "rocket": rocket_value,
            "baseline": base_value,
            "model": model,
        })
    for points in series.values():
        points.sort(key=lambda point: point["length"])
    return series, notes


def plot_speedup(series, output: Path, caption: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    fallback = iter(FALLBACK_COLORS)
    for budget, points in sorted(series.items()):
        color = BUDGET_COLORS.get(budget) or next(fallback, "#333333")
        lengths = [point["length"] for point in points]
        speedups = [point["speedup"] for point in points]
        ax.plot(lengths, speedups, color=color, marker="o", markersize=8,
                linewidth=2, label=f"RocketKV-{budget}")
    lengths = sorted({point["length"] for points in series.values() for point in points})
    speedups = [point["speedup"] for points in series.values() for point in points]
    lo, hi = min(speedups), max(speedups)
    span = max(hi - lo, 0.2)
    if len(lengths) == 1:
        ax.set_xlim(lengths[0] * 0.85, lengths[0] * 1.15)
    else:
        pad = (lengths[-1] - lengths[0]) * 0.08
        ax.set_xlim(lengths[0] - pad, lengths[-1] + pad)
    ax.set_xticks(lengths)
    ax.set_xticklabels([format_length(n) for n in lengths])
    ax.set_ylim(min(1.0, lo) - span * 0.08, hi + span * 0.18)
    ax.set_xlabel("Sequence Length", fontsize=14)
    ax.set_ylabel("Speedup over Full-KV", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(loc="upper left", fontsize=11, frameon=True, edgecolor="0.3")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="Directory that contains efficiency_<length> folders")
    parser.add_argument("--output", type=Path, default=ROOT / "visualization" / "efficiency_speedup.png")
    parser.add_argument("--model", help="Model directory name. Required when several models are present")
    parser.add_argument("--batch-size", type=int, help="Required when several batch sizes are present")
    parser.add_argument("--metric", choices=("decode", "inference"), default="decode",
                        help="decode: generation tokens/sec (paper Figure 7a). "
                             "inference: full prefill + eviction + decode time")
    parser.add_argument("--caption", default="(a) End-to-end decode speedup")
    args = parser.parse_args()
    runs, notes = load_runs(args.results, args.model, args.batch_size)
    series, pair_notes = pair_speedups(runs, args.metric)
    for note in notes + pair_notes:
        print(note, file=sys.stderr)
    if not series:
        raise SystemExit("No baseline and RocketKV pairs to plot")
    unit = "tok/s" if args.metric == "decode" else "inference ms"
    print(f"{'length':>8} {'budget':>8} {'speedup':>8} {'rocket':>12} {'full_kv':>12}  {unit}")
    for budget, points in sorted(series.items()):
        for point in points:
            print(f"{point['length']:8d} {budget:8d} {point['speedup']:8.3f} "
                  f"{point['rocket']:12.3f} {point['baseline']:12.3f}")
    plot_speedup(series, args.output, args.caption)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
