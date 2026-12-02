#!/usr/bin/env python3
"""Download Hugging Face safetensors, then run llama.cpp's HF-to-GGUF converter."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

# Short local names keep result paths and shell scripts short.
MODELS = {
    "meta-llama/Llama-3.2-3B-Instruct": {
        "short_name": "Llama-3.2-3B-Instruct",
        "default_outtype": "f16",
    },
    "RedHatAI/Llama-3.2-3B-Instruct-FP8": {
        "short_name": "Llama-3.2-3B-Instruct-FP8",
        # Metal has no F8_E4M3 mul_mat; default to Q8_0 via --fp8-as-q8.
        # Use --outtype auto without --fp8-as-q8 to keep native F8_E4M3.
        "default_outtype": "auto",
        "default_fp8_as_q8": True,
    },
}


def _gguf_stem(short_name: str, outtype: str, fp8_as_q8: bool) -> str:
    if fp8_as_q8:
        return f"{short_name}-Q8_0"
    if outtype == "auto":
        return short_name if short_name.endswith("-FP8") else f"{short_name}-F16"
    return f"{short_name}-{outtype.upper()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="meta-llama/Llama-3.2-3B-Instruct",
        choices=sorted(MODELS),
        help="Hugging Face model id to download and convert",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Local directory for HF files and GGUF output")
    parser.add_argument("--revision", default="main", help="Resolved to an immutable HF commit before download")
    parser.add_argument(
        "--outtype",
        default=None,
        choices=["f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0", "auto"],
        help="GGUF tensor type (default depends on --model)",
    )
    parser.add_argument(
        "--fp8-as-q8",
        action="store_true",
        help="Dequantize FP8 weights to Q8_0 instead of preserving F8_E4M3",
    )
    parser.add_argument("--check-only", action="store_true", help="Check access and disk space without downloading weights")
    args = parser.parse_args()
    from huggingface_hub import HfApi, get_hf_file_metadata, get_token, hf_hub_url, snapshot_download

    spec = MODELS[args.model]
    short_name = spec["short_name"]
    outtype = args.outtype or spec["default_outtype"]
    fp8_as_q8 = bool(args.fp8_as_q8 or spec.get("default_fp8_as_q8"))
    directory = (args.model_dir or (ROOT / "models" / short_name)).resolve()
    gguf_name = _gguf_stem(short_name, outtype, fp8_as_q8) + ".gguf"

    info = HfApi().model_info(args.model, revision=args.revision, files_metadata=True)
    shards = [f for f in info.siblings if f.rfilename.endswith(".safetensors") and "/" not in f.rfilename]
    if not shards or any(f.size is None for f in shards):
        raise RuntimeError("Model metadata did not include safetensors shard sizes")
    source_bytes = sum(f.size for f in shards)
    directory.mkdir(parents=True, exist_ok=True)
    existing = sum((directory / f.rfilename).stat().st_size for f in shards if (directory / f.rfilename).is_file())
    # F16 from BF16 needs ~1x source; FP8 preserve / Q8 needs ~1x; FP8->F16 needs more headroom.
    output_factor = 1.6 if outtype in ("f16", "bf16", "f32") and "FP8" in short_name and not fp8_as_q8 else 1.0
    needed = max(0, source_bytes - existing) + int(source_bytes * output_factor) + 1024**3
    available = shutil.disk_usage(directory).free
    print(f"Source: {args.model}@{info.sha}", flush=True)
    print(
        f"Safetensors: {source_bytes / 1024**3:.2f} GiB; additional space needed: {needed / 1024**3:.2f} GiB; "
        f"free: {available / 1024**3:.2f} GiB; outtype={outtype}; fp8_as_q8={fp8_as_q8}",
        flush=True,
    )
    # Probe a small file so gated models fail early when the token lacks access.
    get_hf_file_metadata(hf_hub_url(args.model, "config.json", revision=info.sha), token=get_token())
    if available < needed:
        raise RuntimeError(f"Insufficient space for safetensors and {outtype} GGUF; choose another --model-dir or free disk space")
    if args.check_only:
        return
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(
            "Install converter dependencies first: "
            "python -m pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
        )
    output = directory / gguf_name
    if output.exists():
        raise RuntimeError(f"Output already exists: {output}; preserve or move it before converting again")
    snapshot_download(
        args.model,
        revision=info.sha,
        local_dir=directory,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt"],
        ignore_patterns=["original/*"],
    )
    partial = output.with_suffix(".partial.gguf")
    convert_cmd = [
        sys.executable,
        str(ROOT / "llama.cpp/convert_hf_to_gguf.py"),
        str(directory),
        "--outtype",
        outtype,
        "--outfile",
        str(partial),
    ]
    if fp8_as_q8:
        convert_cmd.append("--fp8-as-q8")
    subprocess.run(convert_cmd, check=True)
    partial.replace(output)
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    manifest = {
        "model_id": args.model,
        "revision": info.sha,
        "outtype": outtype,
        "fp8_as_q8": fp8_as_q8,
        "gguf": output.name,
        "gguf_bytes": output.stat().st_size,
        "gguf_sha256": digest.hexdigest(),
        "converter_revision": subprocess.check_output(
            ["git", "-C", str(ROOT / "llama.cpp"), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Converted: {output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Model preparation failed: {exc}")
