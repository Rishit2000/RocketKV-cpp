"""C++ runner backend used by the upstream RocketKV evaluation scripts."""
from __future__ import annotations

import os
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from eval_suite.runner import execute_runner_batch
from pipeline.evaluation_records import annotate, failure_reason, write_records

ROOT = Path(__file__).resolve().parents[1]

# Hugging Face model id -> default local GGUF path (override with ROCKETKV_MODEL).
MODEL_GGUF = {
    "meta-llama/Llama-3.2-3B-Instruct": ROOT
    / "models"
    / "Llama-3.2-3B-Instruct"
    / "Llama-3.2-3B-Instruct-F16.gguf",
    # Metal has no F8_E4M3 mul_mat; prefer Q8_0 produced from the RedHat FP8 checkpoint.
    "RedHatAI/Llama-3.2-3B-Instruct-FP8": ROOT
    / "models"
    / "Llama-3.2-3B-Instruct-FP8"
    / "Llama-3.2-3B-Instruct-FP8-Q8_0.gguf",
}
DEFAULT_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
DEFAULT_MODEL = MODEL_GGUF[DEFAULT_MODEL_ID]
DEFAULT_RUNNER = ROOT / "runner"

# Llama-3.2-3B-Instruct attention layout (needed by upstream compress()).
LLAMA32_3B_CONFIG = SimpleNamespace(num_attention_heads=24, num_key_value_heads=8)


class RunnerModel:
    """Stand-in for the Hugging Face model object expected by upstream scripts."""

    def __init__(self, model_path: Path, runner_path: Path, pipeline_params: Dict[str, Any]):
        self.model_path = Path(model_path)
        self.runner_path = Path(runner_path)
        self.pipeline_params = pipeline_params
        self.config = LLAMA32_3B_CONFIG

    def eval(self):
        return self


def resolve_model_path(pipeline_params: Optional[Dict[str, Any]] = None) -> Path:
    env = os.environ.get("ROCKETKV_MODEL")
    if env:
        return Path(env)
    model_name = None
    if pipeline_params:
        model_name = pipeline_params.get("model_name")
    if model_name and model_name in MODEL_GGUF:
        return MODEL_GGUF[model_name]
    return DEFAULT_MODEL


def resolve_runner_path() -> Path:
    env = os.environ.get("ROCKETKV_RUNNER")
    if env:
        return Path(env)
    return DEFAULT_RUNNER


def resolve_tokenizer_dir(pipeline_params: Dict[str, Any], model_path: Path) -> Path:
    env = os.environ.get("ROCKETKV_TOKENIZER")
    if env:
        return Path(env)
    # Prefer the local conversion directory next to the GGUF.
    if (model_path.parent / "tokenizer.json").exists() or (model_path.parent / "tokenizer_config.json").exists():
        return model_path.parent
    name = pipeline_params.get("tokenizer_name") or pipeline_params.get("model_name")
    return Path(name)


def initialize_model_tokenizer(pipeline_config: Dict[str, Any]):
    from transformers import AutoTokenizer

    model_path = resolve_model_path(pipeline_config)
    runner_path = resolve_runner_path()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"GGUF model not found at {model_path}. "
            "Run scripts/dataset_prep/hf_to_gguf.py or set ROCKETKV_MODEL."
        )
    if not runner_path.is_file():
        raise FileNotFoundError(f"Runner not found at {runner_path}. Build with: make runner (or set ROCKETKV_RUNNER).")
    tokenizer_dir = resolve_tokenizer_dir(pipeline_config, model_path)
    local_only = (tokenizer_dir / "tokenizer.json").exists() or (tokenizer_dir / "tokenizer_config.json").exists()
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=local_only, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = RunnerModel(model_path, runner_path, pipeline_config)
    return model, tokenizer


def strip_bos(tokenizer, prompt: str) -> str:
    # runner.cpp adds BOS during tokenization; avoid adding it twice.
    if getattr(tokenizer, "bos_token", None) and prompt.startswith(tokenizer.bos_token):
        return prompt[len(tokenizer.bos_token) :]
    return prompt


def run_prompts(
    model: RunnerModel,
    prompts: List[str],
    max_new_tokens: int,
    pipeline_params: Dict[str, Any],
    checkpoint_path: Optional[Path] = None,
    sample_metadata: Optional[List[Dict[str, Any]]] = None,
    record_failures: bool = False,
) -> List[Dict[str, Any]]:
    context_len = int(os.environ.get("ROCKETKV_CONTEXT_LEN", pipeline_params.get("model_max_len", 8192)))
    n_ctx = context_len + max_new_tokens
    method = pipeline_params.get("method", "rocket")
    enable_rocket = method != "baseline"
    token_budget = pipeline_params.get("token_budget", 1024)
    window_size = int(pipeline_params.get("window_size", 32) or 32)
    kernel_size = int(pipeline_params.get("kernel_size", 63) or 63)
    samples = [
        {"sample_id": idx + 1, "prompt": prompt, "max_tokens": max_new_tokens}
        for idx, prompt in enumerate(prompts)
    ]
    metadata = sample_metadata if sample_metadata is not None else [{} for _ in samples]
    if len(metadata) != len(samples):
        raise ValueError('Sample metadata count differs from prompt count')
    options = dict(
        token_budget=token_budget if enable_rocket else "N/A", enable_rocket=enable_rocket,
        n_ctx=n_ctx, context_len=context_len, window_size=window_size, kernel_size=kernel_size,
    )
    results = []
    signature = None
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        # Refuse stale checkpoints after a model, runner, workload, or policy change.
        files = [model.model_path, model.runner_path, *sorted((ROOT / "llama.cpp/build/bin").glob("*.dylib"))]
        identity = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
        signature = hashlib.sha256(json.dumps([identity, options, samples], sort_keys=True).encode()).hexdigest()
        if checkpoint_path.exists():
            saved = json.loads(checkpoint_path.read_text())
            if saved.get("signature") != signature:
                raise ValueError(f"Checkpoint settings differ: {checkpoint_path}. Use a new output directory.")
            results = saved["results"]
            if len(results) > len(samples) or any(row.get("sample_id") != i + 1 for i, row in enumerate(results)):
                raise ValueError(f"Invalid checkpoint sample IDs: {checkpoint_path}")
    batch_size = int(os.environ.get("ROCKETKV_RUNNER_BATCH_SIZE", "16")) if checkpoint_path else max(1, len(samples))
    if batch_size <= 0:
        raise ValueError("ROCKETKV_RUNNER_BATCH_SIZE must be positive")
    if record_failures:
        results = [annotate(row, metadata[i], context_len) for i, row in enumerate(results)]
        if checkpoint_path is not None:
            write_records(checkpoint_path, samples, results, metadata, context_len)

    def execute(batch):
        try:
            outputs = execute_runner_batch(
                str(model.runner_path.resolve()), str(model.model_path.resolve()), "f16", batch, **options,
            )
            if len(outputs) != len(batch) or any(row.get("sample_id") != sample["sample_id"] for row, sample in zip(outputs, batch)):
                raise RuntimeError("Runner returned missing or out-of-order sample IDs")
            if any(row.get("metrics", {}).get("prompt_tokens", 0) <= 0 for row in outputs):
                raise RuntimeError("Runner returned invalid inference metrics")
            return outputs
        except RuntimeError as error:
            if not record_failures:
                raise
            if len(batch) > 1:
                # Isolate a failed prompt so healthy samples still get evaluated.
                middle = len(batch) // 2
                recovered = execute(batch[:middle]) + execute(batch[middle:])
                for row in recovered:
                    row.setdefault('attempt_history', []).insert(0, {'status': 'batch_failed_retrying', 'reason': failure_reason(error)})
                return recovered
            return [{'sample_id': batch[0]['sample_id'], 'generated': None, 'metrics': {},
                     'status': 'failed', 'reason': failure_reason(error)}]

    while len(results) < len(samples):
        batch = samples[len(results):len(results) + batch_size]
        outputs = execute(batch)
        if record_failures:
            outputs = [annotate(row, metadata[row['sample_id'] - 1], context_len) for row in outputs]
        results.extend(outputs)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"signature": signature, "results": results}, indent=2) + "\n")
            temporary.replace(checkpoint_path)
            if record_failures:
                write_records(checkpoint_path, samples, results, metadata, context_len)
            print(f"Checkpoint: {len(results)}/{len(samples)} samples -> {checkpoint_path}", flush=True)
    return results
