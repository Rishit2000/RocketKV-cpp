# Safetensors conversion, LongBench, RULER, and efficiency

This tree follows [NVlabs/RocketKV](https://github.com/NVlabs/RocketKV) as closely as possible.
Bash launchers and `pipeline/` entry points match upstream; generation calls the local C++ `runner`.

## Prepare the original model

```bash
python3.12 -m venv .venv-longbench
.venv-longbench/bin/python -m pip install -r scripts/longbench/requirements.txt
.venv-longbench/bin/hf auth login
.venv-longbench/bin/python scripts/dataset_prep/hf_to_gguf.py --check-only
.venv-longbench/bin/python -m pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
.venv-longbench/bin/python scripts/dataset_prep/hf_to_gguf.py
make runner
```

### RedHatAI FP8 weights

`RedHatAI/Llama-3.2-3B-Instruct-FP8` is a public compressed-tensors FP8 checkpoint.
Apple Metal has no `F8_E4M3` matmul, so the default conversion writes Q8_0
(`Llama-3.2-3B-Instruct-FP8-Q8_0.gguf`) via `--fp8-as-q8`.

```bash
.venv-longbench/bin/python scripts/dataset_prep/hf_to_gguf.py \
  --model RedHatAI/Llama-3.2-3B-Instruct-FP8 --check-only
.venv-longbench/bin/python scripts/dataset_prep/hf_to_gguf.py \
  --model RedHatAI/Llama-3.2-3B-Instruct-FP8
```

Optional: keep native FP8 with `--outtype auto` and no `--fp8-as-q8`
(writes `Llama-3.2-3B-Instruct-FP8.gguf`; slow on Metal until F8 kernels exist).

## LongBench

On a 16 GB Mac, run the F16 GGUF with an explicit 8K prompt limit and the
1024-token RocketKV budget (these are separate settings):

```bash
.venv-longbench/bin/python scripts/longbench/evaluate.py \
  --output-root results/longbench_fp16_budget1024 --budget 1024 --context-len 8192
```

This runs all examples from all 16 English tasks. Add `--num-samples 1` for a
smoke run, or `--tasks hotpotqa trec` for selected tasks. Rerun the same command
to resume completed batches. Checkpoints reject changed prompts, settings,
model files, or runner/library files; use a new output root after such changes.
`job_status.json` records task progress. Predictions retain inference metrics.

Every prompt is listed in `evaluation_records.jsonl`, including pending, failed,
and skipped prompts. `evaluation_accounting.json` reports total, evaluated,
truncated, failed, skipped, and pending counts plus scoring denominators by task.
Truncated samples are a subset of evaluated samples. Failures have a reason
(`oom`, `context_limit`, or `inference_failure`), a null prediction/score, and are
excluded from scoring. A failed batch is split to isolate failing prompts.
Original and evaluated prompt lengths and middle-truncation details are stored
per sample; unevaluated lengths remain null with an explanation. Empty text from
a successful EOS response remains a valid prediction.

An 8K run is explicitly labeled as differing from `reference-results`, whose
context ceiling is 127500. Even an untruncated short prompt in the 8K run is not
labeled as a run at reference settings. Do not compare its aggregate score as if
the context policies matched. `scoring_accounting.json` and the LongBench summary
also include the context policy and scoring denominators.

The runner sizes its allocated context to each batch's actual token count while
preserving the requested truncation limit. Completed batches are checkpointed
every 16 samples (`ROCKETKV_RUNNER_BATCH_SIZE` overrides this). Inference errors
stop the run instead of being scored as empty predictions. Keep this distinction
in mind when comparing with older runs that encountered GPU memory errors.
`kv_cache_mb` estimates the live tokens' KV size; eviction does not shrink the
preallocated cache. `allocated_context` records the actual context capacity and
is useful for checking allocation reductions. Neither metric measures peak RSS.

```bash
.venv-longbench/bin/python scripts/dataset_prep/download_longbench.py
PYTHON=.venv-longbench/bin/python bash scripts/longbench/llama3.2-3b-instruct.sh rocket results 1024
```

FP8:

```bash
PYTHON=.venv-longbench/bin/python bash scripts/longbench/llama3.2-3b-instruct-fp8.sh rocket results 1024
```

Outputs: `results/longbench/rocket/1024/Llama-3.2-3B-Instruct/<task>/` with the same filenames as upstream.
FP8 outputs use `Llama-3.2-3B-Instruct-FP8` in the path.

## RULER

Prepare Paul Graham essays / QA sources used by the synthetic generators:

```bash
bash scripts/dataset_prep/download_ruler.sh
```

Run (same CLI as upstream; lengths 16K/32K/64K/96K and all 13 synthetic tasks):

```bash
PYTHON=.venv-longbench/bin/python bash scripts/ruler/llama3.2-3b-instruct.sh rocket results 1024
PYTHON=.venv-longbench/bin/python bash scripts/ruler/llama3.2-3b-instruct-fp8.sh rocket results 1024
```

Each call goes through `pipeline/inf_stream_llm/main.py` with `--dataset` and `--max_seq_length`.
`eval_ruler.py` prepares `validation.jsonl`, runs the C++ runner, then scores with
`eval/ruler_utils/eval/evaluate.py`.

Outputs: `results/ruler_<len>/rocket/1024/Llama-3.2-3B-Instruct/`.
FP8 outputs use `Llama-3.2-3B-Instruct-FP8` in the path.

Single-task example:

```bash
PYTHON=.venv-longbench/bin/python pipeline/inf_stream_llm/main.py \
  --method rocket --token_budget 1024 \
  --dataset niah_single_1 --max_seq_length 16000 \
  --exp_desc ruler_niah_single_1_Llama-3.2-3B-Instruct_rocket_1024 \
  --pipeline_config_dir config/pipeline_config/ruler/Llama-3.2-3B-Instruct.json \
  --eval_config_dir config/eval_config/ruler.json \
  --output_folder_dir results/ruler_16000/rocket/1024/Llama-3.2-3B-Instruct/
```

## Efficiency

The workload follows [NVlabs/RocketKV's efficiency benchmark](https://github.com/NVlabs/RocketKV/blob/main/gpt-fast/generate.py):

- Lengths 16384, 31744, 65536, 96256; batch size 1.
- Raw random token IDs uniformly drawn from [0, 1024), without a BOS token or
  tokenization round trip. Seed 1234 makes the input identical between methods.
- 50 generated tokens, ignoring EOS, with top-k 200 and temperature 0.8.
- One discarded warmup (`--compile`) followed by three measured repetitions,
  all in one runner process with the model/context kept loaded. No saved inference
  results are reused. Errors stop the sweep.
- As upstream, throughput divides 50 tokens by the time for the 49 decode
  forwards after the first token is sampled from prefill logits. Prefill and
  eviction are excluded from this throughput and reported separately.

```bash
PYTHON=.venv-longbench/bin/python bash scripts/efficiency/llama3.2-3b-instruct-fp8.sh baseline results
PYTHON=.venv-longbench/bin/python bash scripts/efficiency/llama3.2-3b-instruct-fp8.sh rocket results 1024
```

Use `llama3.2-3b-instruct.sh` for the F16 model. Outputs retain the upstream layout:
`results/efficiency_<len>/<method>/[<budget>/]<model>/BS_1/`, containing
`results.log` and `summary.json` with measured samples, prompt hash and settings.

Single length, or paired baseline/RocketKV comparison:

```bash
.venv-longbench/bin/python scripts/efficiency/generate.py --compile \
  --model_name RedHatAI/Llama-3.2-3B-Instruct-FP8 \
  --prompt 16384 --rocket --token_budget 1024 --output results/efficiency_single.json
.venv-longbench/bin/python scripts/efficiency/compare_mac.py \
  --model-name RedHatAI/Llama-3.2-3B-Instruct-FP8 --token-budget 1024
```

`compare_mac.py` uses the same protocol and defaults; `--lengths` allows a smaller
explicit sweep. Large contexts require enough unified memory for the full cache.

The shell interface and output layout follow the original paper's scripts:
`baseline OUTPUT_ROOT` or `rocket OUTPUT_ROOT TOKEN_BUDGET`. Individual runs also
accept the upstream flags `--compile`, `--batch_size`, `--num_samples`,
`--max_new_tokens`, `--prompt`, `--top_k`, `--temperature`, `--rocket`, and
`--token_budget`. `--checkpoint_path` selects a local **GGUF**, replacing the
upstream PyTorch `model.pth` checkpoint:

```bash
.venv-longbench/bin/python scripts/efficiency/generate.py --compile \
  --batch_size 1 --prompt 16384 --num_samples 3 --max_new_tokens 50 \
  --checkpoint_path models/Llama-3.2-3B-Instruct-FP8/Llama-3.2-3B-Instruct-FP8-Q8_0.gguf \
  --rocket --token_budget 256 --output results/efficiency_single.json
```

macOS measurements are enabled by default:

- Inside the runner, Mach `task_info(TASK_VM_INFO)` samples process physical
  footprint, resident bytes and compressed bytes every 10 ms, plus each phase's
  start/end. Prefill, eviction and decode have separate sampled peaks. These
  overlapping counters must not be added together. Phase samples include the
  process's existing memory, rather than only the allocations made in that phase.
- `peak_prefill_memory_bytes` and `peak_decode_memory_bytes` are the **mean of
  measured per-repetition peak physical footprints**, following upstream's
  aggregation convention. `max_decode_memory_bytes` is also reported. The warmup
  repetition is excluded from these statistics, but its allocations can remain
  resident. Short allocation spikes between samples may be missed.
  `peak_decode_resident_bytes` also reports mean peak RSS, including resident
  clean mapped model pages that footprint can exclude; the comparison reports
  `decode_resident_save_pct` alongside physical-footprint savings.
- `/usr/bin/time -l` records whole-runner peak RSS and footprint when available,
  page faults and swaps. Its scope includes loading, warmup and all repetitions;
  it is not a decode-only peak. `vm_stat` and `sysctl vm.swapusage` snapshots before
  and after the process record system memory context and swap activity. These
  snapshots include other applications and are not attributed to RocketKV.
- Synchronized prefill, eviction, TTFT, decode and full inference latency are
  reported separately. `avg_decode_forward_ms` divides by 49 actual forwards;
  the upstream throughput convention still divides 50 generated tokens by the
  decode duration. Process wall time additionally includes loading and warmup.
- `compare_mac.py` reports decode/inference speedups and measured decode footprint
  saving against baseline. Negative savings are preserved. Each method runs in
  a fresh process with its own warmup. Results include hardware, prompt hash,
  runner hash and model size/mtime. Full phase samples remain in the JSON.

Use `--no-measure-memory` with either Python entry point for a latency-only
control; the 10 ms sampling thread can affect timing. Mac GPU access may require
running outside a restricted sandbox. Missing Mach measurements on macOS fail
the benchmark instead of silently substituting KV estimates. Unavailable
utility counters remain null or carry their command error.

This matches the workload and throughput convention, not NVIDIA's execution
backend: the paper's efficiency experiment uses FP16 Llama-3.1-8B on A100/H100;
this port uses the selected GGUF, F16 KV and llama.cpp/Metal. Random-number
generators and sampling implementations differ, so generated sequences are not
bit-identical to PyTorch. The prompt IDs are deterministic locally; upstream
constructs its random prompt before setting the sampling seed.

macOS process footprint is not equivalent to CUDA allocator bytes and does not
include every clean file-backed mapping in the same way as RSS. Neither is an
exclusive GPU-memory counter. Do not sum CPU and GPU accounting on unified
memory. Eviction does not shrink this runner's preallocated KV buffer: actual
footprint savings may be small or negative despite a much smaller live token
set. Live prompt KV estimates remain labeled separately and are never used to
compute measured footprint savings.

## Environment overrides

- `PYTHON` – interpreter (default `python`)
- `ROCKETKV_MODEL` – path to the GGUF (overrides model_name lookup)
- `ROCKETKV_MODEL_NAME` – Hugging Face id for efficiency `generate.py` default
- `ROCKETKV_RUNNER` – path to the `runner` binary
- `ROCKETKV_TOKENIZER` – tokenizer directory
- `ROCKETKV_CONTEXT_LEN` – prompt truncation length override

## What changed vs NVlabs/RocketKV

| Kept exact / nearly exact | Replaced for C++ runner |
| --- | --- |
| `scripts/longbench|ruler|efficiency/*.sh` (model name + PYTHON) | `pipeline/runner_backend.py` |
| `pipeline/main_utils.py`, `eval/ruler_utils/*` | `infllm_utils.get_pred` / `scripts/efficiency/generate.py` call `runner` |
| `config/pipeline_config/*`, `config/eval_config/*` | no InfLLM / gpt-fast / CUDA generate path |
