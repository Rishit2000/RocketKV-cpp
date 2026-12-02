# RocketKV-cpp: Two-Stage KV Cache Compression in llama.cpp

High-performance C++ implementation of **RocketKV** integrated with [`llama.cpp`](https://github.com/ggerganov/llama.cpp) for low-latency, memory-efficient LLM inference on consumer-edge devices (Apple Silicon Metal GPU).

---

## Repository Structure

For the commands that produced `results/longbench`, see
[Reproduce `results/longbench`](#reproduce-resultslongbench).
RULER, efficiency, and the 8K LongBench path are in [scripts/README.md](scripts/README.md).

```
RocketKV-cpp/
├── rocket.h / rocket.cpp       # Core RocketKV eviction algorithms (C++17)
├── runner.cpp                  # C++ batch inference runner linked to llama.cpp/GGML
├── test_rocket.cpp             # Unit tests for RocketKV kernel operations
├── Makefile                    # Build scripts for Metal and CPU compilation
├── eval.py                     # CLI benchmark driver
├── eval_suite/                 # Benchmarking orchestration & scoring engine
│   ├── engine.py               # Metric aggregation & comparison table renderer
│   ├── runner.py               # Process batch runner client
│   ├── datasets.py             # LongBench loader & RULER procedural generator
│   ├── metrics.py              # Official scoring metrics (F1, ROUGE, EM, etc.)
│   └── config.py               # Declarative JSON configuration parser
├── configs/                    # Experiment configuration files
│   ├── longbench.json          # Standard LongBench evaluation (6 tasks, 8k context)
│   ├── ruler.json              # NVIDIA RULER synthetic benchmark (13 tasks)
│   └── default.json            # Fast sanity check config
├── scripts/
│   ├── download_model.sh       # Script to fetch Llama-3.2 GGUF weights
│   ├── download_longbench.sh   # Script to download LongBench JSONL datasets
│   └── prepare_ruler_data.py   # RULER synthetic dataset generator
└── environment.yml             # Conda environment definition
```

---

## Step-by-Step Setup & Quickstart

### 1. Clone the Repository

```bash
git clone --recurse-submodules https://github.com/Rishit2000/RocketKV-cpp.git
cd RocketKV-cpp
```

### 2. Set Up the Python Environment

Using Conda:

```bash
conda env create -f environment.yml
conda activate rocketkv
```

Or using standard `pip`:

```bash
pip install datasets transformers tiktoken numpy
```

---

### 3. Initialize and Build the `llama.cpp` Fork

RocketKV dynamically links against the pinned [`kworathur/llama.cpp`](https://github.com/kworathur/llama.cpp) fork, which contains the HSA graph and CPU/Metal backend support. Initialize the submodule and build its shared libraries from the repository root:

```bash
git submodule update --init --recursive

cmake -S llama.cpp -B llama.cpp/build \
  -DGGML_METAL=ON -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build llama.cpp/build --target llama --config Release -j
```

---

### 4. Build the RocketKV Runner

Compile the C++ runner binary using the provided `Makefile`:

```bash
make runner
```

To run unit tests verifying the RocketKV eviction kernel:

```bash
make test_rocket
./test_rocket
```

---

### 5. Download Model Weights

Download the quantized `Llama-3.2-3B-Instruct-Q8_0.gguf` model using the helper script:

```bash
bash scripts/download_model.sh
```

*(Alternatively, download any compatible Llama-3.2 GGUF file from Hugging Face into the root directory.)*

---

### 6. Prepare Evaluation Datasets

Because raw dataset files are large, they are excluded from Git and should be fetched or generated locally:

#### A. LongBench Datasets (Official)
Download all official LongBench JSONL evaluation sets directly from Hugging Face into `data/longbench/`:

```bash
bash scripts/download_longbench.sh
```

#### B. NVIDIA RULER Benchmark (Synthetic)
Generate the 13 official RULER tasks (500 samples per task at 8,192 context length) into `data/ruler/`:

```bash
python3 scripts/prepare_ruler_data.py --context-len 8192 --num-samples 500
```

*(Note: If `data/ruler/` is not pre-generated, `eval.py` will also generate the required evaluation samples procedurally on-the-fly.)*

---

### 7. Run Evaluation Benchmarks

#### LongBench Evaluation
To evaluate across LongBench tasks comparing `full-kv`, `quantized-kv (q8_0)`, and `rocket-kv` (budgets 512, 1024, 2048):

```bash
python3 eval.py configs/longbench.json
```

#### NVIDIA RULER Benchmark
To run the RULER synthetic long-context evaluation suite:

```bash
python3 eval.py configs/ruler.json
```

---

## Benchmark Configuration

All benchmark parameters are defined in declarative JSON files under `configs/`:

```json
{
  "model": {
    "path": "Llama-3.2-3B-Instruct-Q8_0.gguf",
    "runner": "./runner",
    "max_tokens": 32,
    "n_ctx": 9216
  },
  "benchmark": {
    "suite": "longbench",
    "tasks": ["2wikimqa", "qasper", "multi_news", "trec"],
    "context_len": 8192,
    "num_samples": 30
  },
  "attention": {
    "attn_type": "all",
    "kv_type": "q8_0",
    "budget": [512, 1024, 2048],
    "window_size": 32,
    "kernel_size": 63
  },
  "management": {
    "output_dir": "results/longbench",
    "data_dir": "data"
  }
}
```

---

## Reproduce `results/longbench`

The scored LongBench trees in this repository are the full 16-task English run
for `RedHatAI/Llama-3.2-3B-Instruct-FP8`. The context limit is 127500 tokens
(`model_max_len` in `config/pipeline_config/longbench/Llama-3.2-3B-Instruct-FP8.json`).
Do not set `ROCKETKV_CONTEXT_LEN`. An 8K run writes a different directory and is
not this result set.

Completed outputs:

- `results/longbench/baseline/Llama-3.2-3B-Instruct-FP8/`
- `results/longbench/rocket/256/Llama-3.2-3B-Instruct-FP8/`
- `results/longbench/rocket/512/Llama-3.2-3B-Instruct-FP8/`
- `results/longbench/rocket/1024/Llama-3.2-3B-Instruct-FP8/`

Each directory contains `longbench_result_summary.json`.

This branch records `llama.cpp` as a submodule of
[`kworathur/llama.cpp`](https://github.com/kworathur/llama.cpp), branch
`rocketkv-hsa`, at commit `9054fa5018d3927e7852c68ee2fe0d70c147553f`.
Check out that pin, then build the shared libraries and `./runner` (steps 3 and 4):

```bash
git submodule update --init --recursive
```

`git submodule update --init` checks out the commit stored in this branch.
The cmake and `make runner` commands are in steps 3 and 4.

### Download the model weights

`RedHatAI/Llama-3.2-3B-Instruct-FP8` is a public compressed-tensors FP8 checkpoint.
Apple Metal has no `F8_E4M3` matmul, so the default conversion writes Q8_0.
The runner loads that file for this model id.

```bash
python3.12 -m venv .venv-longbench
.venv-longbench/bin/python -m pip install -r scripts/longbench/requirements.txt
.venv-longbench/bin/python -m pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
.venv-longbench/bin/python scripts/dataset_prep/hf_to_gguf.py \
  --model RedHatAI/Llama-3.2-3B-Instruct-FP8 --check-only
.venv-longbench/bin/python scripts/dataset_prep/hf_to_gguf.py \
  --model RedHatAI/Llama-3.2-3B-Instruct-FP8
```

Weights and tokenizer files are stored in `models/Llama-3.2-3B-Instruct-FP8/`.
The GGUF used by the evaluation is
`models/Llama-3.2-3B-Instruct-FP8/Llama-3.2-3B-Instruct-FP8-Q8_0.gguf`.
`--check-only` verifies access and free disk space and does not download weights.
The converter refuses to overwrite an existing GGUF.

### Download the LongBench data

The evaluation reads Hugging Face disk copies under `dataset/longbench/`:

```bash
.venv-longbench/bin/python scripts/dataset_prep/download_longbench.py
```

### Run the evaluation

Each command runs all 16 English tasks, then writes `longbench_result_summary.json`.
Run them from the repository root after `make runner`.

```bash
PYTHON=.venv-longbench/bin/python bash scripts/longbench/llama3.2-3b-instruct-fp8.sh baseline results
PYTHON=.venv-longbench/bin/python bash scripts/longbench/llama3.2-3b-instruct-fp8.sh rocket results 256
PYTHON=.venv-longbench/bin/python bash scripts/longbench/llama3.2-3b-instruct-fp8.sh rocket results 512
PYTHON=.venv-longbench/bin/python bash scripts/longbench/llama3.2-3b-instruct-fp8.sh rocket results 1024
```

A second run of the same command continues from `runner_checkpoint.json` when the
model file, runner, prompts, and settings are unchanged. A changed model or runner
needs a new output directory. The checkpoint check rejects a signature mismatch.

---

## Citation & References

- **RocketKV Paper**: *Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression* ([arXiv:2502.14051](https://arxiv.org/abs/2502.14051), ICML 2025).
- **llama.cpp**: *LLM inference in C/C++* by Georgi Gerganov and contributors ([github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)).

