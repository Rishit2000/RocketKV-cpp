# RocketKV-cpp

RocketKV-cpp runs [RocketKV](https://arxiv.org/abs/2502.14051), a training-free two-stage KV-cache compression method, inside `llama.cpp` on Apple silicon. Both stages run on the GPU as custom Metal kernels:

- **Stage 1** (once, after prefill) scores every prompt token with the last 32 prompt queries and permanently evicts the unimportant ones from the KV cache.
- **Stage 2** (every decode step, every layer) is hybrid sparse attention: it estimates chunk importance in a reduced space, selects the top-$k$ tokens, and computes exact attention over them only.

The full write-up is [`report/report.pdf`](report/report.pdf).

## Results

Llama-3.2-3B-Instruct (Q8_0 weights, F16 KV cache) on an Apple M5 Ultra, token budget 1024:

| | Full KV | RocketKV |
|---|---|---|
| Decode latency at 32K context | 9.09 ms/token | 7.16 ms/token (1.27×) |
| Decode latency at 128K context | 21.89 ms/token | 7.51 ms/token (2.91×) |
| LongBench (16 tasks, 32K) | 44.9 | 43.6 (−1.4) |
| RULER (5 tasks, 2K–32K) | 79.5 | 71.9 (−7.5, almost all from multi-key retrieval) |

The Metal kernels are 33–115× faster than the CPU reference and produce identical generations.

### Where the results are

All raw results of the report are in [`results/a106/bench/`](results/a106/bench/), one directory per experiment. [`results/a106/bench/report.md`](results/a106/bench/report.md) has every table computed from them. `MACHINE.txt` and `SOURCE_COMMIT` record the machine and the code version.

| Report | Directory in `results/a106/bench/` | Content |
|---|---|---|
| Table 4, Figure 2 (decode latency) | `latency/`, `latency_128k/` | 2K–32K and 64K/128K, 128 output tokens |
| Figure 3 (long generation) | `latency_long/`, `latency_long_128k/` | 1024 output tokens from 32K and 128K prompts |
| Table 5 (LongBench) | `longbench/` | 16 tasks × 20 samples |
| Tables 6–7, Figure 4 (RULER) | `ruler/` | 5 tasks × 10 samples at 2K–32K, budgets 512/1024/2048 |
| Figure 5 (budget sweep) | `ruler/`, `ruler_budget/` | Budgets 256 and 4096 at 16K/32K |
| Table 8 (64K and 128K) | `ruler_128k/`, `ruler_64k_extra/`, `ruler_64k_extra_stage1/` | Samples 1–3 at 64K/128K, then samples 4–10 at 64K |
| Section 5.4, Figure 6 (Stage 2 only) | `ruler_stage2/`, `ruler_128k_stage2/`, `ruler_64k_extra_stage2/`, `latency_stage2/` | Stage 2 over the whole prompt |
| Section 4.2 (CPU vs Metal) | `ruler_cpu/` | 4 samples per task at 2K/4K/8K, CPU backends |
| Budget sweep (latency) | `latency_budget/`, `latency_budget_128k/` | Budgets 256–4096 at 32K/128K |

In each directory, `summary.json` holds scores (%) and timings (ms) per configuration (`off`, `stage1_b1024`, `hsa_b1024`, `stage2_b1024`) and per `<length>/<task>`; `samples.json` holds every generation; `manifest.json` records the inputs, settings and binary hashes. `longbench_stage2/` (Stage 2 only on LongBench) is not used in the report.

## Reproduce

Requirements: a Mac with Apple silicon, Xcode command line tools, Git, and conda. The report was run on an M5 Ultra with 256 GB; at 128K context the runner's peak RSS is 18.5 GB.

**1. Build.**

```bash
conda env create -f environment.yml && conda activate rocketkv
bash scripts/stage2.sh build     # checks out the pinned llama.cpp, applies patches/*.patch, builds build/runner
```

**2. Download the model and data.**

```bash
bash scripts/data/download_model.sh                                  # Llama-3.2-3B-Instruct Q8_0 GGUF + tokenizer → models/
bash scripts/data/download_longbench.sh                              # LongBench → data/longbench/
bash scripts/data/prepare_ruler.sh                                   # RULER 2K–32K → data/ruler/
bash scripts/data/prepare_ruler.sh --config configs/ruler_128k.json  # RULER 64K/128K
```

`prepare_ruler.sh` uses the RULER generator from [NVlabs/RocketKV](https://github.com/NVlabs/RocketKV), cloned to `../RocketKV` unless `ROCKETKV_DIR` is set.

**3. Run the experiments.** `OUT` is any output directory; every command resumes when re-run.

```bash
bash scripts/eval/benchmark.sh OUT       # latency, latency_long, ruler, ruler_cpu, ruler_budget, longbench
bash scripts/eval/latency_128k.sh OUT    # latency_128k, latency_long_128k
bash scripts/eval/ruler.sh OUT/ruler_128k --config configs/ruler_128k.json
bash scripts/eval/stage2_only.sh OUT     # ruler_stage2, ruler_128k_stage2, latency_stage2
python -m eval_suite.latency --config configs/latency_budget.json --output OUT/latency_budget
python -m eval_suite.latency --config configs/latency_budget_128k.json --output OUT/latency_budget_128k
```

The `ruler_64k_extra*` directories hold samples 4–10 at 64K, generated into a separate input directory and run with the same binaries; `eval_suite/report.py` merges them with samples 1–3 from `ruler_128k*`.

**4. Build the tables and figures.**

```bash
bash scripts/eval/report.sh OUT                                       # OUT/report.md
cd report/figures && for f in *.py; do python "$f"; done              # report/figures/outputs/*.pdf
```

The figure scripts read `results/a106/bench/` and need matplotlib ≥ 3.10; to plot your own run, change the results path at the top of each script.

## How it works

`build/runner` (`src/runner.cpp`) runs one request: prefill, Stage 1 eviction, then the decode loop with Stage 2 in every layer. Three patches to a pinned `llama.cpp` (`patches/`) let the Metal kernels read the KV cache in place and run inside GGML's own command buffer. The report (Sections 3–4) describes the design and kernels; [`HSA_OPTIMIZATION_LOG.md`](HSA_OPTIMIZATION_LOG.md) records every kernel experiment.

| `--rocket-mode` | Configuration in the report | Stage 1 | Stage 2 |
|---|---|---|---|
| `off` | Full KV | — | — (native attention) |
| `hsa` | RocketKV | `--stage1-backend metal\|cpu` | `--stage2-backend metal\|cpu-reference` |
| `stage1` | Stage 1 only | yes | — (native attention over the kept tokens) |
| `stage2` | Stage 2 only | — (whole prompt kept) | yes |

A single request:

```bash
echo '[{"prompt": "Summarize: ...", "max_tokens": 128}]' > in.json
build/runner --model models/Llama-3.2-3B-Instruct-Q8_0.gguf --batch in.json --output out.json \
    --rocket-mode hsa --stage1-backend metal --stage2-backend metal --budget 1024 --kv-type f16 --gpu-layers 99
```

| Code | Role |
|---|---|
| `src/runner.cpp` | Model loading, prefill → Stage 1 → decode loop, metrics |
| `src/rocket.cpp`, `include/rocket.h` | Budget derivation and CPU reference of both stages (also the test oracle) |
| `src/rocket_adapter.cpp` | Replaces each layer's decode attention with a custom GGML op |
| `src/metal/rocket_metal.metal`, `rocket_metal.mm` | Stage 1 and Stage 2 kernels and their dispatch |
| `patches/` | Pinned `llama.cpp` revision and the three patches |
| `eval_suite/`, `scripts/eval/`, `configs/` | Prompts, scoring, experiment drivers and their settings |
| `tests/` | CPU reference, Metal kernel and end-to-end tests |
| `report/` | Report source, PDF and figure scripts |

## Development

| Command | Purpose |
|---|---|
| `make runner` | Rebuild `build/runner` after C++ changes |
| `ROCKET_TEST_METAL=1 bash scripts/stage2.sh test` | CPU and Metal kernel tests, integration tests, UBSan |
| `bash scripts/stage2.sh run MODEL.gguf` | Compare `off`, `stage1` and `hsa` on a demo batch |
| `bash scripts/bench/stage1.sh` | Time Stage 1 capture and scoring |
