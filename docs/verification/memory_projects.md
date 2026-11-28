# Verification Checklist for Memory Optimization Projects 73–76

This page is the execution checklist for the `Part 02` memory optimization projects. It explains the run order, result files, budget sensitivity, and the profiling close-out requirements for 74; it does not replace each notebook's mechanism explanations and problem answers.

## Verification Sequence

```text
Static checks → answer-area regression → 73 training baseline → 76 strategy benchmark → 75 budget decision → 74 profiling close-out
```

## 1. Static Checks and Answer-Area Regression

Run from the repository root:

```bash
python -m py_compile \
  tools/training_memory_result_schema.py \
  tools/normalize_training_memory_results.py \
  tools/profiling_result_schema.py

for f in \
  73_Training_Performance_Analysis.ipynb \
  74_Profiling_Driven_End_to_End_Optimization.ipynb \
  75_Memory_Budget_Compression_Project.ipynb \
  76_Activation_Checkpoint_Offload_Benchmark.ipynb; do
  python tools/test_notebook_answers.py \
    "02_PyTorch_Algorithms/$f" --mode answer
done

python tools/check_docs_links.py \
  --skip-convert --skip-mirror-check --skip-build
```

Real GPU cells are off by default; passing the answer area does not mean real GPU verification has been completed.

## 2. Project Breakdown and Result Files

| Project | Role | Run switch | Raw result | Unified sidecar result |
|---|---|---|---|---|
| 73 | Establish the training performance and memory baseline | `RUN_REAL_GPU = True` | `73_real_gpu_training.json` | `73_real_gpu_training_v1.json` |
| 76 | Compare checkpoint / offload / hybrid | `RUN_REAL_GPU = True` | `76_real_gpu_memory.json` | `76_real_gpu_memory_v1.json` |
| 75 | Make decisions under budget and quality constraints | `RUN_REAL_PROJECT = True` | `75_memory_budget_decision.json` | `75_memory_budget_decision_v1.json` |
| 74 | Explain and verify the final scheme with profiling | Currently needs a real run entry point | `74_profiling_optimization.json` | Uses `profiling-optimization/v1` |

The raw JSON is the experiment record and must not be overwritten; `*_v1.json` is the compatibility-normalized result. The existing 73, 76, and 75 results do not need to be rerun just because of schema unification.

## 3. 73 Training Baseline

Fix the following conditions:

- model, model version, GPU, driver, PyTorch/CUDA;
- batch size, seq_len, dtype, optimizer;
- warmup, iters, seed, and input data;
- baseline and tuned differ in only one variable.

Each configuration should be repeated 3 times, recording:

```text
step_time_ms / samples_per_s
peak_memory_mb / peak_reserved_mb
train_loss / eval_loss / loss_delta
model / dtype / device / torch / CUDA
```

The AMP comparison in 73 must also check the loss or eval loss; time and peak memory alone cannot be used to judge that the optimization succeeded.

## 4. 76 Strategy Benchmark

The core candidates are:

```text
baseline / checkpoint / offload / hybrid
```

We recommend running two tiers:

| workload | Recommended seq_len | Purpose |
|---|---:|---|
| `smoke` | 512 | Quickly confirm that the strategy and the saving pipeline run |
| `pressure` | 768 | Compare memory savings against the throughput cost |

If conditions permit, keep increasing seq_len and record the OOM boundary. For each candidate, record:

- `status`, OOM error summary;
- step time, samples/s;
- peak allocated, peak reserved;
- train/eval loss;
- strategy-specific costs such as checkpoint recomputation and offload transfer.

75/76 already handle OOM, missing fields, and an invalid baseline: abnormal candidates are counted in `oom_count` or `invalid_count` and do not cause the summary cell to crash outright.

## 5. 75 Budget Sensitivity

75 does not re-measure the model; it uses 76's candidate results to test different constraints. We recommend running the following grid:

| Parameter | Recommended value |
|---|---|
| `memory_cap_mb` | `9500 / 10000 / 11200` |
| `min_samples_per_s` | `0.5 / 0.7 / 0.9` of the baseline |
| `max_val_loss` | `+1% / +2% / +5%` of the baseline |

For each combination, save at least:

```text
feasible_names
best_candidate
memory_saving_mb
throughput_ratio
decision
```

If a candidate reaches `accept` only within a very narrow threshold range, mark it as a sensitive conclusion; if the memory saving is below the significance threshold, usually output `tune` rather than forcing `accept`.

In the current local results, checkpointing saves about 332 MB with throughput at about 80% of the baseline, which is below the 512 MB significant memory-saving threshold, so the current `tune` conclusion is reasonable.

## 6. 74 Profiling Close-Out

74 uses the candidate selected by 76 as tuned, with the same workload as the baseline. We recommend:

```text
seq_len=768
warmup=3
iters=10
Each candidate is repeated 3 times
```

In addition to the common metrics of 73/76, also save:

```text
profile.tool
profile.trace_path
profile.top_operators
profile.compute_ratio
profile.memory_ratio
profile.communication_ratio
bottleneck.category
bottleneck.evidence
bottleneck.optimization
validation
decision
```

When a single GPU has no real communication, use `not_applicable`; do not write an unmeasured communication ratio as `0`. The recommended result path is:

```text
benchmarks/results/74_profiling_optimization.json
```

The result protocol is provided by `tools/profiling_result_schema.py`. Currently 74 has only a CPU-first template and a protocol definition, with no real profiling JSON yet; therefore the 73–76 chain is still not fully closed out.

## 7. Result Checks

Check the raw and sidecar results:

```bash
ls -lh benchmarks/results/73_real_gpu_training*.json \
  benchmarks/results/76_real_gpu_memory*.json \
  benchmarks/results/75_memory_budget_decision*.json \
  benchmarks/results/74_profiling_optimization*.json
```

The unified judgment order is:

```text
73: has a reproducible baseline been established
→ 76: were the candidates and their costs compared
→ 75: does the decision stay stable across multiple budget sets
→ 74: does profiling evidence explain the end-to-end gain
```

