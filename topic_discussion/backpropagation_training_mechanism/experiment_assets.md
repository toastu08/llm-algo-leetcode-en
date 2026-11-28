# Backpropagation and Training Mechanics Experiment Asset Registry

This table registers the environments, workloads, metrics, and evidence status of the training-mechanics experiments. For environment creation, see the [experiment Quickstart](./quickstart.md); for Profiles and isolation relationships, see the [environment asset index](../../docs/gpu_environment_assets.md); the actual dependencies and hardware are written into the result JSON.

## Direct Runtime Environments

The six mechanism-level GPU experiments in this topic use only one environment. The CPU mechanism exercises do not require a separate GPU Profile; post-training and multi-GPU experiments are later cross-topic entry points and are not part of this topic's installation requirements.

| Environment ID | Direct entry point | Evidence it can produce |
|:---|:---|:---|
| `TRAIN-CPU` | Framework conformance checks for Part 02 · 09–12, mixed-precision backward, 55, 56, and 19 | Native operators, Accelerate, Transformers, and checkpoint behavior |
| `TRAIN-CUDA-MECHANISM` | Part 02 · 11, TRAIN-MIXED-PRECISION-BACKWARD, 55, 56, 19, 42 | Correctness, peak memory, and step time for single-GPU gradient accumulation, AMP, update magnitude, continual pretraining, checkpointing, and offload |

`TRAIN-CUDA-MECHANISM` does not install Serving, multi-GPU orchestration, or quantized-artifact tooling. The six GPU experiments share the same immutable commit of `Qwen/Qwen2.5-0.5B` and build training batches from fixed text; they verify local mechanisms on the computation graph of a real model, while full training and strategy combinations move to the project pages.

### Cross-Topic Environment Entry Points

| Follow-up task | Standalone Profile | Entry condition |
|:---|:---|:---|
| Full SFT and LoRA | `PT-SFT-CUDA` | Enter the post-training topic when a real model, dataset, and training artifacts are needed |
| Preference optimization and RL | `PT-RL-CUDA` | Enter the post-training topic when rollouts, rewards, or policy updates are needed |
| Multi-GPU synchronization and sharding | `PAR-CUDA-MECHANISM` | Enter the communication and parallelism topic when collectives, state sharding, or scaling efficiency are needed |

## Mechanism Experiment Registry

| Experiment ID / page | Fixed control | Main metrics | Current status |
|:---|:---|:---|:---|
| `TRAIN-LOCAL-BACKWARD` / Part 02 · 09 | Hand-written local gradients → Autograd | Output, input gradients, parameter gradients, error | CPU mechanism complete; no standalone GPU benchmark needed |
| `TRAIN-ATTENTION-BACKWARD` / Part 02 · 10 | Hand-written attention backward → Autograd | Q/K/V gradients, saved state, numerical error | CPU mechanism complete; the real kernel belongs to operator optimization |
| `TRAIN-GRADIENT-ACCUMULATION` / Part 02 · 11 | Full batch → 2 / 4 micro-batch accumulation | Parameter/loss difference, absolute and incremental peak, step median/P95 | On RTX 5070 Ti with Qwen2.5-0.5B, the sequence 128 / 256 comparison has been verified; the short-sequence case is `tune`, and sequence 256 lowers the peak by up to about 17.3% while increasing the median by about 33.5% |
| `TRAIN-SCHEDULER-CLOCK` / Part 02 · 12 | WSD clock under successful updates and skipped steps | Warmup/Stable/Decay boundaries, effective update count | CPU mechanism complete; no standalone GPU benchmark needed |
| `TRAIN-UPDATE-DYNAMICS` / Part 02 · 55 | Baseline learning rate / high learning rate without clipping / high learning rate with clipping | Finite values, gradient norm, clipping coefficient, parameter delta, peak, step median/P95 | GPU experiment prepared; local stability does not replace independent quality and holdout-set evaluation |
| `TRAIN-CONTINUAL-PRETRAIN` / Part 02 · 56 | 0-update baseline → fixed-step full-sequence domain continued training | Domain / holdout token loss, finite values, checkpoint fields, peak, step median/P95 | GPU experiment prepared; the built-in short text only verifies the measurement chain, and real conclusions require a versioned domain set and holdout set |
| `TRAIN-AMP-BACKWARD` / mixed-precision backward | FP32 → AMP and overflow samples | Finite values, scale, skipped steps, peak, step time | `default14` on RTX 5070 Ti with Qwen2.5-0.5B has been verified; FP16 memory drops by about 10.7%, and time is essentially unchanged |
| `TRAIN-CHECKPOINT` / Part 02 · 19 | Regular save → native gradient checkpointing | loss/gradient norm, peak, step time | `b2s512_default2` on RTX 5070 Ti with Qwen2.5-0.5B has been verified; allocated peak drops by about 33.7% and the median increases by about 19.2%, with a decision of `accept` |
| `TRAIN-OFFLOAD` / Part 02 · 42 | GPU resident → host offload | loss/gradient norm, D2H/H2D, peak, step time | `b2s512_default1` on RTX 5070 Ti with Qwen2.5-0.5B has been verified; allocated peak drops by about 34.3% and the median rises to 5.87×, with a decision of `tune` |
| `TRAIN-STATE-LEDGER` / Part 02 · 43 | Baseline lifecycle → post-strategy lifecycle | Staged residency, peak objects, theoretical peak | CPU ledger complete; real peaks are provided by Part 02 · 19, 42, and 76 |

## Project Interfaces

| Stable project ID | Input mechanism assets | Evidence the project adds |
|:---|:---|:---|
| `TRAIN-BASELINE` / Part 02 · 73 | Supervision, effective updates, and AMP | Training baseline, throughput, and quality for a fixed model and data |
| `TRAIN-PROFILING-DIAGNOSIS` / Part 02 · 74 | Lifecycle ledger and trace fields | Dominant state, critical path, and candidate attribution |
| `TRAIN-MEMORY-STRATEGY` / Part 02 · 76 | checkpoint, offload, AMP | Quality–capacity–time decisions for single and combined strategies |

## Common Result Fields

| Field group | Must be recorded |
|:---|:---|
| Identity | `semantic_id`, `workload_id`, `run_label`, page and candidate |
| Workload | model ID and commit, tokenizer, input shape, effective batch, update count, dtype, random seed |
| Environment | Profile ID, Python, PyTorch, CUDA, GPU and memory |
| Correctness | output/gradient error, finite values, skipped updates and update count |
| Resources and performance | peak allocated/reserved, step median/P95, transfer volume or recomputation count |
| Conclusion | `failure`, `evidence_level`, decision, and next action |
