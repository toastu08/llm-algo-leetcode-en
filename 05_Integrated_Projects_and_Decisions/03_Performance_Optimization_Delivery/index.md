# 03 · End-to-End Performance Optimization and Regression Delivery Project

> Project type: single-machine training performance delivery　Experiment environment: `PERF-CUDA-MECHANISM`

## Project Goal

Around a fixed single-GPU training workload, measure the baseline, the two optimizations, and their combination. This project generates its own workload identity and paired records; the results of 73–76 serve only as background reference and are not admission conditions.

The workload is fixed to the cached Qwen2.5-0.5B-Instruct snapshot `7ae557604adf67be50417f59c2c2f167def9a775`, batch 1, sequence length 768, FP32 parameters, and BF16 compute; the inputs are token IDs generated from a fixed seed, and no model or dataset is downloaded. Each condition is repeated once on each of 3 paired seeds, comparing full training step time, peak memory, and loss. Each training run includes 1 warm-up step and 3 timed steps, and the run order rotates with each repeat.

| Condition | AdamW fused | Activation checkpointing |
|:---|:---:|:---:|
| Baseline | Off | Off |
| Single optimization A | On | Off |
| Single optimization B | Off | On |
| Combination | On | On |

Fused AdamW uses PyTorch's fused execution path; activation checkpointing recomputes selected activations during the backward pass. The project compares full training steps, and the combination condition is measured separately.

The project judges each single optimization and the combination separately; in the end you may choose a single optimization that passes the threshold or a combination that passes the threshold. The conclusion applies only to this model snapshot, inputs, hardware, and software version.

## Project Phases

| Phase | Work completed in this project | Record produced |
|:---|:---|:---|
| Workload and baseline | Check the cached model, CUDA, BF16, and memory headroom; measure the baseline | Workload identity, baseline samples |
| Single optimizations and combination | Rotate through measurements of the two optimizations and their combination; check the actual execution switches, paired loss, and timing | Single-optimization and combination samples, profiler traces |
| Regression and delivery | In the CPU environment, verify the samples, thresholds, profiler sources, and configuration fallback record | `accept / tune / reject` decision and the SHA256 source manifest |

## How to Run

1. Use the [performance analysis single-GPU environment](../../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart) `llm_perf_cu128`, open [`Performance_Optimization_Delivery_Project.ipynb`](./Performance_Optimization_Delivery_Project.ipynb), and set `RUN_LABEL` and `RUN_STAGE`.
2. Run `contract_check`, `prepare`, `measure`, and `close` in order; after switching stages, run the cells from the top. `prepare` checks the cache, CUDA, BF16, and memory headroom and runs a small device probe; it stops on failure. Only `measure` loads the model, and it does not download automatically.
3. `close` verifies only this project's records and does not run the GPU. When evidence is missing or a threshold is not met, keep `tune`; when identity, pairing, or correctness is wrong, reject the corresponding candidate.

## Evidence Rules

Measurement records use `performance-delivery-measurement/v1`. Each record contains the workload identity, paired samples, actual execution switches, loss difference, and measured values; combination records are sampled separately. Target metrics and guard metrics are fixed in the example protocol, and the CPU stage verifies pairing, sample counts, thresholds, profiling files, and source SHA256; the CPU review produces no performance conclusion.

The existing results of 73–76 can be registered as `context_sources` to explain where the candidates come from; they do not decide whether this project's candidates are admitted, and they are not merged with this project's benefit. Results on different workloads keep their conclusions separately and cannot be added across workloads.

The fallback record explains how to reload the fixed baseline and turn off the optimization switches; it does not mean that a production rollback was performed. `PERF-DELIVERY` is optional for reviewing results without installing CUDA.

## Pre-registered Metrics

The metrics and thresholds fixed before the experiment are used to screen candidates and do not predict the measured benefit; values for different candidates must come from the same input shapes and paired seeds.

| Metric | Comparison purpose | Pass condition |
|:---|:---|:---|
| Full training step time and paired speedup | Decide whether fused AdamW, activation checkpointing, and the combination speed up end-to-end training | The candidate reaches the minimum benefit ratio in the protocol; the combination is measured independently |
| Peak allocated memory | Check the resource cost | Does not exceed the memory growth ceiling in the protocol |
| Loss difference and finite-value check | Check numerical correctness | The loss difference stays within bounds and there are no NaN/Inf values |
| Execution switches and profiling sources | Confirm that the target path was measured | Run configuration, traces, and source hashes are complete |
| Paired sample count and fluctuation range | Judge measurement stability | The minimum repeat count is met; keep `tune` when samples are insufficient or fluctuation is too large |

`accept` also requires a verifiable fallback configuration to be kept; a combination benefit must come from an independent measurement of the combination condition.
