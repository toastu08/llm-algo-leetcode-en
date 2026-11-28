# 02 Reproducible Baselines and Comparison Conditions

A baseline saves the run conditions and per-run results under a fixed workload, for use by the timeline, residency analysis, and candidate comparison. Declare the variables to be changed before the experiment, and keep the remaining conditions consistent; when the driver, inputs, or statistical method change unexpectedly, re-collect the affected baseline and candidate.

## Fix the Environment, Workload, and Measurement Process

Complete the environment and input pre-check first, then run warmup; formal repeated runs save each result and the failure reason, rather than keeping only aggregate values. Steady-state experiments exclude initialization, compilation, and warmup from timing; cold-start experiments separately specify whether these stages count toward the total time.

| What to record | What to save at minimum | What it is used to check |
|:---|:---|:---|
| Environment | Hardware, driver, CUDA, framework, backend, precision, and versions | Whether non-experimental variables changed, and whether the actual execution path is the same |
| Workload | Model version, input and output lengths, batch or concurrency, data split, and seed | Whether both sides process the same tasks and input distribution |
| Measurement method | Warmup, repetition count, timing scope, synchronization points, statistical method, and timeout | Whether first-call, steady-state, and asynchronous execution times are mixed |
| Per-run samples | Latency and peak for each round, run order, failure stage and reason | Whether fluctuation, outliers, and failure ratio can be recomputed |
| Quality and service requirements | Output checks, task score, failure rate, and SLO with its gate | Whether the performance difference is accompanied by unacceptable result regression |

## Which Results Can Be Compared Directly

Pre-specified variables may differ, while other conditions that affect the result should stay consistent. The table below distinguishes comparisons that can be made directly from cases that need re-collection.

| Case | Can it be compared directly? | Reason and next step |
|:---|:---|:---|
| Same model version, input distribution, backend, warmup, and statistical method; only the candidate strategy changes | Yes | Proceed to timeline, residency, or paired regression analysis |
| Precision or execution backend is a pre-specified experimental variable | Yes | Fix the task, inputs, and measurement scope, record the execution stack for each side, and check quality and the actual effective path |
| The model commit, driver, or another non-experimental variable changes unexpectedly | No | Re-collect the baseline and candidate under the new common conditions |
| Input length, concurrency, or data split differ | No | Restore the same workload first, or state clearly that different scenarios are being compared |
| OOM, timeout, or quality failure occurs during measurement | Cannot compare only successful samples | Keep the failure reason, and include failures in the guardrail judgment |

## How the Same Baseline Is Used for Three Kinds of Analysis

When tracing events, analyzing residency, or checking regression, always record the baseline used and the changed variables. Measure the collection overhead of profiling separately; the two sides used to compare latency use the same collection settings, and the diagnostic trace and the independent timing are saved separately.

| Analysis method | Which conditions are held | What is added |
|:---|:---|:---|
| Execution trace | Workload, environment, stage definitions | Event timeline, synchronization, and critical path |
| Object residency | Workload, environment, warmup | Objects, states, buffers, and residency evidence |
| Performance regression | Workload, measurement method, and quality gate | Candidate paired samples, interval, failure statistics, and regression judgment |

![Fix comparison conditions, save the baseline, and use it for later analysis](../../docs/public/topic_discussion/performance_analysis/reproducible_baseline_contract.svg)

## Moving to Timeline and Regression Judgment

[Part 00 · 17 Profiling Basics](../../00_Prerequisites/17_PyTorch_Profiling_Basics.ipynb) provides entries for synchronized timing, warmup, and memory observation. Training, inference, and multi-GPU experiments each save the input distribution and environment snapshot, and record the comparison conditions by the same rules.

Related reading: [PyTorch Benchmark Utilities](https://pytorch.org/tutorials/recipes/recipes/benchmark.html).
