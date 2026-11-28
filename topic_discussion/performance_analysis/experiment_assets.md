# Performance Analysis Experiment Assets

This table registers the fixed inputs, formal results, and reproduction conditions of the diagnostic experiments. For environment creation, see the [Quickstart](./quickstart.md); for units and decision conditions, see the [formula index](./formula_reference.md); for the shared result specification, see the [Result Asset Specification](../../docs/part02_result_assets.md). The actual versions and hardware are recorded by the result JSON.

## Environments and Experiment Entry Points

First choose the environment according to the experiment goal. The CPU is used to verify computation and decision logic, and a single GPU is used to collect device events and peaks; system traces, multi-GPU, and serving metrics use the corresponding tools or execution environments.

| Environment or tool layer | Direct entry point | Records it can produce |
|:---|:---|:---|
| CPU foundation exercises | [Part 00 · 0E](../../00_Prerequisites/0E.md), Part 01 resource and execution foundations, mechanism page Step 4 | Metric definitions, event dependencies, residency ledger, resource reference, and regression rules |
| `PERF-CUDA-MECHANISM` | [Creation and check](./quickstart.md#perf-cuda-mechanism-quickstart) | Single-GPU execution trace, object residency, empirical resource reference, local time, and paired distribution; this topic's experiments and Part 05 · 03 and 05 share this Profile |
| Nsight Systems / Compute | External collection on the target machine | System timeline, compute kernel resource metrics, and exposed wait; keep the collection command and the original report |
| Multi-GPU communication environment | [Part 02 · 47](../../02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb) and [communication experiment assets](../communication_parallelism/experiment_assets.md) | Collective communication, slowest process, and scaling efficiency |
| Serving environment | [Inference experiment assets](../inference_optimization/experiment_assets.md) | Request queue, cache, TTFT, TPOT, and throughput |

## Mechanism Experiments

The four experiments in this topic below share `PERF-CUDA-MECHANISM`. Time and dependencies use TRACE, peaks use MEMORY-TIMELINE, and resource references use ROOFLINE; when a candidate or version comparison exists, use REGRESSION. You can read the registered results directly, and complete the environment and input pre-check only when re-collecting. Conclusions keep their respective measurement scopes; local results and project adoption are judged separately.

| Experiment ID / page | Fixed workload | Main results | Current conclusion | Result record |
|:---|:---|:---|:---|:---|
| [Part 02 · PERF-TRACE](../../02_PyTorch_Algorithms/PERF-TRACE_Trace_Dependencies_and_Critical_Path.ipynb) | 2048 square matrices; per-step synchronization versus end-of-step synchronization; 10 alternating-order pairs | Host annotations, execution trace, and paired times | RTX 5070 Ti: median 25.89 → 25.32 ms, latency down about 2.20% (1.0225×); 5 of 10 pairs faster, directional evidence only | [v3 summary](../../benchmarks/results/perf_trace/perf-trace-critical-path_rtx5070ti_trace_v3.json) · [v3 trace](../../benchmarks/results/perf_trace/perf-trace-critical-path_rtx5070ti_trace_v3.trace.json) |
| [Part 02 · PERF-MEMORY-TIMELINE](../../02_PyTorch_Algorithms/PERF-MEMORY-TIMELINE_Memory_Residency_and_Peak_Overlap.ipynb) | 8192 × 2048 FP32; activation overlaps the workspace → recompute after releasing the activation | Checksum, allocated / reserved peaks, and latency samples | RTX 5070 Ti: checksum check passes, no per-element error recorded; allocated peak down about 33.3%, reserved unchanged, latency becomes 1.86× the baseline | [v1 result](../../benchmarks/results/perf_memory_timeline/perf-memory-peak-overlap_rtx5070ti_memory_v1.json) |
| [Part 02 · PERF-ROOFLINE](../../02_PyTorch_Algorithms/PERF-ROOFLINE_Arithmetic_Intensity_and_Resource_Ceiling.ipynb) | 256 MiB FP32 device copy, 4096 reference GEMM and 2048 candidate GEMM | Empirical bandwidth, empirical compute throughput, arithmetic intensity, and candidate efficiency | RTX 5070 Ti: 394.76 GB/s, 20.04 TFLOP/s; the model points to a compute-side constraint. The candidate is about 100.4% of the reference throughput; this empirical reference is not a strict hard upper bound | [v1 result](../../benchmarks/results/perf_roofline/perf-empirical-roofline_rtx5070ti_roofline_v1.json) |
| [Part 02 · PERF-REGRESSION](../../02_PyTorch_Algorithms/PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.ipynb) | 1 / 32 / 256 Token, hidden dimension 2048; Eager / Compile pairs; 5% latency regression allowed | First call, paired ratio, bootstrap interval, failures, and per-workload decisions | RTX 5070 Ti: outputs match across all three settings; in order `reject` / `tune` / `accept`, overall decision `reject`. The 256 Token median paired ratio is about 1.017; `accept` only means the regression threshold is not exceeded, not that there is a speedup | [v3 result](../../benchmarks/results/perf_regression/perf-paired-regression_rtx5070ti_regression_v3.json) |

Targeted comparisons of input and I/O are registered by the performance optimization topic; when you need to trace the source of the wait further, use the cross-entry points below, and do not re-register the values here.

| Question | Cross-mechanism entry point | What is fixed and retained |
|:---|:---|:---|
| Training input wait | [Part 02 · PERF-INPUT](../../02_PyTorch_Algorithms/PERF-INPUT_Training_Input_Pipeline_Performance.ipynb) | Fixed batch, input wait, and host–device transfer timeline; reuse the single-GPU mechanism environment |
| Artifact, state, and output I/O | [Part 02 · PERF-IO](../../02_PyTorch_Algorithms/PERF-IO_Artifact_State_and_Output_IO_Critical_Path.ipynb) | Collect stage service time and the copy + compute pipeline separately, keeping their respective measurement scopes |

## Project Experiments

The diagnostic record serves as input to performance optimization; the formal project configuration, results, and handoff status are registered by the [performance optimization experiment asset table](../performance_optimization/experiment_assets.md).

| Question | Project entry point | What performance analysis contributes |
|:---|:---|:---|
| Training baseline | [Part 02 · 73 Training Performance Analysis](../../02_PyTorch_Algorithms/73_Training_Performance_Analysis.ipynb) | Model, batch, length, correctness, step range, and repeated-measurement conditions |
| Candidate re-measurement and handoff | [Part 02 · 74 Profiling-Driven Optimization](../../02_PyTorch_Algorithms/74_Profiling_Driven_End_to_End_Optimization.ipynb) | Baseline, execution trace, residency, current attribution, and regression threshold; the specific candidate is validated within the project |

## Result Versions and Reproduction

The mechanism table links to the currently registered version. Reading and reproduction are distinguished in the table below; when the input, backend, hardware, or measurement method changes, old samples are retained under their original conditions.

| Operation | What to use | Whether GPU data is collected |
|:---|:---|:---|
| Read existing conclusions | Open the JSON in the mechanism table; for TRACE, use the relative trace link on the same row, since absolute paths inside the summary correspond only to the collection machine | No |
| Reproduce a registered comparison | Fix the input, controlled variables, and measurement method according to the corresponding mechanism page, and use a new `RUN_LABEL` after completing the pre-check | Yes; new results are saved separately from old records |
| Change the input or execution conditions | State the changed fields explicitly, re-collect a matching baseline and comparison, and use a new label | Yes; interpret different conditions separately |

The shared identity, environment, and failure fields follow the result specification at the top of the page; this topic additionally checks the collection conditions below. Anything not collected is explicitly recorded as missing, and is not replaced with zero or data from another measurement layer.

| Analysis object | Retained record | Check condition |
|:---|:---|:---|
| Time and event dependencies | Timing start and end, synchronization points, warmup, per-iteration samples; keep the trace and tool configuration at collection time | Distinguish event duration, overlap interval, and end-to-end completion time; keep collection time separate from independent timing |
| VRAM peak and object residency | Allocated and reserved peaks, output checks; when explaining a peak, add object creation, release, and same-instant records | A peak value does not replace the full residency timeline; two independent maxima cannot reconstruct the same-instant difference |
| Resource reference | Compute volume, byte volume, reference and target shapes, measurement samples, and precision | Empirical bandwidth and compute throughput belong to the current measurement conditions and are not treated as strict hard upper bounds |
| Paired regression | Pair identity, run order, raw samples, interval method and level, threshold, and failure denominator | Regression pass and benefit achievement are judged separately; for correlated samples, choose the resampling method according to the data structure |

<details>
<summary>How to use early records</summary>

The summaries below explain changes in collection or workload and do not replace the current records in the mechanism table.

| Experiment | Early record | Reason for retention |
|:---|:---|:---|
| TRACE | [v1](../../benchmarks/results/perf_trace/perf-trace-critical-path_rtx5070ti_trace_v1.json), [v2](../../benchmarks/results/perf_trace/perf-trace-critical-path_rtx5070ti_trace_v2.json) | Explains early collection and annotation differences; not used as a conclusion about stable synchronization benefit |
| REGRESSION | [v2 single workload](../../benchmarks/results/perf_regression/perf-paired-regression_rtx5070ti_regression_v2.json) | Interpreted separately from the later three-setting workload matrix |

</details>
