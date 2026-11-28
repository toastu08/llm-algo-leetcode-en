# 06 Single-Candidate Execution and Admission

## Section Guide

Taking AdamW as an example, the same update can take a single-tensor, foreach, or fused execution path. When comparing these implementations, first confirm which path is actually hit, then look at the full training-step time, memory, and parameter error; a faster single step does not mean end-to-end training is necessarily faster.

This section moves from this local comparison to the more general admission judgment: whether the candidate takes effect, whether it holds the correctness, quality, capacity, and cost requirements, and whether it reaches the preset gain, before deciding to accept, keep tuning, or reject.

## Whether the Candidate Hits the Target Execution Path

Map the candidate configuration to the actual run item by item: the model-checkpoint artifact that needs to be saved and loaded, the loader, and the backend; for in-process operator changes, check whether the configuration is enabled and which kernel is actually called; for KV configurations, also check cache allocation and the access path. Keep actual logs or traces for every check, and measure silent fallback separately from the target path.

| Execution stage | Must be recorded | Common failure |
|:---|:---|:---|
| Artifact | Model/weight version, format, data type, quantization or sparsity metadata | The artifact is incomplete or incompatible with the loader |
| Loader | Files actually read, conversion steps, warnings, and fallback | Silent conversion to high precision or ignoring the candidate configuration |
| Execution backend | Backend version, capability gate, enabled configuration | The backend does not support the target model, shape, or data type |
| Compute kernel | Compute path actually hit, input shapes, and fallback path | The artifact loads successfully but the target kernel is not hit |
| Output | Correctness, quality, failed requests, and abnormal states | Local speed improves but the result is unusable |

## Whether Correctness, Quality, and Performance Pass the Gate

Paired statistics use the method of [PERF-REGRESSION](../../02_PyTorch_Algorithms/PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.ipynb). Passing the allowed-regression threshold is only a guardrail; adopting a single candidate additionally requires reaching the pre-declared speed, capacity, or cost target. Quantization schemes keep the source and version of the calibration and independent evaluation data separately, preventing calibration-set performance from substituting for the quality generalization check.

| Candidate observation | Admission judgment to make first | Conditions still to be re-measured |
|:---|:---|:---|
| Memory drops and step time rises | Whether effective throughput and quality are still within budget | Batch, length, and peak boundaries |
| Throughput rises and P99 degrades | Whether the interactive or batch SLO is still met | Peak concurrency, queue, and fallback strategy |
| The low-precision backend is faster | Whether the artifact, quality, and target compute kernel hold at the same time | Model version, quality set, and fallback precision |
| Multi-GPU scaling improves | Whether exposed communication and device cost cancel the gain | Topology, load, failure recovery, and capacity |
| I/O wait shrinks | Whether the critical path truly shortens | Cold start, steady state, network/storage cost, and backpressure |
| Post-training quality improves | Whether the quality gain is worth the training, sampling, and validation cost | Effective sample rate, failure retries, and rollback checkpoints |

![Production admission gate for a performance candidate](../../docs/public/topic_discussion/performance_optimization/production_admission_gate.svg)

## Whether Capacity, Cost, and Operational Risk Are Acceptable

| Dimension | What needs to be estimated or fixed | Common misjudgment |
|:---|:---|:---|
| Demand | Request volume, length distribution, peak concurrency, training steps, or job window | Using average load in place of the peak distribution |
| Capacity | Batch, concurrency, or training state that a single GPU/single instance can hold | Estimating capacity only from the model parameter count |
| Direct cost | Devices, run time, power, storage, and network | Ignoring warm-up, failures, retries, and idling |
| Compatibility risk | Changes in hardware, drivers, backend, model, or data distribution | Treating one successful run as long-term compatibility |
| Recovery risk | Checkpoints, fallback paths, state reconstruction, and failure scope | Recording only successful results without verifying recovery |

## Accept, Tune, or Reject

Cost estimation can draw on [Part 01 · 33 TCO and Cost Model](../../01_Hardware_Math_and_Systems/33_TCO_and_Cost_Model.ipynb), and backend compatibility conditions are in [Part 01 · 34 Runtime Constraints](../../01_Hardware_Math_and_Systems/34_Heterogeneous_Accelerators_and_Runtime_Constraints.ipynb). After reaching the single-item target, move to the [combination comparison](./07_end_to_end_performance_engineering.md) to continue checking shared resources, marginal gains, and rollback paths.

| Conclusion | Conditions that must be met | Follow-up action |
|:---|:---|:---|
| `accept` | The execution path holds, the preset target is reached, and all guardrails pass; the improvement of a timing target must exceed the explainable fluctuation | Keep the candidate within the verified scope; when strategies need to be stacked, move to combination re-measurement |
| `tune` | The mechanism takes effect but the gain is unstable, or holds only under part of the load | Narrow the scope or adjust the configuration and re-pair; when correctness, quality, and resource safety pass, an exploratory combination comparison may be made, keeping the items that did not pass |
| `reject` | Execution fallback, correctness/quality failure, cost out of bounds, or performance regression | Save the failure evidence and restore the baseline |
