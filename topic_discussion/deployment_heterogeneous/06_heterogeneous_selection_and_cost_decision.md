# 06 Heterogeneous Selection and Cost Decision

Devices, models, quantization formats, inference backends, and service topologies depend on one another. Even if a candidate has higher throughput, it may still be unsuitable for the target service because of a quality regression, insufficient capacity headroom, exposed state handoff, or maintenance complexity.

![How deployment candidates pass through quality, resource, SLO, and cost filters](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_decision_funnel.svg)

## Which dimensions must be fixed for candidate comparison
| Decision dimension | Candidates to compare | Constraints that cannot be ignored |
|:---|:---|:---|
| Model and artifact | revision, precision, quantization, modality capability | quality gate, license, loading compatibility |
| Hardware and runtime | GPU / NPU / CPU, memory, bandwidth, interconnect | available capacity, driver, operator and backend support |
| backend | scheduling, caching, quantized execution, observability | input contract, version, runtime stability |
| Service topology | single machine, replicas, multiple GPUs, PD disaggregation, heterogeneous routing | transfer, failure boundary, P95/P99, operations cost |
| Cost | devices, runtime, network, storage, and labor | per-request cost, utilization, scaling and rollback risk |

## How single-GPU quantization and multi-device serving are compared separately

| Decision question | Reasonable baseline / candidate | Most critical gate | Common misjudgment |
|:---|:---|:---|:---|
| Is a single-GPU quantized service deliverable? | Floating-point baseline of the same model ↔ quantized artifact / backend for the same workload | quality, loading compatibility, memory headroom, TTFT/TPOT | Using model file size in place of serving performance |
| Is a PD / multi-GPU service worth the added complexity? | Single-instance or multi-replica baseline ↔ tiered/parallel candidate | P95/P99, handoff, scaling efficiency, failure recovery | Using average throughput while ignoring tail latency and state handoff |

## How cost assumptions stay replaceable

A cost model does not need to give an exact price from the start, but it must expose its assumptions, such as device-hour cost, target concurrency, effective throughput, storage/network cost, and manual maintenance cost. A first approximation can use:

```text
unit_request_cost ≈ (device_cost_per_hour / effective_requests_per_hour)
                    + transfer_cost + storage_cost + estimated_operations_cost
```

Here `effective_requests_per_hour` must come from stable results that pass the quality gate and use the same workload. If a candidate has not yet passed loading, quality, or repeated verification, the cost calculation can only serve as a planning assumption, not as a procurement or launch conclusion.

![Single-GPU quantization and multi-GPU PD have different decision evidence](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_decision_cases.svg)

## Which conditions map to accept, tune, or reject

- `reject`: the artifact / backend is incompatible, quality does not meet the gate, or the resource and reliability constraints are unacceptable;
- `tune`: the direction holds, but the workload, repetitions, trace, quality samples, or cost assumptions are still insufficient;
- `accept`: under a fixed model, hardware, backend, workload, and quality gate, the candidate has a repeatable gain and has a rollback and failure-handling path.

## From candidate comparison to integrated delivery

First use [Part 02 · 72 Single-Node Multi-Model Deployment](../../02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb) to complete the single-machine candidate comparison, then use [Part 02 · 83 Quantized Serving Analysis](../../02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb) to fill in runtime-path evidence, and finally enter [Part 05 Inference Service Integrated Project](../../05_Integrated_Projects_and_Decisions/01_Inference_Service_Integrated_Project.md). Multi-model, multimodal, or heterogeneous hardware are subsequent extension variables; do not rank across devices when there is no common quality protocol.
