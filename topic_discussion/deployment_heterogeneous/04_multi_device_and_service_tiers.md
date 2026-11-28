# 04 Multi-Device and Service Tiers

When weights, KV Cache, concurrency, or tail latency exceed the single-instance budget, the problem is no longer just "add another card". You need to decide how model state is split, whether Prefill and Decode are tiered, how KV is handed off, and whether communication and failure boundaries cancel out the scaling gain.

![Service form selection beyond a single instance](../../docs/public/topic_discussion/deployment_heterogeneous/service_tier_selection.svg)

## What constraint each service form solves
| Candidate form | What it mainly solves | Added cost | Validation fields to keep |
|:---|:---|:---|:---|
| Multi-replica routing | Increase request concurrency and isolation | replica capacity, load skew | pool utilization, queue wait, P95/P99 |
| Model-parallel instance | A single model exceeds single-card capacity | communication, synchronization, topology dependence | shard, communication time, scaling efficiency |
| Prefill / Decode disaggregation | Different resource requirements across stages | KV handoff, scheduling complexity | transfer bytes, handoff time, TTFT/TPOT |
| Heterogeneous routing | Different models/devices handle different requests | capability matrix, degradation and consistency | routing reason, quality, fallback, cost |

## How to choose a service form from failure evidence

| Primary symptom | Preferred candidate | Misjudgment that must be ruled out before choosing |
|:---|:---|:---|
| The model fits on one card, but concurrency causes queueing | Multi-replica routing or continuous batching | It is not that KV capacity or single-request prefill itself is already over budget |
| One card cannot hold the candidate model or context | Model parallelism, quantization, or a larger-capacity device | Do not mistake "adding replicas" for a fix to single-instance capacity |
| TTFT and TPOT have conflicting resource requirements | PD disaggregation or tiered pools | Handoff transfer and queue reordering do not swallow the stage gain |
| Different requests need different models or device capabilities | Heterogeneous routing and explicit fallback | After routing, a shared quality protocol and explainable degradation remain |

## How to degrade when state handoff fails

With PD disaggregation or cross-device state migration, record at least the send/receive side, KV or other state bytes, transfer duration, whether it overlaps with computation, failures/retries, and request quality. Reporting only overall throughput cannot tell whether the gain comes from genuine tiering or from a change in workload or queueing.

![State handoff, parallel execution, and fallback in PD disaggregation](../../docs/public/topic_discussion/deployment_heterogeneous/pd_handoff_timeline.svg)

## What evidence a multi-device candidate needs

[Part 02 · 39 Hetero PD and Serving Tiers](../../02_PyTorch_Algorithms/39_Hetero_PD_and_Serving_Tiers.ipynb) explains the stage separation mechanism; [Part 02 · 81 Distributed Inference Project](../../02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb) requires saving configuration, communication, and scaling evidence under real multi-card conditions. When routing to different devices or models, the quality gate and degradation reason must be recorded together with the performance fields.

## From the service topology to real multi-card validation

When you need to extend service tiering to the device, edge, and cloud, continue with [08 Device–Edge–Cloud Placement and State Handoff](./08_edge_cloud_placement_and_handoff.md); then proceed to [05 Observability, Regression, and Release](./05_observability_regression_and_release.md) to confirm that path drift and quality regression can still be detected after tiering.
