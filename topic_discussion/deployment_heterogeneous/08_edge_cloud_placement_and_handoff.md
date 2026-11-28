# 08 Device–Edge–Cloud Placement and State Handoff

Device, edge, and cloud are not three synonymous deployment locations. They differ in device capability, network distance, data boundary, concurrency pool, and operations model. An inference service must decide separately: where the request enters, where preprocessing is completed, whether the model and KV state stay resident, when to hand off across layers, and how to degrade after a failure.

![Placement objects and state handoff across device, edge, and cloud](../../docs/public/topic_discussion/deployment_heterogeneous/edge_cloud_placement_map.svg)

| Placement layer | Objects it is better suited to carry | Common constraints | Evidence to retain |
|:---|:---|:---|:---|
| Device | Lightweight preprocessing, privacy-sensitive input, offline or low-dependency functions | device resources, model size, upgrade frequency | local capacity, offline quality, fallback reason |
| Edge | Nearby access, protocol conversion, caching, local batching | regional capacity, network jitter, model synchronization | RTT, queue wait, cache hits, regional load |
| Cloud | Large-model execution, cross-region pooling, multi-device parallelism, and unified evaluation | network round trips, cost, data governance | TTFT, P95/P99, throughput, capacity, and cost |

## Which objects to place first

A placement decision does not start by choosing “device” or “cloud”; it first identifies objects and constraints. Model weights, KV state, raw input, and output streams have different movement costs: weights usually avoid per-request movement, KV handoff must explicitly account for bytes and waiting, and input and output require evaluating network latency, privacy rules, and degradation plans at the same time.

![Decision path from objects and constraints to a placement plan](../../docs/public/topic_discussion/deployment_heterogeneous/edge_cloud_placement_decision.svg)

| Object | Question to ask first | Reasonable default tendency |
|:---|:---|:---|
| Raw input | Must it be processed locally; does uploading add unacceptable waiting or governance risk? | Prefer completing necessary filtering and de-identification on the device/edge |
| Model weights | Do they need to be shared across requests; does the target layer have stable capacity and runtime? | Keep them resident in the resource pool that can provide the required capabilities |
| KV state | Will the request continue generating across layers, instances, or stages? | Co-locate with the pool where decode runs whenever possible; record the handoff cost when handing off |
| Output stream | Are the first token and continuous streaming response sensitive to network and backpressure? | Retain end-to-end TTFT, interval, and disconnection evidence |

## How state handoff forms a measurable boundary

Cross-layer handoff may occur when a request enters the cloud, when Prefill and Decode are separated, during device-pool migration, or on failure rollback. Each handoff should have records of the sender, receiver, state type, byte count, transfer time, retries, and quality/session consistency. Without these fields, it is impossible to judge whether tiering improved the experience or merely moved the wait from one stage to another.

| Handoff type | Minimum fields to record | What to judge it together with |
|:---|:---|:---|
| Input uplink | payload bytes, RTT, queueing, authentication/parsing time | TTFT, failure rate, and data boundary |
| KV / session state | state bytes, sender/receiver, handoff time, retries | TPOT, P95/P99, session continuity |
| Model or configuration switch | revision, artifact, load time, rollback version | output consistency, capacity, and release risk |
| Degradation | trigger condition, target model/layer, quality gate | user-visible quality, cost, and recovery action |

## What evidence placement candidates need

An edge–device–cloud plan is compared with at least one “all in the cloud” or “single-layer execution” candidate on the same request set. Record end-to-end TTFT, P95/P99, transfer/waiting, quality, failures, and cost; if KV handoff is introduced, also separately state the state bytes and whether they overlap with computation. The goal is not to have as many layers as possible, but to choose the minimum necessary handoff under explicit data, latency, and capacity constraints.

## From a placement plan to multi-device validation

[04 Multi-Device and Service Tiers](./04_multi_device_and_service_tiers.md) provides PD, routing, and multi-instance candidates; [Part 02 · 81 Distributed Inference Project](../../02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb) saves communication and scaling evidence in a real multi-GPU environment, and finally enter [Part 05 · Inference Service Integrated Project](../../05_Integrated_Projects_and_Decisions/01_Inference_Service_Integrated_Project.md).

- [OpenTelemetry Semantic Conventions](https://opentelemetry.io/docs/concepts/semantic-conventions/): keep consistent resource and request attributes for cross-layer traces.
- [Part 02 · 39 Heterogeneous PD and Serving Tiers](../../02_PyTorch_Algorithms/39_Hetero_PD_and_Serving_Tiers.ipynb): review the Prefill / Decode separation and state handoff mechanism.
- [Deployment Question Chain](./walkthrough.md): the complete evidence order from artifact to the edge–device–cloud decision.
