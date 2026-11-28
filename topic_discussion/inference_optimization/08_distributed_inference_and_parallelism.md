# 08 Distributed Inference and Parallelism

## Learning Questions

A model fits on a single GPU, yet cannot process arriving requests in time; another model cannot even hold the weights and state needed for a single request. The former can consider replicating full instances, while the latter needs to split the model or the context. The two kinds of scaling change different objects, communication, and failure scope.

First use the capacity and time ledger to choose a branch, then compare the computation saved by adding devices, the communication introduced, and request waiting. The figure below takes a full replica and layer-wise sharding as examples: replicas let different requests execute separately, while layer-wise sharding lets the same request pass through multiple devices; tensor parallelism and context parallelism also introduce different intra-layer exchanges.

![Full replicas process requests separately; layer-wise sharding makes the same request execute across devices](../../docs/public/topic_discussion/inference_optimization/distributed_request_paths.svg)

## When the Model Fits, First Distinguish Queuing from Single-Request Computation

Suppose a constructed service receives 12 requests per second on average, and a single instance can stably complete only 8. If requests are independent of each other, adding an identical replica can share the arrival stream, but each request is still processed by one full instance. It may shorten queuing, but does not directly shorten the single-request model forward pass.

Two replicas totaling 16 requests per second is only an ideal capacity that ignores routing, load imbalance, and state locality. If a shared prefix is spread across two cache pools, each instance may prefill it again; pinning a session to the same instance may in turn create a hotspot. Replica routing therefore needs to consider queue, cache, and session continuity at the same time, rather than only distributing requests round-robin.

## When the Model Does Not Fit, Sharding Must Also Preserve the Workspace

Consider another constructed ledger: weights occupy 18 GiB, the available budget per GPU is 12 GiB, and the KV, activations, and workspace of the target request need additional capacity. Dividing the weights evenly into two only yields about 9 GiB of weights per GPU; it does not yield a total per-GPU footprint below 12 GiB. How the cache is sharded, which tensors stay replicated, and how much communication buffers occupy are all decided by the parallel scheme.

| Branch | How the same request executes | Main added cost |
| --- | --- | --- |
| Pipeline parallelism (PP) | Passes through model layers on different devices in sequence | Inter-stage activation transfer, stage imbalance, and pipeline bubbles |
| Tensor parallelism (TP) | Multiple devices jointly complete intra-layer matrix computation | Intra-layer collective communication and synchronization |
| Context parallelism (CP) | Context or attention working set distributed across devices | Cross-shard state exchange required by attention |
| Expert parallelism (EP) | Tokens are sent to the devices holding the selected experts | Dispatch, combine, and expert load imbalance |

When a single GPU cannot hold the original model, first save the capacity failure and the resource estimate of the target model, then establish the smallest runnable parallel configuration as the baseline for later comparison. Shrinking the model can help check sharding correctness, but its time cannot serve as the single-GPU performance of the original model.

## Why Multiple GPUs Do Not Necessarily Shorten One Iteration

Suppose a runnable single-device reference iteration takes 20 ms; a constructed dual-GPU scheme shortens device computation to 11 ms but adds 7 ms of communication and waiting that computation cannot cover, so the critical path is about 18 ms and the speedup is only about 1.11×. If exposed communication grows to 12 ms, the total is about 23 ms, which is actually slower. This assumes both sides complete the same work; the numbers only explain the trade-off between computation and communication.

Total communication duration and exposed communication are different: some transfers can overlap with independent computation, and only the part that is not covered and blocks subsequent computation directly lengthens the critical path. Synchronization also waits for the slowest participant, so average computation time is not enough to explain multi-GPU iteration. Completion times of each device, communication intervals, and idle gaps should be compared.

MoE especially needs to retain the assignment counts of each expert and each device. If a batch of tokens concentrates on a few experts, idle devices cannot automatically take over weights that do not belong to them; the cross-GPU dispatch cost and the computation of the hottest device may jointly determine this round's time. Expert placement and routing semantics differ; you cannot create balanced benefits by arbitrarily re-choosing experts.

## How to Handle Request Failures After Scaling

When an independent replica fails, new requests can be reassigned to healthy instances; for a request that has already output part of its content, you must also judge whether the input, generation progress, and KV are recoverable. A direct retry may regenerate content, and retry success cannot be equated with uninterrupted continuation.

Failure domain refers to the execution scope that one failure affects. Model-internal parallelism usually has a larger failure domain: if one member on which the same request depends fails, the whole parallel group may stop. Recovery requires rebuilding membership and communication state, then deciding whether to continue from existing state, recompute, or return a failure. Prefill/decode disaggregation also requires confirming whether the KV handoff has completed and its ownership, to avoid the source and target pools advancing the same request twice.

| Comparison question | Observation retained | Scope of judgment |
| --- | --- | --- |
| Does request capacity increase? | Completion rate, queuing, throughput, and tail latency under the same arrival stream | Benefit of replica scaling and routing |
| Does a single instance fit and run faster? | Per-GPU peak, computation, communication, idling, and the full iteration | Capacity and time cost of model sharding |
| Can state be recovered safely? | Failed requests, output progress, rebuild time, and extra computation | Failover and request recovery |

Choose [communication and parallelism mechanisms](../communication_parallelism/intro.md) according to the above capacity or queuing question, and record the computation, communication, and request completion time of each device in the target topology. For experiment inputs and existing results, see [the asset table](./experiment_assets.md); for request pairing and adoption decisions, see [Benchmark and Decision](./07_benchmark_and_decision.md).

## Related Reading

Choose a branch in [Part 01 · 26 Parallel Strategy Decision Framework](../../01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.ipynb) according to capacity and throughput constraints: request sharing enters [Part 02 · PAR-REPLICA Serving Replicas and Request Routing](../../02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.ipynb), model sharding enters [Part 02 · 87 Model-Internal Parallel Benchmark](../../02_PyTorch_Algorithms/87_Model_Internal_Parallel_Benchmark.ipynb), and expert cross-GPU enters [Part 02 · 80 MoE Expert Parallel Benchmark](../../02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.ipynb). For the logical check of the target topology, see [Part 02 · 81 Distributed Inference Logic Verification](../../02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb); actual multi-GPU execution still needs corresponding device validation.

- [Part 01 · 28 Fault Tolerance and Checkpointing](../../01_Hardware_Math_and_Systems/28_Fault_Tolerance_and_Checkpointing.ipynb)
- [Part 02 · 47 Communication Profiling](../../02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb)
- [Part 02 · 49 Parallelism Strategy Selection](../../02_PyTorch_Algorithms/49_Parallelism_Strategy_Selection.ipynb)
- [NCCL](https://github.com/NVIDIA/nccl)
