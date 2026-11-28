# 07 Strategy Combination and Bottleneck Shift

## Learning Questions

Even when single candidates are each effective, their combined gains cannot be added directly. Two candidates may contend for the same bandwidth or VRAM, or may change each other's execution order, moving the original main constraint to a new stage.

This section compares the baseline, single candidates, combined candidates, and rollback plans, and re-checks the critical path, capacity, quality, and cost under the same workload. After correctness, quality, and resource safety pass, a single item that has not yet reached the gain target may also take part in the combination comparison, but its failed items must still be retained; final adoption is determined by whether the measured combination reaches the preset gate.

![From local candidates to the end-to-end performance decision](../../docs/public/topic_discussion/performance_optimization/strategy_combination_decision.svg)

## Which Dependencies and Conflicts Exist Between Single Candidates

First list the object each change acts on and its resource requirements, then judge whether the two can be enabled at the same time. When they share bandwidth or reduce the same work, the combined gain may be lower than the sum of the single-item gains; after one item frees capacity, the other may also gain execution space it did not have before.

| Combination relationship | Example | Must check |
|:---|:---|:---|
| Prerequisite dependency | A quantized artifact must first be supported by the loader and the execution backend before the low-precision kernel can be tested | Artifact version, load path, and actual kernel |
| Shared resource | Input prefetching and offload both occupy host memory and PCIe bandwidth | Exposed H2D/D2H, host memory, and per-step time |
| Capacity synergy | After activation recomputation frees capacity, a larger batch size is allowed | Throughput, peak, and per-step time under the new batch size |
| Execution conflict | Operator fusion changes intermediate tensors and may break the original overlap window | New timeline, workspace, and synchronization points |
| Serving conflict | A larger batch raises throughput but lengthens TPOT or P99 | Request distribution, queue, throughput, and tail latency |
| Quantization combined with caching or scheduling | Compressed weights or KV change the available capacity, and the batching and cache policies adjust accordingly | First fix the requests, concurrency, and scheduling to measure the single item and the combination, then scan capacity separately; re-check the target kernel, long-context quality, and tail latency |
| Distributed conflict | State sharding lowers per-GPU capacity but increases collective communication | Capacity, exposed communication, scaling efficiency, and recovery |

## How Does the Combination Order Change Resources and the Critical Path

First fix the workload to compare the baseline, A, B, and A+B, then compute the marginal change of the combination relative to the best single item in this run. Only when the configuration rewrite or execution order really changes the artifact, shape, and dependencies should A→B and B→A be measured separately; independent switches do not need a manually added order experiment. The capacity-expansion gain after changing the batch size or concurrency gets a separate control.

| Comparison stage | Fixed content | Content to re-measure |
|:---|:---|:---|
| Baseline | Workload, environment, quality gate, and resource budget | Original critical path, peak, and failure states |
| Single candidates A / B | Their independent configurations and execution paths | Single-item gain, cost shift, and applicable scope |
| Combination A+B | Inputs, measurement, and judgment gates in the same experiment | Marginal gain relative to the best single item, P95, and resource contention |
| Combination A → B | Apply A first, then apply B in the new state | Marginal gain of B, shared resources, and new synchronization points |
| Combination B → A | Re-measure when the reverse execution order is feasible | Whether the order changes the artifact, shape, or execution path |
| Rollback plan | A recoverable baseline or a single candidate that has passed | Rollback time, state consistency, and remaining capacity |

## Where Has the Main Constraint Shifted

After combination, check the end-to-end time and the per-stage changes at the same time. The original bandwidth limit may weaken, and freed capacity may make input supply the new limit; observing only that the share of a stage has risen cannot confirm that it has become the main bottleneck — an execution trace, a resource reference, or a control targeted at that stage is also needed.

| Combination result | Question to answer | Decision action |
|:---|:---|:---|
| Total time drops and the share of the original bottleneck falls | What is the new longest stage | Build a resource or dependency hypothesis for the new stage |
| A single item is effective, but the gain disappears after combination | Do the two contend for the same resource or repeatedly reduce the same work | Keep the item with the higher marginal gain |
| Capacity increases but throughput is unchanged | Whether input, compute, communication, or scheduling has become the new upper bound | Stop expanding capacity and investigate the new constraint |
| The average improves but P99 degrades | Whether the queue, length dispersion, or failure retries have been amplified | Narrow the applicable scope or roll back the combination |
| The gain holds only for some shapes | Whether the execution path or compute kernel changes with the shape | State the admission scope explicitly and keep a rollback path |

## Composite Re-measurement and Rollback Decision

[PERF-COMPOSITION](../../02_PyTorch_Algorithms/PERF-COMPOSITION_Strategy_Interaction_and_Bottleneck_Shift.ipynb) provides a local combination comparison. After completing it, check the actual path, quality, re-analysis, and rollback records against the target workload; the output similarity and latency gain of the local MLP can only support that local comparison. For the full project entry and registered results, see the [experiment asset table](./experiment_assets.md#项目实验).

| Field group | At least record |
|:---|:---|
| Comparison conditions | Model, version, hardware, data type, execution backend, workload, warmup, repetitions, and parallelism configuration |
| Candidate configuration | Single-item parameters, necessary combination order, artifact version, execution path, and applicable scope |
| Results | Stage time, latency/throughput, peak VRAM, communication/queue wait, I/O, quality, and failures |
| Bottleneck shift | Main constraint, critical path, and resource upper bound before and after combination |
| Decision | `accept / tune / reject`, unverified risks, stop conditions, and rollback plan |
