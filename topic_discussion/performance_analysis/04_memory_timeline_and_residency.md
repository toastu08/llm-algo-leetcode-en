# 04 Memory Timeline and Residency State

When memory is insufficient, first find the objects still occupying space at the peak; when allocation is frequent or reclamation is delayed, then check whether those behaviors make computation wait. This section puts object size and creation and release instants back on the same timeline to explain how the peak forms.

<a id="先定位峰值与生命周期"></a>

## First Locate the Peak and the Lifecycle

Put the peak back into the run stage and distinguish long-lived state from temporary workspace. `allocated` is the memory already allocated to tensors, while `reserved` is the memory held by the allocator; when analyzing space that is not used by active allocations, compare the two values at the same instant. The maxima of the two intervals may occur at different instants, and their difference cannot represent the reserved space at the peak. The 32, 16, 8, and 8 MiB in the figure are illustrative sizes for explaining the residency sum, not measurements from this machine; horizontal length represents time, not capacity.

| Observation | Hypothesis that can be raised | Evidence still to be added |
|:---|:---|:---|
| The `allocated` peak rises | Active-object capacity increased | Object type, shape, and lifecycle |
| `reserved` is clearly above `allocated` at the same instant | The allocator holds more space than active tensors use | Memory snapshot, allocation frequency, and reuse |
| Activations stay resident across the backward pass | Training-state pressure rises | Comparison of the computation graph and activation checkpointing |
| The cache grows with concurrency | Request-state capacity is limited | Context, concurrency, and eviction policy |

![Memory timeline and residency diagnosis](../../docs/public/topic_discussion/performance_analysis/memory_timeline_diagnosis.svg)

<a id="用驻留区间解释峰值"></a>

## Explaining the Peak with Residency Intervals

First mark the allocation and release instants of each independent storage, then count the bytes still resident at the same instant. Let storage $i$ occupy $b_i$ bytes, with allocation and release instants $a_i,f_i$, and let $\mathbf1(\cdot)$ be the indicator function that is 1 when the condition holds and 0 otherwise; then:

$$
M(t)=\sum_i b_i\mathbf1(a_i\le t<f_i),\qquad M_{\mathrm{peak}}=\max_t M(t).
$$

$t$ is time within the observation window, and both $M(t)$ and $M_{\mathrm{peak}}$ are in bytes. A view that shares the underlying storage is counted only once; allocations and releases at the same instant use a consistent event ordering. The schematic assumes a fixed number of bytes per row and no shared storage; only the interval in which all four object classes are resident together is the peak interval in the figure. A real allocator also involves alignment, caching, and other behaviors; the ledger should be checked against measured values over the same scope, and cannot directly replace the memory usage of the whole device.

`reserved` being higher than `allocated` means the allocator still holds space not used by active allocations; to judge whether fragmentation exists, memory snapshots, allocation failures, or reuse records are still needed.

| Object | Common residency interval | Question to ask when the peak appears | Discriminating comparison that can be made |
|:---|:---|:---|:---|
| Parameters, gradients, and optimizer state | Long-lived after loading or after an update begins | Does the state itself exceed the capacity budget? | Fix the model, input, and update budget, and change only the data type, sharding, or update scope |
| Saved activations | From creation in the forward pass until release after the last consumption | Do they overlap with gradients and temporary workspace? | Peak and training-step time before and after activation checkpointing |
| Temporary workspace | Short-lived within a single operator or stage | Does it land exactly in a window where other objects have not yet been reclaimed? | Operator or backend comparison under fixed shapes |
| KV Cache, request state | From request entry until completion or eviction | Do context, concurrency, or eviction delay expand the capacity? | Change concurrency or reuse rate under a fixed request length |

## Moving into Capacity-Strategy Re-measurement

Practice lifecycle estimation and reconciliation against constructed snapshots with [Part 00 · 18 Memory Profiling](../../00_Prerequisites/18_Memory_Profiling_and_Optimization.ipynb); the CPU exercise in [Part 02 · PERF-MEMORY-TIMELINE](../../02_PyTorch_Algorithms/PERF-MEMORY-TIMELINE_Memory_Residency_and_Peak_Overlap.ipynb) computes active objects from allocation and release events, while the GPU comparison measures the peak, duration, and checksum after a lifecycle change. Once the peak objects are confirmed, training state moves into [Performance Optimization · Training Inputs and State](../performance_optimization/03_training_memory_ledger.md), and request state moves into [Performance Optimization · Inference State Capacity](../performance_optimization/04_inference_memory_and_kv_cache.md), to continue comparing capacity gains against the time and quality costs.
