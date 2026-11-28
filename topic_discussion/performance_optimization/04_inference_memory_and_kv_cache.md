# 04 Inference State Capacity and KV Cache Cost

## Section Guide

Inference capacity is not determined only by model weights. KV Cache keeps growing with the context and the active requests, and its representation, physical allocation, reuse, eviction, and data type jointly limit concurrency and affect TTFT, TPOT, and tail latency.

This section puts the per-token state cost, the request distribution, and the serving metrics into the same comparison. Weight quantization first changes the resident part of the model, activation quantization affects the intermediate tensors during computation, and KV quantization changes the state that grows with requests; when verifying capacity gains, these objects and the temporary workspace must be recorded separately.

## How KV State Grows with Requests

First estimate the per-token KV from the model structure, then count the logical capacity over the active sequences, and finally check the actual block allocation, sharing, and free space. [Part 01 · 11 KV Cache Growth](../../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.ipynb) gives the basic estimate, while [Part 02 · 22 PagedAttention](../../02_PyTorch_Algorithms/22_vLLM_PagedAttention.ipynb) and [Part 02 · 37 KV Cache Lifecycle](../../02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control.ipynb) explain how logical state maps to physical blocks.

| Capacity field | Question it answers | Run information that must be paired with it |
|:---|:---|:---|
| Per-token K/V representation and data type | How much state one more token adds for a single request | Model structure, layer count, KV head count, data type |
| Active sequence length | How much history state each current request keeps | Input/output length distribution and termination state |
| Number of active requests | How many requests occupy state at the same time | Queuing, admission, and iteration batch |
| Block utilization and fragmentation | Whether physical allocation wastes capacity | Block size, tail block, and free blocks |
| Sharing and reference counts | Whether prefix state can be reused by multiple requests | Hit, invalidation, eviction, and reclamation events |

## How the Request Distribution Changes Capacity and Latency

The same cache policy may significantly lower TTFT for requests with more shared prefixes, yet for random requests it may only add matching and maintenance overhead. The length, concurrency, and shared-prefix distributions must be recorded together with the cache results.

| Change in request distribution | Object it changes first | Possible serving outcome |
|:---|:---|:---|
| Longer context | Per-request KV and attention read volume | Concurrency drops, TPOT rises, eviction increases |
| More active requests | KV resident at the same time and iteration workload | Throughput rises then plateaus, P99 keeps growing |
| More shared prefixes | Reusable blocks and avoided prefill tokens | TTFT drops; matching cost may also increase |
| Dispersed output lengths | Request exit instants and tail-block occupancy | Empty batch slots, fragmentation, and higher tail latency |

![Relationship among KV capacity, concurrency, and serving latency](../../docs/public/topic_discussion/performance_optimization/kv_capacity_concurrency_latency.svg)

## The Cost of Allocation, Reuse, Eviction, and Compression

[Part 02 · 24 Prefix Cache](../../02_PyTorch_Algorithms/24_Prefix_Cache_Matching_and_Reuse.ipynb) and [Part 02 · 34 RadixAttention](../../02_PyTorch_Algorithms/34_SGLang_RadixAttention.ipynb) reuse existing state through indexing, while [Part 02 · 54 KV Quantization](../../02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb) changes the representation of each piece of state. The work they reduce is different; check hits, actual bytes, and the added overhead separately.

| Candidate | Expected gain | Added cost or limitation |
|:---|:---|:---|
| Paged allocation | Lowers the contiguous-memory requirement and external fragmentation | Page table, tail block, and block-management overhead |
| Prefix reuse | Avoids repeated prefill and state creation | Matching, indexing, reference counting, and invalidation handling |
| Eviction or recomputation | Releases state when capacity is insufficient | Hit loss, recomputation, swap-in/swap-out, or request latency |
| KV quantization | Lowers per-token storage and transfer bytes | Error, dequantization, and execution-backend limitations |
| Compact representations such as MLA | Reduces history state at the model-structure level | Requires a matching model architecture and compute path |

## How to Verify Capacity Gains

First measure the effect of the representation change under the same request list, lengths, concurrency, and scheduling configuration, then separately test the higher concurrency that the released capacity allows. The latter group answers how many requests the system can carry; register the two groups of results separately, and avoid writing the newly added batching opportunity as a direct speedup under the same workload.

| Observation | Evidence that must be added | Judgment |
|:---|:---|:---|
| Peak memory drops | Same length, concurrency, quality, and execution path | Confirms only the capacity gain, not automatically a speedup |
| Hit rate rises | Reused tokens, matching time, TTFT, and request distribution | Distinguish between the compute gain from avoiding prefill and whether request-side TTFT improves |
| Concurrency limit rises | Queuing, TPOT, P99, rejection, and OOM | Adopt only if tail latency and quality remain within the gate |
| Capacity rises after quantization | Real backend, compute kernel, dequantization, and quality | Judge the performance gain only after the execution path holds |
| Quantization is faster under the same request load | Same request list, concurrency, scheduling, quality gate, and timing scope | Compare TTFT, TPOT, throughput, and tail latency under that load |
| Throughput rises after increasing concurrency | Concurrency sweep, peak, rejection rate, and SLO for the floating-point and quantized schemes respectively | Register as the serving-scaling gain enabled by capacity; if the floating-point baseline OOMs, keep the failure state and do not compute a speedup at that point |
| Eviction reduces OOM | Recomputation/swap time, failure rate, and request completion rate | Cannot use higher tail latency to mask insufficient capacity |
