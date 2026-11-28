# 04 KV Cache Representation, Management, and Reuse

## Learning Questions

How does the key-value cache established by prefill grow during decoding? How does the system allocate, share, evict, and reclaim this state, and how does it trade off capacity, latency, and correctness?

## Core Mechanism

### Representation and capacity

Multi-head attention (MHA), grouped-query attention (GQA), and multi-query attention (MQA) determine how many sets of keys and values are stored per token; multi-head latent attention (MLA) further changes the representation of historical state. For an ordinary key-value representation, capacity grows approximately linearly with the number of layers, the number of KV heads, the context length, the number of concurrent requests, and the bytes per element.

$$
\text{KV bytes}\approx
2\times L\times H_{kv}\times D\times S\times B\times \text{bytes(dtype)}
$$

This assumes that all requests have the same cache length, that every layer uses the same number of KV heads and head dimension, and that K/V use the same precision; the factor 2 corresponds to keys and values respectively. The formula above accumulates logical state per request: with a shared prefix, positions that are referenced repeatedly are still counted multiple times. When estimating physical residency, count by unique physical block and its allocation size, then account for the block table, quantization metadata, allocator, and execution workspace. When request lengths differ, use the sum of the actual cache lengths of the requests in place of $S B$; without sharing, a difference between logically valid bytes and physical allocation can still remain because of tail blocks and reserved space.

| Variable | Meaning | Direct effect after growth |
|:---|:---|:---|
| $L$ | Number of model layers covered by the cache | Per-token state grows |
| $H_{kv}$ | Number of KV heads per layer | Per-token state grows |
| $D$ | Feature dimension of each key or value head | Per-token state grows |
| $S$ | Number of cached tokens per resident request | Per-request cache grows |
| $B$ | Number of requests holding KV state at the same time | Total resident capacity grows |
| $\text{bytes(dtype)}$ | Bytes per cache element | Capacity and read bandwidth change |

For example, with 24 layers, 8 KV heads, a head dimension of 128, 4096 cached tokens per request, and four requests using a cache of 2 bytes per element, the formula above gives about 1.5 GiB. Under the same conditions, appending one more token for each request adds about 96 KiB of logical K/V. If physical allocation is done by page, the actual allocation grows in steps when a page boundary is crossed.

MLA and KV Cache quantization can reduce the state bytes per token, but they do not replace physical paging, lifecycle management, or prefix matching.

These kinds of changes save different costs: a compact representation reduces per-token state, paging reduces reservation and fragmentation waste, reclamation frees residency that is no longer needed, and prefix reuse skips recomputation of existing input. With more free capacity, the service may admit more requests, but each request still has to read its own historical state. Logical bytes, actual occupancy, recomputation volume, and request time should therefore be observed separately; a drop in capacity alone does not prove that single-step decoding has become faster.

### Paged allocation and lifecycle

A paged cache divides physical device memory into fixed-size blocks and uses a block table to record the mapping from a request's logical positions to physical blocks; during attention execution, the block table is used to find where the historical K/V is actually stored. A request no longer reserves contiguous space according to the maximum length but requests space on demand during prefill and continuous decoding. A tail block may still waste a small amount of space, but the blocks of a finished request can be returned to the shared pool.

Suppose each block holds four tokens, and the eight prompt positions of request A are written into two blocks, P0 and P1. After prefill finishes, the ninth token of the sequence is sampled; when the next forward pass processes that token and writes its K/V, a third block, P2, is needed; when the tenth position is processed, the remaining space in P2 is still used. The executor can reserve P2 in advance, but sampling a token and writing the KV for that position are two separate moments. This explains why output progress, effective cache length, and physical block allocation need to be recorded separately.

If request B has the same first eight tokens as A, uses the same model weights, adapter, positional encoding and position numbering, and cache representation, and the access permissions allow sharing, B can reference P0 and P1 and then request P3 for its own suffix. In this case four physical blocks carry two requests instead of storing two complete copies of the prefix. The suffixes of the two requests are written to different blocks, while the shared prefix remains unchanged.

When A finishes, it releases its active references to the blocks, but P0 and P1 are still used by B and cannot be reclaimed. Once P2 has no active references, it can enter the reclaimable set; whether it is kept as prefix cache is decided by the cache policy. After B finishes, P0 and P1 may also become evictable cache blocks, but in-flight reads and writes must be confirmed to have ended, and the index and allocation state must be updated in sync. Capacity pressure determines when eviction is needed; it is not a condition for safe eviction. Request completion, reference count reaching zero, and physical capacity becoming available again are therefore different events.

![KV Cache lifecycle and resource boundaries](../../docs/public/topic_discussion/inference_optimization/kv_cache_lifecycle_zh.svg)

The scheduler chooses which requests run in the next round, while the cache resource pool maintains block allocation, references, residency, and reclamation. After A finishes, whether P2 has already been released and whether P0 and P1 are still referenced by B determine whether the next request can obtain enough space. Cache management provides the number of available blocks and the protected active state; the scheduler uses this to decide admission, advancement, or preemption, and counts the transfer and recomputation time needed for recovery as waiting. Scheduling actions must be performed through the cache state machine and must not bypass reference constraints to overwrite shared blocks directly.

### Prefix matching, indexing, and reuse

When multiple requests share consecutive identical tokens from the beginning, the already-computed prefix state can be reused. A general prefix cache first defines “which states can be hit”; a Radix index then organizes many shared paths in a compressed prefix tree to improve the efficiency of longest-prefix matching.

| Layer | Core question | Main evidence |
|:---|:---|:---|
| Prefix matching | How many tokens are matched consecutively from the start of the request? | Hit length, unmatched suffix length |
| Radix index | How are large numbers of prefixes inserted, split, and looked up? | Index nodes, longest matching path |
| State references | Is the matched cache shared safely? | Reference counts, number of reused tokens; in the example, P0 and P1 still belong to B's active state after A finishes |
| Request gain | Does skipping repeated prefill improve first-token latency? | TTFT, throughput, failed requests |

![Mechanism comparison of paged allocation and prefix indexing](../../docs/public/topic_discussion/inference_optimization/kv_cache_backend_mechanisms_zh.svg)

In the example above, B computes eight fewer prefix tokens but still has to wait for admission and compute its own suffix. Whether the saved prefill time shows up in TTFT also depends on queueing and suffix length; read the number of reused tokens together with the request time when comparing.

When comparing cache off with cache on, record the first establishment of the prefix and later hot reuse separately. The reuse length is determined by the backend's actual matching and the reusable blocks; retaining a prefix also occupies capacity and may squeeze other requests. Only by comparing the number of reused tokens and resident blocks against TTFT can you explain whether what was saved is recomputation or waiting; for request pairing and alternating order, see [Benchmark and Decision](./07_benchmark_and_decision.md).

### Capacity actions and correctness

When capacity is insufficient, cold cache can be evicted, active requests preempted, discarded state recomputed, or a more compact representation used. Eviction removes cache that no active request is currently using; preemption pauses requests that are not yet complete. After pausing, state can be swapped out to another storage location and moved back on recovery, or the state can be discarded and recomputed on recovery. Every action converts memory pressure into another cost; for the mechanism exercise on reference changes and capacity actions, see [Part 02 · 37 KV Cache Lifecycle and Capacity Control](../../02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control.ipynb), then use the table below to judge the time cost of each.

| Action | Capacity gain | Cost and risk |
|:---|:---|:---|
| Eviction | Frees cold cache that meets the safe-release conditions | A later access to that prefix may miss and require prefill again |
| Preempt and swap out | Frees GPU residency capacity | Adds transfer and recovery latency |
| Preempt and recompute | Frees the residency of discarded state without storing that state elsewhere | Recomputes history on recovery; a request that has not yet produced output may see higher TTFT, and a request that has started generating may see longer generation gaps; both may increase E2E |
| Compact representation or quantization | Reduces cache bytes per token | Introduces reconstruction, kernel support, and quality risks |

A prefix index must check both the token sequence and the computation conditions under which these K/V were generated. Identical text with different tokenization, or differences in model, adapter, positions, and cache precision, can all make old K/V no longer applicable; tenant permissions also determine whether shared state can be accessed.

## Selection Conditions and Verification Evidence

| Observed symptom | Check first | Next step |
|:---|:---|:---|
| Capacity is exhausted quickly after context or concurrency increases | Per-token state and block utilization | Compare GQA/MLA, paging, and KV quantization |
| Repeated prefixes are obvious but TTFT does not drop | Hit conditions, index, and actual reuse count | Check prefix matching and the Radix index |
| Preemption and long tails appear under capacity pressure | Eviction, swap-out, or recomputation policy | Read the lifecycle and capacity-pressure evidence |
| Cache capacity is sufficient but throughput is still low | Batch organization or execution scheduling | Move to serving iteration and scheduling analysis |

## Related Reading

- [PagedAttention paper](https://arxiv.org/abs/2309.06180)
- [vLLM](https://github.com/vllm-project/vllm)
- [SGLang](https://github.com/sgl-project/sglang)
