# 05 Serving Budgets, Batching and Phase Scheduling

## Learning Questions

Three requests are generating token by token when a long-input request arrives. Processing the full long input immediately may make existing requests wait; always prioritizing decode may in turn leave the new request unable to get its first token for a long time. Serving scheduling has to decide, among cache, token budget, and wait targets, who runs in the next round and how much work runs.

The rest of this page follows this group of requests continuously, entering the execution timeline from admission, dynamic backfilling, and phase quota; when single-instance arrangement is still insufficient, it then compares resource pool splitting and routing.

## The Next Round Reads the Queue, and Also the Cache

The scheduler reads waiting requests, active requests, and cache capacity. Admission is allowing a waiting request to occupy an active slot and the cache resources it needs; it is not the same as the request having just arrived at the server. Request priority gives the selection preference, cache decides whether state can be retained, and the single-iteration token budget constrains the actual work. All three conditions must be satisfied together; you cannot select requests in queue order and only then discover that there is no space to write KV.

Suppose three decode requests each advance one position per round, the server keeps at most four active requests, and the iteration token budget is eight. Provided the cache can hold the new blocks, the long input can enter the fourth slot; if the arrangement protects existing decodes first, this round first reserves three units of work for the three requests and then splits the remaining five positions among prefill. Eight is the serving budget of this example, not a universal hardware constant, and reserving three decode positions is not a fixed rule of every scheduling policy.

| Constraint | What it limits in the example | Action when exceeded |
| --- | --- | --- |
| Active slots | Which requests are kept at the same time | Wait or pause at a safe boundary |
| KV capacity | Whether new and old state can stay resident | First reclaim releasable state, then decide admission or preemption |
| Token budget | Total work of prefill and decode this round | Shrink the input chunk or defer some requests |
| Wait target | Which requests cannot yield any further | Adjust priority, quota, or reject new pressure |

## Continuous Batching Backfills Between Rounds

A fixed batch often waits for the requests in the same batch to finish before admitting new requests. If one short request has already finished while other requests are still generating, the freed slot may stay idle. Continuous batching removes finished requests at the iteration boundary — that is, after this round's results and request state are updated and before next round's work is determined — and backfills the waiting requests that can be admitted; it changes the active set, rather than guaranteeing that each request's single-step computation is faster. For a mechanism exercise on batch backfilling, see [Part 02 · INF-CONTINUOUS-BATCHING Continuous Batching](../../02_PyTorch_Algorithms/INF-CONTINUOUS-BATCHING_Continuous_Batching.ipynb); the following continues to observe how backfilling and the phase budget jointly affect waiting.

Continuing the previous example, after one decode request finishes, its active reference is released, and the next round can give the slot and part of the token budget to a waiter. The scheduler first confirms which blocks can be reallocated, then judges whether new members can write state. A request finishing does not mean that all associated KV has already become free blocks; shared or cache-retained state may still be occupied. If the completion event, references, and membership updates are not synchronized, duplicate execution or premature overwrite may occur.

## How Chunked Prefill Changes the Two Kinds of Waiting

If the new request has twenty uncached input tokens, five can be processed first under this round's remaining budget and the rest continued in later rounds. Existing decode requests therefore get another execution opportunity within a shorter interval; the long request needs more rounds to finish prefill, and its TTFT may rise or fall depending on queuing and the per-round cost.

If chunks are too large, long decode intervals may still occur; if chunks are too small, matrix efficiency may drop and commit and round costs increase. When comparing, record the long request's first token, the existing requests' generation intervals, and overall throughput at the same time; you cannot pick only the most favorable one.

A cache hit also changes this round's actual work: if fifteen of the twenty input tokens already have a reusable prefix, only five suffix tokens need processing. But the hit state must have completed reference and capacity checks; identical text alone is not enough to skip computation.

First look at the case with no prefix hit: the three decode requests are labeled A, B, and C, and the newly arrived long-input request is labeled D. The iteration token budget of eight tokens is still used, and it is assumed that the cache is sufficient and every round can admit the work in the table below. B finishes at the end of round 1; the next round has only two decode positions to advance, so D can process one more input position. The completion event in the table is a constructed condition; rounds are not equal-length time slices; after prefill finishes, the first token can be sampled, which here does not additionally occupy an input position.

| Round | D's remaining input at the start of the round | Selected work | Change after the round ends |
| --- | --- | --- | --- |
| 1 | 20 | A, B, and C each decode 1 position; D prefills 5 positions | B finishes and releases its active reference; D has 15 left |
| 2 | 15 | A and C each decode 1 position; D prefills 6 positions | D has 9 left |
| 3 | 9 | A and C each decode 1 position; D prefills 6 positions | D has 3 left |
| 4 | 3 | A and C each decode 1 position; D prefills 3 positions | D finishes prefill and samples the first token; it then enters decode |

## The Same Token Count Does Not Guarantee the Same Round Cost

Prefill and decode have different matrix shapes and history read volumes; context, precision, and the execution path also change the cost. The token budget is a controllable proxy for work and needs to be corrected by actual iteration time. Iteration cost can first form a hypothesis from the approximate relation of computation and transfer overlap, and then locate exposed waiting from the trace.

For example, construct two rounds that each process eight positions: one round is three decode positions plus five prefill positions and takes 6 ms; the other is eight long-context requests each decoding one position and takes 10 ms. Although the latter has the same token count, it needs to read more historical KV. The numbers here do not predict actual device performance; they show that the budget constrains work, while round completion time decides when a request can get an execution opportunity again. Therefore, membership, phase, context, and round time should be recorded together.

MoE also splits the same batch of tokens into expert matrices of different sizes. Even if the batch token count stays the same, the expert load distribution may still change. The serving scheduler selects the batch, the model router selects experts, and expert placement arranges devices; the three must not be conflated into one “routing.” [The expert execution mechanism](../../02_PyTorch_Algorithms/INF-MOE-EXECUTION_MoE_Inference_Dispatch_and_Expert_Execution.ipynb) provides a local comparison under fixed routing; cross-GPU exchange still needs expert-parallel evidence.

## Overlap Preparation and Computation Only When Dependencies Allow

After the batch is selected, the CPU prepares the next round's input while the GPU executes the current round; necessary transfers and state handoffs can overlap with independent computation. This batch's computation must still wait for its own inputs to be ready; buffers must also be retained until use ends. Adding streams or threads does not by itself eliminate these dependencies.

The figure below uses the constructed timing of two batches to show preparation, transfer, and computation: the later batch's input can be transferred early, but computation must wait until both the input and the device are ready. A transfer covered by other work still occupies resources; only when it leaves the critical path can it shorten request waiting. Timing should distinguish total duration, exposed transfer, and idle gaps.

![Dependencies and overlap of preparation, computation, and state handoff in the timeline](../../docs/public/topic_discussion/inference_optimization/07_execution_overlap_timeline.svg)

## When to Consider Splitting Resource Pools

Within a single instance, you can first change the phase quota and chunk size; only if the resource demands of the two phases are still hard to satisfy at the same time should you evaluate prefill/decode disaggregation (PD disaggregation), in which different execution resources carry Prefill and Decode separately. After splitting, KV must be handed off across roles, and requests must also wait for the target pool to admit them. The contention that was reduced may be offset by transfer or imbalance between the pools.

For example, when the prefill pool has finished computing the long input but the decode pool does not have enough capacity to admit it, the request still waits, and the source pool may also keep the KV. Splitting does not remove the capacity constraint; it adds the two conditions of handoff and target-pool admission. Heterogeneous resources also require confirming that the state formats on both sides are compatible, and whether a failure can continue or be recomputed in the original pool.

Attention–FFN decoupling (AFD) goes further by splitting computational roles by layer and transferring inter-layer activations; the object and frequency of its handoff differ from handing off KV after prefill completes. Cross-role dependencies, communication, and recovery costs are compared further in [Distributed Inference](./08_distributed_inference_and_parallelism.md).

## Backend Comparison Selects by Mechanism Capability

Paging, prefix indexing, batching, and PD belong to different layers. When comparing two backends, first confirm the paths and configurations each actually supports; you cannot attribute paging to only one backend and prefix reuse to only the other. The following classifies by question rather than treating backend names as mutually exclusive mechanisms.

![Cache, batch, and phase resource contention in serving requests](../../docs/public/topic_discussion/inference_optimization/vllm_sglang_serving_zh.svg)

When putting the example back into real serving, use arrival, admission, execution, and completion events to explain queuing and round waiting, then cross-check each round's membership, phase budget, and cache headroom. For the pairing, quality, and tail-latency comparison of different configurations, see [Benchmark and Decision](./07_benchmark_and_decision.md).

## Related Reading

- [Continuous batching](../../02_PyTorch_Algorithms/INF-CONTINUOUS-BATCHING_Continuous_Batching.ipynb): membership changes between rounds.
- [Phase scheduling](../../02_PyTorch_Algorithms/38_Prefill_Decode_Scheduling.ipynb): whole and chunked prefill.
- [State handoff and execution overlap](../../02_PyTorch_Algorithms/INF-SERVING-OVERLAP_Serving_Overlap_and_State_Handoff.ipynb): buffer dependencies and exposed waiting.
- [Attention–FFN decoupling](../../02_PyTorch_Algorithms/INF-AFD_Attention_FFN_Disaggregation.ipynb): role splitting and bidirectional payload.
