# Inference Optimization Question Chain: Tracing the Wait, State, and Execution of a Group of Requests

In the same service, three requests are generating, and a long-input request arrives afterward. The long request may wait a long time for its first token, and the existing requests may also experience generation pauses. The following traces this group of requests continuously, distinguishing intra-layer computation, historical state, and shared resources, and then selects the candidates that need to be compared.

First record the request timing and quality requirements, and enter the corresponding branch according to the observation; after every change, return to the same request protocol and re-measure. To understand the metrics, read [request path](./01_request_path_and_metrics.md) first; the specific mechanisms and experiment entry points are provided by the links in each section.

![Choosing a mechanism from request observations and returning to paired re-measurement](../../docs/public/topic_discussion/inference_optimization/inference_optimization_story.svg)

## Which segment the first-token wait occurs in

From arrival to first output, a long request goes through queuing, admission, prefill, and return. If most of the time is spent queuing, even shortening the attention computation may produce no obvious improvement; only if it still takes long after admission should you look further into the intra-layer forward pass. The client-side first-token time and the device phase time therefore need to be recorded separately.

Prefill establishes the initial KV, and decode continues to read and append. The state occupancy of existing requests also affects whether the long request can be admitted. The figure below separates the computation phases from the state that runs through generation.

![Request lifecycle with state and phase metrics](../../docs/public/topic_discussion/inference_optimization/request_lifecycle_zh.svg)

## Why prefill is still long after admission

Read the attention, projection, feed-forward, and normalization time along the same decoder layer. The intermediate matrices of explicit attention may increase reads and writes; the dense feed-forward contains gating and multiple projections, and many short computations may also be spent on submission and write-back of intermediate values. First use [model forward and execution](./02_prefill_and_attention_kernel.md) to distinguish these costs, then choose a compilation, fusion, or kernel candidate.

The figure below unfolds attention, two residual paths, and the feed-forward computation along a LLaMA-style layer, then distinguishes kernel reads/writes, matrix shapes, and computation submission. Here FFN means feed-forward network, Pre-Norm means normalization before the sublayer computation, and Graph replay means re-submitting captured device work.

![Intra-layer data flow of a complete forward pass and three kinds of execution cost](../../docs/public/topic_discussion/inference_optimization/prefill_attention_zh.svg)

## How tokens are regrouped into batches when the model uses experts

After replacing this service with an MoE model, the tokens of the same iteration are assigned to different experts by the model router. Routing decides which experts are computed, the executor then reorders the input by expert, and after computation restores the original token order and performs weighted combination. Imbalance may form a few larger matrices, or cause cross-card waiting; the actual time needs to be explained together with the execution mode.

[MoE expert execution](../../02_PyTorch_Algorithms/INF-MOE-EXECUTION_MoE_Inference_Dispatch_and_Expert_Execution.ipynb) keeps the expert selection and weights unchanged and compares per-token execution with expert-batched execution. Results reused from a fixed routing plan still require separately accounting for the cost of constructing a dynamic plan before they can be put back into a real model.

![Expert grouping changes the execution arrangement while original token identity and weights stay aligned](../../docs/public/02_PyTorch_Algorithms/inf_moe_execution_flow.svg)

## Why subsequent generation still pauses after the first token returns

Existing requests need repeated forward passes, reads of historical KV, and waits for resources in the next iteration. First compare the single-iteration computation with the wait between iterations; the former leads into execution and cache analysis, and the latter into batching and phase quotas. Ordinary sampling and speculative generation also have different work compositions.

If speculative generation is chosen, the draft goes through consecutive acceptance and rejection correction, and a fully accepted segment may also append a target token. When the acceptance rate is high but the draft, verification, and correction costs are higher, the complete request may still become slower; [decoding strategies](./03_decoding_strategies.md) explain this trade-off through the final committed amount and the total cost.

![Acceptance, correction, and state rollback in ordinary generation and linear speculation](../../docs/public/topic_discussion/inference_optimization/decode_strategies_zh.svg)

<a id="generation-cache-scheduling"></a>

## How generation, cache, and scheduling constrain each other

While three decode requests keep generating, the candidate budget determines how many positions can be verified in this iteration and how much temporary state is requested; the actual accepted amount in turn determines which state is kept and which is rolled back. The cache pool provides available blocks, shared references, and restore costs, and the scheduler selects this iteration's members and workload accordingly. Even if a request with longer candidates can call the target model fewer times, it may delay other requests by occupying more cache and verification time.

In the figure, solid lines represent demand, state feedback, or actions, and dashed lines represent capacity and budget constraints. Every edge participates in subsequent iterations; the Task numbers indicate learning entry points, not three modules that a request passes through in order; preemption and release must be performed through the cache management interface.

![Generation demand, cache capacity, and scheduling budget form bidirectional constraints](../../docs/public/topic_discussion/inference_optimization/generation_cache_scheduling_constraints.svg)

## How growing cache changes which requests can be admitted

The three decode requests keep growing their historical state, and the long request's prefill needs to request new blocks. The logical cache grows with tokens, and physical blocks are requested when crossing pages; after a request ends, blocks still referenced by shares cannot be reclaimed immediately. Free slots and available cache are therefore different conditions.

First estimate the logical capacity from the number of layers, KV heads, length, and precision, then compare it with the block table, references, and actual allocation. For state anomalies, fix allocation and reclamation first; only when capacity is genuinely insufficient should you compare preemption, recomputation, or a more compact representation.

![KV establishment, paging, sharing, and capacity actions](../../docs/public/topic_discussion/inference_optimization/kv_cache_lifecycle_zh.svg)

## How much computation can be skipped when a long request carries a repeated prefix

If the long request shares a contiguous prefix with the existing cache, only the unmatched suffix needs processing. Before reuse, check the token sequence, model weights, positions, adapters, and cache representation, and confirm access permissions; after a successful match, the reference must also be incremented to protect the blocks in use. After the index finds a node, whether the device actually processed fewer of these prefix positions can be checked by the number of tokens actually reused.

Paging determines which physical block a logical position corresponds to, and the prefix index determines which computed state can be shared; the two can be combined. [The cache chapter](./04_kv_cache_lifecycle_and_reuse.md) links hit tokens, the unmatched suffix, capacity occupancy, and TTFT.

![What physical paging and prefix indexing each solve](../../docs/public/topic_discussion/inference_optimization/kv_cache_backend_mechanisms_zh.svg)

## How a long input shares the next iteration with existing decoding

Suppose one iteration processes at most eight tokens, and the three decode requests each take one. When the cache allows a new request to enter, the long request can process five input tokens in this iteration and then wait for subsequent iterations. The existing requests regain generation opportunities earlier, while the long request needs more iterations to finish prefill; the waits of both must be compared together.

After completed requests exit, continuous batching uses the released slots to admit waiting requests; queue priority, cache, and the token budget jointly constrain the members. The figure below classifies the competition among cache, batch, and phase, and [serving scheduling](./05_serving_scheduling_and_pd.md) then unfolds the specific iterations.

![Cache capacity, batching, and phase competition jointly constrain serving](../../docs/public/topic_discussion/inference_optimization/vllm_sglang_serving_zh.svg)

## Whether the next iteration's preparation can finish early

After the members are selected, CPU preparation, device transfer, and computation still have their own dependencies. The next batch's input can be transferred while the previous batch computes, but this batch's computation must wait for its own input to be ready, and a buffer can be overwritten only after its use ends. When adding a stream or thread, use a timeline to confirm that it actually reduces exposed waiting.

The figure below is a constructed example with two batches: the next batch's transfer overlaps with the previous batch's computation, and the next batch still has to wait for the GPU to become available. A real experiment records total time, transfer, and idle time separately, and does not treat a reduction in total transfer volume as already shortening request waiting.

![Preparation, transfer, and computation time for two batches](../../docs/public/topic_discussion/inference_optimization/07_execution_overlap_timeline.svg)

## What low bits change when capacity is still constrained

When weight residency crowds out cache, evaluate the weight representation; when computation or activation read/write cost stands out, compare activation scaling with low-precision computation; when historical state grows with context, observe the KV representation. A weight candidate requires checking the artifact and the loader, a runtime configuration requires confirming the actual kernel, and a cache candidate also requires checking per-step append and restore. Conversion, scaling, or dequantization may all increase execution cost.

Using the same tasks and request rules, check output length, termination, quality, resources, and latency separately. [Quantized deployment](./06_quantized_inference_and_deployment.md) focuses on how existing candidates perform on the target backend; calibration and bit-width selection belong to the quantization topic.

![Entering loading, execution, and result comparison according to the quantization target](../../docs/public/topic_discussion/inference_optimization/quantized_deployment_zh.svg)

## Which candidate is worth keeping

Return to the same group of requests and read the long request's first token, the existing requests' generation intervals, effective throughput, peaks, and failures. A single switch explains a mechanism, while a combined configuration only shows the gain of the whole scheme; first-time preparation, cold cache, and hot reuse must also be separated. When a candidate is faster but its answers are incomplete, the reduced output cannot be counted as a speedup at the same workload.

[Benchmarking and decisions](./07_benchmark_and_decision.md) place quality, SLO, and resource gates before ranking. Topic-specific results can provide candidate sources; an independent integrated project fixes the model and requests on its own and re-measures, and a single GPU can also complete the adoption judgment. When capacity or throughput is still insufficient, compare replicas or intra-model partitioning according to [distributed inference](./08_distributed_inference_and_parallelism.md), and additionally measure communication, load, and recovery costs.

![Comparison and decision under a common request and quality protocol](../../docs/public/topic_discussion/inference_optimization/benchmark_decision_zh.svg)

## After a single instance is insufficient, is a replica or a model shard added

When the model can reside fully but requests are queued, replicas can handle different requests separately; when weights and state exceed the single-GPU budget, the model or the context must be split. The figure below uses layer-wise partitioning to illustrate the latter path: the same request advances across devices and must also wait for inter-layer activation transfer. The two kinds of scaling compare routing and cache locality, and post-partition communication and capacity, respectively; for the specific trade-off, see [distributed inference](./08_distributed_inference_and_parallelism.md).

![Replicas admit requests separately, while layer-wise partitioning connects the same request through activations](../../docs/public/topic_discussion/inference_optimization/distributed_request_paths.svg)
