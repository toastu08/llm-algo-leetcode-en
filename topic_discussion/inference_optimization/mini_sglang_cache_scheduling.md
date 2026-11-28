# Mini-SGLang Cache and Execution Comparison

When two requests share a stretch of input, how much less computation does the second request need? After a long input joins, how long will the existing decode requests wait? These questions involve prefix indexing, iteration budgets, and execution order respectively. Read along the changes in shared state first, then observe scheduling and low-precision execution, so that different optimizations are not all reduced to “the framework is faster”.

Start using this comparison at Task3: understand [cache state and reuse](./04_kv_cache_lifecycle_and_reuse.md) first, or already have equivalent grounding, before reading the scenarios below. For installation, see [Quickstart](./quickstart.md); for the code branch, pinned version, and run preparation, see the [teaching engine assets](./experiment_assets.md#teaching-engine).

<a id="prefix-cache"></a>

## How the same prefix becomes reusable state

The prefix cache reuses the KV state already computed for the same input prefix, not the answer to a similar question. First find the radix cache entry point in the [Mini-SGLang feature description](https://github.com/sgl-project/mini-sglang/blob/main/docs/features.md): the tree index locates the matchable prefix, and the underlying storage holds the corresponding KV. When comparing with [nano-vLLM block management](./nano_vllm_request_walkthrough.md#cache-blocks), observe the match length, physical allocation, and reference changes separately.

Construct three illustrative inputs: A is “shared prefix P + question one”, B is “P + question two”, and C uses a different prefix. Process A first, then B, and observe how much input matches and how much of the remaining suffix still needs computation; C checks the behavior on a mismatch. The comparison target should be the token sequence actually fed to the model after the chat template is applied; text that looks identical does not necessarily mean identical token prefixes, and matching may also be limited by storage granularity.

When observing the end of a request, first distinguish “releasing an active reference” from “deleting reusable cache”: a prefix that no active request uses may still be retained until capacity pressure requires reclamation; state still used by other requests cannot be overwritten directly. For detailed matching and reference exercises, see [Part 02 · 24 Prefix Cache Matching and Reuse](../../02_PyTorch_Algorithms/24_Prefix_Cache_Matching_and_Reuse.ipynb) and [Part 02 · 34 SGLang RadixAttention](../../02_PyTorch_Algorithms/34_SGLang_RadixAttention.ipynb).

## How to tell that the reduction is in duplicate computation

Record the first fill, hot prefix access, and mismatched input separately. Fix the model, tokenizer, template, request order, and generation limit; first confirm whether a real match occurs and the suffix work is reduced, then compare the first-token latency. Model loading, compilation, and initial allocation change cold-start time, and they cannot all be counted as cache gains.

For an on/off comparison, change only the cache policy within the same version of Mini-SGLang, and keep the prefill chunking, execution overlap, and Graph settings consistent. The two engines have different default configurations, so a difference in whole-stack default throughput cannot prove that prefix indexing is better. Formal serving evidence goes into [Part 02 · 69 Prefix Caching Benchmark](../../02_PyTorch_Algorithms/69_Prefix_Caching_Benchmark.ipynb).

<a id="phase-scheduling"></a>

## How decoding continues after a long input joins

Task4 continues with the same engine and then looks at the [chunked prefill and execution overlap description](https://github.com/sgl-project/mini-sglang/blob/main/docs/features.md). Chunked prefill splits a long input into parts that can be processed across iterations, leaving scheduling opportunities for other requests; execution overlap lets independent CPU preparation and GPU computation proceed at the same time. The former changes the amount advanced per iteration, and the latter changes the timing of preparation and computation; the two must be observed separately.

Use three active decode requests and one new long input, and record the members, prefill amount, decode amount, and completion events iteration by iteration; for an example, see [serving budgets, continuous batching, and phase scheduling](./05_serving_scheduling_and_pd.md). Explain how the long input is inserted first, then compare the switches actually provided by the pinned version separately, so that changing chunking and overlap at the same time does not make the source of the gain undecidable.

<a id="quantized-execution"></a>

## Which kind of data and computation low precision changes

Task5 can continue using Mini-SGLang as the source comparison, but first confirm whether you are reading the merged implementation or an experimental branch. For example, upstream has an [INT8 output projection proposal](https://github.com/sgl-project/mini-sglang/pull/169) that targets the output layer (lm_head) mapping hidden states to vocabulary scores; the proposal code can be used to understand local quantization, but it does not mean the selected mainline version already supports it, nor can it be used to infer that the entire model or the KV cache is quantized.

First determine the quantization target with the [low-precision chapter](./06_quantized_inference_and_deployment.md), then trace the four stages of loading, scaling, computation, and output: how the weights are stored, whether the input precision is converted, what type the matrix computation actually uses, and how the output is restored to the representation the subsequent operations need. Fewer weight bytes do not guarantee that activations or KV shrink at the same time; temporary conversions, extra copies, and high-precision correction may also increase time and peak memory.

When a branch has no corresponding implementation, the earlier request observations still apply, and the quantization comparison moves to the [mechanism and serving experiments](./experiment_assets.md#低精度执行分支) that support that branch. After verifying the path, fix the inputs and generation rules following the [unified comparison method](./07_benchmark_and_decision.md) and judge whether the reduced reads/writes or computation offset the conversion cost; the specific switches and run results are governed by the pinned code version.

| Comparison target | What to find in the selected version | What to verify next |
| --- | --- | --- |
| Weights | Quantization parameters, scale metadata, loading or conversion entry points | Resident bytes of the weights and extra copies, conversion cost, and output quality |
| Activations and computation | Input precision conversion and the actual matrix computation call | Computation type, scaling overhead, numerical error, and whether it falls back |
| KV state | Write format, read and restore paths | State capacity, position and append semantics, restore overhead, and generation quality |
