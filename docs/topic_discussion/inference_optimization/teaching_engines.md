# Tracing Inference Requests with nano-vLLM and Mini-SGLang

One model forward pass is not the same as a complete inference service: the engine must also receive requests, save generation state, choose the work for the next iteration, and return the result to the caller. First follow nano-vLLM to see this process clearly, then use Mini-SGLang to compare cache reuse, phase scheduling, and low-precision execution; this lets the scattered mechanisms be understood within the same request.

## Where to start

[nano-vLLM request tracing](./nano_vllm_request_walkthrough.md) starts from the offline generation entry point and observes requests, model calls, and cache blocks step by step. [Mini-SGLang cache and execution comparison](./mini_sglang_cache_scheduling.md) starts from the shared prefix, then compares chunked prefill, execution overlap, and the quantization path when the conditions are met. Both are source-code practices that go deeper as the learning stage advances; there is no need to read through the entire engine at the introductory stage.

| Stage | Main observation questions | Reading entry point |
| --- | --- | --- |
| <a id="task0"></a>Task0 Request basics | How does the input enter the engine, generate step by step, and finish? What is the difference between an offline call and an online service? | [nano-vLLM request entry](./nano_vllm_request_walkthrough.md#request-entry) |
| <a id="task3"></a>Task3 Cache management and reuse | Where does state live, which prefixes can be reused, and which state must still be retained after completion? | [nano-vLLM block management](./nano_vllm_request_walkthrough.md#cache-blocks) → [Mini-SGLang prefix index](./mini_sglang_cache_scheduling.md#prefix-cache) |
| <a id="task4"></a>Task4 Iteration scheduling | Who is selected next, how much input is processed, and which preparation can overlap with computation? | [nano-vLLM request selection](./nano_vllm_request_walkthrough.md#iteration-scheduling) → [Mini-SGLang phase scheduling](./mini_sglang_cache_scheduling.md#phase-scheduling) |
| <a id="task5"></a>Task5 Low-precision comparison | Which kind of data became smaller, and which path do conversion and computation actually take? | [Mini-SGLang low-precision execution comparison](./mini_sglang_cache_scheduling.md#quantized-execution); first confirm the capabilities of the selected version and branch |

## How to go deeper

<a id="task1"></a>
<a id="task2"></a>

The model forward pass and the generation loop already have dedicated mechanism explanations; when reading the source, compare them against [nano-vLLM model input](./nano_vllm_request_walkthrough.md#model-forward) and [sequence update and stopping](./nano_vllm_request_walkthrough.md#generation-loop) respectively. Answer the questions of the current stage first, then follow the same request into the next part.

<a id="task6"></a>

The observations in the teaching engines can raise performance hypotheses, for example how much duplicate input processing a shared prefix removes. When adopting a scheme, return to [end-to-end benchmarking and decisions](./07_benchmark_and_decision.md) and re-measure under fixed requests, quality, and resource conditions; a difference in the default throughput of the two engines cannot by itself explain the gain of a particular mechanism.

For installation entry points, see [Quickstart](./quickstart.md); for the pinned versions and run preparation status, see the [teaching engine assets](./experiment_assets.md#teaching-engine).
