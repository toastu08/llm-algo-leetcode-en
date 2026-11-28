# nano-vLLM Request Tracing Walkthrough

After two prompts are submitted, why can't the engine call the model once and return? Autoregressive generation only produces the next step at a time, and it must also retain the generation progress and historical state. Trace one request: first see how the input enters and how the result is returned, then observe model execution, caching, and scheduling step by step.

Task0 starts at the request entry point; the model forward pass and the generation loop are briefly compared in Task1 and Task2, and block management and iteration selection continue in Task3 and Task4. For installation, see [Quickstart](./quickstart.md); for the pinned code version, model, and run preparation, see the [teaching engine assets](./experiment_assets.md#teaching-engine); the observation order below does not mean the experiments have been completed on this machine.

<a id="request-entry"></a>

## Following two inputs through to normal completion

First read [request path and metrics](./01_request_path_and_metrics.md) and distinguish request, sequence, and batch: a request is one generation task, a sequence holds its current input and output tokens, and a batch is the set of sequences executed together in one iteration. Starting from the [nano-vLLM example](https://github.com/GeeeekExplorer/nano-vllm/blob/main/example.py), observe how the prompt becomes model input through the chat template, how sampling parameters are passed into the generation call, and how the returned result corresponds to the original input.

While reading, keep only one short input first, then observe two inputs. Record the input tokens, generation limit, returned tokens, and stop conditions, and confirm that “passing two prompts” does not mean “all requests always occupy the same fixed batch”. In the first pass it is enough to be able to point out the input, the generation loop, and the ending position; the specific ordering and slot filling continue in the iteration scheduling section. The whole-batch time of an offline call cannot be taken directly as time to first token (TTFT) or average time per output token (TPOT): these two metrics need the corresponding output events, and request measurement is developed in [Part 02 · 66 Inference Measurement Baseline](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb).

| Call mode | Who receives the request and returns the result | Which events to start observing from |
| --- | --- | --- |
| Offline generation in the example | The current Python program calls the engine and reads the result after the generation call returns | Call start, internal generation steps, and whole-batch return |
| Online inference service | A long-running service receives client requests and may stream generation results in segments | Client submission, first-token arrival, subsequent output, and request completion |

<a id="model-forward"></a>

## Seeing what one forward pass receives

Together with [model forward and computation execution](./02_prefill_and_attention_kernel.md), read the [model runner](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py): how are the selected sequences organized into input tokens, positions, and cache information before being fed to the model? Prefill processes input that has not yet been computed, while decode uses the historical KV to advance generation, so the input size and the amount of historical reading differ.

Compare only the information passed to the model and the purpose of the output in the two phases. When CUDA Graph needs explaining, read [Part 04 · 11 CUDA Graph and JIT Compilation](../../04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.ipynb), and distinguish preparation, capture, and replay; first-time initialization cannot be mixed into steady-state forward-pass time.

<a id="generation-loop"></a>

## Seeing how a sequence is updated and stopped

Following the [generation loop](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py), check: after one model call, how is the next token chosen and appended to the sequence, and how is the request completed after an end-of-sequence token (EOS) or the length limit is reached? The emitted tokens and the positions written to the KV must be tracked separately; whether the token just selected has already taken part in model computation depends on the generation step it belongs to.

This ordinary generation loop is the reference for [autoregressive generation and speculative verification](./03_decoding_strategies.md). A speculative method proposes multiple candidates at once and still requires acceptance, correction, and rollback; simply increasing the number of outputs per step in the ordinary loop does not count as completing speculative decoding.

<a id="cache-blocks"></a>

## Seeing how cache blocks are allocated, shared, and released

After understanding [KV state, paging, and reuse](./04_kv_cache_lifecycle_and_reuse.md), read the [block manager](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py). The block table maps logical positions in a sequence to physical storage; focus on the allocation for a new request, sequence growth, reuse of existing blocks, and how references change when a request ends.

Do not draw “request ends”, “reference count reaches zero”, and “state is overwritten” as the same event. Observe these state changes side by side with the [Mini-SGLang prefix index](./mini_sglang_cache_scheduling.md#prefix-cache): the prefix index answers how far existing content can match, and the allocator answers where state lives and which space can be used again. The two are not mutually substitutable caching schemes.

<a id="iteration-scheduling"></a>

## Seeing how the next iteration selects requests

Following the [scheduler](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/scheduler.py), identify the waiting and running sets, and observe the points at which a request enters the running set, generates one step, and exits on completion. Use the “three decode requests plus one new long input” scenario from [serving scheduling](./05_serving_scheduling_and_pd.md), and record the members, input advance amount, and capacity conditions of each iteration, rather than comparing total throughput first.

Then move on to the [Mini-SGLang phase scheduling comparison](./mini_sglang_cache_scheduling.md#phase-scheduling) and distinguish who is selected, how much input each iteration processes, and which preparation can overlap with GPU computation. The source code explains how the implementation arranges the work; a performance conclusion still requires a controlled comparison on the same backend under the same workload.
