# Inference Optimization Experiment Assets

This table registers inputs, experiment entries, and existing results. For environment installation see [Quickstart](./quickstart.md); for field definitions see [Part 02 Result Assets and Evidence Contract](../../part02_result_assets.md). The models, software versions, and workloads in the results determine the applicable scope of the conclusions.

<a id="环境角色"></a>

<a id="环境与实验入口"></a>

## Environment and Experiment Entries

| Environment | Experiment entry | Input preparation |
| --- | --- | --- |
| [BASE-CPU](../../guide.md#base-cpu) | Step1–4 for requests, cache, routing, budget, and scheduling | Fixed in-page samples; no serving backend required |
| [INF-CUDA-MECHANISM](./quickstart.md#inf-cuda-mechanism-quickstart) | Attention, execution dispatch, MoE, iteration budget, dynamic proposal, and execution overlap | Synthetic tensors or page-specified models; the first use of a model requires downloading or staging the cache in advance |
| [INF-VLLM-011-CU128](./quickstart.md#inf-vllm-quickstart) | Continuous batching, chunked prefill, KV lifecycle, and the traditional serving baseline | Page-specified models and a fixed request list; for external service parameters see [Service Preparation](#外部服务准备) |
| [INF-VLLM-SPEC025](./quickstart.md#inf-vllm-spec025-quickstart) | Speculative candidate selection in Part 02 · 68 | Same-source target model and paired draft assets; pass target-only first |
| [INF-VLLM-MTP](./quickstart.md#inf-vllm-mtp-quickstart) | Native MTP in Part 02 · 35 | Qwen3.5-0.8B; dedicated build, model contract, and startup memory precheck |
| Standalone SGLang environment | Optional cross-backend comparison | See the [environment index](../../gpu_environment_assets.md); do not install it alongside the vLLM environment |
| Communication and parallelism environment | Part 02 · 81 and multi-GPU execution | See the [parallel experiment assets](../communication_parallelism/experiment_assets.md); requires the target topology |

Models use the repository and revision specified on the page; when caching in advance, keep the same identity and do not substitute a model with a similar name. When download permissions or network access are insufficient, complete the CPU part first; store authentication tokens only in the local environment or a credential store. Check the server, client, and Notebook interpreters separately; an environment precheck cannot replace experiment results.

<details>
<summary>Single-GPU capacity planning: a starting range only, not a promise of passing</summary>

| Hardware | Inputs to try first | Conditions and limitations |
| --- | --- | --- |
| 12 GB | Classic speculation, small-model MTP, a trained Qwen3-0.6B DSpark | Start from batch=1 and a context of 1024–2048; confirm target-only and the asset contract first; a BF16 8B verifier and the drafter residing at the same time are not supported by default |
| 24 GB | Small-model MTP, same-source quantized Qwen3-8B with paired EAGLE-3 / DFlash | The drafter, KV, and workspace still have to be counted; the quantization format and hidden-layer contract must match; do not extrapolate to long contexts or high concurrency |

A driver upgrade does not automatically turn an old failure into a pass. Current reproduction follows the gate of the selected Profile and this round's precheck; historical hardware and versions remain in the original reports.

</details>

<a id="单卡机制验证顺序"></a>
<a id="机制实验注册表"></a>

## Mechanism Experiments

Choose the mechanism that matches the bottleneck first; you do not have to run every experiment in order: for the compute path look at Attention / execution dispatch first, for generation cost look at the proposal budget, for cache pressure look at KV, and for queueing and interference look at continuous batching / chunked prefill. MoE compares expert execution modes separately using fixed routing.

| Mechanism and page | GPU role | Fixed comparison and metrics | Current status |
|:---|:---|:---|:---|
| Request lifecycle / `INF-REQUEST-LIFECYCLE` | No dedicated GPU | Event trace, TTFT, TPOT, E2E, failure status | CPU mechanism complete; 66 provides the real-backend baseline |
| Attention and execution / 20, `INF-EXECUTION-DISPATCH` | Single-GPU mechanism | Explicit Attention / SDPA, eager / compile candidates; output consistency, latency, peak, path, and fallback | 20's [formal result](../../../benchmarks/results/20_flashattention/inference-attention-sdpa_rtx5070ti_sdpa_matrix_v3.json): all four levels pass correctness, `2.13×–6.18×`, and Flash Attention is hit; the execution-dispatch [formal result](../../../benchmarks/results/inf_execution_dispatch_compile_rtx5070ti_dispatch_v3.json): 1/32 token is only suitable for high-reuse steady-state compilation, and 256/1024 falls back to eager |
| <a id="moe-execution"></a>MoE expert execution / [INF-MOE-EXECUTION](../../02_PyTorch_Algorithms/INF-MOE-EXECUTION_MoE_Inference_Dispatch_and_Expert_Execution.md) | `INF-CUDA-MECHANISM` single-GPU expert layer | Fixed eight SwiGLU experts, Top-K=2, BF16, hidden width 512, intermediate width 1536; 1/16/128 tokens × balanced/hot routing; per-token and per-expert execution | CPU grouping, weighted recovery, and load-ledger tests pass; GPU not measured. The routing plan is constructed and reused in advance, and its CPU cost is listed separately; a complete GPU call includes reordering, expert computation, and combining, recording error, linear calls, CUDA events, latency, and extra peak. Results are written to the root directory `benchmarks/results/inf_moe_execution/moe_execution_<RUN_LABEL>.json`; no claim is made about full-model or dynamic-routing gains |
| Iteration budget / `INF-ITERATION-BUDGET` | Single-GPU mechanism | Batch × context; median/P95, KV bytes, peak, OOM recovery, and operating knee | [Formal result](../../../benchmarks/results/inf_iteration_budget/iteration_budget_rtx5070ti_iteration_budget_v3.json) registered as `tune`: Qwen3-0.6B commit `c1899de`, 12 shapes succeed, KV and peak-memory evidence complete; handed to the continuous batching and admission projects for re-measurement |
| Continuous batching / `INF-CONTINUOUS-BATCHING` | Single-GPU real-backend mechanism + project follow-up | Client batch barrier / rolling refill; client slot utilization, admission wait, TTFT, TPOT, E2E, throughput, and P99 | Both [forward order](../../../benchmarks/results/inf_continuous_batching/continuous_batching_rtx5070ti_continuous_slots_v2_forward.json) and [reverse order](../../../benchmarks/results/inf_continuous_batching/continuous_batching_rtx5070ti_continuous_slots_v2_reverse.json) accept rolling refill: after swapping the order, slot utilization rises by `18.1–23.9` percentage points, admission wait P99 drops by `44.2%–52.8%`, and throughput rises by `34.6%–40.4%`; the TPOT direction is unstable; this set of results validates the client submission boundary and does not mean the engine-internal scheduler or single-step computation has been accelerated |
| Dynamic proposal budget / `INF-PROPOSAL` | Single-GPU mechanism | Transformers-assisted generation with a fixed budget, a heuristic budget, and confidence-based early stopping; output consistency, target forward count, Median/P95, and net gain | [Formal result](../../../benchmarks/results/inf_proposal_rtx5070ti_proposal_v2.json): Qwen2.5-1.5B + 0.5B, dynamic-confidence proposals produce consistent output with a latency ratio of `0.854`; fixed-budget and heuristic proposals were not accepted, and this is handed to 68 to expand to a dedicated backend |
| <a id="mtp-experiment"></a>Native MTP / 35 | Single-GPU backend mechanism | Both 12 GB/24 GB start with Qwen3.5-0.8B target-only / MTP-1; output consistency, acceptance length, Median/P95, throughput, and memory | No successful target-only / MTP paired report yet; the failures located so far involve process startup, driver, startup memory, and dedicated-build gates, see the historical record below. Use `INF-VLLM-MTP` to pass target-only first, then run MTP |
| EAGLE | 24 GB preferred, 12 GB conditional | Same-source quantized Qwen3-8B verifier + `RedHatAI/Qwen3-8B-speculator.eagle3`; acceptance length, candidate-tree cost, quality, and net gain | [Asset check](../../../benchmarks/results/inf_eagle_rtx5070ti_eagle_asset_v1.json) is `not_ready` / `defer_to_multi_gpu`, with no real paired performance. It can be re-measured later on a quantized target model that satisfies the contract or on a device with more memory; the historical decision name does not mean multiple GPUs are required |
| DFlash / DSpark | 24 GB paired backend; 12 GB small-model self-training branch | DFlash uses same-source quantized Qwen3-8B and a paired artifact; DSpark uses a trained Qwen3-0.6B speculator | [Asset check](../../../benchmarks/results/inf_parallel_drafting_rtx5070ti_parallel_drafting_asset_v1.json) is `not_ready` / `defer_to_project`; public pairs or local training artifacts are not ready, with no real paired performance. The 12 GB self-training branch prefers the offline two-stage approach |
| MLA historical representation / [ARCH-MLA](../../02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.md) | `ARCH-CUDA-MECHANISM` single-GPU local mechanism | Plain KV, latent representation, and absorbed computation path; numerics, state bytes, and cost | [v3 formal report](../../../benchmarks/results/arch_mla_representation_rtx5070ti_mla_v3.json): `accept_latent_representation_and_absorbed_path_mechanism`; it only proves the local representation and computation mechanism and does not mean a full MLA model or serving deployment has passed |
| KV lifecycle and reuse / 22, 24, 34, 37 | Execution-backend mechanism + project follow-up | Capacity, hits, references, eviction, reclamation, and first-token latency | 37's [first](../../../benchmarks/results/37_kv_cache_lifecycle/inference-kv-prefix-lifecycle_rtx5070ti_kv_lifecycle_v3_01.json) and [second](../../../benchmarks/results/37_kv_cache_lifecycle/inference-kv-prefix-lifecycle_rtx5070ti_kv_lifecycle_v3_02.json) swapped-order re-measurements, and the [capacity report](../../../benchmarks/results/37_kv_cache_lifecycle/rtx5070ti_kv_pressure_v4_03/kv_capacity_pressure_rtx5070ti_kv_pressure_v4_03.json) 12/12 capacity-pressure matrix are all registered as `tune`: 512/1024/1536 tokens at concurrency 4/8/16/32 all succeed without preemption; the first 512-token, concurrency-4 point includes a cold-start anomaly, so the matrix only supports pressure trends and has not yet determined eviction or capacity limits; 22 does not set up a substitutive GPU probe, and 69 takes over stable serving evidence later |
| Request selection / Part 02 · 36 | CPU mechanism + project follow-up | Priority, aging, deadline, admission, and preemption | The CPU simulation on this page does not prove the real policy has been replaced; Part 02 · 70 performs real scheduling-policy pairing on a single serving instance |
| Chunked prefill / 38 | Single-GPU real-backend mechanism + project follow-up | Whole / chunked prefill; client streaming output interval, short-probe first-token latency, TPOT, and throughput | [Forward pair](../../../benchmarks/results/inf_chunked_prefill/chunked_prefill_rtx5070ti_chunked_interference_v2_pair.json) and [reverse pair](../../../benchmarks/results/inf_chunked_prefill/chunked_prefill_rtx5070ti_chunked_interference_v3_reverse_pair.json): after swapping the run order, the maximum streaming interval drops by about `75.0%–81.4%` and short-probe first-token latency drops by about `21.7%–58.7%`; this interval includes scheduling, transfer, and client read time and is not equivalent to GPU kernel time |
| Heterogeneous PD and serving tiers / 39 | Multi-resource backend + project follow-up | Resource-pool capability, KV handoff, fallback, P95/P99 | Requires at least two independently observable execution roles; 81 takes over real-topology evidence |
| Execution overlap / `INF-SERVING-OVERLAP` | Single-GPU CUDA mechanism + project follow-up | Serial / CUDA Stream; correctness, transfer, exposed time, median/P95 | [Formal result](../../../benchmarks/results/inf_serving_overlap_rtx5070ti_overlap_v2.json): all three levels pass, latency ratios `0.788/0.934/0.965`, overlap efficiency `95.7%–97.6%`; queue and state handoff are taken over by 70 or a phased project |
| AFD / `INF-AFD` | Optional multi-GPU / execution backend | Plain MoE / AFD; correctness, communication, exposed time, TTFT, TPOT, and throughput | Fixed plugin, model, adapter, and real multi-GPU results are still missing |

<a id="teaching-engine"></a>

### Teaching Engine Run Preparation

The learning entry points are split into [nano-vLLM request tracing](./nano_vllm_request_walkthrough.md) and the [Mini-SGLang cache and execution comparison](./mini_sglang_cache_scheduling.md): Task0 starts with getting to know requests, Task3 adds prefix reuse, Task4 continues scheduling observation, and Task5 checks the low-precision path according to each branch's capability. The two engines have not yet fixed an acceptance commit, registered an independent Profile, or completed local installation and GPU verification; installation commands will be added to [Quickstart](./quickstart.md) during the pre-experiment preparation stage. The existing mechanism and serving environments stay independent, and teaching-engine dependencies are not installed directly into them.

The first nano-vLLM round plans to use a fixed version of `Qwen/Qwen3-0.6B`, a single GPU, eager execution, and two short prompts, with a generation limit of 32 tokens. Record the code commit, model revision, interpreter, dependencies, GPU, inputs, output tokens, and stop reason; model preparation and first initialization are timed separately from generation. The passing conditions are that the environment has no dependency conflicts, CUDA computation is actually usable, both requests complete normally with non-empty output, and the process exits normally. Answer correctness is read separately; "having output" is not a substitute for task quality, and the total batch generation time is not labeled as streaming TTFT / TPOT.

The first Mini-SGLang preparation uses the same model identity and short inputs, and after ordinary generation completes, adds a set of shared-prefix requests to check the actual match, state references, and release at the end. At present only the learning and acceptance goals are fixed; the observable fields and passing conditions for the fixed version are to be verified during pre-experiment preparation; there are no citable run results yet.

The Mini-SGLang quantization entry for Task5 is first compared at the source level: the [INT8 output projection PR](https://github.com/sgl-project/mini-sglang/pull/169) checked on 2026-11-11 is still Open and cannot be registered as an already-merged capability on the mainline. Before the experiment, confirm the base commit, proposal-branch commit, quantization object, compute type, and extra resident copies separately, and then decide whether to prepare that branch; no quantization environment or local result has been registered yet. This local proposal does not mean that all three paths of weights, activations, and KV are covered.

<a id="低精度执行分支"></a>

### Low-Precision Execution Branches

Reuse the [quantization topic assets](../quantization_compression/experiment_assets.md) and choose evidence by weights, activations and computation, and KV state. For weights, check the versioned artifact and loader first; for the runtime low-precision configuration, check the scales and the actual kernel; for KV quantization, check appends, state metadata, and the read path. A local quantization pass does not equal a serving deployment pass; the table below keeps the existing evidence and the next conditions.

| Path | Existing mechanism evidence | Current gap | Next evidence layer |
|:---|:---|:---|:---|
| [W8A16 layer representation and execution](../../02_PyTorch_Algorithms/25_Quantization_W8A16.md) | TorchAO local layer state, numerics, and timing evidence already exist; see the [quantization mechanism registry](../quantization_compression/experiment_assets.md#机制实验注册表) | An in-process quantized module does not automatically become a deployable weight directory | Confirm the savable format, loading path, and independent request gain for the target backend |
| GPTQ W4A16 | 40 has generated a `candidate_bundle.json` containing the model version, quantization configuration, data identity, and file hashes | Target loader compatibility and the real low-precision compute kernel are not yet proven | Target-backend loading, path hits, and floating-point baseline pairing |
| SmoothQuant W8A8 | 53 has completed calibration candidates, quality comparison, and compressed-artifact generation | There is no unified candidate bundle yet, and the real W8A8 compute kernel has not been verified | Versioned candidate bundle, loader, and kernel verification |
| FP8 | 41 has recorded torchao FP8 physical-storage and scaled-matmul interface events; 18 matrix points are complete, the local numerical threshold is not fully passed, 0 speedup points, and the decision is `tune_or_fallback` | The interface events are not yet associated with CUDA sub-kernels and input/accumulation types; this cannot be extrapolated to a serving-backend path or an overall quality pass | After associating actual execution, run independent quality and same-workload pairing experiments on a target backend that supports FP8 |
| KV Cache quantization | 54's six Transformers / HQQ matrices recorded incremental peak, whole-segment generation time, and a fixed 16-token trace check; the 2048-token candidate passes the local threshold, and the decision is `accept_local_cache_candidate` | The K/V candidates are on the same axis, not a KIVI cross-axis comparison; flush events were not recorded per occurrence, the whole-segment average time is not an independent TPOT, and the fixed trace is not task-set quality | Check the cache format and restore path on the target backend, then compare independent task quality, Decode timing, and concurrency capacity; this cannot be extrapolated to vLLM / SGLang having passed |
| Mixed bit width | Mixed-bit has formed layer-level sensitivity and capacity candidates | There is no unified serving artifact that can be loaded directly, and no speedup conclusion | Versioned artifact, backend capability, and end-to-end pairing experiments |

### Multi-Instance and Multi-GPU Branches

When a single instance is insufficient, then measure the target topology's communication, scaling efficiency, and recovery behavior. The CPU mechanisms or configuration checks below do not count as multi-GPU measurements; real multi-GPU verification is still pending.

| Path | Existing evidence | Current gap | Verification conditions |
|:---|:---|:---|:---|
| Serving replicas | PAR-REPLICA already covers queueing, locality, session continuity, and routing decisions | Lacks queue, cache, and failover results for two real instances | At least two independent serving instances; fixed request stream, routing policy, and instance state |
| PP / TP / CP | Partitioning, communication volume, and capacity mechanisms already exist | Lacks real collective communication, idle time, and scaling efficiency | At least two GPUs; fixed model, parallelism degree, interconnect, and request workload |
| EP | Dispatch of tokens, expert capacity, and load balancing already covered | Lacks real All-to-All, hot-expert, and failure evidence | MoE model, at least two GPUs, fixed routing and capacity configuration |
| Reliability and recovery | Part 01 · 28 and the topic body have defined failure domains, recovery points, and degradation actions | Lacks measurements of request interruption, state rebuild, and recovery time | Multi-process or multi-instance fault injection; keep evidence of failed requests and state consistency |

<a id="项目出口"></a>

## Project Experiments

| Project entry | Fixed comparison object and responsibility | Current result entry and conclusion |
| --- | --- | --- |
| <a id="baseline-66"></a>[Part 02 · 66 single-GPU measurement baseline](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.md) | Fixed model and request protocol; verify identity, requests, per-round statistics, and citable scope | [Historical v4 G0 report](../../../benchmarks/results/66_g0_vllm_rtx5070ti_vllm_g0_v4.json): Qwen2.5-0.5B-Instruct, 30/30 requests succeed per round, and the original protocol is registered as `ready`. The new protocol that adds first/last content times, stops, and raw-report verification has not been measured on GPU; the old report is interpreted read-only, without adding fields or rewriting historical conclusions |
| [Part 02 · 68 speculative decoding](../../02_PyTorch_Algorithms/68_Speculative_Decoding_Benchmark.md) | Target generation and draft proposals; quality, acceptance, and net gain | [v3 receipt](../../../benchmarks/results/68_evidence_record_rtx5070ti_speculative_ngram_smoke_v3.json): `reject`, the quality gate failed; the performance signal from repeated inputs does not replace the quality conclusion |
| [Part 02 · 69 prefix caching](../../02_PyTorch_Algorithms/69_Prefix_Caching_Benchmark.md) | Same requests, cache off/on, and output verification | [v4 receipt](../../../benchmarks/results/69_evidence_record_rtx5070ti_prefix_cache_v4.json): `tune`, performance passes but output equivalence is not yet resolved |
| [Part 02 · 70 serving scheduling](../../02_PyTorch_Algorithms/70_Serving_Scheduler_Benchmark.md) | Compare real scheduling under a fixed request stream and configuration | [v4 receipt](../../../benchmarks/results/70_serving_scheduler/70_evidence_record_rtx5070ti_scheduler_priority_v4.json): `accept`, applicable only to that priority pairing protocol |
| [Part 02 · 82 quantization artifact admission](../../02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.md) | Verify the model, format, calibration source, and artifact identity | This table has not yet registered a formal GPU result for this project; existing local quantization evidence is in the branches above |
| [Part 02 · 67 quantized deployment](../../02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.md) | Target loader, actual execution path, and deployment conditions | This table has not yet registered a report of a real deployment pass; artifact generation is not a substitute |
| [Part 02 · 83 quantized serving re-measurement](../../02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.md) | Complete three types of request pressure on the same quantized deployment accepted in 67, each judged within its own SLO | This table has not yet registered the three types of real serving pressure results; the floating-point / quantized pairing is completed in 67 |
| [Part 02 · 72 single-GPU deployment](../../02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.md) | Verify candidates, workload, and deployment conditions, and form a handoff checklist | [v1 evaluation](../../../benchmarks/results/72_single_gpu_deployment/72_evaluation_rtx5070ti_single_gpu_delivery_v1.json): `tune`, independent task-quality evidence still required |
| [Part 02 · 81 distributed inference](../../02_PyTorch_Algorithms/81_Distributed_Inference_Project.md) | Multi-GPU execution and scaling efficiency after a single instance is insufficient | Real multi-GPU evidence is pending; a single-GPU partitioning simulation is not a substitute |
| [Part 05 integrated practice](../../05_Integrated_Projects_and_Decisions/intro.md) · 01 inference serving | Re-measure after independently fixing the model, requests, and configuration combination; the 72 checklist is only an optional source | [Historical v1 report](../../../benchmarks/results/part05_inference_service/inference_service_delivery_rtx5070ti_inference_service_v1.json) records `accept` itself; interpret it under its own protocol, and it cannot replace review under the current quality protocol |

Part 02 summary pages read result files according to their own protocols; Part 05 prepares inputs and measures independently and does not require first obtaining an acceptance conclusion from Part 02. Projects exchange evidence through files and do not depend on another Notebook's in-memory variables.

<a id="公共结果字段"></a>

## Result Versions and Reproduction

Use a unique `RUN_LABEL` to save the raw report, configuration, and failure records. Use a new label after changing the model, backend, or measurement protocol; keep old reports as they are. Performance comparison also requires the same workload, sampling conditions, and quality rules, and result fields follow the [unified contract](../../part02_result_assets.md).

New measurements for 66 run as `prepare → measure → close`, executing 5.1–5.6 in order after each stage change; `read` only reads an existing label. Only `measure` uses the GPU, and `close` rechecks the raw-report hash and writes the registration; only `ready` generates a qualified reference under the same label and does not rewrite the old shared pointer. The new protocol keeps 30 requests per round and three rounds of raw records; the content-interval proxy and the stream-end definition are interpreted separately, and total device memory is not treated as serving-exclusive memory.

The fixed parameters for 66 use a [versioned contract](../../../benchmarks/contracts/inference_baseline_v3.json), and the project registry only specifies the default contract for new measurements. Measurement reports, registrations, and references carry the contract snapshot and the SHA256 of the normalized JSON content; `read` / `close` load that binding from the saved report and do not read the new default parameters. When adjusting parameters, create a separate contract version; when changing the time definition or verification semantics, upgrade the protocol and the corresponding code together. Historical reports without a contract binding remain read-only, and no snapshot is backfilled.

The registered N-gram report for 68 belongs to the historical serving stack and does not prove that other SPEC025 methods have passed. MoE has no formal GPU result yet; its planned path is not a citable measured file. Keep each environment snapshot for cross-version re-measurement, and do not backfill current driver information into old reports.

<a id="外部服务准备"></a>

### External Service Preparation

The external services for continuous batching, Part 02 · 37, and Part 02 · 38 use `llm_vllm_cu128`. Run the commands below after activating that environment, keep the service running, and then send requests from the Notebook; stop the previous service before switching configurations. First confirm that `/v1/models` returns the expected model; cache experiments also need to check `/metrics`. Projects that manage the service automatically from the Notebook (such as Part 05 · 01) do not start another service on the same port.

<details>
<summary>Continuous batching: prefix caching off, fixed concurrency capacity</summary>

This template explicitly disables prefix caching to avoid counting reuse gains as rolling-refill gains; historical reports are still interpreted according to the service configuration recorded in them.

```bash
vllm serve Qwen/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \
  --dtype auto --host 127.0.0.1 --port 8000 \
  --max-model-len 2048 --gpu-memory-utilization 0.8 \
  --max-num-seqs 8 --no-enable-prefix-caching
```

</details>

<details>
<summary>Part 02 · 37: enable prefix caching</summary>

```bash
vllm serve Qwen/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \
  --dtype auto --host 127.0.0.1 --port 8000 \
  --max-model-len 2048 --gpu-memory-utilization 0.8 --enable-prefix-caching
```

</details>

<details>
<summary>Part 02 · 38: start whole and chunked prefill separately</summary>

The two runs use the same `PAIR_LABEL`, setting `SERVICE_VARIANT=whole_prefill` and `chunked_prefill` respectively; the model, requests, and other comparison conditions stay consistent.

```bash
vllm serve Qwen/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \
  --dtype auto --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --gpu-memory-utilization 0.8 --no-enable-chunked-prefill
```

```bash
vllm serve Qwen/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \
  --dtype auto --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --gpu-memory-utilization 0.8 \
  --enable-chunked-prefill --max-num-batched-tokens 512
```

</details>

<details>
<summary>Historical failure records for native MTP</summary>

These reports did not form a successful pair and are not used to judge MTP speedup or model quality. First pass the precheck and target-only under the current Profile, then try candidates.

| Record | Failure stage in the report |
| --- | --- |
| [Asset check](../../../benchmarks/results/inf_mtp_rtx5070ti_mtp_v1.json) | Assets not ready; no real backend measurement was formed |
| [Qwen3.5 v1](../../../benchmarks/results/inf_mtp_rtx5070ti_qwen35_08b_mtp1_v1.json) | CUDA re-initialization after fork; the process startup method needs to be checked |
| [Qwen3.5 v2](../../../benchmarks/results/inf_mtp_rtx5070ti_qwen35_08b_mtp1_v2.json) | Driver gate failed |
| [Qwen3.5 v3](../../../benchmarks/results/inf_mtp_rtx5070ti_qwen35_08b_mtp1_v3.json) | Available memory at backend startup was below the requested quota |
| [Qwen3.5 v4](../../../benchmarks/results/inf_mtp_rtx5070ti_qwen35_08b_mtp1_v4.json) | Dedicated MTP build gate failed |

</details>
