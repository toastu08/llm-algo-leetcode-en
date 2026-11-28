# 02 Inference Backend Compatibility and Single-Node Execution

The same model may be loaded by multiple inference backends, but it does not necessarily take the same cache, batching, quantized compute kernel, or sampling path. The starting point of a backend comparison is not a ranking but confirming whether the candidate identity, input contract, and workload are truly equivalent.

![Execution path from the model framework to the serving runtime](../../docs/public/topic_discussion/deployment_heterogeneous/framework_runtime_path.svg)

## What the Different Execution Stacks Answer Respectively

`Transformers` is an important entry point for models, configurations, tokenizer / processor, and the generic `generate` interface. It is suitable for reading the model contract, validating inputs and outputs, establishing a quality baseline, and completing a lightweight CPU / GPU smoke test; it does not by itself represent continuous batching, a paged cache, or a production-grade scheduling policy.

| Usage scenario | Layer to prefer | Typical responsibility | Evidence still needed |
|:---|:---|:---|:---|
| Model and input correctness | PyTorch / Transformers | config, weights, tokenizer, processor, generate, quality baseline | Whether the backend accepts the same artifact / input contract |
| Training and adaptation | PEFT / Accelerate / TRL | adapter, training orchestration, preference or RL training | Whether the merged or exported artifact is deployable |
| Inference serving | vLLM / SGLang / TensorRT-LLM and other runtimes | cache, batch, scheduling, streaming interface, serving configuration | Latency, throughput, peak resources, and quality under the same workload |
| Quantized artifacts | bitsandbytes, GPTQ / AWQ toolchains, format tools | Generate, load, or describe low-bit artifacts | The actual backend's kernel, memory, and task quality |
| Multi-GPU execution | torch.distributed / NCCL / DeepSpeed / FSDP | sharding, communication, training or execution parallelism | Communication exposure, scaling efficiency, and serving tail latency under the actual topology |

"Transformers can run" only means that the candidate has passed some of the model and request contract checks. Each layer may reject the previous layer's candidate: the model architecture, quantization metadata, processor, runtime version, or device capability can all be reasons for incompatibility.

## How Loading, Request, and Execution Compatibility Are Layered

| Compatibility level | Question to answer | Minimal evidence | What it still cannot show |
|:---|:---|:---|:---|
| Loading compatibility | Can the model, artifact, and dependencies be recognized? | Startup logs, versions, minimal loading result | Whether the generation semantics or the low-bit kernel is correct |
| Request compatibility | Can the same input contract produce comparable outputs? | Serialized request, token count, stop reason, quality gate | That the performance difference comes from the runtime itself |
| Execution compatibility | Does it take the expected dtype, cache, batch, or quantization path? | Configuration echo, runtime logs, a trace if necessary | That this path is better under all workloads |

![The three compatibility layers in a single-node comparison](../../docs/public/topic_discussion/deployment_heterogeneous/backend_compatibility_layers.svg)

The actual backend capability matrix should use three states, "verified / unverified / unsupported", rather than only supported or unsupported; after a version change, the corresponding cell should be verified again.

## How to Perform a Single-Node Comparison on a Fixed Workload

First fix the model revision, artifact, input set, maximum output length, sampling parameters, concurrency, warmup, and number of repeats, and then replace only one main variable, such as the backend or precision. Only in this way can you determine that a difference comes from the candidate rather than from workload drift.

## How to Interpret Failures and Differences

| Failure type | Check first | Next step |
|:---|:---|:---|
| Cannot load | format, dependency versions, quantization metadata, architecture support | Record it as a compatibility failure; do not fabricate performance results |
| Inconsistent output | template, tokenizer, stop conditions, sampling configuration | Go back to the common request contract and re-check |
| OOM / insufficient capacity | weights, KV, workspace, allocator, and context | Adjust the candidate or move to a quantization / cache path |
| Excessive latency fluctuation | warmup, concurrency, device contention, request length | Add repeats and traces; do not rush to a conclusion |

## From a Single-Node Comparison to Project Validation

Different tools enter the comparison only when they change the candidate identity, the loading boundary, or the execution path. First confirm whether the tool handles model semantics, training artifacts, quantized artifacts, or inference serving, and then choose the corresponding validation entry point.

| Tool layer | Part 02 entry point | What to validate at that entry point | What should not be inferred from that entry point |
|:---|:---|:---|:---|
| Transformers / PyTorch | [Part 02 · 13 SFT Training Loop](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb), [Part 02 · 15 End-to-End Fine-Tuning](../../02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.ipynb) | Model training, input format, and checkpoint artifacts | Throughput or scheduling capability of production serving |
| Attention and compute kernels | [Part 02 · 20 FlashAttention Simulation](../../02_PyTorch_Algorithms/20_FlashAttention_Sim.ipynb) | Attention path, SDPA comparison, and local mechanism | The complete execution behavior of a particular serving runtime |
| vLLM / SGLang | [Part 02 · 22 PagedAttention](../../02_PyTorch_Algorithms/22_vLLM_PagedAttention.ipynb), [Part 02 · 34 RadixAttention](../../02_PyTorch_Algorithms/34_SGLang_RadixAttention.ipynb), [Part 02 · 66 Inference Performance Comparison](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb) | Cache, backend mechanisms, and common request metrics | A universal ranking under any model, hardware, or version |
| Quantization and artifacts | [Part 02 · 25 W8A16](../../02_PyTorch_Algorithms/25_Quantization_W8A16.ipynb), [Part 02 · 40 GPTQ / AWQ](../../02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization.ipynb), [Part 02 · 41 FP8 Runtime](../../02_PyTorch_Algorithms/41_FP8_Runtime_Low_Precision_Paths.ipynb), [Part 02 · 54 KV Cache Quantization](../../02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb), [Part 02 · 82 Artifact Project](../../02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb) | Representation, error, artifact admission, and quality records | That a low-bit compute kernel is necessarily faster |
| Serving delivery | [Part 02 · 67 Quantized Inference Deployment](../../02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.ipynb), [Part 02 · 72 Multi-Model Deployment](../../02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb) | Measured backend results, failure records, and deployment decisions | Scaling conclusions for multi-GPU, PD, or heterogeneous hardware |
| Communication and parallelism | [Part 02 · 47 NCCL Profiling](../../02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb), [Part 02 · 79 Distributed Parallelism](../../02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.ipynb) | Communication mechanisms, configuration, and scaling evidence | Performance conclusions for a single-node backend |

[Part 02 · 66 Inference Performance Comparison](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb) provides the floating-point baseline; [Part 02 · 67 Quantized Deployment](../../02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.ipynb) and [Part 02 · 83 Serving Configuration Benchmark](../../02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb) add evidence for quantized artifacts and the serving path; [Part 02 · 72 Single-GPU Deployment Comparison](../../02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb) then forms the single-node candidate comparison. For moving objects between devices, continue with [03 Device Coordination and Data Path](./03_device_coordination_and_data_path.md).
