# Part 05: Integrated Projects and Architecture Decisions

> Through end-to-end projects, measure models, backends, workloads, and quality requirements together, and then choose a solution based on that.

## Positioning of This Part

This part starts from complete projects: first clarify the goals and constraints, then fix the workload and baseline, locate bottlenecks, compare solutions, and finally check quality, performance, resources, and cost.

## Recommended Learning Path

Projects proceed along this path:

```text
Clarify goals and constraints → Fix workload and baseline → Locate bottlenecks → Compare solutions → Check quality, performance, and cost → Make a decision
```

This part is divided into "core delivery projects" and "open practice projects". Core projects prepare environments and inputs according to their respective entry pages; open practice is used to explore other models, hardware, or application scenarios.

## 5.1 Core Delivery Projects

Choose a project by goal; the environment, inputs, and run steps used by each project are described on the project entry page.

| Project Direction | Scope of Combination | Project Conclusion | Environment |
|:---|:---|:---|:---|
| [Inference Service Delivery Project](./01_Inference_Service/index.md) | Inference backend, cache, and concurrency configuration | Quality, service level objective (SLO), capacity, and rollback judgment under a fixed request workload | [`INF-VLLM-011-CU128`](../docs/gpu_environment_assets.md#inf-vllm-011-cu128) |
| [Post-Training Delivery Project](./02_Post_Training_Delivery/index.md) | MiniMind data, SFT, LoRA, DPO, and independent evaluation | Model quality, resources, and artifact delivery under a fixed training budget | [`PT-SFT-CUDA`](../docs/gpu_environment_assets.md#pt-sft-cuda) |
| [End-to-End Performance Optimization and Regression Delivery Project](./03_Performance_Optimization_Delivery/index.md) | Optimizer path, activation checkpointing, and combinations | Full training step gains and regression judgment under a fixed training workload | [`PERF-CUDA-MECHANISM`](../docs/gpu_environment_assets.md#perf-cuda-mechanism) |
| [Quantization Delivery Project](./04_Quantization_Delivery/index.md) | GPTQ artifact generation, quality evaluation, and vLLM deployment | Quality, performance, and resource conclusions for quantized artifacts under the target serving workload | [`Q-CUDA-MECHANISM`](../docs/gpu_environment_assets.md#q-cuda-mechanism) → [`INF-VLLM-011-CU128`](../docs/gpu_environment_assets.md#inf-vllm-011-cu128) |
| [Operator Optimization Delivery Project](./05_Operator_Optimization_Delivery/index.md) | Triton FlashAttention and two-layer decoder prefill | Output correctness, long-sequence latency, and memory conclusions at fixed shapes | [`PERF-CUDA-MECHANISM`](../docs/gpu_environment_assets.md#perf-cuda-mechanism) |

## 5.2 Open Practice Projects

Can be used for scenarios such as new model or hardware adaptation, competition tasks, industry data, edge deployment, and multimodal services. See the [open practice project template](./open_practice/_template/README.md) for project entry points and experiment records.

## Integrated Decision Checklist

Project conclusions should consider quality, performance, resources, cost, and fallback conditions at the same time; do not choose a solution based only on theoretical peak values or a single benchmark.

| Decision Dimension | Question to Answer | Main Evidence |
|:---|:---|:---|
| Hardware and capacity | Can the model, context, and concurrency run stably, and what limits scaling? | Peak memory, bandwidth, capacity boundaries, and scaling efficiency |
| Architecture and engine | Among single-node, multi-GPU, multi-node, or staged deployment, which combination meets the goal? | Deployment topology, backend capabilities, end-to-end latency, and reliability |
| Performance | Do latency, throughput, and resource utilization reach the goals? | P50/P99, throughput, time spent in each stage, and regression results |
| Quality and delivery | Do outputs, training stability, and model artifacts meet the requirements, and can they be rolled back? | Holdout set, correctness/regression tests, model file checksums, startup and rollback records |
| Cost | How do device, operation, communication, storage, and maintenance costs change? | Cost per request or per unit of throughput, capacity planning, and sensitivity analysis |
