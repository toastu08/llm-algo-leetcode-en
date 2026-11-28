# 05. Runtime Quantization Paths

## Learning Questions

This section answers three interrelated but distinct questions: what activation representation, the FP8 compute path, and KV Cache state each change; and how hardware, execution backend, and context length change the choice.

The output is not a blanket “low precision is effective”, but three independent classes of candidate: activation quantization, FP8 execution, and KV Cache quantization, each recording its object, scale factors, compute kernel or cache behavior, and quality and resource evidence.

## Core Mechanism

All three paths reduce the number of bytes of some class of data, but the objects and the stages they change differ:

- activation quantization handles inter-layer tensor ranges, outliers, and matrix multiplication inputs;
- FP8 depends on the hardware, scale factors, and compute kernel, and changes the low-precision compute path;
- KV Cache quantization compresses the appended state over a request's lifetime, mainly affecting long-context and concurrency budgets.

All of them differ from the weight-only quantization route, which changes only weight residency, and they cannot share a single execution conclusion.

Before choosing a runtime low-precision path, first confirm:

- whether the current bottleneck comes from the execution stack, or from the cache budget.
- whether the hardware already has native FP8 support.
- whether long context and concurrency have already made KV Cache the first constraint.

Activation quantization must trade off outliers against execution gains; FP8 requires the hardware and compute-kernel stack to work together; KV Cache quantization can expand the context and concurrency budget, but it adds state quantization, read, and quality risks.

### Runtime Paths

Activation quantization first changes the representation of intermediate tensors, and then decides whether FP8 can execute along the hardware and compute-kernel path; KV Cache quantization changes how the K/V state is stored and read over a request's lifetime. All three may reduce the number of bytes, but they affect different stages: activation quantization affects inter-operator state, FP8 affects the execution path, and KV Cache quantization is concentrated in cache reads and writes during the decode stage. Weight quantization and KV Cache quantization can appear at the same time, but capacity and quality must be recorded separately, and the combined gain cannot be added directly.

| Route | Main object | Key variables | Workload that must be aligned |
|:---|:---|:---|:---|
| Activation quantization | Intermediate activations and matrix multiplication inputs and outputs | Calibration, scale factors, outliers, accumulation precision | prefill / decode, input length, output length |
| FP8 | Weights, activations, or matrix multiplication inputs and outputs | Scaling, hardware capability, compute kernel, mixed-precision boundary | prefill / decode, input length, output length |
| KV Cache quantization | Per-request K/V state | Cache data type, quantization granularity, update and dequantization location | Context length, concurrency, prefix sharing, TPOT |

![Path split of activation quantization, FP8 execution, and KV Cache quantization](../../docs/public/topic_discussion/quantization_compression/fp8_kv_cache.svg)

## Selection Conditions and Validation Evidence

1. First judge whether the main constraint comes from the activation range, the low-precision compute path, or the cache budget.
2. When activation outliers or inter-layer movement are the main cause, look first at activation quantization and smoothing.
3. When the execution stack and hardware support are the main cause, verify FP8.
4. When long context and a high-concurrency budget are the main cause, verify KV Cache quantization.
5. Finally, verify the combined effect in the real request path and in the capacity ledger.

### How Runtime State Changes

The key to runtime low precision is not only the bit width, but also who computes the scale factors, when they are updated, and where precision is restored on read:

| State | Where quantization parameters are usually produced | What must be confirmed on read / compute |
|:---|:---|:---|
| Activation | Calibration stage or runtime statistics | Whether the scale factors cover the current input, and whether accumulation precision is sufficient |
| FP8 inputs / weights | Model configuration, historical statistics, or dynamic scale factors | Tensor Core path, accumulation data type, fallback path |
| KV Cache | Cache initialization or per-block / per-token updates | Quantization granularity, dequantization location, cache read/write overhead |

### Evidence Levels

The same low-bit representation can be acceptable on offline tensor error and still show unstable TPOT, quality, or concurrency gains once it enters long-context serving. When the activation range dominates the error, check smoothing and accumulation precision; when the compute path is the main cause, check the FP8 compute kernel; when long-context capacity is the main cause, check KV Cache granularity, read/write cost, and quality. After completing local mechanism verification, use [06 Artifact, Execution, and Workload Decision](./06_deployment_and_benchmark_decision.md) to check the loading, execution, and workload evidence.

| Evidence level | What it can answer | What it cannot replace |
|:---|:---|:---|
| CPU / numerical simulation | Scale factors, quantization error, byte counts, KV Cache ledger | Real compute kernels, VRAM, and serving latency |
| GPU environment pre-check / local mechanism benchmark | Whether FP8 data types, scale factors, and candidate Tensor Core paths can run | The complete behavior of the target serving execution backend |
| Execution backend benchmark | Cache allocation, TTFT, TPOT, concurrency, quality, and fallback paths | Generalization conclusions under different workloads |
