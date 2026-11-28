# Deployment and Heterogeneous Experiment Asset Registry

This registry records the environments, candidate identities, workloads, result paths, and evidence status used by deployment experiments. For installation and recovery commands, see the [Experiment Quickstart](./quickstart.md); for cross-topic software versions and hardware snapshots, see the [GPU Environment Asset Registry](../../docs/gpu_environment_assets.md).

## Environment Roles

| Environment or role | Direct entry point | Evidence it can produce | Evidence it cannot replace |
|:---|:---|:---|:---|
| CPU contract validation | Main text 01–08, Part 01 · 34 | Artifact fields, capability gates, placement, cost, and rollback logic | Real loading, compute kernels, and serving performance |
| `INF-VLLM-011-CU128` | Part 02 · 66, 67, 72, 82, 83 | Single-GPU vLLM loading, fixed requests, latency, throughput, capacity, and failure records | SGLang, llama.cpp, on-device, or multi-GPU conclusions |
| Quantized artifact environment | 40, 53, and 82 in the quantization topic | Generating or admitting candidate artifacts such as GPTQ, AWQ, and W8A8 | Execution gains in the target serving backend |
| Communication and parallelism environment | Part 02 · 39 and 81 plus the communication topic projects | Multi-device state layout, communication, state handoff, and scaling evidence | Quality and artifact completeness of single-GPU candidates |
| On-device execution environment | Independent candidates such as llama.cpp / GGUF | Latency and memory of CPU, unified-memory, or partial offload paths | Throughput ranking of GPU serving backends |

Backend environments are isolated from one another. The deployment topic connects results through a shared model revision, input protocol, quality set, and workload, not through a shared Python environment across different execution stacks.

## Model and Workload Roles

| Role | Default choice | Purpose | Conclusion boundary |
|:---|:---|:---|:---|
| Semantic and artifact baseline | `Qwen/Qwen2.5-0.5B-Instruct` | Checking the model, tokenizer, template, quantized artifacts, and loader | Does not form a production serving performance conclusion |
| Single-GPU serving candidate | `Qwen/Qwen3-0.6B` | vLLM startup, fixed requests, concurrency, capacity, and serving metrics | Applies only to the registered model configuration and backend version |
| Quantized deployment candidate | A stable artifact reference that passed 82 admission | Comparing floating-point and quantized paths | Successful artifact generation does not mean the target compute kernel takes effect |
| Multi-device candidate | The real model and request set registered in 81 | Comparing replicas, model sharding, or stage separation | Single-GPU results cannot be extrapolated to scaling efficiency |

Each run fixes at least the model revision, tokenizer and template, input and output lengths, concurrency, warm-up, repetitions, quality set, device, and inference backend. After the model, backend, or workload changes, use a new run label.

## Project and Result Registry

| Stable project ID / page | Direct input and fixed control | Result path | Current evidence status |
|:---|:---|:---|:---|
| `INF-FLOAT-BASELINE` / Part 02 · 66 | A fixed model and requests; Transformers semantic reference and the vLLM floating-point service | `benchmarks/results/66_*.json` and backend logs | Single-GPU vLLM results exist; the baseline must be re-established after changing the model or serving configuration |
| `QUANT-ARTIFACT-GATE` / Part 02 · 82 | One quantized candidate bundle; check lineage, files, quality direction, and the target loader | `benchmarks/results/82_quantization_artifact_evaluation/` | The project entry and contract are established; specific candidates must be registered in the quantization asset registry |
| `QUANT-INFERENCE-DEPLOY` / Part 02 · 67 | The floating-point baseline of the same model and an 82-qualified artifact | `benchmarks/results/67_quantized_deployment/` | The project entry is established; only real loading and request results can be upgraded to deployment evidence |
| `INF-SINGLE-GPU-DEPLOY` / Part 02 · 72 | Model, backend, or precision candidates under the same workload | `benchmarks/results/72_single_gpu_deployment/` | The CPU project logic is usable; stable real backend results still need to be registered |
| `QUANT-SERVING-PROFILE` / Part 02 · 83 | A stable deployment candidate from 67 or 72; latency, balance, and throughput configurations | `benchmarks/results/83_quantized_serving_profile/` | The configuration benchmark entry is established; adoption conclusions depend on paired re-measurement |
| `PAR-DISTRIBUTED-INFERENCE` / Part 02 · 81 | Single-instance baseline and replica, model-sharding, or stage-separation candidates | `benchmarks/results/81_distributed_inference/` | The logical project is established; real multi-GPU backend results are still missing |

## Recommended Verification Order

| Order | Verification target | Pass condition | Action after failure |
|:---|:---|:---|:---|
| 0 | CPU contract and device capabilities | The candidate identity is complete, and the target device and backend have no known blockers | Fix the artifact, input protocol, or capability conditions; do not enter the performance comparison |
| 1 | 82 artifact admission | The file, hash, model revision, quality direction, and loader checks pass | Reject the artifact or return to the quantization topic to regenerate it |
| 2 | 66 floating-point serving baseline | Fixed requests can be completed repeatedly, and quality and serving metrics can be recorded | Fix the environment, model, or request protocol |
| 3 | 67 or 72 single-GPU candidate | Uses the same model identity, requests, device, and statistical method as the baseline | Keep the failure logs and check for path fallback or capacity boundaries |
| 4 | 83 serving configuration regression | At least one configuration meets the corresponding quality, capacity, and serving targets | Adjust the configuration or roll back to the previous stable candidate |
| 5 | 81 multi-device candidate | The evidence that a single GPU is insufficient is clear, and the communication, state handoff, and recovery results are complete | Do not substitute single-GPU simulation for multi-GPU evidence; keep it as a candidate awaiting verification |
| 6 | Part 05 integrated delivery | The candidate has cost, degradation, recovery, and rollback conditions | Output a tune or reject decision; do not substitute partial throughput for the delivery conclusion |

## Incremental Deployment Result Fields

Beyond the common result contract, deployment evidence adds at least the following fields:

| Field group | Content that must be recorded |
|:---|:---|
| Candidate identity | Model, revision, tokenizer, template, artifact ID, file hashes, and configuration |
| Execution environment | Device, driver, runtime, inference backend, actual data type, and target compute path |
| Workload | Input modality, input and output lengths, concurrency, warm-up, repetitions, and quality-set version |
| Serving metrics | TTFT, TPOT, end-to-end latency, P95/P99, throughput, peak memory, and failure rate |
| Path evidence | Loader, compute kernel or execution events, fallback reason, state handoff, and transfer waits |
| Delivery status | Failure, degradation, recovery, rollback, evidence level, and adoption decision |

An environment preflight, a successful load, and a single request only prove that the corresponding stage is runnable. A result can enter deployment selection only when repeated measurements under a fixed workload, quality checks, and path evidence are all complete at the same time.
