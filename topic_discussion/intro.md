# Topic Roadmap Overview

`topic_discussion` is the cross-Part navigation layer for learning paths and evidence. It does not duplicate notebook code, exercises, or experimental results; instead it answers three questions: what problem is being solved now, in what order to learn, and which mechanisms and evidence a conclusion requires.

![Topic roadmap: main learning paths, cross-cutting engineering capabilities, domain topics, and project close-out](../docs/public/topic_discussion/topic_discussion_overview.svg)

## How to Use the Topic Roadmap

First choose a main learning path based on the goal; when encountering quantization, communication, deployment, or data problems, enter the cross-cutting engineering topics; when the task targets Agents or multimodality, add the domain topics. Look up Part 00/01 by knowledge gap. "Model Architecture and Training" connects structure, gradients, and updates; the original model architecture and backpropagation topics can still be studied independently. Part 05 then compares candidates with independent inputs and project protocols to form end-to-end validation and adoption decisions.

Topic pages are responsible for relationships, decision conditions, and project entry points; code implementations, CPU mechanism experiments, and GPU/backend benchmarks remain governed by the notebooks in the corresponding Parts.

## Five Main Learning Paths

The five paths can be entered independently according to the goal; the table below runs from model structure and capability formation through serving operation, performance diagnosis, and low-level implementation. It expresses the object hierarchy, not a strict prerequisite dependency.

| Path | Core Question | Main Entry | Current Focus |
|:---|:---|:---|:---|
| Model Architecture and Training | How do structural choices change forward computation, backward dependencies, and training state? | [Model Architecture and Training](./model_architecture_and_training/intro.md) | Attention, position, expert, and memory branches; local backward, effective updates, and state strategies |
| Post-Training Optimization | How do you complete SFT, preference optimization, RL alignment, and their engineering delivery? | [Post-Training Optimization](./post_training_optimization/intro.md) | Data, DPO, GRPO, RL engineering, and evaluation |
| Inference Optimization | How do you reduce request latency, raise throughput, and stabilize serving? | [Inference Optimization](./inference_optimization/intro.md) | Decode, KV Cache, scheduling, PD, and distributed inference |
| Performance Optimization | How do you screen, combine, and re-measure optimization plans under quality and resource constraints? | [Performance Optimization](./performance_optimization/intro.md) | Candidate cost, state ledger, execution admission, and combination re-measurement |
| Operator Optimization | How do you choose graph compilation, kernel, or runtime intervention and verify the gain of the complete call? | [Operator Optimization](./operator_optimization/intro.md) | Compilation and fusion, Triton/CUDA implementation, execution attribution, and component re-measurement |

<a id="横向工程专题"></a>

## Cross-Cutting Engineering Topics

These topics serve multiple main paths; they do not replace one another.

| Topic | Main Audience | Current Assessment |
|:---|:---|:---|
| [Quantization and Compression](./quantization_compression/intro.md) | Inference, post-training, deployment | The main line covers objects, calibration, PTQ, QLoRA, runtime low precision, artifacts, and serving decisions; pruning, distillation, and sparsification remain future extensions and should not be treated as covered by default. |
| [Communication and Parallelism](./communication_parallelism/intro.md) | Training, inference, MoE, performance | Covers communication primitives, state partitioning, parallelism, EP hotspots, overlap, and benchmarks; real multi-GPU projects provide the final evidence. |
| [Data Engineering](./data_engineering/intro.md) | Post-training, RAG, performance | Covers lifecycle, parsing, cleaning, deduplication, mixing, synthetic validation, post-training interfaces, lineage, and downstream adoption. |
| [Deployment and Heterogeneous Systems](./deployment_heterogeneous/intro.md) | Inference, quantization, communication, domain services | Brings artifacts, backends, device compatibility, data paths, serving tiers, edge–device–cloud placement, release, and cost together into a deliverable deployment plan. |

The quantization topic produces re-testable artifacts, quality, and serving candidates; the deployment topic continues to verify their target devices, runtimes, serving topologies, and costs. The communication topic explains multi-device mechanisms; the performance topic is responsible for collecting, attributing, and re-measuring their system cost.

<a id="领域专题"></a>

## Domain Topics

| Topic | Objects of Focus | Current Stage |
|:---|:---|:---|
| [Agent Infrastructure](./agent/intro.md) | Tool trajectories, sandboxes, task scheduling, observability, and Agentic RL | Task0–2 have standalone text; Task3–6 still rely mainly on inference, evaluation, and Part 05 coverage. |
| [Multimodal and Visual Reasoning](./multimodal/intro.md) | Visual representation, object detection, VLM requests, critical paths, and deployment decisions | Two image mainlines, detection and VLM, are in place; real GPU and serving evidence still needs to be completed. |

Domain topics reuse the shared evidence fields of inference, post-training, data, performance, and deployment, but should retain their own quality protocols, such as task completion rate, VQA/OCR metrics, or trajectory correctness.

## Standalone Topics and Analysis Entries

| Entry | Purpose | When to Enter |
|:---|:---|:---|
| [Model Architecture Evolution](./llm_architecture_evolution/intro.md) | Structural comparison of decoders, attention, positions, experts, and recurrent memory | When you want to study model structure independently or audit a specific model |
| [Backpropagation and Training Mechanisms](./backpropagation_training_mechanism/intro.md) | Autograd, saved tensors, checkpointing, offload, and the training state ledger | When training, post-training, or training-side performance problems need mechanism backfill |
| [Performance Analysis](./performance_analysis/intro.md) | Profiling, traces, regression validation, and action decisions | When you first need evidence on time, memory, communication, or the serving path |

SFT/LoRA enters from [Post-Training Optimization](./post_training_optimization/intro.md) Task1–2. Graph compilation and fusion enter from [Operator Optimization](./operator_optimization/intro.md) Task1; Task4 checks compilation artifacts and configurations, and Task6 returns to component re-measurement. Training and inference memory problems enter the state and cache branches of [Performance Optimization](./performance_optimization/intro.md) respectively; when evidence must be collected first, use the standalone performance analysis topic.

## Choosing an Entry Point from Symptoms

| Symptom | Preferred Entry | Common Next Hop |
|:---|:---|:---|
| TTFT, TPOT, throughput, queueing, or KV Cache problems | Inference Optimization | Performance Optimization, Quantization, Deployment and Heterogeneous |
| OOM, activation, offload, or memory budget problems | Performance Optimization | Backpropagation and Training Mechanisms, Quantization |
| A single kernel is slow, memory-access utilization is low, or fusion yields no gain | Operator Optimization | Performance Optimization, graph-level transformation and compilation content in Operator Optimization Task1 |
| SFT, preference data, DPO, GRPO, or reward problems | Post-Training Optimization | Data Engineering, Backpropagation and Training Mechanisms |
| Model structure, context, MoE, or attention selection | [Model Architecture and Training](./model_architecture_and_training/intro.md) | Model structure audit, Inference Optimization, Communication and Parallelism |
| Quantization artifacts, dtype, quality, or low-bit serving problems | Quantization and Compression | Deployment and Heterogeneous, Performance Optimization |
| Multi-GPU scaling, NCCL, EP, or communication waits | Communication and Parallelism | Performance Optimization, Deployment and Heterogeneous |
| The model cannot load, the target device is incompatible, or edge–device–cloud placement | Deployment and Heterogeneous Systems | Quantization, Communication and Parallelism, Part 05 |

## Cross-Topic Division of Responsibilities for Model Evaluation and Decisions

Model evaluation is not an additional step at the end of a path; it is a quality gate shared by every topic that changes data, model representation, execution path, or deployment environment. It is currently maintained by [Post-Training Optimization Task6](./post_training_optimization/10_evaluation_and_adoption_decision.md), which defines the shared model quality, alignment, robustness, failure-record, and `accept / tune / reject` protocol; each topic adds only the specialized evidence for the object it changes.

| Topic | Primary Responsibility in Model Evaluation | Part to Hand to Other Topics |
|:---|:---|:---|
| [Data Engineering](./data_engineering/intro.md) | Evaluation-set version, train/eval isolation, decontamination, coverage, and lineage | Post-training judges capability improvement; inference judges retrieval and serving effects |
| [Post-Training Optimization](./post_training_optimization/intro.md) | Task quality, safety, helpfulness, robustness, judge consistency, and online rollback | Data Engineering ensures evaluation credibility; Performance Optimization explains resource cost |
| [Quantization and Compression](./quantization_compression/intro.md) | Reuses the quality gate and checks quality regression caused by low-bit representation | Performance and Deployment record artifacts, latency, memory, and backend paths |
| [Communication and Parallelism](./communication_parallelism/intro.md) | Reuses the quality gate and checks numerical consistency and training regression | Performance Optimization records communication, overflow, and scaling costs |
| [Deployment and Heterogeneous Systems](./deployment_heterogeneous/intro.md) | Reuses the fixed quality set and checks output consistency across backends/devices | Part 05 closes out compatibility, cost, and delivery choices |
| [Performance Optimization](./performance_optimization/intro.md) | Ensures performance gains do not come at the cost of lowering quality conditions | Post-training or task pages define quality metrics |

## Unified Model Roles and Result Comparability

Cross-cutting topics share model roles but do not require every experiment to use the same model. The stable functional baseline verifies code and execution paths, the modern compatibility candidate checks new architectures and tool stacks, and only performance workloads and production candidates are used to form resource and system conclusions.

| Model Role | Default Choice | Main Purpose | Can It Support Performance Conclusions? |
|:---|:---|:---|:---|
| Stable functional baseline | `Qwen/Qwen2.5-0.5B-Instruct` | Load, forward, quantization, training, and distributed-mechanism smoke tests | No; only proves the functional path runs |
| Modern compatibility candidate | `Qwen/Qwen3-0.6B` with a fixed `enable_thinking` | Qwen3 architecture, tokenizer, chat template, and new-backend compatibility | No; only explains candidate compatibility |
| Performance workload | The 1.5B–7B model or synthetic large payload registered by each topic | Memory, throughput, latency, communication, and scaling efficiency | Yes, but the comparison contract must be fixed |
| Production candidate | The model and artifact specified by the project | Real deployment, cost, and delivery decisions | Valid only for the registered environment and workload |

The functional baseline cannot be extrapolated to production performance; Qwen2.5 and Qwen3 differ in architecture, KV heads, tokenizer, and chat template, so their results cannot be compared directly. When reusing evidence across topics, at minimum fix `model_id`, revision, tokenizer, chat template, thinking mode, and the actual input/output tokens. Specific model versions, tool-stack requirements, and applicable topics are registered together in the [model, execution stack, and environment asset registry](../docs/gpu_environment_assets.md); each topic only explains why that role was chosen.

## Unified Execution-Stack Roles and Version Conventions

The same model can run through different execution stacks, but these tools answer different questions. When choosing an execution stack, topic pages first separate by experimental purpose and do not use "they can all generate text" as a basis for cross-stack comparison.

| Execution Stack | Main Role in the Tutorial | Questions It Is Suited to Answer | Conclusions It Does Not Directly Support |
|:---|:---|:---|:---|
| Transformers | Reference path for model semantics and fixed inputs | Whether the model, tokenizer, chat template, training interface, and native forward pass are correct | Production serving throughput or scheduling quality |
| vLLM | Main GPU serving baseline | Continuous batching, KV Cache, concurrency, TTFT, TPOT, and throughput | SGLang or other engines' behavior under different workloads |
| SGLang | Structured execution and cache/scheduling comparison | Prefix cache, RadixAttention, structured generation, and scheduling strategies | Cross-engine ranking without common inputs and version conditions |
| llama.cpp | GGUF and local, CPU, and edge execution paths | Low-resource deployment, CPU/GPU offload, edge latency, and memory | An alternative baseline for NVIDIA data-center serving |
| TensorRT-LLM | NVIDIA optimized-engine candidate | Engine construction, plugins and precision paths, optimized deployment on the target GPU | General gains detached from CUDA, TensorRT, GPU architecture, and build artifacts |

Versions use three layers of convention: requirements record the repository's installation intent, the model, execution stack, and environment asset registry records the minimum compatible and verified snapshots, and a single result JSON records the versions that actually participated in the experiment. "Current version" in the documentation does not equal a verified version; when there is no run snapshot, it can only be marked as pending verification. For the specific pinning method, official matrix, and repository status, see the [model, execution stack, and environment asset registry](../docs/gpu_environment_assets.md).

## Unified Evidence and Project Reuse

A cross-topic conclusion must describe at least the following:

| Field Group | Minimum Description |
|:---|:---|
| workload | Input/output length, concurrency, warmup, repeats, quality-set version |
| candidate | Model revision, artifact, quantization/parallelism/serving configuration |
| environment | Device, driver/runtime, backend, actual dtype, and critical path |
| metrics | Quality, TTFT, TPOT, throughput, P95/P99, peak memory, communication/transfer waits, cost |
| evidence | CPU simulation, GPU probe, load smoke, fixed benchmark, or real deployment; failure records and `accept / tune / reject` |

The same Part 02 or Part 05 project can be referenced by multiple topics, but it can have only one primary narrative: the primary topic defines the problem, quality protocol, and final judgment; related topics only explain the mechanism within it or reuse the corresponding evidence. For example, the primary narrative of quantization project 67 is quantized deployment; the deployment topic reuses its artifact and backend conclusions, and the performance topic reuses its measurement evidence.

## Part 05 Close-out

[Part 05: Integrated Projects and Architecture Decisions](../05_Integrated_Projects_and_Decisions/intro.md) is responsible for combining multiple paths into real engineering projects: inference serving, training optimization, Agents, multimodality, and hardware, architecture, engine, deployment, and TCO selection. It does not repeat topic mechanisms; instead it requires projects to state the candidate, evidence, constraints, failures, and final decision.
