# Tutorial Models, Execution Stacks, and Environment Asset Index

> For the unified review entry point, see the [Tutorial Asset Registry and Review Ledger](./asset_registry.md).

This page helps learners choose an environment Profile, confirm environment isolation relationships, and find the maintenance entry points for models, execution stacks, and experiment snapshots. It does not duplicate installation commands, per-package versions, Notebook configuration, or experiment results; that information is maintained by the Profile registry, the topic Quickstarts, the topic experiment asset table, and the result JSON respectively.

## Information Ownership

| Information | Single Maintenance Entry Point | Responsibility of This Page |
|:---|:---|:---|
| A Profile's requirements, constraints, required modules, GPU gates, and forbidden packages | [`requirements/environment-profiles.json`](../requirements/environment-profiles.json) | Provide the purpose and entry index |
| Environment creation, recovery, Kernel registration, and common failures | The corresponding topic `quickstart.md` | Link to the operational entry points |
| Models, data, workloads, result paths, and current evidence status | The corresponding topic `experiment_assets.md` | Explain asset ownership |
| The software, driver, hardware, and runtime parameters of this run | The runtime snapshot in the result JSON | Explain which field groups must be recorded |
| Project-wide common result fields and evidence levels | [Part 02 Result Assets and Evidence Contract](./part02_result_assets.md) | Do not duplicate field definitions |
| Hosted images and documentation delivery status | [Tutorial Asset Registry and Review Ledger](./asset_registry.md) | Describe runtime entry points only |

## Environment Layering

```text
Base runtime
  ├─ CPU PyTorch
  └─ CUDA PyTorch
        ↓
Capability or backend Profile
  ├─ Training / post-training / quantization / architecture / performance / distributed
  └─ vLLM / SGLang / other standalone execution backends
        ↓
Topic Quickstart → Profile preflight → Notebook → Result JSON
```

The base runtime determines Python, PyTorch, and the CUDA wheel; a capability Profile adds topic dependencies; a standalone backend Profile maintains its own PyTorch and CUDA combination. A Profile preflight can only confirm that the current environment satisfies the registered conditions; it cannot replace experiment results under a fixed workload.

## Environment Profile Index

The exact configuration is defined by [`requirements/environment-profiles.json`](../requirements/environment-profiles.json). In the table, “entry” covers installation and recovery, and “evidence registration” covers workloads and result status.

### CPU and Delivery Control Environments

| Profile | Purpose | Operations and Evidence Entry Points |
|:---|:---|:---|
| <a id="base-cpu"></a>`BASE-CPU` | General CPU mechanism practice, exercises, and tests for Parts 00–02 | [Installation and Launch](./guide.md#base-cpu) |
| <a id="train-cpu"></a>`TRAIN-CPU` | PyTorch, Transformers, and Accelerate checks for the backward-pass and training-control mechanism pages | [Training Mechanisms Quickstart](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart) · [Experiment Assets](../topic_discussion/backpropagation_training_mechanism/experiment_assets.md) |
| <a id="pt-cpu"></a>`PT-CPU` | Datasets, PEFT, TRL, TorchRL, Accelerate, and Gymnasium checks for the post-training mechanism pages | [Post-Training Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart) · [Experiment Assets](../topic_discussion/post_training_optimization/experiment_assets.md) |
| <a id="par-cpu"></a>`PAR-CPU` | Two-process Gloo, DTensor, context splitting, and Pipeline API checks for the communication and parallelism mechanism pages | [Communication and Parallelism Quickstart](../topic_discussion/communication_parallelism/quickstart.md#par-cpu-quickstart) · [Experiment Assets](../topic_discussion/communication_parallelism/experiment_assets.md) |
| <a id="q-cpu"></a>`Q-CPU` | Small-scale framework checks of TorchAO, LLM Compressor, compressed-tensors, and HQQ for the quantization mechanism pages | [Quantization Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cpu-quickstart) · [Experiment Assets](../topic_discussion/quantization_compression/experiment_assets.md) |
| `PERF-DELIVERY` | Aggregate performance evidence and form delivery judgments without re-running GPU experiments | [Performance Optimization Quickstart](../topic_discussion/performance_optimization/quickstart.md#perf-delivery-quickstart) · [Experiment Assets](../topic_discussion/performance_optimization/experiment_assets.md) |

### CUDA Mechanism and Training Environments

| Profile | Device Scope and Purpose | Operations and Evidence Entry Points |
|:---|:---|:---|
| <a id="train-cuda-mechanism"></a>`TRAIN-CUDA-MECHANISM` | Single GPU; gradient accumulation, AMP, recomputation, and offload | [Training Mechanisms Quickstart](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cuda-mechanism-quickstart) · [Experiment Assets](../topic_discussion/backpropagation_training_mechanism/experiment_assets.md) |
| <a id="arch-cuda-mechanism"></a>`ARCH-CUDA-MECHANISM` | Single GPU; Block, Attention, recurrent state, MLA, and hybrid memory | [Architecture Quickstart](../topic_discussion/llm_architecture_evolution/quickstart.md#arch-cuda-mechanism-quickstart) · [Experiment Assets](../topic_discussion/llm_architecture_evolution/experiment_assets.md) |
| <a id="perf-cuda-mechanism"></a>`PERF-CUDA-MECHANISM` | Single GPU; performance analysis mechanism experiments and Part 05 · 03, 05 integrated projects | [Performance Analysis Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart) · [Experiment Assets](../topic_discussion/performance_analysis/experiment_assets.md) |
| <a id="inf-cuda-mechanism"></a>`INF-CUDA-MECHANISM` | Single GPU; real-model iteration cost, memory, and local latency | [Inference Optimization Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart) · [Experiment Assets](../topic_discussion/inference_optimization/experiment_assets.md) |
| <a id="par-cuda-mechanism"></a>`PAR-CUDA-MECHANISM` | At least two GPUs; collective, splitting, synchronization, and local scaling behavior | [Communication and Parallelism Quickstart](../topic_discussion/communication_parallelism/quickstart.md#par-cuda-mechanism-quickstart) · [Experiment Assets](../topic_discussion/communication_parallelism/experiment_assets.md) |
| <a id="q-cuda-mechanism"></a>`Q-CUDA-MECHANISM` | Single GPU; quantization mechanism comparisons and Part 05 · 04 quantized artifact generation | [Quantization Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cuda-mechanism-quickstart) · [Experiment Assets](../topic_discussion/quantization_compression/experiment_assets.md) |
| <a id="q-qlora"></a>`Q-QLORA` | Single GPU; paired BF16 LoRA and NF4 QLoRA training | [Quantization Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-qlora-quickstart) · [Experiment Assets](../topic_discussion/quantization_compression/experiment_assets.md) |
| <a id="pt-sft-cuda"></a>`PT-SFT-CUDA` | Single GPU; SFT, LoRA updates, validation, and training artifacts | [Post-Training Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart) · [Experiment Assets](../topic_discussion/post_training_optimization/experiment_assets.md) |
| <a id="pt-rl-cuda"></a>`PT-RL-CUDA` | Single GPU; reward model, reward signals, DPO, and GRPO mechanism experiments | [Post-Training Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-rl-cuda-quickstart) · [Experiment Assets](../topic_discussion/post_training_optimization/experiment_assets.md) |
| <a id="pt-verl-cuda"></a>`PT-VERL-CUDA` | Single GPU; verl trajectory admission, stage timing, and cache residency mechanism experiments | [Post-Training Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-verl-cuda-quickstart) · [Experiment Assets](../topic_discussion/post_training_optimization/experiment_assets.md) |
| <a id="pt-distill-cuda"></a>`PT-DISTILL-CUDA` | Single GPU; student baseline, fixed-trajectory KD, and TRL on-policy distillation | [Post-Training Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-distill-cuda-quickstart) · [Experiment Assets](../topic_discussion/post_training_optimization/experiment_assets.md) |
| `PT-DELIVERY-CUDA` | Single GPU; frozen re-measurement of post-training candidates and integrated delivery | [Post-Training Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-delivery-cuda-quickstart) · [Experiment Assets](../topic_discussion/post_training_optimization/experiment_assets.md) |

### Standalone Inference Backend Environments

| Profile | Purpose | Operations and Evidence Entry Points |
|:---|:---|:---|
| <a id="inf-vllm-011-cu128"></a>`INF-VLLM-011-CU128` | vLLM 0.11, PyTorch 2.8, and CUDA 12.8; used for Part 05 · 01 serving comparisons and 04 quantized artifact validation | [Inference Optimization Quickstart](../topic_discussion/inference_optimization/quickstart.md) · [Experiment Assets](../topic_discussion/inference_optimization/experiment_assets.md) |
| <a id="inf-vllm-spec025"></a>`INF-VLLM-SPEC025` | N-gram, draft, EAGLE, DFlash, and DSpark selection with vLLM 0.25.1 and CUDA 12.9 | [Speculative Decoding Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-spec025-quickstart) · [Experiment Assets](../topic_discussion/inference_optimization/experiment_assets.md) |
| <a id="inf-vllm-mtp"></a>`INF-VLLM-MTP` | The vLLM native MTP path; separated from the historical baseline and the 0.25.1 selection environment | [MTP Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-mtp-quickstart) · [Experiment Assets](../topic_discussion/inference_optimization/experiment_assets.md) |

## Environment Isolation Relationships

| Environment Type | Can Be Combined | Must Be Separated |
|:---|:---|:---|
| CPU mechanism environment | Base CPU PyTorch + corresponding capability packages | CUDA PyTorch, Serving backends, quantization runtimes, and multi-GPU frameworks |
| CUDA PyTorch mechanism environment | CUDA PyTorch + one target topic capability Profile | vLLM, SGLang, TensorRT-LLM, and other backends that maintain an independent PyTorch stack |
| Post-training environment | SFT/LoRA, preference/RL, teacher—student distillation, and delivery control are each created per Profile | QLoRA uses `Q-QLORA`; multi-worker rollout and Serving sampling need separately created project environments |
| Quantization environment | `Q-CPU`, `Q-CUDA-MECHANISM`, or `Q-QLORA` are each created per evidence target | CPU checks are not Kernel or performance evidence; quantized artifacts are validated separately by the matching backend |
| Inference backend environment | The backend, PyTorch, CUDA, and model assets are fixed within one Profile | Different vLLM versions, SGLang, llama.cpp, and TensorRT-LLM are not installed together |
| Multi-GPU training environment | CUDA PyTorch + `PAR-CUDA-MECHANISM` | Serving backends and single-GPU mechanism environments cannot directly serve as multi-GPU evidence |

The driver is provided by the host; `nvidia-smi` shows the upper limit supported by the driver, and `torch.version.cuda` indicates the CUDA version of the current PyTorch wheel. Installing requirements will not install or roll back the NVIDIA driver.

## Hosted Runtime Environments

A hosted environment is the runtime carrier for a Profile, not a new dependency layer. Formal results must record the platform, image, Python, PyTorch, driver, and device in the runtime snapshot.

| Entry | Repository Entry | Usage Boundaries |
|:---|:---|:---|
| CNB CPU | `.cnb.yml`, `.ide/Dockerfile`, `cnb/environment.yml` | Part 00–02 CPU learning and smoke; cannot produce GPU evidence |
| CNB GPU | `.cnb.yml`, `.ide/Dockerfile.gpu`, `cnb/environment-gpu.yml` | A GPU Profile can run only after passing `tools/validate_cnb_gpu.sh` |
| Colab / ModelScope | [Usage Guide](./guide.md) | Prefer reusing the platform Kernel; write the actual runtime versions into the results and do not treat them as a fixed image commitment |
| Self-hosted container or cloud machine | [Usage Guide](./guide.md) | The deployer maintains the host and the image; the repository records only the Profile and the runtime snapshot |

## Model and Workload Roles

| Role | Default Asset | Applicable Scope | Usage Boundaries |
|:---|:---|:---|:---|
| Stable functional baseline | `Qwen/Qwen2.5-0.5B-Instruct` | Mechanism, LoRA/QLoRA, quantization, inference, and communication smoke | Fix the model/tokenizer revision; do not infer production throughput from this |
| Modern compatibility candidate | `Qwen/Qwen3-0.6B` | Qwen3 architecture, Tokenizer, Chat Template, and backend compatibility | Record Thinking mode explicitly; do not compare performance directly with Qwen2.5 |
| Quantization performance workload | `Qwen/Qwen2.5-1.5B-Instruct` or a large model registered by the topic | Quantized artifacts, memory, latency, throughput, and quality re-measurement | Fix the quantization format, evaluation checklist, backend, and token scale |
| Communication performance workload | A 1.5B–7B model registered by the topic or a synthetic large payload | collective, TP/CP/EP, FSDP/DeepSpeed | Fix the world size, topology, parallelism, and per-rank input |
| Production candidate | Project-specified model, artifacts, and input manifest | Part 05 and deployment projects | Conclusions apply only to the registered model, backend, hardware, and workload |

After the model, Tokenizer, Chat Template, or Thinking mode changes, a new candidate record must be created; old results must not be overwritten. The training side saves a tokenized manifest, and the Serving side saves the input identity after the template is applied.

## Execution Stack Roles

| Execution Stack | Main Purpose | Environment Requirements |
|:---|:---|:---|
| Transformers | Model and Tokenizer semantic baseline, training, and fixed-input forward passes | Record the package version and the model/tokenizer revision |
| vLLM | GPU Serving, KV Cache, scheduling, and speculative decoding | Use the corresponding standalone Profile and record Engine parameters and the backend version |
| SGLang | Prefix Cache, structured generation, and scheduling comparisons | Standalone environment; do not install together with vLLM |
| llama.cpp | GGUF, local CPU, on-device, and CPU/GPU Offload | Record the release/commit, build options, threads, and number of Offload layers |
| TensorRT-LLM | NVIDIA Engine, plugins, quantization, and specialized deployment | Prefer versioned release containers and record the TensorRT/CUDA/GPU combination |

The execution stack name cannot substitute for experimental identity. Formal comparisons must also fix the model revision, input manifest, concurrency, token count, dtype, build options, and hardware.

## Preflight, Runtime Snapshot, and Result Entry Points

| Stage | Entry | Output |
|:---|:---|:---|
| List or check a Profile | `python tools/environment_preflight.py --list-profiles` / `--profile <ID>` | `ok`, `warning`, `blocked`, and remediation actions |
| Register the repository runtime | `python tools/register_notebook_runtime.py` | The current environment can import repository tools from a Notebook subdirectory |
| Run a topic experiment | The corresponding topic Quickstart and Notebook | Result JSON under a fixed workload |
| Query validated results | The corresponding topic `experiment_assets.md` | RUN_LABEL, result path, evidence level, and current decision |

The result JSON records at least the selected Profile, Python/PyTorch/CUDA, device, key package versions, model and backend identity, workload, failure causes, and evidence level. Field naming follows [Part 02 Result Assets and Evidence Contract](./part02_result_assets.md); passing a Profile preflight does not automatically raise the evidence level.

<a id="environment-isolation-troubleshooting"></a>

## Environment Isolation Troubleshooting

| Symptom | Handling Entry Point |
|:---|:---|
| The current Kernel and the installation environment are not the same Python | [Usage Guide](./guide.md) and the Kernel registration step in the corresponding topic Quickstart |
| `PYTHONPATH` mixes in ROS, the system Python, or another environment | First check `sys.executable` and `sys.path`; repair per the topic Quickstart only after confirming contamination |
| PyTorch, the CUDA wheel, and the driver are incompatible | Stop the experiment and check the Profile's CUDA requirements and the host driver; do not overwrite the installation in the original environment |
| Conflicting vLLM, SGLang, quantization, or distributed dependencies | Create a new environment for the target Profile; do not keep stacking dependencies onto an existing training or Serving environment |

## Maintenance Boundaries

- When adding or modifying a Profile, first update `requirements/environment-profiles.json`, then update this index and the corresponding topic Quickstart.
- New requirements or constraints express installation intent and compatibility constraints only; they do not record experiment conclusions.
- Validated versions and hardware go into the result JSON; the topic experiment asset table registers only the stable summary, result path, and re-measurement status.
- Do not commit accounts, tokens, private Endpoints, model caches, large Checkpoints, compilation caches, Binaries, or temporary Traces.
- For a new backend, first establish a standalone Profile and a topic experiment entry; do not overwrite an existing environment and then reuse old results.
