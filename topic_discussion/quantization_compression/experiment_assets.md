# Quantization and Compression Experiment Assets

This table answers “what input a given quantization experiment actually uses, which candidates it compares, where the output goes, and how far the current evidence has reached”. For environment creation commands, see the [experiment Quickstart](./quickstart.md); for Profiles and isolation relationships, see the [environment asset index](../../docs/gpu_environment_assets.md); the actual dependency versions and hardware snapshots are written into the result JSON. This page does not copy installation commands or per-package versions.

## Environment Roles

Mechanism, training, and serving use mutually isolated environments. Successful dependency resolution only means the environment is usable; it does not mean the quantization path, compute kernel, or performance has been verified.

| Environment ID | Role and direct entry | Evidence boundary |
|:---|:---|:---|
| `Q-CPU` | Small-scale framework checks for TorchAO, LLM Compressor, compressed-tensors, and HQQ | Forms only CPU framework semantic evidence, and is not used as Kernel, VRAM, or performance evidence |
| `Q-CUDA-MECHANISM` | 25, 40, 41, 53, 54, Mixed-bit, QAT, and the Part 05·04 quantization stage | Single-GPU real-model mechanism, artifact generation, or local execution evidence; not equal to Serving evidence |
| `Q-QLORA` | 26, 65 | Paired BF16 LoRA / NF4 QLoRA training and adapter delivery |
| `INF-VLLM-011-CU128` (topic role: `Q-VLLM`) | The main serving backend for 67, 82, and 83 | Quantized artifact loading, actual request, and serving performance evidence; uses the locked combination of vLLM 0.11 / PyTorch 2.8 / CUDA 12.8 |
| `Q-SGLANG` | Optional same-protocol comparison for 67 and 83 | Must fix the same model, artifact, hardware, and request list |
| `Q-GGUF` | The llama.cpp / on-device extension for 67 | No default environment has been established yet; it does not enter the current main experiment chain |

## Model and Data Conventions

| Role | Fixed choice | Usage rules |
|:---|:---|:---|
| Mechanism matrix baseline | `Qwen/Qwen2.5-0.5B-Instruct` | Used for real layer shapes, multiple candidates, and quality comparison; the model and tokenizer use the same commit |
| Scale crossover candidate | `Qwen/Qwen2.5-1.5B-Instruct` | Used for QLoRA scale re-measurement and subsequent serving candidates; must not be merged with the 0.5B results |
| New-architecture compatibility candidate | `Qwen/Qwen3-0.6B` | Verifies only new-architecture, tokenizer, or backend compatibility; results are registered separately |
| Calibration and quality data | `Salesforce/wikitext / wikitext-2-raw-v1` | Fix the revision; calibration, training, validation, and test are isolated according to page responsibilities, and sample ID hashes are saved |
| Dataset-free workload | Fixed layers, prompts, token lengths, and random seeds | 25, 41, and 54 use workload manifests and do not download unrelated datasets for execution-path verification |

After the model, data, or quantization format changes, a new run label must be used. An offline JSONL can replace a Hugging Face data snapshot only when sample identity, splitting, and content hashes can be reviewed.

<a id="机制实验注册表"></a>

## Mechanism Experiment Registry

Each experiment is registered only once in this table. Detailed candidate parameters remain in 5.1 of the corresponding Notebook, and complete metrics are saved in the result JSON.

| Experiment ID / page | Environment and input | Fixed comparison | Result assets and current conclusion |
|:---|:---|:---|:---|
| `QUANT-W8A16-LAYER` / 25 | `Q-CUDA-MECHANISM`; `q_proj` / `gate_proj` / `down_proj` of 0.5B; 1 / 32 / 256 Token | FP16 Linear → torchao INT8 weight-only quantization | `benchmarks/results/25_torchao_w8a16_layer_microbenchmark_default1.json`; capacity and quality pass, and only `q_proj` at 32 Token reaches an obvious speedup |
| `QUANT-QLORA-MECHANISM` / 26 | `Q-QLORA`; 0.5B and 1.5B; fixed training / validation / test split | BF16 LoRA → NF4 QLoRA | Results: `benchmarks/results/26_lora_qlora_mechanism_matrix_default2.json`; adapters: `benchmarks/artifacts/26_qlora/default2/`; the 1.5B VRAM gain comes with quality and per-step time costs |
| `QUANT-WEIGHT-PTQ` / 40 | `Q-CUDA-MECHANISM`; 0.5B; mutually exclusive calibration / evaluation data | BF16 → RTN / GPTQ / AWQ W4A16 | Results: `benchmarks/results/40_llmcompressor_gptq_awq_default11.json`; artifacts: `benchmarks/artifacts/40_gptq_awq/default11/`; GPTQ is selected for downstream checks, and there is no Serving performance conclusion yet |
| `QUANT-SMOOTHQUANT` / 53 | `Q-CUDA-MECHANISM`; 0.5B; mutually exclusive calibration / evaluation data | BF16 / ordinary W8A8 → `alpha=0.5/0.7/0.8/0.9` | Results: `benchmarks/results/53_llmcompressor_smoothquant_default111.json`; artifacts: `benchmarks/artifacts/53_smoothquant/default111/`; `alpha=0.5` is selected, and the real W8A8 Kernel still awaits verification |
| `QUANT-FP8-RUNTIME` / 41 | `Q-CUDA-MECHANISM`; 0.5B; prompt × Token length matrix | BF16 → FP8 weight-only / dynamic per-tensor / dynamic PerRow | `benchmarks/results/41_torchao_fp8_runtime_default13.json`; 18 matrix points completed, storage and interface events recorded; not all local numeric gates passed, there is no speedup point, and the decision is `tune_or_fallback`. The native path still needs to associate the CUDA sub-kernel with the input / accumulation types |
| `QUANT-KV-RUNTIME` / 54 | `Q-CUDA-MECHANISM`; 0.5B; context × high-precision residual window | Transformers `DynamicCache` → HQQ `QuantizedCache`, K/V on the same axis | `benchmarks/results/54_transformers_quantized_cache_matrix_default18.json`; six matrix groups, the 2048-token candidate passes the local gate, `accept_local_cache_candidate`. Capacity is the incremental peak during generation, and the time includes Prefill; quality covers only a fixed 16-token trajectory and does not represent an independent task set, KIVI different-axis gains, or Serving admission |
| `QUANT-MIXED-BIT-ALLOCATION` / Mixed-bit | `Q-CUDA-MECHANISM`; 0.5B; all-layer Block sensitivity and independent evaluation | Uniform INT8 / INT4 → 12.5% / 25% / 50% high-sensitivity Block protection | `benchmarks/results/quant_mixed_bit_mechanism_default3.json`; accepts the 3/24 minimal-capacity candidate, and 6/24 is the robust candidate; no speedup conclusion |
| `QUANT-QAT-CLOSED-LOOP` / QAT | `Q-CUDA-MECHANISM`; 0.5B intermediate Block; training / validation / test isolation | INT4 PTQ → QAT training for 5 / 20 / 50 steps, then conversion | Results: `benchmarks/results/quant_qat_closed_loop_default2.json`; artifacts: `benchmarks/artifacts/quant_qat/default2/block_12_50_steps.pt`; proves local quality recovery, and does not prove full-model compression or a production Kernel |

## Artifacts and Execution Backends

| Path | Deliverable | Verification entry | Explicit limitation |
|:---|:---|:---|:---|
| INT8 weight-only quantization | The current in-process torchao module | 25 / PyTorch | Does not automatically form a vLLM-loadable artifact |
| NF4 QLoRA | Adapter, base model, and quantization configuration | 26 → 65 / Transformers | The adapter is not a GPTQ, AWQ, or GGUF artifact |
| GPTQ / AWQ W4A16 | Model directory with quantization metadata | 40 → 82 → 67 / vLLM | Successful artifact generation does not prove loader and Kernel support |
| SmoothQuant W8A8 | W8A8 compressed artifact | 53 → 82 → compatible backend | The real W8A8 compute kernel must be confirmed separately |
| FP8 path | In-process model or run configuration | 41 / PyTorch | Storage type, accumulation precision, and Kernel are each evidenced separately |
| KV Cache quantization | Transformers runtime Cache state | 54 / Transformers | Does not represent the quantized Cache path of vLLM/SGLang |
| GGUF | `.gguf` file | 67 extension → llama.cpp | Uses a separate environment and on-device evidence, and is not handed to vLLM |

vLLM is the main verification backend for GPTQ/AWQ serving execution; SGLang serves only as a same-protocol comparison. TensorRT-LLM can join the default candidates only after a versioned container, Engine build records, and a plugin support matrix have been established.

## Project Exit Points

| Stable project ID | Input → output | Current carrier and primary owner |
|:---|:---|:---|
| `PT-QLORA-SELECTION` | Fixed data, rank, steps, and budget → training JSON, adapter manifest | 65; primary owner in post-training, crossover entry for quantization training |
| `QUANT-ARTIFACT-GATE` | The accepted result and selected artifact of 40 → an artifact that passes lineage, file hash, quality record, and real-loader checks | 82; locates the candidate bundle automatically through `UPSTREAM_RUN_LABEL`, with no need to copy paths |
| `QUANT-INFERENCE-DEPLOY` | Floating-point baseline and a qualified artifact → same-model backend deployment result | 67; vLLM is the main verification, GGUF takes a separate path |
| `QUANT-SERVING-PROFILE` | The same artifact and request list → latency-first, balanced, and throughput-first results | 83; serving configuration and decision close-out |
| `QUANT-INTEGRATED-DELIVERY` | Fixed model and data → GPTQ artifact, holdout-set quality, and vLLM serving pairing | Part 05·04; independently generates quantization artifacts and forms cross-environment delivery conclusions, without replacing the dedicated evidence of 40, 82, 67, and 83 |

<a id="项目验证顺序"></a>

### Project Validation Order

Quantization projects run by evidence stage, not in Notebook number order. Each stage consumes only one required direct upstream asset; the model, data, and artifact lineage of earlier stages continue to be carried by that asset.

| Order | Project and input | Verified at this stage | Output after passing |
|:---|:---|:---|:---|
| 0 | 40 / `Q-CUDA-MECHANISM`, a single `RUN_LABEL` | Run the RTN / GPTQ / AWQ matrix; confirm that the decision accepts and the selected directory contains `candidate_bundle.json` | The 40 result JSON and the local artifact directory |
| 1 | `INF-VLLM-011-CU128` | Check the Serving environment, model cache, and result directory; the candidate weights must be readable from a local path | An environment that can execute the loader preflight |
| 2 | `QUANT-ARTIFACT-GATE` / 82, filling in the `UPSTREAM_RUN_LABEL` of 40 | Locate the selected candidate automatically; check file roles, hashes, data isolation, quality direction, and vLLM loading | A qualified artifact companion and a stable reference |
| 3 | `QUANT-INFERENCE-DEPLOY` / 67, filling in the `UPSTREAM_RUN_LABEL` of 82 | A local immutable floating-point snapshot and a same-source quantized artifact; three rounds of alternating-order pairing with the same requests and backend; startup parameters do not serve as quantization kernel evidence | Raw members, reports, and receipts; only accept generates a deployment reference |
| 4 | `QUANT-SERVING-PROFILE` / 83, filling in the `UPSTREAM_RUN_LABEL` of 67 | Judge by their respective SLOs after all three stress classes of latency, balanced, and throughput are complete; the repeated p95 is the mean of the per-round p95 | Per-scenario conclusions, a summary report, and receipts |
| 5 | Full-chain asset review | schema, lineage, failure records, result paths, and unique run labels | Project evidence that can enter Part 05 |

40 must generate and accept the candidate bundle first before 82 can perform load admission; the project results of 82, 67, and 83 must be completed in order in the corresponding environments. When reproducing in a new environment, run 40 first, then fill that run label into the `UPSTREAM_RUN_LABEL` of 82. Local conclusions of mechanism experiments cannot replace acceptance of the quantization serving chain.

An `accept` from 82 only means the artifact can enter deployment verification; an `accept` from 67 means the quantized candidate has sufficient execution evidence under a fixed workload and reaches the gates on this page, and it stays `pending` by default while the loading logs and startup parameters are not yet sufficient; an `accept` from 83 requires all three stress classes to be complete and at least one to satisfy its own SLO, with the scope limited to the scenarios that pass. Real results for the new protocols of these three pages have not been registered yet. When the driver, backend, candidate artifact, or fixed workload changes, re-measure from the earliest affected stage and do not overwrite historical results.

## Quantization Contract Additions

Common result fields and evidence levels follow the [Part 02 Result Assets and Evidence Contract](../../docs/part02_result_assets.md). Quantization experiments additionally record the following.

| Quantization-specific layer | Fields that must be fixed or recorded |
|:---|:---|
| Representation configuration | quantization target, format, bits, scheme, scale, zero point, granularity, group size |
| Data isolation | calibration / training / validation / test responsibilities, revision, sample ID hashes, and the stage at which statistics are updated |
| Artifact identity | `artifact_id`, manifest, file hashes, quantization tool version, base model version |
| Path evidence | actual dtype, quantization state, loader, Kernel or profiler events, fallback reason |

Only when both the common contract and the quantization additions are complete can a result be upgraded from “entry designed” to “verified snapshot”.
