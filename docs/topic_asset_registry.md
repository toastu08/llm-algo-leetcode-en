# Cross-Cutting Topic Assets and Dependency Registry

> For the unified review entry point, see the [Tutorial Asset Registry and Review Ledger](./asset_registry.md).

This page is the maintenance index for cross-cutting topics. It records how the topics reuse the code, diagrams, results, and project assets of Parts 00–04. It does not replace each topic's `intro`, `walkthrough`, `casebook`, or main text, nor does it replace Part 02's original experiment results.

## Usage Rules

- **Parts 00–04 are the authoritative location for assets**: base code, kernels, build configuration, raw JSON, artifacts, and traces are not copied into the topic directories.
- **Topics are responsible for organization and explanation**: `intro` gives the route, `walkthrough` holds concept diagrams and pipeline diagrams, `casebook` holds failure modes and decision cases, and the main text fills in topic-specific mechanisms.
- **A project keeps only one primary narrative**: cross-cutting topics reuse assets through linked entry points; they do not rewrite goals, fields, or conclusions.
- **Part 05 only consumes verified assets**: at minimum it has one of the following: a fixed workload, a source path, an evidence level, or quality / cost constraints.

## Topic Asset Overview

| Topic | Positioning | Main input assets | Topic-owned assets | Project exit | Main consumers |
| --- | --- | --- | --- | --- | --- |
| Inference Optimization | mainline | Part 01 execution and memory access; Part 02 cache, scheduling, speculative decoding | workload, serving strategy diagram, benchmark interpretation | 66, 68–72 | Deployment and Heterogeneous Systems, performance, Part 05 |
| Performance Optimization | mainline | Part 01 execution / memory access / I/O; Part 02 training and inference experiments | trace, profile, regression and evidence protocol | 73–76 | post-training, deployment, Part 05 |
| Operator Optimization | mainline | Part 01 hardware; Part 03 Triton; Part 04 CUDA | kernel comparison, fusion and tuning decisions | Part 03 / 04 projects | inference, performance, Part 05 |
| Post-Training Optimization | mainline | Part 00 training fundamentals; Part 02 SFT, preference, and alignment | data / alignment protocol, quality gates, online feedback | 62–65, 84–86 | Data Engineering, Agent, Part 05 |
| LLM Architecture Evolution | mainline | Transformer, Attention, and MoE mechanisms of Parts 00–02 | architecture map, audit cards, model-selection framework | 60, 61, 71, 77, 78 | inference, performance, Part 05 |
| Quantization and Compression | supporting | Part 01 numerics and scale; Part 02 quantization and deployment | artifact gate, quantization evidence chain | 67, 82, 83 | inference, Deployment and Heterogeneous Systems, Part 05 |
| Communication and Parallelism | supporting | Part 01 1C; Part 02 parallelism and communication projects | topology, communication / overlap evidence | 79–81 | performance, Deployment and Heterogeneous Systems, Part 05 |
| Data Engineering | supporting | Part 00 data entry points; Part 02 SFT / preference data | data lineage, versions, decontamination, and quality protocol | later data projects | post-training, inference RAG, performance |
| Deployment and Heterogeneous Systems | supporting | Part 01 1F; Part 02 72, 81–83; Part 04 system evidence | deployment contract, compatibility and model-selection framework | 72, 81–83 | Part 05 |
| Agent Infrastructure | domain | inference, post-training, data, and deployment assets | trajectory workload, sandbox, tools, and evaluation environment | later Agent projects | Part 05 |
| Multimodal and Vision Inference | domain | vision models, inference, deployment, and data assets | visual token workload, VLM environment and evaluation | later multimodal projects | Part 05 |

## Cross-Topic Shared Assets

| Asset | Canonical owner | Producer | Consumer | Reuse rule |
| --- | --- | --- | --- | --- |
| workload contract | Inference Optimization / Performance Optimization | 66, 68–70, 73–76 | quantization, deployment, Part 05 | cite the workload id; do not copy implicit configuration |
| quality gate | Post-Training Optimization / Data Engineering | 50, 51, 84–86 | quantization, parallelism, deployment, performance | cite the evaluation protocol, data version, and thresholds |
| artifact manifest | Quantization and Compression | 65, 82 | 67, 72, 83 | link records by `artifact_id`, revision, and gate |
| trace / profile | Performance Optimization | 74, Part 03 / 04 | operators, deployment, Part 05 | keep the raw path and environment; a summary cannot replace the trace |
| topology and communication evidence | Communication and Parallelism | 79, 80 | 81, performance, Part 05 | fix topology, workload, and communication metrics; split by training state, MoE, and serving |
| architecture audit card | LLM Architecture Evolution | 60, 61, 71, 77, 78 | inference, performance, Part 05 | reuse config and quality / cost records; do not copy conclusions |
| data version and lineage | Data Engineering | Data Engineering, 64, 50 | post-training, Agent, multimodal, model evaluation | train / eval isolation and decontamination must be traceable |
| kernel correctness and tuning record | Operator Optimization | Part 03, Part 04 | performance, inference, Part 05 | meet the input contract and correctness first, then compare performance |

## Topic Maintenance Status

| Topic | Route and main text | walkthrough / casebook | Result or artifact contract | Current priority gap |
| --- | --- | --- | --- | --- |
| Inference Optimization | Built | Built | `inference-benchmark/v1` | Deployment and I/O evidence close-out |
| Performance Optimization | Built | Built | training memory, profiling contract | Unified regression entry point |
| Operator Optimization | Built | Built | Kernel / system asset table initially built | Per-kernel audit of correctness—benchmark—profile |
| Post-Training Optimization | Built | Built | training contract exists; model evaluation to be built | Evaluation result assets for 84–86 |
| LLM Architecture Evolution | Route and mechanism pages established | Five projects connected | `architecture-evaluation/v1` established and connected | 60→78→71→77 produce partial evidence, 61 validates references and summarizes the audit |
| Quantization and Compression | Built | Built | `quantization-evidence/v1` | Deployment link keys for 67, 72, 83 |
| Communication and Parallelism | Built | Built | `distributed-benchmark/v1` established | Real multi-GPU adapter and unified re-measurement for model-internal parallelism projects |
| Data Engineering | Initial build | Initial build | To be built | Data projects, version, and lineage assets |
| Deployment and Heterogeneous Systems | Initial build | Initial build | Reuses inference / quantization contracts | Device compatibility and deployment contract |
| Agent Infrastructure | Initial build | Initial build | To be built | Trajectory, sandbox, and evaluation projects |
| Multimodal and Vision Inference | Initial build | Initial build | To be built | VLM workload, visual tokens, and deployment projects |

## Three-Topic Maturity Audit (2026-10-04)

This table audits Quantization and Compression, Communication and Parallelism, and LLM Architecture Evolution against the topic-construction SOP in the *Maintenance and Release Handbook*. The score only reflects how complete the current assets are, not the difficulty of the content: `1` means planned or placeholder, `2` means the mechanisms and the CPU path are usable, `3` means a structured GPU entry point or result contract has been established, `4` means the topic loop is basically complete, and `5` means real results under a fixed workload have been re-measured and can be continuously regression-tested.

| Topic | Topic maturity | Mechanism sections | Mechanism GPU experiments | Project sections | Project GPU experiments | Current judgment |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Quantization and Compression | 4/5 | 4.5/5 | 4/5 | 4/5 | 3/5 | The mechanism chain, execution stack, and `quantization-evidence/v1` are in place; most mechanism pages already have a GPU path driven by mature libraries, but the existing results are mainly environment preflight, and a unified re-measurement set for the current version has not yet formed |
| Communication and Parallelism | 4/5 | 4/5 | 4/5 | 3.5/5 | 2.5/5 | The sharding—collective—payload—overlap—scaling-efficiency chain is complete; apart from decision page 49, every core mechanism page already has a real multi-GPU entry point; the project adapters and formal multi-GPU results are not all connected yet |
| LLM Architecture Evolution | 4.5/5 | 4/5 | 3/5 | 4.5/5 | 3/5 | Task0–6, the four-layer coverage matrix, and `architecture-evaluation/v1` are established; 44, 45, `ARCH-MLA`, and `ARCH-HYBRID-MEMORY` already cover access scope, recurrent state, compact representation, and hybrid plans, while formal quality and cost evidence is still concentrated on the project pages |

### Mechanism Pages and GPU Coverage

| Topic | Mechanism page range | Existing GPU entry points | Parts that should not be rebuilt | Next necessary reinforcement |
| --- | --- | --- | --- | --- |
| Quantization and Compression | 25, 26, 40, 41, 52–54, `QUANT-MIXED-BIT`, `QUANT-QAT` | All except 52 have 5.x GPU units; uses torchao, Transformers, bitsandbytes, PEFT, or LLM Compressor | For 52, calibration-set isolation, error conventions, and the outlier protocol rest mainly on CPU / data evidence, so a GPU unit need not be forced in | Complete current-revision re-measurements of 25, 40, 41, 53, and 54 in the same environment, and connect the artifact, loader, kernel/backend hits, and fallback into one evidence chain |
| Communication and Parallelism | 27–29, 46–49, `PAR-CONTEXT`, `PAR-REPLICA` | 27–29, 46–48, `PAR-CONTEXT`, and `PAR-REPLICA` already have multi-GPU execution entry points | 49 is a combined decision page, and each kind of collective benchmark should not be duplicated there | Run the new entry points in the registered environment and uniformly record topology, world size, payload, collective, communication exposure time, and scaling efficiency |
| LLM Architecture Evolution | 00–08, 44, 45, `ARCH-MLA`, `ARCH-HYBRID-MEMORY` | 44 verifies the access mask; 45 verifies single-layer explicit history and fixed state; `ARCH-MLA` verifies representation and reconstruction; `ARCH-HYBRID-MEMORY` verifies the multi-layer hybrid plan | The kernel microbenchmarks of 01/02 belong to Operator Optimization; the multi-GPU dispatch of 06/07 is covered by 80; 08 is the configuration audit entry point | Run the new comparisons in the registered single-GPU environment; the quality—cost of the real checkpoint is still closed out by 71 and 77 |

### Project Pages and Real Evidence

| Topic | Stable project chain | Completed | Still incomplete |
| --- | --- | --- | --- |
| Quantization and Compression | `QUANT-ARTIFACT-GATE → INF-FLOAT-BASELINE → QUANT-INFERENCE-DEPLOY → QUANT-SERVING-PROFILE`; 65 is the cross entry point for low-bit training | 82, 67, and 83 are connected to `quantization-evidence/v1`, and the mechanism pages already clarify the framework roles | The quantized artifact, real backend profile, quality gates, and fallback results of the current revision have not been collected uniformly; historical preflight cannot be treated as a benchmark |
| Communication and Parallelism | `PAR-TRAINING-STATE → PAR-MODEL-INTERNAL → PAR-MOE-EXPERT → PAR-DISTRIBUTED-INFERENCE` | The four semantic IDs and `distributed-benchmark/v1` are registered; 79, 80, and 81 already have layered GPU units | `PAR-MODEL-INTERNAL` only has a configuration entry point; the real multi-GPU adapter, unified companion results, and cross-topology re-measurement are not complete |
| LLM Architecture Evolution | `ARCH-BLOCK-STABILITY → ARCH-ATTENTION-ACCESS → ARCH-MLA-KV → ARCH-LONG-SEQUENCE-MEMORY → ARCH-MODEL-AUDIT` | The four producers and the 61 audit are connected to `architecture-evaluation/v1`; paths, hashes, roles, and semantic IDs are verifiable | 60/71/77/78 still need to be collected under a fixed model, tokenizer, workload, and environment; 78 is still an SDPA mask rather than a dedicated sparse kernel, and 71 has the thinnest real MLA backend evidence |

This round of auditing only confirms “whether the code entry points and contracts exist” and does not count an unrun GPU cell as real evidence. The next round of collection should prioritize executing one shortest loop per topic rather than expanding GPU coverage across all pages at the same time.

## Maintenance Boundaries

- Do not add a separate `visual_assets.md` for each topic. Concept diagrams stay in `walkthrough`; historical visual asset pages serve only as migration or audit records.
- The topic tables record only dependencies and maturity; they do not repeat the code details of Parts 00–04, the project fields of Part 02, or the raw result directories.
- A new topic is first registered in this table with its “input assets, planned owned assets, project exits, and gaps”, and only then is a decision made on whether to build its main text or projects.
- Whenever the primary project ownership, artifact consumption relationships, or result contracts change, update this table and the [Part 02 Result Assets and Evidence Contract](./part02_result_assets.md) at the same time.
