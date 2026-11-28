# LLM Architecture Evolution Experiment Assets

This table registers the Profiles, workloads, result paths, and evidence status used by architecture mechanisms and projects. For environment creation see [Experiment Quickstart](./quickstart.md); for Profiles and isolation relationships see the [environment asset index](../../docs/gpu_environment_assets.md); actual dependencies and hardware are written to the result JSON; for the common project outer layer see [Part 02 Result Assets and Evidence Contract](../../docs/part02_result_assets.md).

## Environment Roles

| Environment ID | Direct entry | Evidence it can form |
|:---|:---|:---|
| `ARCH-CPU` | Step1–4 of 00–08, 44, 45, ARCH-MLA, and ARCH-HYBRID-MEMORY | Shape, state, access, capacity, and configuration audit mechanisms |
| `ARCH-CUDA-MECHANISM` | 44, 45, ARCH-MLA, ARCH-HYBRID-MEMORY | Single-GPU access patterns, state growth, KV representation, and hybrid layer plan evidence |
| Project-specified Transformers environment | 60, 71, 77, 78 | Quality–cost evidence for fixed model snapshots, tokenizers, inputs, and length ladders |
| Standalone inference serving backend | 71 or later deployment extensions | Real loading and execution evidence for supported architectures on backends such as vLLM / SGLang |
| Communication and parallelism environment | 80 | MoE expert capacity, dispatch / combine, All-to-All, and slowest-process evidence |

`ARCH-CUDA-MECHANISM` does not install inference serving, quantization, or multi-GPU orchestration dependencies. Mechanism pages verify local structure first, and project pages then fix a real model snapshot and execution stack; a cross-model observation must not be written up as a single-variable architectural causal conclusion.

The environment precheck passed on 2026-10-08 on an NVIDIA GeForce RTX 5070 Ti Laptop GPU: PyTorch 2.11.0+cu128, CUDA 12.8, 11.48 GiB of GPU memory, and native BF16 available; `pip check`, repository runtime imports, and Jupyter Kernel registration all succeeded. 44, 45, ARCH-MLA, and ARCH-HYBRID-MEMORY have each generated single-GPU mechanism results; these records do not replace real model quality, dedicated Kernel, or production backend verification.

## Validation Order

| Stage | Fixed items | What this stage answers only | Evidence it must not replace |
|:---|:---|:---|:---|
| CPU mechanism | Shapes, random seeds, candidate mechanisms | Whether data flow, state, access, and capacity invariants hold | Real GPU performance and model quality |
| Single-GPU mechanism GPU | Environment configuration, data types, shapes, and length ladders | How the target mechanism's state, peak memory, and local time change on the GPU | End-to-end quality of a real model snapshot |
| Architecture-specific project | Model snapshot, tokenizer, inputs, lengths, and candidates | Whether a single-variable structural candidate can form quality–cost evidence | Whether the inference serving backend supports production execution |
| Backend and multi-GPU validation | Artifacts, loaders, execution backends, hardware topology | Whether the target path is hit and whether communication and serving costs are acceptable | Speculative gains from paths that were not executed |
| Architecture audit | Stable references and hashes of the preceding results | Whether the declared, instantiated, and run evidence supports an adoption decision | Re-copying and executing the upstream mechanism code |

### Single-GPU Mechanism Execution Order

The four experiments reuse the same `ARCH-CUDA-MECHANISM` environment, but each step uses a new `RUN_LABEL` and a separate result file. If a step fails, keep the failure record and fix the environment or execution path first; do not skip it and continue aggregating an architecture conclusion.

| Order | Page and workload | Why verify it first | Conditions for proceeding to the next step |
|:---|:---|:---|:---|
| 0 | Profile installation and precheck | Rule out Python, PyTorch, CUDA, repository import, and Kernel selection problems first | `pip check` reports no conflicts; the Profile returns `status=ok`; the Notebook's `sys.executable` points at the target environment |
| 1 | [Part 02 · 44](../../02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb) · `arch-window-sdpa-v1` | Use the smallest paired SDPA matrix to confirm CUDA timing, peak memory, and the explicit mask path | Both dense and window results are finite; record actual execution limits and do not equate an explicit mask with a dedicated sparse Kernel |
| 2 | [Part 02 · 45](../../02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb) · `arch-linear-recurrence-v1` | Confirm on a single layer that explicit history grows with length while recurrent state stays fixed | All three length tiers produce records of state bytes, per-step time, and peak memory |
| 3 | [Part 02 · ARCH-MLA](../../02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.ipynb) · `arch-mla-representation-v2` | Reuse the state ledger from the previous step, then compare MHA, GQA, latent-state reconstruction, and the absorbed proxy path | `enable_gqa` is available; all four path types use the same length and the same dtype; the absorbed proxy also requires checking semantic consistency with the reconstruction path |
| 4 | [Part 02 · ARCH-HYBRID-MEMORY](../../02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.ipynb) · `arch-hybrid-memory-growth-v1` | Combine attention history, recurrent state, and the hybrid layer plan last, to avoid interpreting combined results directly before the individual mechanisms are verified | Full attention, recurrence, and hybrid candidates all complete the length ladder; only local state and time evidence is formed |

The default configuration is designed for a single GPU with 8 GB or more; whether it suits the current GPU still depends on the Profile precheck and the actual peak memory. First validation uses the default shapes and does not expand sequence length, batch, or attention head count first.

## Model and Workload Roles

| Role | How it is fixed | Usage rules |
|:---|:---|:---|
| Synthetic mechanism inputs | Fixed shapes, length ladders, dtype, random seeds, and candidate sets | Used for local structural invariants and state cost; produces no model quality conclusion |
| Transformers semantic baseline | Fixed model / tokenizer version, input tokens, and generation parameters | Verify configuration, model semantics, and output; create a new result after switching models |
| Architecture-specific model snapshot | A real model that the project page registers as supporting the target structure | MLA, SSM, sparse attention, and similar mechanisms must not be forcibly compared with mismatched model snapshots |
| Inference serving backend candidate | Fixed same model, inputs, hardware, and output constraints | If the capability check fails, record the failure; do not fall back silently |

## Mechanism Experiment Registry

| Experiment ID / page | Fixed comparison | Main metrics | Current status |
|:---|:---|:---|:---|
| `ARCH-ATTENTION-ACCESS-MECHANISM` / 44 | Dense access → windowed access | Visible connections, actual SDPA path, explicit mask, memory, latency | On 2026-10-08, four length tiers were validated: `benchmarks/results/44_sparse_attention/gpu_sdpa_window_rtx5070ti_window_ladder_v2.json`, with the two-tier v1 retained; the access constraint holds, but the explicit mask and the extra peak grow quickly with length, so the decision is `investigate_mask_backend`; a dedicated sparse compute kernel is still to be verified by later projects |
| `ARCH-RECURRENT-STATE-MECHANISM` / 45 | Explicit history → fixed recurrent state | State bytes, growth with length, per-step update time | On 2026-10-08, independent candidate allocation was validated: `benchmarks/results/45_linear_recurrent_state_rtx5070ti_recurrent_v2.json`; the fixed state is 0.0625 MiB, and state, time, and peak stay stable as length grows, so the decision is `accept_fixed_state_growth_mechanism`; v1 retains only preliminary records of state and timing, and its peak does not enter the conclusion because of candidate co-residency |
| `ARCH-MLA-REPRESENTATION-MECHANISM` / ARCH-MLA | MHA / GQA → latent-state reconstruction / absorbed proxy | Bytes per token, materialized K/V bytes, semantic consistency, peak memory, execution time | `rtx5070ti_mla_v2` validates latent-state compression and reconstruction cost; `rtx5070ti_mla_v3` validates that the absorbed proxy does not materialize K/V, with a cosine of about 0.99999, and at length 8192 its peak is about 30.5% lower than reconstruction, but the generic operator path is not accelerated; results are in `benchmarks/results/arch_mla_representation_*.json`, and the real model snapshot and execution backend are validated by 71 |
| `ARCH-HYBRID-MEMORY-MECHANISM` / ARCH-HYBRID-MEMORY | Full attention / recurrence / hybrid layer plan | State growth, layer plan, peak memory, per-step time | Verified on an RTX 5070 Ti: the recurrent state of four layers is fixed at 0.25 MiB; the hybrid candidate with one attention layer has about 16.19 MiB of state at length 8192, versus 64 MiB for full attention; the decision is `accept_hybrid_state_growth_mechanism`, and real quality and dedicated compute kernel evidence are validated by 77 |

The composition order of a single Transformer block in 05 and the routing and load feedback in 06/07 are first verified by CPU mechanism tests; multi-layer Transformer block stability goes to 60, and multi-GPU token dispatch goes to 80. The compute kernel performance of 01/02 belongs to operator optimization, and the real long-context quality of 03 goes to 78/77.

## Project Interfaces

| Stable project ID | Input mechanism assets | Evidence the project adds | Current responsibility |
|:---|:---|:---|:---|
| `ARCH-BLOCK-STABILITY` / 60 | 01, 02, 05, 08 | Model snapshot matching, training stability, and quality–cost | Receives local mechanism results and adds multi-layer stability evidence |
| `ARCH-ATTENTION-ACCESS` / 78 | 03, 44 | Long-range coverage, real quality, and execution backend capability | Receives access pattern results; a dedicated sparse compute kernel is not yet integrated |
| `ARCH-MLA-KV` / 71 | 04, ARCH-MLA | Real MLA model snapshot, KV capacity, reconstruction, and execution backend | Receives MLA representation results; real execution backend evidence is still missing |
| `ARCH-LONG-SEQUENCE-MEMORY` / 77 | 45, ARCH-HYBRID-MEMORY | Quality, state, and cost over the length ladder | Local evidence producer; by default belongs to cross-model observation |
| `ARCH-MODEL-AUDIT` / 61 | Stable references and hashes of the preceding projects | Configuration differences, evidence level, and overall judgment | Aggregation exit; does not re-execute local benchmarks |
| `PAR-MOE-EXPERT` / 80 | 06, 07 | Expert capacity, capacity overflow, dispatch, and communication | Primary owner of communication and parallelism; the architecture audit cites its results |

60, 71, 77, and 78 write producer records with `architecture-evaluation/v1`; 61 only consumes registered semantic IDs, result paths, and SHA-256 hashes and does not read the internal variables of upstream Notebooks. Controlled GPU comparisons, cross-model observations, and matched quality benchmarks are registered as `controlled_gpu_benchmark`, `observational_gpu_benchmark`, and `matched_quality_benchmark` respectively; when quality or backend evidence is missing, the status stays `tune`, and it must not enter `accept` merely because the code ran successfully.

## Artifact and Execution Backend Admission

| Check item | Must record | Handling when it does not pass |
|:---|:---|:---|
| Model artifact | Model / tokenizer version, configuration source, weight format, and license | Do not enter real model comparison |
| Loader | Loader and version, remote code switch, load logs | Record a capability failure; do not keep the original conclusion after switching models |
| Execution backend | Actual backend and version, such as Transformers / vLLM / SGLang | Do not write semantic baseline results as inference serving performance |
| Target path | Run evidence for the attention, sparse, SSM, MoE, or fallback path | Register fallback results separately; do not claim the candidate mechanism was executed |
| Result artifact | JSON path, schema, run label, raw logs, and hashes | Do not enter the Part 02 · 61 aggregation audit |

## Common Result Fields

| Field group | Must record |
|:---|:---|
| Identity | `semantic_id`, `workload_id`, `run_label`, page, and candidate |
| Model semantics | Model / tokenizer version, configuration source, inputs, and length ladder |
| Environment | Profile ID, Python, PyTorch, CUDA, GPU, dtype, and execution stack |
| Correctness or quality | Shape/state invariants, numerical error, task quality, or an explicit not-measured status |
| Resources and performance | State bytes, peak memory, latency/throughput, and their statistical basis |
| Path evidence | Actual attention / state / execution backend path, capability checks, and fallback records |
| Conclusion | `failure`, `evidence_level`, decision, and next step |
