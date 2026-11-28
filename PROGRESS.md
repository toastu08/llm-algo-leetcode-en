# PROGRESS.md — English Translation Progress

> **Last updated:** 2026-11-29  
> **Overall:** 472 / 472 source files translated (100%)  
> **Current focus:** M10 — Ancillary docs — **complete (5/5)**. M11 — Regeneration and final QA — **complete**. The English edition is ready for study.

This file is the single source of truth for translation status. Update it
after every file and every batch. Do not delete completed rows.

## Status legend

| Marker | Meaning |
| --- | --- |
| `[ ]` | Not started |
| `[~]` | In progress (optional; use for a long batch) |
| `[x]` | Translated and self-checked |
| `[x] · reviewed` | Translated and reviewed by a second agent |
| `[!]` | Blocked (append `· blocked: reason`) |
| `[-]` | N/A or derived (do not translate) |

## Dashboard

| ID | Milestone | Files | Translated | Reviewed | Blocked | Not started | % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | Bootstrap and dry run | 0 | 0 | 0 | 0 | 0 | ✅ |
| M1 | Part 00 — Prerequisites | 26 | 26 | 0 | 0 | 0 | 100% |
| M2 | Part 01 — Hardware, Math, and Systems | 41 | 41 | 0 | 0 | 0 | 100% |
| M3 | Part 02 — PyTorch Algorithms | 136 | 136 | 0 | 0 | 0 | 100% |
| M4 | Part 03 — Triton Kernels | 26 | 26 | 0 | 0 | 0 | 100% |
| M5 | Part 04 — CUDA and System Optimization | 25 | 25 | 0 | 0 | 0 | 100% |
| M6 | Part 05 — Integrated Projects and Decisions | 13 | 13 | 0 | 0 | 0 | 100% |
| M7 | Topic discussions | 180 | 180 | 0 | 0 | 0 | 100% |
| M8 | Team study | 6 | 6 | 0 | 0 | 0 | 100% |
| M9 | Docs-only pages | 14 | 14 | 0 | 0 | 0 | 100% |
| M10 | Ancillary development and environment docs (optional) | 5 | 5 | 0 | 0 | 0 | 100% |
| M11 | Regeneration and final QA | 0 | 0 | 0 | 0 | 0 | ✅ |
| **Total** | | **472** | **472** | **0** | **0** | **0** | **100%** |

Update the counts as you go. A file counts as “Translated” only when it
meets the definition of done in `AGENTS.md` §13. “Reviewed” means a second
agent checked it and confirmed the same criteria.

## Current focus

**M4 — Part 03 — is complete (26/26).** **M5 — Part 04 — is complete (25/25).** **M6 — Part 05 — is complete (13/13).** **M7 — Topic discussions — is complete (180/180).** **M8 — Team study — is complete (6/6).** **M9 — Docs-only pages — is complete (14/14).** **M10 — Ancillary docs — is complete (5/5).**

M11 is complete:

- Full docs rebuild run (`convert_notebook.py` no-arg: 218 notebooks + 36 Markdown pages; removed 13 stale `docs/02_PyTorch_Algorithms/` pages with no source counterpart).
- Navigation sync run, including `topic_discussion` and `team_study`; the five topic mirrors that the no-arg sync regressed were re-synced with `--topic <name> --prune`. Part 05 sub-page mirrors produced once.
- `check_source_docs_mirror.py` passes; `check_chapter_links.py` passes for both `docs` and `source` scopes.
- Residual-CJK scan: 0 CJK in code comments/docstrings and 0 in prose-page code fences. The only non-H1 prose CJK is the intentionally preserved `docs/terminology.md` Chinese canonical-term column, the topic `glossary.md` Chinese primary-term columns, and `team_study/part2_l1_202606/intro.md` community handles/squad names.
- `check_docs_links.py` reports 76 broken local targets; every one traces to the same target string in the pre-translation HEAD source and is a pre-existing missing asset/link (see “Content issues”), not a translation defect.
- CPU-safe unit tests: 76 run, 8 skipped (“requires the CPU PyTorch foundation environment”), 3 failures all in `tools/tests/test_performance_analysis_docs.py`, which hard-codes Chinese headings — the same known false-positive class as §12.5.
- Spot review by second agents: one sample file per milestone M1–M10 — M1 `00_Prerequisites/05_PyTorch_Tensor_Fundamentals.ipynb`, M2 `1B.md`, M3 `09_Activation_and_Loss_Backward.ipynb`, M4 `11_Triton_Flash_Attention.ipynb`, M5 `19_TCO_and_Hardware_Selection.ipynb`, M6 `01_Inference_Service/index.md`, M7 `inference_optimization/05_serving_scheduling_and_pd.md`, M8 `team_study/part2_l1_202606/group_topic_1.md`, M9 `docs/guide.md`, M10 `tools/README.md`. All were PASS or PASS WITH NOTES: no untranslated prose, dropped/added sentences, structural drift, code-logic change, or CJK in comments/docstrings; the sampled notebook code cells are AST-equal to the pre-translation baseline.

No remaining translation work is known. Note that `README.md` / `docs/index.md` remain Chinese by decision (§3.2), and the SVGs under `docs/public/` keep Chinese diagram labels (accepted, §8.4).

### M0 dry-run notes

- The numbered notebook H1 was left untouched, as required by `verify.py`.
- Display metadata labels (`Difficulty`, `Environment`, `Tags`, `Audience`,
  `Keywords`) and display tag values were translated; cell metadata and tags
  were not touched.
- Code docstrings were translated; print/assert string literals were left in
  Chinese per the comments+docstrings-only policy.
- Markdown headings, link targets, image paths, table rows, and cell structure
  were preserved.
- `intro.md` contains no remaining Chinese; the notebook's only Markdown CJK is
  the required H1 subtitle.
- A dry-run docs conversion in a temp directory confirmed that the generator
  keeps the H1, rewrites notebook links to `.md`, and emits the accepted
  Chinese cloud-run banner.

## Per-file checklists

Mark a file `[x]` only after translating, self-checking, and updating the
notes. Append `· reviewed`, `· blocked: reason`, or a short note as needed.

### M1 — Part 00 — Prerequisites (26 files, 24,903 CJK)

#### 00-P — Prose and navigation (6 files, 2,705 CJK)

- [x] `00_Prerequisites/intro.md`
- [x] `00_Prerequisites/0A.md`
- [x] `00_Prerequisites/0B.md`
- [x] `00_Prerequisites/0C.md`
- [x] `00_Prerequisites/0D.md`
- [x] `00_Prerequisites/0E.md`

#### 00-1 — Notebooks 01–10 (10 files, 8,690 CJK)

- [x] `00_Prerequisites/01_Python_Essentials_for_LLM.ipynb`
- [x] `00_Prerequisites/02_NumPy_and_Einsum.ipynb`
- [x] `00_Prerequisites/03_Python_OOP_and_Utility_Patterns.ipynb`
- [x] `00_Prerequisites/04_Python_Config_and_Data_Entry.ipynb`
- [x] `00_Prerequisites/05_PyTorch_Tensor_Fundamentals.ipynb`
- [x] `00_Prerequisites/06_PyTorch_Tensor_Layout_and_Indexing.ipynb`
- [x] `00_Prerequisites/07_PyTorch_Autograd_and_Backward.ipynb`
- [x] `00_Prerequisites/08_PyTorch_Grad_Hygiene_and_No_Grad.ipynb`
- [x] `00_Prerequisites/09_PyTorch_nn_Module_Basics.ipynb`
- [x] `00_Prerequisites/10_PyTorch_State_dict_and_Persistence.ipynb`

#### 00-2 — Notebooks 11–20 (10 files, 13,508 CJK)

- [x] `00_Prerequisites/11_PyTorch_Optimizers_and_Loss.ipynb`
- [x] `00_Prerequisites/12_PyTorch_Minimal_Training_Interface.ipynb`
- [x] `00_Prerequisites/13_Transformer_Block_Dataflow_and_Residual_Stream.ipynb`
- [x] `00_Prerequisites/14_Activation_Functions.ipynb`
- [x] `00_Prerequisites/15_Normalization_Techniques.ipynb`
- [x] `00_Prerequisites/16_Attention_Mechanism_Intro.ipynb`
- [x] `00_Prerequisites/17_PyTorch_Profiling_Basics.ipynb`
- [x] `00_Prerequisites/18_Memory_Profiling_and_Optimization.ipynb`
- [x] `00_Prerequisites/19_Debugging_and_Anomaly_Localization.ipynb`
- [x] `00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.ipynb`

### M2 — Part 01 — Hardware, Math, and Systems (41 files, 55,676 CJK)

#### 01-P — Prose and navigation (7 files, 4,438 CJK)

- [x] `01_Hardware_Math_and_Systems/intro.md`
- [x] `01_Hardware_Math_and_Systems/1A.md`
- [x] `01_Hardware_Math_and_Systems/1B.md`
- [x] `01_Hardware_Math_and_Systems/1C.md`
- [x] `01_Hardware_Math_and_Systems/1D.md`
- [x] `01_Hardware_Math_and_Systems/1E.md`
- [x] `01_Hardware_Math_and_Systems/1F.md`

#### 01-A — Groups 1A + 1B (13 files, 23,921 CJK)

- [x] `01_Hardware_Math_and_Systems/01_Data_Types_and_Precision.ipynb`
- [x] `01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.ipynb`
- [x] `01_Hardware_Math_and_Systems/21_Quantization_Theory_and_INT4_INT8.ipynb`
- [x] `01_Hardware_Math_and_Systems/22_MoE_Parameter_and_Compute.ipynb`
- [x] `01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb`
- [x] `01_Hardware_Math_and_Systems/04_Attention_Memory_Optimization.ipynb`
- [x] `01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.ipynb`
- [x] `01_Hardware_Math_and_Systems/12_TensorCore_and_Mixed_Precision.ipynb`
- [x] `01_Hardware_Math_and_Systems/13_Profiling_and_Bottleneck_Analysis.ipynb`
- [x] `01_Hardware_Math_and_Systems/14_FlashAttention_Memory_Model.ipynb`
- [x] `01_Hardware_Math_and_Systems/23_TensorCore_Deep_Dive.ipynb`
- [x] `01_Hardware_Math_and_Systems/24_SRAM_Optimization_Techniques.ipynb`
- [x] `01_Hardware_Math_and_Systems/25_Sparse_Computation_and_Sparse_Attention.ipynb`

#### 01-B — Groups 1C + 1D (13 files, 17,056 CJK)

- [x] `01_Hardware_Math_and_Systems/05_Communication_Topologies.ipynb`
- [x] `01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.ipynb`
- [x] `01_Hardware_Math_and_Systems/06_VRAM_Calculation_and_ZeRO.ipynb`
- [x] `01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.ipynb`
- [x] `01_Hardware_Math_and_Systems/27_Communication_Scheduling_Optimization.ipynb`
- [x] `01_Hardware_Math_and_Systems/28_Fault_Tolerance_and_Checkpointing.ipynb`
- [x] `01_Hardware_Math_and_Systems/07_CPU_GPU_Heterogeneous_Scheduling.ipynb`
- [x] `01_Hardware_Math_and_Systems/08_Programming_Models_CUDA_Triton.ipynb`
- [x] `01_Hardware_Math_and_Systems/15_CUDA_Execution_Model.ipynb`
- [x] `01_Hardware_Math_and_Systems/16_Warp_Block_SharedMemory_Basics.ipynb`
- [x] `01_Hardware_Math_and_Systems/18_Triton_Block_Model.ipynb`
- [x] `01_Hardware_Math_and_Systems/17_CUDA_Stream_and_Asynchrony.ipynb`
- [x] `01_Hardware_Math_and_Systems/29_CUDA_Stream_Advanced_Scheduling.ipynb`

#### 01-C — Groups 1E + 1F (8 files, 10,261 CJK)

- [x] `01_Hardware_Math_and_Systems/09_AI_Compilers_and_Graph_Optimization.ipynb`
- [x] `01_Hardware_Math_and_Systems/32_TVM_MLIR_Deep_Practice.ipynb`
- [x] `01_Hardware_Math_and_Systems/19_Operator_Fusion_Introduction.ipynb`
- [x] `01_Hardware_Math_and_Systems/30_Dynamic_Shape_Handling.ipynb`
- [x] `01_Hardware_Math_and_Systems/10_Domestic_AI_Chips_Overview.ipynb`
- [x] `01_Hardware_Math_and_Systems/34_Heterogeneous_Accelerators_and_Runtime_Constraints.ipynb`
- [x] `01_Hardware_Math_and_Systems/31_GPU_Virtualization_and_MIG.ipynb`
- [x] `01_Hardware_Math_and_Systems/33_TCO_and_Cost_Model.ipynb`

### M3 — Part 02 — PyTorch Algorithms (136 files, 413,874 CJK)

#### 02-P — Prose and navigation (11 files, 9,760 CJK)

- [x] `02_PyTorch_Algorithms/intro.md`
- [x] `02_PyTorch_Algorithms/2_1.md`
- [x] `02_PyTorch_Algorithms/2_2.md`
- [x] `02_PyTorch_Algorithms/2_3.md`
- [x] `02_PyTorch_Algorithms/2_4.md`
- [x] `02_PyTorch_Algorithms/2_5.md`
- [x] `02_PyTorch_Algorithms/2_6.md`
- [x] `02_PyTorch_Algorithms/2_7.md`
- [x] `02_PyTorch_Algorithms/2_8.md`
- [x] `02_PyTorch_Algorithms/2_9.md`
- [x] `02_PyTorch_Algorithms/2_10.md`

#### 02-1 — Notebooks 00–14 (15 files, 37,146 CJK)

- [x] `02_PyTorch_Algorithms/00_PyTorch_Warmup.ipynb`
- [x] `02_PyTorch_Algorithms/01_RMSNorm_Tutorial.ipynb`
- [x] `02_PyTorch_Algorithms/02_SwiGLU_Activation.ipynb`
- [x] `02_PyTorch_Algorithms/03_RoPE_Tutorial.ipynb`
- [x] `02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb`
- [x] `02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb`
- [x] `02_PyTorch_Algorithms/06_MoE_Router.ipynb`
- [x] `02_PyTorch_Algorithms/07_MoE_Load_Balancing_Loss.ipynb`
- [x] `02_PyTorch_Algorithms/08_Architecture_Tricks.ipynb`
- [x] `02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.ipynb`
- [x] `02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.ipynb`
- [x] `02_PyTorch_Algorithms/11_Gradient_Accumulation.ipynb`
- [x] `02_PyTorch_Algorithms/12_Optimizer_Updates_and_Learning_Rate_Scheduling.ipynb`
- [x] `02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb`
- [x] `02_PyTorch_Algorithms/14_LoRA_Tutorial.ipynb`

#### 02-2 — Notebooks 15–25 (11 files, 39,978 CJK)

- [x] `02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.ipynb`
- [x] `02_PyTorch_Algorithms/16_RLHF_PPO_Memory.ipynb`
- [x] `02_PyTorch_Algorithms/17_DPO_Loss_Tutorial.ipynb`
- [x] `02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.ipynb`
- [x] `02_PyTorch_Algorithms/19_Activation_Checkpointing.ipynb`
- [x] `02_PyTorch_Algorithms/20_FlashAttention_Sim.ipynb`
- [x] `02_PyTorch_Algorithms/21_Decoding_Strategies.ipynb`
- [x] `02_PyTorch_Algorithms/22_vLLM_PagedAttention.ipynb`
- [x] `02_PyTorch_Algorithms/23_Speculative_Decoding.ipynb`
- [x] `02_PyTorch_Algorithms/24_Prefix_Cache_Matching_and_Reuse.ipynb`
- [x] `02_PyTorch_Algorithms/25_Quantization_W8A16.ipynb`

#### 02-3 — Notebooks 26–36 (11 files, 39,405 CJK)

- [x] `02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization.ipynb`
- [x] `02_PyTorch_Algorithms/27_ZeRO_Optimizer_Sim.ipynb`
- [x] `02_PyTorch_Algorithms/28_Pipeline_Parallelism_MicroBatch.ipynb`
- [x] `02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim.ipynb`
- [x] `02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning.ipynb`
- [x] `02_PyTorch_Algorithms/31_LoRA_Variants_Theory.ipynb`
- [x] `02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb`
- [x] `02_PyTorch_Algorithms/33_Fine_Tuning_Readiness.ipynb`
- [x] `02_PyTorch_Algorithms/34_SGLang_RadixAttention.ipynb`
- [x] `02_PyTorch_Algorithms/35_Multi_Token_Decoding.ipynb`
- [x] `02_PyTorch_Algorithms/36_Decode_Scheduling.ipynb`

#### 02-4 — Notebooks 37–48 (12 files, 40,835 CJK)

- [x] `02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control.ipynb`
- [x] `02_PyTorch_Algorithms/38_Prefill_Decode_Scheduling.ipynb`
- [x] `02_PyTorch_Algorithms/39_Hetero_PD_and_Serving_Tiers.ipynb`
- [x] `02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization.ipynb`
- [x] `02_PyTorch_Algorithms/41_FP8_Runtime_Low_Precision_Paths.ipynb`
- [x] `02_PyTorch_Algorithms/42_Activation_Offload.ipynb`
- [x] `02_PyTorch_Algorithms/43_Unified_Training_Memory_Ledger.ipynb`
- [x] `02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb`
- [x] `02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb`
- [x] `02_PyTorch_Algorithms/46_MoE_Expert_Parallel.ipynb`
- [x] `02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb`
- [x] `02_PyTorch_Algorithms/48_Communication_Hotspots_and_Mitigation.ipynb`

#### 02-5 — Notebooks 49–62 (14 files, 39,173 CJK)

- [x] `02_PyTorch_Algorithms/49_Parallelism_Strategy_Selection.ipynb`
- [x] `02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb`
- [x] `02_PyTorch_Algorithms/51_Online_DPO.ipynb`
- [x] `02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error.ipynb`
- [x] `02_PyTorch_Algorithms/53_Activation_Quantization_and_SmoothQuant.ipynb`
- [x] `02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb`
- [x] `02_PyTorch_Algorithms/55_Training_Update_Dynamics.ipynb`
- [x] `02_PyTorch_Algorithms/56_Continual_Pretraining_and_Retention.ipynb`
- [x] `02_PyTorch_Algorithms/57_Reserved_57.ipynb`
- [x] `02_PyTorch_Algorithms/58_Reserved_58.ipynb`
- [x] `02_PyTorch_Algorithms/59_Reserved_59.ipynb`
- [x] `02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/61_Model_Architecture_Exploration.ipynb`
- [x] `02_PyTorch_Algorithms/62_Instruction_Fine_Tuning_Project.ipynb`

#### 02-6 — Notebooks 63–72 (10 files, 41,526 CJK)

- [x] `02_PyTorch_Algorithms/63_LoRA_Variants_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.ipynb`
- [x] `02_PyTorch_Algorithms/65_QLoRA_Selection_Project.ipynb`
- [x] `02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb`
- [x] `02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.ipynb`
- [x] `02_PyTorch_Algorithms/68_Speculative_Decoding_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/69_Prefix_Caching_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/70_Serving_Scheduler_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb`

#### 02-7 — Notebooks 73–86 (14 files, 41,537 CJK)

- [x] `02_PyTorch_Algorithms/73_Training_Performance_Analysis.ipynb`
- [x] `02_PyTorch_Algorithms/74_Profiling_Driven_End_to_End_Optimization.ipynb`
- [x] `02_PyTorch_Algorithms/75_Optimizer_Execution_Path_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/78_Attention_Access_Pattern_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb`
- [x] `02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb`
- [x] `02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/84_DPO_Preference_Project.ipynb`
- [x] `02_PyTorch_Algorithms/85_GRPO_Groupwise_Alignment_Project.ipynb`
- [x] `02_PyTorch_Algorithms/86_DPO_Online_Benchmark.ipynb`

#### 02-8 — Reserved tail + ARCH/DISTILL/INF-A…P (14 files, 40,476 CJK)

- [x] `02_PyTorch_Algorithms/87_Reserved_87.ipynb`
- [x] `02_PyTorch_Algorithms/88_Distilled_Student_Delivery_Project.ipynb`
- [x] `02_PyTorch_Algorithms/89_Reserved_89.ipynb`
- [x] `02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.ipynb`
- [x] `02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.ipynb`
- [x] `02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.ipynb`
- [x] `02_PyTorch_Algorithms/INF-AFD_Attention_FFN_Disaggregation.ipynb`
- [x] `02_PyTorch_Algorithms/INF-CONTINUOUS-BATCHING_Continuous_Batching.ipynb`
- [x] `02_PyTorch_Algorithms/INF-EAGLE_Feature_Drafter_and_Candidate_Tree.ipynb`
- [x] `02_PyTorch_Algorithms/INF-EXECUTION-DISPATCH_Inference_Fusion_and_Backend_Dispatch.ipynb`
- [x] `02_PyTorch_Algorithms/INF-ITERATION-BUDGET_Serving_Iteration_Cost_and_Batch_Bounds.ipynb`
- [x] `02_PyTorch_Algorithms/INF-MOE-EXECUTION_MoE_Inference_Dispatch_and_Expert_Execution.ipynb`
- [x] `02_PyTorch_Algorithms/INF-PARALLEL-DRAFTING_DFlash_and_DSpark.ipynb`
- [x] `02_PyTorch_Algorithms/INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.ipynb`

#### 02-9 — INF-R…S + PAR + PERF-C…R + QUANT-QAT + TRAIN-MIXED (14 files, 44,997 CJK)

- [x] `02_PyTorch_Algorithms/INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.ipynb`
- [x] `02_PyTorch_Algorithms/INF-SERVING-OVERLAP_Serving_Overlap_and_State_Handoff.ipynb`
- [x] `02_PyTorch_Algorithms/PAR-CONTEXT_Context_and_Sequence_Parallelism.ipynb`
- [x] `02_PyTorch_Algorithms/PAR-MODEL-INTERNAL_Model_Internal_Parallel_Benchmark.ipynb`
- [x] `02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.ipynb`
- [x] `02_PyTorch_Algorithms/PERF-CANDIDATE_Constraint_to_Candidate_and_Cost_Transfer.ipynb`
- [x] `02_PyTorch_Algorithms/PERF-COMPOSITION_Strategy_Interaction_and_Bottleneck_Shift.ipynb`
- [x] `02_PyTorch_Algorithms/PERF-INPUT_Training_Input_Pipeline_Performance.ipynb`
- [x] `02_PyTorch_Algorithms/PERF-IO_Artifact_State_and_Output_IO_Critical_Path.ipynb`
- [x] `02_PyTorch_Algorithms/PERF-MEMORY-TIMELINE_Memory_Residency_and_Peak_Overlap.ipynb`
- [x] `02_PyTorch_Algorithms/PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.ipynb`
- [x] `02_PyTorch_Algorithms/PERF-ROOFLINE_Arithmetic_Intensity_and_Resource_Ceiling.ipynb`
- [x] `02_PyTorch_Algorithms/QUANT-QAT_Quantization_Aware_Training.ipynb`
- [x] `02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.ipynb`

#### 02-10 — PERF-TRACE + PT-* + QUANT-MIXED-BIT (10 files, 39,041 CJK)

- [x] `02_PyTorch_Algorithms/PERF-TRACE_Trace_Dependencies_and_Critical_Path.ipynb`
- [x] `02_PyTorch_Algorithms/PT-AGENTIC-RL_Environment_Trajectory_and_Credit_Assignment.ipynb`
- [x] `02_PyTorch_Algorithms/PT-KTO_Binary_Feedback_Alignment.ipynb`
- [x] `02_PyTorch_Algorithms/PT-REWARD-MODEL_Reward_Model_Training_and_Calibration.ipynb`
- [x] `02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.ipynb`
- [x] `02_PyTorch_Algorithms/PT-RL-SYSTEM_Rollout_Training_and_Reward_System.ipynb`
- [x] `02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.ipynb`
- [x] `02_PyTorch_Algorithms/PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.ipynb`
- [x] `02_PyTorch_Algorithms/PT-SYNTHETIC-DATA_Instruction_Generation_and_Verifier_Admission.ipynb`
- [x] `02_PyTorch_Algorithms/QUANT-MIXED-BIT_Mixed_Bit_Allocation.ipynb`

### M4 — Part 03 — Triton Kernels (26 files, 53,581 CJK)

#### 03-P — Prose and navigation (6 files, 3,180 CJK)

- [x] `03_Triton_Kernels/intro.md`
- [x] `03_Triton_Kernels/3_1.md`
- [x] `03_Triton_Kernels/3_2.md`
- [x] `03_Triton_Kernels/3_3.md`
- [x] `03_Triton_Kernels/3_4.md`
- [x] `03_Triton_Kernels/3_5.md`

#### 03-1 — Notebooks 01–10 (10 files, 24,331 CJK)

- [x] `03_Triton_Kernels/01_Triton_Vector_Addition.ipynb`
- [x] `03_Triton_Kernels/02_Triton_Layouts_and_Memory_Access.ipynb`
- [x] `03_Triton_Kernels/03_Triton_Fused_SwiGLU.ipynb`
- [x] `03_Triton_Kernels/04_Triton_Fused_RMSNorm.ipynb`
- [x] `03_Triton_Kernels/05_Triton_GEMM_Tutorial.ipynb`
- [x] `03_Triton_Kernels/06_Triton_Persistent_GEMM_and_Tile_Scheduling.ipynb`
- [x] `03_Triton_Kernels/07_Triton_Fused_Softmax.ipynb`
- [x] `03_Triton_Kernels/08_Triton_Softmax_Backward.ipynb`
- [x] `03_Triton_Kernels/09_Triton_Autotune_and_Profiling.ipynb`
- [x] `03_Triton_Kernels/10_Triton_Fused_RoPE.ipynb`

#### 03-2 — Notebooks 11–20 (10 files, 26,070 CJK)

- [x] `03_Triton_Kernels/11_Triton_Flash_Attention.ipynb`
- [x] `03_Triton_Kernels/12_Triton_Variable_Length_GQA.ipynb`
- [x] `03_Triton_Kernels/13_Triton_PagedAttention.ipynb`
- [x] `03_Triton_Kernels/14_Triton_Quantization.ipynb`
- [x] `03_Triton_Kernels/15_Triton_Multi_LoRA.ipynb`
- [x] `03_Triton_Kernels/16_Triton_KV_Cache_Quantized_Decode.ipynb`
- [x] `03_Triton_Kernels/17_Triton_Memory_Model_and_Debug.ipynb`
- [x] `03_Triton_Kernels/18_Triton_Compilation_Artifacts_and_Execution.ipynb`
- [x] `03_Triton_Kernels/19_Triton_PyTorch_Op_Integration.ipynb`
- [x] `03_Triton_Kernels/20_Triton_Llama3_Block_Project.ipynb`

### M5 — Part 04 — CUDA and System Optimization (25 files, 51,401 CJK)

#### 04-P — Prose and navigation (6 files, 4,701 CJK)

- [x] `04_CUDA_and_System_Optimization/intro.md`
- [x] `04_CUDA_and_System_Optimization/4_1.md`
- [x] `04_CUDA_and_System_Optimization/4_2.md`
- [x] `04_CUDA_and_System_Optimization/4_3.md`
- [x] `04_CUDA_and_System_Optimization/4_4.md`
- [x] `04_CUDA_and_System_Optimization/4_5.md`

#### 04-1 — Notebooks 01–10 (10 files, 22,890 CJK)

- [x] `04_CUDA_and_System_Optimization/01_CUDA_Custom_Kernel_Intro.ipynb`
- [x] `04_CUDA_and_System_Optimization/02_CUDA_Global_Memory_Coalescing.ipynb`
- [x] `04_CUDA_and_System_Optimization/03_Warp_Level_Primitives.ipynb`
- [x] `04_CUDA_and_System_Optimization/04_Bank_Conflict_Deep_Dive.ipynb`
- [x] `04_CUDA_and_System_Optimization/05_CUDA_Block_Resources_and_Residency.ipynb`
- [x] `04_CUDA_and_System_Optimization/06_CUDA_Shared_Memory_Optimization.ipynb`
- [x] `04_CUDA_and_System_Optimization/07_Tensor_Core_MMA_Programming.ipynb`
- [x] `04_CUDA_and_System_Optimization/08_Async_Data_Prefetch_and_Double_Buffering.ipynb`
- [x] `04_CUDA_and_System_Optimization/09_CUDA_Async_Copy_Pipeline.ipynb`
- [x] `04_CUDA_and_System_Optimization/10_PyTorch_CUDA_Streams_and_Transfer.ipynb`

#### 04-2 — Notebooks 11–19 (9 files, 23,810 CJK)

- [x] `04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.ipynb`
- [x] `04_CUDA_and_System_Optimization/12_Memory_Pool_and_VRAM_Management.ipynb`
- [x] `04_CUDA_and_System_Optimization/13_Distributed_Communication_Primitives.ipynb`
- [x] `04_CUDA_and_System_Optimization/14_Ring_AllReduce_Deep_Dive.ipynb`
- [x] `04_CUDA_and_System_Optimization/15_Communication_Computation_Overlap_Advanced_Scheduling.ipynb`
- [x] `04_CUDA_and_System_Optimization/16_DeepSpeed_Zero_Config.ipynb`
- [x] `04_CUDA_and_System_Optimization/17_Heterogeneous_Training_CPU_Offload_NVMe_Offload.ipynb`
- [x] `04_CUDA_and_System_Optimization/18_CUDA_vs_Triton_vs_PyTorch.ipynb`
- [x] `04_CUDA_and_System_Optimization/19_TCO_and_Hardware_Selection.ipynb`

### M6 — Part 05 — Integrated Projects and Decisions (13 files, 8,394 CJK)

#### 05-1 — All project pages and notebooks (13 files, 8,394 CJK)

- [x] `05_Integrated_Projects_and_Decisions/01_Inference_Service/Inference_Service_Project.ipynb`
- [x] `05_Integrated_Projects_and_Decisions/01_Inference_Service/index.md`
- [x] `05_Integrated_Projects_and_Decisions/01_Inference_Service_Integrated_Project.md`
- [x] `05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/Post_Training_Delivery_Project.ipynb`
- [x] `05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/index.md`
- [x] `05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md`
- [x] `05_Integrated_Projects_and_Decisions/03_Performance_Optimization_Delivery/Performance_Optimization_Delivery_Project.ipynb`
- [x] `05_Integrated_Projects_and_Decisions/03_Performance_Optimization_Delivery/index.md`
- [x] `05_Integrated_Projects_and_Decisions/04_Quantization_Delivery/Quantization_Delivery_Project.ipynb`
- [x] `05_Integrated_Projects_and_Decisions/04_Quantization_Delivery/index.md`
- [x] `05_Integrated_Projects_and_Decisions/intro.md`
- [x] `05_Integrated_Projects_and_Decisions/open_practice/_template/README.md`
- [x] `05_Integrated_Projects_and_Decisions/open_practice/_template/index.md`

### M7 — Topic discussions (180 files, 240,702 CJK)

#### 07-0 — Topic overview (1 files, 2,795 CJK)

- [x] `topic_discussion/intro.md`

#### 07-01 — Topic: agent (8 files, 6,611 CJK)

- [x] `topic_discussion/agent/00_agent_workload_and_trace.md`
- [x] `topic_discussion/agent/01_agent_trajectory_data.md`
- [x] `topic_discussion/agent/02_agent_sandbox_environment.md`
- [x] `topic_discussion/agent/casebook.md`
- [x] `topic_discussion/agent/experiment_assets.md`
- [x] `topic_discussion/agent/glossary.md`
- [x] `topic_discussion/agent/intro.md`
- [x] `topic_discussion/agent/walkthrough.md`

#### 07-02 — Topic: backpropagation_training_mechanism (13 files, 15,386 CJK)

- [x] `topic_discussion/backpropagation_training_mechanism/01_training_loop_and_computation_graph.md`
- [x] `topic_discussion/backpropagation_training_mechanism/02_autograd_and_transformer_backward.md`
- [x] `topic_discussion/backpropagation_training_mechanism/03_loss_reduction_gradient_accumulation_effective_update.md`
- [x] `topic_discussion/backpropagation_training_mechanism/04_training_state_lifecycle.md`
- [x] `topic_discussion/backpropagation_training_mechanism/05_checkpointing_and_offload.md`
- [x] `topic_discussion/backpropagation_training_mechanism/06_correctness_and_performance_evidence.md`
- [x] `topic_discussion/backpropagation_training_mechanism/casebook.md`
- [x] `topic_discussion/backpropagation_training_mechanism/experiment_assets.md`
- [x] `topic_discussion/backpropagation_training_mechanism/formula_reference.md`
- [x] `topic_discussion/backpropagation_training_mechanism/glossary.md`
- [x] `topic_discussion/backpropagation_training_mechanism/intro.md`
- [x] `topic_discussion/backpropagation_training_mechanism/quickstart.md`
- [x] `topic_discussion/backpropagation_training_mechanism/walkthrough.md`

#### 07-03 — Topic: communication_parallelism (13 files, 11,388 CJK)

- [x] `topic_discussion/communication_parallelism/01_why_parallel_and_communication.md`
- [x] `topic_discussion/communication_parallelism/02_data_parallel_and_synchronization.md`
- [x] `topic_discussion/communication_parallelism/03_state_sharding_and_zero.md`
- [x] `topic_discussion/communication_parallelism/04_pipeline_and_tensor_parallel.md`
- [x] `topic_discussion/communication_parallelism/05_expert_parallel_and_communication_hotspots.md`
- [x] `topic_discussion/communication_parallelism/06_communication_profiling_and_overlap.md`
- [x] `topic_discussion/communication_parallelism/07_benchmark_and_parallel_decision.md`
- [x] `topic_discussion/communication_parallelism/casebook.md`
- [x] `topic_discussion/communication_parallelism/experiment_assets.md`
- [x] `topic_discussion/communication_parallelism/glossary.md`
- [x] `topic_discussion/communication_parallelism/intro.md`
- [x] `topic_discussion/communication_parallelism/quickstart.md`
- [x] `topic_discussion/communication_parallelism/walkthrough.md`

#### 07-04 — Topic: data_engineering (12 files, 9,598 CJK)

- [x] `topic_discussion/data_engineering/00_data_lifecycle_and_contract.md`
- [x] `topic_discussion/data_engineering/01_collection_parsing_contract.md`
- [x] `topic_discussion/data_engineering/02_cleaning_quality_chain.md`
- [x] `topic_discussion/data_engineering/03_data_mixture_and_curriculum.md`
- [x] `topic_discussion/data_engineering/04_synthetic_data_and_trajectory_validation.md`
- [x] `topic_discussion/data_engineering/05_post_training_data_interfaces.md`
- [x] `topic_discussion/data_engineering/06_pipeline_lineage_and_downstream_validation.md`
- [x] `topic_discussion/data_engineering/casebook.md`
- [x] `topic_discussion/data_engineering/experiment_assets.md`
- [x] `topic_discussion/data_engineering/glossary.md`
- [x] `topic_discussion/data_engineering/intro.md`
- [x] `topic_discussion/data_engineering/walkthrough.md`

#### 07-05 — Topic: deployment_heterogeneous (14 files, 12,822 CJK)

- [x] `topic_discussion/deployment_heterogeneous/01_model_artifact_and_deployment_contract.md`
- [x] `topic_discussion/deployment_heterogeneous/02_backend_compatibility_and_single_node_execution.md`
- [x] `topic_discussion/deployment_heterogeneous/03_device_coordination_and_data_path.md`
- [x] `topic_discussion/deployment_heterogeneous/04_multi_device_and_service_tiers.md`
- [x] `topic_discussion/deployment_heterogeneous/05_observability_regression_and_release.md`
- [x] `topic_discussion/deployment_heterogeneous/06_heterogeneous_selection_and_cost_decision.md`
- [x] `topic_discussion/deployment_heterogeneous/07_accelerator_runtime_compatibility.md`
- [x] `topic_discussion/deployment_heterogeneous/08_edge_cloud_placement_and_handoff.md`
- [x] `topic_discussion/deployment_heterogeneous/casebook.md`
- [x] `topic_discussion/deployment_heterogeneous/experiment_assets.md`
- [x] `topic_discussion/deployment_heterogeneous/glossary.md`
- [x] `topic_discussion/deployment_heterogeneous/intro.md`
- [x] `topic_discussion/deployment_heterogeneous/quickstart.md`
- [x] `topic_discussion/deployment_heterogeneous/walkthrough.md`

#### 07-06 — Topic: inference_optimization (17 files, 35,435 CJK)

- [x] `topic_discussion/inference_optimization/01_request_path_and_metrics.md`
- [x] `topic_discussion/inference_optimization/02_prefill_and_attention_kernel.md`
- [x] `topic_discussion/inference_optimization/03_decoding_strategies.md`
- [x] `topic_discussion/inference_optimization/04_kv_cache_lifecycle_and_reuse.md`
- [x] `topic_discussion/inference_optimization/05_serving_scheduling_and_pd.md`
- [x] `topic_discussion/inference_optimization/06_quantized_inference_and_deployment.md`
- [x] `topic_discussion/inference_optimization/07_benchmark_and_decision.md`
- [x] `topic_discussion/inference_optimization/08_distributed_inference_and_parallelism.md`
- [x] `topic_discussion/inference_optimization/casebook.md`
- [x] `topic_discussion/inference_optimization/experiment_assets.md`
- [x] `topic_discussion/inference_optimization/glossary.md`
- [x] `topic_discussion/inference_optimization/intro.md`
- [x] `topic_discussion/inference_optimization/mini_sglang_cache_scheduling.md`
- [x] `topic_discussion/inference_optimization/nano_vllm_request_walkthrough.md`
- [x] `topic_discussion/inference_optimization/quickstart.md`
- [x] `topic_discussion/inference_optimization/teaching_engines.md`
- [x] `topic_discussion/inference_optimization/walkthrough.md`

#### 07-07 — Topic: llm_architecture_evolution (16 files, 17,158 CJK)

- [x] `topic_discussion/llm_architecture_evolution/01_transformer_decoder.md`
- [x] `topic_discussion/llm_architecture_evolution/02_tokenization_embedding.md`
- [x] `topic_discussion/llm_architecture_evolution/03_norm_evolution.md`
- [x] `topic_discussion/llm_architecture_evolution/04_attention_evolution.md`
- [x] `topic_discussion/llm_architecture_evolution/05_rope_position_encoding.md`
- [x] `topic_discussion/llm_architecture_evolution/06_block_residual_path.md`
- [x] `topic_discussion/llm_architecture_evolution/07_mlp_ffn_evolution.md`
- [x] `topic_discussion/llm_architecture_evolution/08_representative_models.md`
- [x] `topic_discussion/llm_architecture_evolution/09_moe_sparsity_evolution.md`
- [x] `topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.md`
- [x] `topic_discussion/llm_architecture_evolution/casebook.md`
- [x] `topic_discussion/llm_architecture_evolution/experiment_assets.md`
- [x] `topic_discussion/llm_architecture_evolution/glossary.md`
- [x] `topic_discussion/llm_architecture_evolution/intro.md`
- [x] `topic_discussion/llm_architecture_evolution/quickstart.md`
- [x] `topic_discussion/llm_architecture_evolution/walkthrough.md`

#### 07-08 — Topic: memory_performance_tuning (1 files, 299 CJK)

- [x] `topic_discussion/memory_performance_tuning/intro.md`

#### 07-09 — Topic: model_architecture_and_training (2 files, 4,034 CJK)

- [x] `topic_discussion/model_architecture_and_training/intro.md`
- [x] `topic_discussion/model_architecture_and_training/walkthrough.md`

#### 07-10 — Topic: multimodal (12 files, 7,279 CJK)

- [x] `topic_discussion/multimodal/00_visual_representation_cnn_to_vit.md`
- [x] `topic_discussion/multimodal/01_detection_yolo_to_detr.md`
- [x] `topic_discussion/multimodal/02_realtime_detr_evolution.md`
- [x] `topic_discussion/multimodal/03_vlm_architecture_and_input_contract.md`
- [x] `topic_discussion/multimodal/04_vlm_workload_and_cache.md`
- [x] `topic_discussion/multimodal/05_multimodal_profiling_and_deployment.md`
- [x] `topic_discussion/multimodal/06_multimodal_delivery_decision.md`
- [x] `topic_discussion/multimodal/casebook.md`
- [x] `topic_discussion/multimodal/experiment_assets.md`
- [x] `topic_discussion/multimodal/glossary.md`
- [x] `topic_discussion/multimodal/intro.md`
- [x] `topic_discussion/multimodal/walkthrough.md`

#### 07-11 — Topic: operator_optimization (14 files, 33,945 CJK)

- [x] `topic_discussion/operator_optimization/01_optimization_targets_and_baselines.md`
- [x] `topic_discussion/operator_optimization/02_graph_compilation_and_fusion.md`
- [x] `topic_discussion/operator_optimization/03_kernel_semantics_and_memory.md`
- [x] `topic_discussion/operator_optimization/04_attention_and_inference_data_paths.md`
- [x] `topic_discussion/operator_optimization/05_measurement_profiling_and_autotuning.md`
- [x] `topic_discussion/operator_optimization/06_cuda_execution_and_runtime_constraints.md`
- [x] `topic_discussion/operator_optimization/07_integration_benchmarking_and_adoption.md`
- [x] `topic_discussion/operator_optimization/casebook.md`
- [x] `topic_discussion/operator_optimization/experiment_assets.md`
- [x] `topic_discussion/operator_optimization/formula_reference.md`
- [x] `topic_discussion/operator_optimization/glossary.md`
- [x] `topic_discussion/operator_optimization/intro.md`
- [x] `topic_discussion/operator_optimization/quickstart.md`
- [x] `topic_discussion/operator_optimization/walkthrough.md`

#### 07-12 — Topic: performance_analysis (14 files, 16,368 CJK)

- [x] `topic_discussion/performance_analysis/01_why_profiling_matters.md`
- [x] `topic_discussion/performance_analysis/02_reproducible_baseline.md`
- [x] `topic_discussion/performance_analysis/03_time_breakdown_and_trace_reading.md`
- [x] `topic_discussion/performance_analysis/04_memory_timeline_and_residency.md`
- [x] `topic_discussion/performance_analysis/05_bottleneck_attribution.md`
- [x] `topic_discussion/performance_analysis/06_benchmark_design_and_regression_validation.md`
- [x] `topic_discussion/performance_analysis/07_diagnosis_and_action_decision.md`
- [x] `topic_discussion/performance_analysis/casebook.md`
- [x] `topic_discussion/performance_analysis/experiment_assets.md`
- [x] `topic_discussion/performance_analysis/formula_reference.md`
- [x] `topic_discussion/performance_analysis/glossary.md`
- [x] `topic_discussion/performance_analysis/intro.md`
- [x] `topic_discussion/performance_analysis/quickstart.md`
- [x] `topic_discussion/performance_analysis/walkthrough.md`

#### 07-13 — Topic: performance_optimization (13 files, 18,290 CJK)

- [x] `topic_discussion/performance_optimization/01_performance_problem_and_benchmark.md`
- [x] `topic_discussion/performance_optimization/02_observability_and_profiling.md`
- [x] `topic_discussion/performance_optimization/03_training_memory_ledger.md`
- [x] `topic_discussion/performance_optimization/04_inference_memory_and_kv_cache.md`
- [x] `topic_discussion/performance_optimization/05_compute_communication_and_io.md`
- [x] `topic_discussion/performance_optimization/06_cost_model_and_production_decision.md`
- [x] `topic_discussion/performance_optimization/07_end_to_end_performance_engineering.md`
- [x] `topic_discussion/performance_optimization/casebook.md`
- [x] `topic_discussion/performance_optimization/experiment_assets.md`
- [x] `topic_discussion/performance_optimization/glossary.md`
- [x] `topic_discussion/performance_optimization/intro.md`
- [x] `topic_discussion/performance_optimization/quickstart.md`
- [x] `topic_discussion/performance_optimization/walkthrough.md`

#### 07-14 — Topic: post_training_optimization (17 files, 31,849 CJK)

- [x] `topic_discussion/post_training_optimization/01_sft_data_and_loss.md`
- [x] `topic_discussion/post_training_optimization/02_lora_peft_design.md`
- [x] `topic_discussion/post_training_optimization/03_training_control.md`
- [x] `topic_discussion/post_training_optimization/04_end_to_end_experiment.md`
- [x] `topic_discussion/post_training_optimization/05_dpo_and_preference_optimization.md`
- [x] `topic_discussion/post_training_optimization/06_rlhf_and_ppo_system_cost.md`
- [x] `topic_discussion/post_training_optimization/07_grpo_and_groupwise_alignment.md`
- [x] `topic_discussion/post_training_optimization/08_trajectory_lifecycle_and_environment_interaction.md`
- [x] `topic_discussion/post_training_optimization/09_rl_execution_system_and_efficiency.md`
- [x] `topic_discussion/post_training_optimization/10_evaluation_and_adoption_decision.md`
- [x] `topic_discussion/post_training_optimization/casebook.md`
- [x] `topic_discussion/post_training_optimization/experiment_assets.md`
- [x] `topic_discussion/post_training_optimization/formula_reference.md`
- [x] `topic_discussion/post_training_optimization/glossary.md`
- [x] `topic_discussion/post_training_optimization/intro.md`
- [x] `topic_discussion/post_training_optimization/quickstart.md`
- [x] `topic_discussion/post_training_optimization/walkthrough.md`

#### 07-15 — Topic: quantization_compression (13 files, 17,445 CJK)

- [x] `topic_discussion/quantization_compression/01_quantization_object_and_error.md`
- [x] `topic_discussion/quantization_compression/02_ptq_and_qat_timing.md`
- [x] `topic_discussion/quantization_compression/03_low_bit_training_adaptation.md`
- [x] `topic_discussion/quantization_compression/04_weight_only_compression.md`
- [x] `topic_discussion/quantization_compression/05_fp8_and_kv_cache_quantization.md`
- [x] `topic_discussion/quantization_compression/06_deployment_and_benchmark_decision.md`
- [x] `topic_discussion/quantization_compression/07_pruning_distillation_and_structured_sparsity.md`
- [x] `topic_discussion/quantization_compression/casebook.md`
- [x] `topic_discussion/quantization_compression/experiment_assets.md`
- [x] `topic_discussion/quantization_compression/glossary.md`
- [x] `topic_discussion/quantization_compression/intro.md`
- [x] `topic_discussion/quantization_compression/quickstart.md`
- [x] `topic_discussion/quantization_compression/walkthrough.md`

### M8 — Team study (6 files, 2,994 CJK)

#### 08-1 — All study-group pages (6 files, 2,994 CJK)

- [x] `team_study/intro.md`
- [x] `team_study/part2_l1_202606/group_topic_1.md`
- [x] `team_study/part2_l1_202606/group_topic_2.md`
- [x] `team_study/part2_l1_202606/intro.md`
- [x] `team_study/part2_l1_202607/intro.md`
- [x] `team_study/part2_l2_202607/intro.md`

### M9 — Docs-only pages (14 files, 25,810 CJK)

#### 09-1 — Guides, maintenance, environment, CNB history (6 files, 7,328 CJK)

- [x] `docs/guide.md`
- [x] `docs/contributing.md`
- [x] `docs/maintenance.md`
- [x] `docs/template_guidelines.md`
- [x] `docs/gpu_environment_assets.md`
- [x] `docs/cnb/README.md`

#### 09-2 — Registries, audits, verification, terminology (8 files, 18,482 CJK)

- [x] `docs/part02_result_assets.md`
- [x] `docs/part02_visual_assets_audit.md`
- [x] `docs/topic_asset_registry.md`
- [x] `docs/topic_discussion_visual_assets_audit.md`
- [x] `docs/verification/fine_tuning_projects.md`
- [x] `docs/verification/inference_projects.md`
- [x] `docs/verification/memory_projects.md`
- [x] `docs/terminology.md`

### M10 — Ancillary development and environment docs (optional) (5 files, 3,487 CJK)

#### 10-1 — Tooling and environment docs (5 files, 3,487 CJK)

- [x] `tools/README.md`
- [x] `tools/diagram_style_guide.md`
- [x] `tools/tests/README.md`
- [x] `tools/_scratch/README.md`
- [x] `cnb/README.md`

## Session log

| Date | Agent | Milestone / batch | Files touched | Validation run | Notes |
| --- | --- | --- | ---: | --- | --- |
| 2026-11-23 | OpenCode | M0 dry run (M1 `00-P`/`00-1`) | 2 | JSON/schema, AST, residual-CJK, structure | Conventions confirmed; code print/assert strings left Chinese per policy |
| 2026-11-23 | OpenCode | M1 `00-P` (0A–0E) | 5 | Structure diff, residual-CJK, mirror check, chapter links | Zero residual CJK; heading/table/link counts match baseline; mirrors rebuilt for the six `00-P` pages |
| 2026-11-23 | OpenCode | M1 `00-1` (02–10) | 9 | Structure diff, AST (docstrings normalized), cell metadata/outputs, residual-CJK scan, mirror check, chapter links | 0 CJK in markdown prose and 0 in code comments/docstrings; the 56 remaining markdown CJK characters are the required numbered H1 subtitles; no notebook outputs changed; mirrors rebuilt for the nine notebooks |
| 2026-11-23 | OpenCode | M1 `00-2` (11–20) + M1 close-out | 10 | Structure diff, AST (docstrings normalized), cell metadata/outputs, residual-CJK scan, full Part 00 mirror rebuild, mirror and chapter-link checks, `verify.py` | 0 CJK in markdown prose and 0 in code comments/docstrings; remaining code CJK is print/assert literals plus the numbered H1 subtitles; `verify.py` reported 34 passed / 20 failed, all failures being `ModuleNotFoundError: numpy`/`torch` in this environment; out-of-scope mirrors rewritten by `verify.py` were reverted |
| 2026-11-23 | OpenCode | M2 `01-P` (intro, 1A–1F) | 7 | Structure diff, residual-CJK, mirror check, chapter links | Zero residual CJK; heading levels, table column counts, link counts, and line/blank-line counts match the baseline; `1E.md` was Chinese-only and received an English H1 and headings; no inbound heading anchors existed |
| 2026-11-24 | OpenCode | M2 `01-A` (groups 1A + 1B, 13 notebooks) | 13 | Structure diff, AST (docstrings normalized), cell metadata/outputs, comment/docstring CJK scan, mirror check, chapter links | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; heading levels, table column counts, and link/image targets match the baseline; code-cell dict values that are displayed as data were left in Chinese per the string-literal policy; no notebook outputs changed; mirrors rebuilt for the 13 notebooks |
| 2026-11-24 | OpenCode | M2 `01-B` (groups 1C + 1D, 13 notebooks) | 13 | Structure diff, AST (docstrings normalized), cell metadata/outputs, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 13, mirror check, chapter links | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; heading levels, table column counts, and link/image targets match the baseline; remaining code CJK is print/assert/trade-off label strings plus expert-case names, left unchanged per the string-literal policy; no notebook outputs changed; mirrors rebuilt for the 13 notebooks; mirror rebuild also rewrote three untranslated mirrors (31/33/34) with generator-only whitespace noise, which was reverted |
| 2026-11-24 | OpenCode | M2 `01-C` (groups 1E + 1F, 8 notebooks) + M2 close-out | 8 | Structure diff, AST (docstrings normalized), cell metadata/outputs, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 8, full Part 01 mirror rebuild, mirror and chapter-link checks | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; heading levels, table column counts, and link/image targets match the baseline; remaining code CJK is `raise ValueError`/`print` string literals plus dict values, left unchanged per the string-literal policy; no notebook outputs changed; `convert_notebook.py --dir` + `sync_docs_navigation.py --part` regenerated only the 8 changed mirrors; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; M2 closed at 41/41 |
| 2026-11-24 | OpenCode | M3 `02-P` (intro, 2_1–2_10, 11 pages) | 11 | Structure diff, residual-CJK scan, mirror check, chapter links | 0 CJK in prose or headings; the only residual CJK is one compatibility anchor on `2_10.md` (`#project-chains-and-stable-ids--项目链与稳定身份`), preserved for an inbound link from `docs/part02_result_assets.md`; heading levels, table shapes, link/image targets, blank lines, and fences match the baseline; mirrors regenerated for the 11 pages only; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; `check_docs_links.py` could not build (no `vitepress`), and its internal rebuild rewrote 54 out-of-scope Part 02 notebook mirrors with whitespace-only noise, which was reverted |
| 2026-11-24 | OpenCode | M3 `02-1` (notebooks 00–14, 15 notebooks) | 15 | Structure diff, AST (docstrings normalized), cell metadata/outputs, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 15, mirror check, chapter links | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; heading levels, table shapes, list structure, link/image targets, and line counts match the baseline; remaining code CJK is `print`/`assert`/`raise` string literals plus dict values, left unchanged; no notebook outputs changed; mirrors regenerated for the 15 notebooks only; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; batch translated by four parallel subagents and independently re-validated |
| 2026-11-24 | OpenCode | M3 `02-2` (notebooks 15–25, 11 notebooks) | 11 | Structure diff, AST (docstrings normalized), cell metadata/outputs, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 11, mirror check, chapter links | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; the only extra markdown CJK is a preserved Chinese anchor in `20` (`#机制实验注册表`); table shapes, list structure, and link/image targets match the baseline (line-count deltas are trailing-newline only); remaining code CJK is `print`/`assert`/`raise`/dict-value literals plus stored outputs, left unchanged; mirrors regenerated for the 11 notebooks only; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated |
| 2026-11-24 | OpenCode | M3 `02-3` (notebooks 26–36, 11 notebooks) | 11 | Structure diff, AST (docstrings normalized), cell metadata/outputs, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 11, mirror check, chapter links | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; heading levels, table shapes, link/image targets, anchors, and fences match the baseline; remaining code CJK is `print`/`assert`/`raise`/dict-value literals plus stored outputs, left unchanged; no notebook outputs changed; mirrors regenerated for the 11 notebooks only; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents plus one follow-up for notebook 29 (omitted from the first split) and independently re-validated |
| 2026-11-24 | OpenCode | M3 `02-4` (notebooks 37–48, 12 notebooks) | 12 | Structure diff, AST (docstrings normalized), heading-token alignment, cell metadata/outputs, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 12, mirror check, chapter links | 0 CJK in code comments/docstrings; markdown CJK is limited to the numbered H1 subtitles plus the preserved link anchors `#外部服务准备` in 37/38; heading level sequences and Step/5.x tokens match the baseline; a `---`→`------` separator drift in 40 was corrected and re-validated; remaining code CJK is `print`/`assert`/`raise`/dict-value literals plus stored outputs, left unchanged; no notebook outputs changed; mirrors regenerated for the 12 notebooks only; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by six parallel subagents and independently re-validated |
| 2026-11-24 | OpenCode | M3 `02-5` (notebooks 49–62, 14 notebooks) | 14 | Structure/AST (docstrings normalized) per cell, heading-level and table-shape alignment, cell ids/metadata/tags/execution_count/outputs integrity, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 14, notebook-level metadata and `<a id>` set comparison, mirror CJK/link scan, mirror check, chapter links | 0 CJK in code comments/docstrings; markdown CJK is limited to the numbered H1 subtitles (no inbound Chinese anchors target 49–62, so no compatibility anchors were added and the existing `<a id>` sets match baseline); heading sequences, table shapes, anchors, and fences match the baseline; trailing-newline-only deltas remain in 50/51/53/61/62 and are normalized away by the generator; remaining code CJK is `print`/`assert`/`raise`/dict-value literals, left unchanged; one incident: agent E briefly overwrote four code cells in 60, restored them byte-identically from `570d681`, and the restore was independently re-verified (cells 16/18/20/22 are byte-identical to baseline, AST/structure clean); mirrors regenerated for the 14 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; all 14 mirrors contain CJK only in the H1, the accepted cloud banner, and fenced code strings; translated by six parallel subagents and independently re-validated |
| 2026-11-24 | OpenCode | M3 `02-6` (notebooks 63–72, 10 notebooks) | 10 | Structure/AST (docstrings normalized) per cell, heading-level and table-shape alignment, line/separator/fence/blank-line counts, cell ids/metadata/tags/execution_count/outputs integrity, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 10, mirror CJK scan, mirror check, chapter links | 0 CJK in code comments/docstrings; markdown CJK is limited to the numbered H1 subtitles (no inbound Chinese anchors target 63–72, so no compatibility anchors were added); heading sequences, table shapes, link/image targets, anchors, fences, and blank lines match the baseline; the only extra line-count delta is 70 (`+3` lines from re-wrapped docstrings in cells 8/13, AST-clean); three Chinese curly-quote pairs in 65 cells 2/9/22 were normalized to ASCII quotes for consistency with earlier batches; remaining code CJK is `raise`/`print`/`assert`/`reason` string literals, left unchanged; no notebook outputs changed; mirrors regenerated for the 10 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M3 `02-7` (notebooks 73–86, 14 notebooks) | 14 | Structure/AST (docstrings normalized) per cell, heading-level and table-shape alignment, separator-row and trailing-newline comparison, line/blank counts, cell ids/metadata/tags/execution_count/outputs integrity, comment/docstring CJK scan, `json.tool` + `nbformat.validate` on all 14, mirror CJK scan, mirror check, chapter links | 0 CJK in code comments/docstrings; markdown CJK is limited to the numbered H1 subtitles plus the preserved link anchor `#项目验证顺序` in 82 (no inbound Chinese anchors target 73–86); heading sequences, table shapes, link/image targets, anchors, fences, and blank lines match the baseline; fixed three whitespace/structure drifts (76 cell 12 and 78 cell 9 trailing newline, 80 cell 3 separator spacing and trailing newline) and normalized eight capitalized `**Audience:**` values to the lowercase style used in earlier batches; only remaining line-count deltas are docstring re-wraps in 73 cells 6/10, AST-clean; stored Chinese outputs in 73/74/76 preserved byte-identically; remaining code CJK is `raise`/`print`/`assert`/`reason` string literals, left unchanged; mirrors regenerated for the 14 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M3 `02-8` (reserved tail + ARCH/DISTILL/INF-A…P, 14 notebooks) | 14 | Structure/AST (docstrings normalized) per cell, non-docstring literal multiset, heading level + Step/TODO token alignment, table row/column shapes, link/image target and `<a id>` sets, fence count, blank-line and trailing-newline state, cell ids/metadata/tags/execution_count/output byte equality, `json.tool` + `nbformat.validate` on all 14, mirror CJK scan, mirror check, chapter links | 0 CJK in markdown prose beyond the preserved H1 subtitles and 0 in code comments/docstrings; all 14 H1s are byte-identical to the baseline except `INF-PARALLEL-DRAFTING`, whose source H1 uses a fullwidth `｜` with no ` \| ` separator and was translated so the generator title stays valid; restored two subagent-translated H1s in 88/INF-MOE and normalized the DISTILL-OPD `**Audience:**` capitalization; standardized the shared headings `### 测试` → `Tests`, `5.2 Execute and save JSON`, and `5.4 Interpret the results and make a decision`; fixed two trailing-newline drifts (INF-ITERATION-BUDGET cell 13, INF-PROPOSAL cell 21); remaining code CJK is `raise`/`print`/`assert`/`reason`/prompt literals, left unchanged; stored Chinese outputs in 88/INF-EAGLE/INF-ITERATION-BUDGET preserved byte-identically; mirrors regenerated for the 14 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated, including a repo-wide anchor and broken-link audit |
| 2026-11-28 | OpenCode | M3 `02-9` (INF-R…S + PAR + PERF-C…R + QUANT-QAT + TRAIN-MIXED, 14 notebooks) | 14 | Structure/AST (docstrings normalized) per cell, non-docstring literal multiset, heading level + Step/TODO token alignment, table row/column shapes, link/image target and `<a id>` sets, fence count, blank-line and trailing-newline state, cell ids/metadata/tags/execution_count/output equality, `json.tool` + `nbformat.validate` on all 14, in-page anchor and local-link resolution, mirror CJK scan, mirror check, chapter links | 0 CJK in markdown prose beyond the preserved H1 subtitles and 0 in code comments/docstrings; all 14 H1s byte-identical (every page has a standard ` \| ` separator); remaining code CJK is `raise`/`print`/`assert`/`reason`/`TODO` literals, left unchanged; stored Chinese outputs in QUANT-QAT and TRAIN-MIXED-PRECISION-BACKWARD preserved byte-identically; every in-page anchor and relative link resolves; mirrors regenerated for the 14 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by six parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M3 `02-10` (PERF-TRACE + PT-* + QUANT-MIXED-BIT, 10 notebooks) + M3 close-out | 10 | Structure/AST (docstrings normalized) per cell, non-docstring literal multiset, heading level + Step/TODO/N.M token alignment, table row/column shapes, link/image target and `<a id>` sets, fence count, blank-line and trailing-newline state, per-cell line-count equality, cell ids/metadata/tags/execution_count/output equality, `json.tool` + `nbformat.validate` on all 10, local-link resolution in source and mirrors, mirror CJK scan, mirror check, chapter links | 0 CJK in markdown prose beyond the preserved H1 subtitles and 0 in code comments/docstrings; the only extra markdown CJK is the preserved link anchor `#可选扩展` in PT-AGENTIC-RL; all 10 H1s byte-identical; heading levels preserved per page (PERF-TRACE/PT-* use `## Step`, QUANT-MIXED-BIT uses `### Step`); display metadata translated including QUANT-MIXED-BIT's ideographic-space separators; normalized 25 prose/comment/docstring `Token(s)` occurrences to lowercase `token(s)` for terminology consistency, leaving `Token` inside Chinese string literals untouched; remaining code CJK is `raise`/`print`/`assert`/`reason`/`TODO` literals, left unchanged; stored Chinese outputs in PT-RL-SYSTEM, PT-ROLLOUT-LIFECYCLE, and QUANT-MIXED-BIT preserved byte-identically; mirrors regenerated for the 10 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated. **M3 closed at 136/136.** |
| 2026-11-28 | OpenCode | M4 `03-P` (Part 03 intro + group pages 3_1–3_5, 6 prose pages) | 6 | Structure diff vs HEAD (heading count and level sequence, table shapes, link/image target multiset, blank-line/`---`/fence counts, line counts), residual-CJK scan, local-link resolution in source and mirrors, mirror CJK scan, mirror check, chapter links | 0 CJK in all six pages; every bilingual heading kept its English half and dropped the Chinese half; tables, link/image targets, blank lines, and line counts match the baseline; standardized the mixed-language link label as `Operator Optimization Experiment Quickstart`, fixed one plural table header, one part-of-speech slip (`persistent` → `persistence`), and one alt-text gerund before validation; mirrors regenerated for the six pages only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by three parallel subagents and independently re-validated; SVG diagrams remain Chinese (accepted) |
| 2026-11-28 | OpenCode | M4 `03-1` (Triton notebooks 01–10, 10 notebooks) | 10 | Structure/AST (docstrings normalized) per cell, non-docstring literal multiset, heading level + Step/TODO/N.M token alignment, table row/column shapes, link/image target and `<a id>` sets, fence count, blank-line and trailing-newline state, cell ids/metadata/tags/execution_count/output equality, `json.tool` + `nbformat.validate` on all 10, in-page anchor and local-link resolution, mirror CJK scan, mirror check, chapter links | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; all 10 H1s byte-identical; the only structural deltas are the six sanctioned `<a id="performance-measurement"></a>` anchors added before the translated `## Performance Measurement (optional)` heading, with the matching `#性能测量-可选` → `#performance-measurement` link update in 01/04/05/07/09/10; remaining code CJK is `tl.static_assert`/`raise`/`print`/`assert` literals, left unchanged; no stored outputs; display metadata translated and audience phrases normalized to `learners who …`; mirrors regenerated for the 10 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by three parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M4 `03-2` (Triton notebooks 11–20, 10 notebooks) + M4 close-out | 10 | Structure/AST (docstrings normalized) per cell, non-docstring literal multiset, heading level + Step/TODO/N.M token alignment, table row/column shapes, link/image target and `<a id>` sets, fence count, blank-line and trailing-newline state, cell ids/metadata/tags/execution_count/output equality, `json.tool` + `nbformat.validate` on all 10, in-page anchor and local-link resolution, mirror CJK scan, mirror check, chapter links | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; all 10 H1s byte-identical (including the three whose Chinese half names a different aspect than the English half); the only structural deltas are the two `<a id="performance-measurement"></a>` anchors in 13/14 and the `<a id="view-current-compilation-artifact"></a>` anchor in 18, with matching English link targets; remaining code CJK is `tl.static_assert`/`raise`/`print`/`assert`/label literals, left unchanged; no stored outputs; display metadata translated and audience phrases use `learners who …`; mirrors regenerated for the 10 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by four parallel subagents and independently re-validated. **M4 closed at 26/26.** |
| 2026-11-28 | OpenCode | M5 `04-P` (Part 04 intro + group pages 4_1–4_5, 6 prose pages) | 6 | Structure diff vs HEAD (heading count and level sequence, table row/column shapes, link/image target multiset, fence/`---`/blank-line counts, line counts, `<a id>` set), residual-CJK scan in source and mirrors, local-link resolution in source and mirrors, mirror check, chapter links | 0 CJK in all six pages; every bilingual heading kept its English half and dropped the Chinese half; tables, link/image targets, blank lines, `<a id>` sets, and line counts match the baseline; no inbound Chinese anchors target these pages, so no compatibility anchors were added; normalized three `Part01·NN`/`Part02·NN` labels to the corpus style `Part 01 · NN`/`Part 02 · NN`, standardized `Intra-block Shared Reuse`, and resolved the ambiguous `2／3进程` as `2 or 3 processes` (notebook 13 runs both scales); mirrors regenerated for the six pages only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by three parallel subagents and independently re-validated; SVG diagrams remain Chinese (accepted) |
| 2026-11-28 | OpenCode | M5 `04-1` (CUDA notebooks 01–10, 10 notebooks) | 10 | Structure/AST (docstrings normalized) per cell, non-docstring literal multiset, heading level + Step/TODO token alignment, table row/column shapes, link/image target and `<a id>` sets, fence/`---`/line/trailing-newline state, cell ids/metadata/tags/execution_count/output equality, `json.tool` + `nbformat.validate` on all 10, in-page anchor and local-link resolution, mirror CJK scan, mirror check, chapter links | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; all 10 H1s byte-identical; heading levels, table shapes, link/image targets, anchors, fences, and line counts match the baseline; the only authoring change is `Part01·16` → `Part 01 · 16` in notebook 05 for corpus style; remaining code CJK is `raise`/`print`/`assert`/`NotImplementedError` literals plus Chinese `//` comments embedded inside the `CUDA_SOURCE` raw string in 05 (string-literal policy), left unchanged; no stored outputs; display metadata translated with `Difficulty`/`Environment`/`Tags`/`Audience`; mirrors regenerated for the 10 notebooks only with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by four parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M5 `04-2` (CUDA notebooks 11–19, 9 notebooks) + M5 close-out | 9 | Structure/AST (docstrings normalized) per cell, non-docstring literal multiset, heading level + Step/TODO/5.x token alignment, table row/column shapes, link/image target and `<a id>` sets, fence/`---`/line/trailing-newline state, cell ids/metadata/tags/execution_count/output equality, `json.tool` + `nbformat.validate` on all 9, in-page anchor and local-link resolution, mirror CJK scan, mirror check, chapter links, full Part 04 mirror rebuild + navigation sync | 0 CJK in markdown prose beyond the numbered H1 subtitles and 0 in code comments/docstrings; all 9 H1s byte-identical; heading levels, table shapes, link/image targets, anchors, fences, and line counts match the baseline; normalized `Part01·NN`/`Part02·NN` link labels to `Part 01 · NN`/`Part 02 · NN` in 14/16/17/19 and translated `\text{每百万合格请求}` inside notebook 19's formula; fixed one ungrammatical sentence in 13 cell 0 (`This section has … exchange` → `In this section, … exchange`); remaining code CJK is `raise`/`print`/`assert`/`NotImplementedError`/`AssertionError` literals plus Chinese printed table headers in 12/17, left unchanged; no stored outputs; display metadata translated with `Difficulty`/`Environment`/`Tags`/`Audience`; full `convert_notebook.py --dir` rebuilt all 19 notebook mirrors and `sync_docs_navigation.py --part` synced the 6 Part 04 pages with no out-of-scope rewrites; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by four parallel subagents and independently re-validated. **M5 closed at 25/25.** |
| 2026-11-28 | OpenCode | M6 `05-1` (Part 05 intro, four project pages, four notebooks, open-practice template) + M6 close-out | 13 | Structure/AST (docstrings normalized) per cell, non-docstring literal multiset, heading level + numbered-step token alignment, table row/column shapes, link/image target and `<a id>` sets, fence/`---`/line/blank-line/trailing-newline state, cell ids/metadata/tags/execution_count/output equality, `json.tool` + `nbformat.validate` on all 4 notebooks, local-link resolution, residual-CJK scan in sources and the 3 synced mirrors, mirror check, chapter links | 0 CJK in all 13 sources except the preserved compatibility anchor `#小模型-agentic-rl-扩展` in `02_Post_Training_Delivery_Project.md` (three inbound links from `topic_discussion/agent/*` still resolve); 0 CJK in code comments/docstrings; all four Part 05 H1s translated with no numeric prefix (`02` kept its English half); intro H1 is `# Part 05: Integrated Projects and Architecture Decisions`; project `index.md` H1s keep the `01 ·`–`04 ·` prefixes; display metadata translated; Part 05 sub-page `index.md`/notebook mirrors deliberately NOT regenerated (deferred to final QA per `SPEC.md` §6.2), only the three tooling-synced navigation mirrors (`intro.md`, two summary pages) were rebuilt and contain 0 CJK; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by three parallel subagents and independently re-validated. **M6 closed at 13/13.** |
| 2026-11-28 | OpenCode | M7 `07-0` (topic roadmap overview, 1 prose page) | 1 | Structure diff vs HEAD (heading count/levels, table shapes, link/image targets, fence/blank-line counts, line counts), residual-CJK scan in source and mirror, local-link resolution, anchor verification, mirror check, chapter links | 0 CJK in the source and mirror; added two compatibility anchors (`#横向工程专题`, `#领域专题`) before the translated Cross-Cutting and Domain headings because `README.md` and `docs/index.md` link to those Chinese anchors; the third nav anchor `#基础与诊断入口` was already broken before translation and has no matching section, so none was invented (recorded below); all 12 tables, link/image targets, heading levels, and fences match the baseline; line count grew by 4 (two anchors plus their blank lines); only `docs/topic_discussion/intro.md` was mirrored — `sync_docs_navigation.py --part topic_discussion` was run for the overview, then its out-of-scope changes to the other 179 topic mirror files (about 50 modified and 26 newly created) were reverted/removed; `check_source_docs_mirror.py` and `check_chapter_links.py` pass |
| 2026-11-28 | OpenCode | M7 `07-01` (topic: agent, 8 prose pages) | 8 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, `<a id>` sets, fences, `---`, line/blank counts, trailing newline), residual-CJK scan in sources and mirrors, cross-file anchor resolution, mirror check, chapter links, topic sync with `--topic agent --prune` | 0 CJK in `casebook`, `experiment_assets` (outside the preserved link fragment), and all five explanatory pages; `glossary.md` intentionally keeps the Chinese primary-term column (36 chars) and the `#小模型-agentic-rl-扩展` link fragment as a bilingual terminology mapping, analogous to `docs/terminology.md`; added four compatibility anchors in `walkthrough.md` (`#多步任务怎样调度和恢复`, `#怎样同时评估质量可靠性和成本`, `#什么时候需要改变协议或编排框架`, `#什么时候才进入-agentic-rl`) because `intro.md` links to those Chinese headings, and all four targets now resolve; heading levels, table shapes, link targets, and line counts otherwise match the baseline; all 8 mirrors regenerated with `sync_docs_navigation.py --topic agent --prune` (4 new mirror files added, 0 stale pruned); `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by three parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M7 `07-02` (topic: backpropagation_training_mechanism, 13 prose pages) | 13 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, `<a id>` sets, fences, `---`, line/blank counts, trailing newline), residue scan in sources and mirrors, math-token comparison, local-link/anchor resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose, mirrors, and fenced-code comments/commands; `glossary.md` intentionally keeps its Chinese primary-term column (108 chars) as a bilingual mapping; both `quickstart.md` anchors (`#train-cpu-quickstart`, `#train-cuda-mechanism-quickstart`) are byte-identical and inbound links from Part 02 still resolve; notebook H1s `01`–`06` keep their numbers and drop the Chinese half; all table shapes, headings, links, and line counts match baseline except two benign inline-math order swaps in 02 (`$\bar x$`/`$\bar y$`) and 03 (`$i$`/`$k$`) caused by English clause order, with identical formulas and meaning; all 13 mirrors regenerated with `sync_docs_navigation.py --topic backpropagation_training_mechanism --prune`; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M7 `07-03` (topic: communication_parallelism, 13 prose pages) | 13 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, `<a id>` sets, fences, `---`, line/blank counts, trailing newline), residue scan in sources and mirrors, math-token comparison, local-link/anchor resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose, mirrors, and fenced blocks; `glossary.md` keeps its Chinese primary-term column (129 chars) as a bilingual mapping; both `quickstart.md` anchors (`#par-cpu-quickstart`, `#par-cuda-mechanism-quickstart`) are byte-identical and Part 04/operator-topic inbound links still resolve; H1s `01`–`07` keep their numbers and drop the Chinese half; all 13 mirrors regenerated with `sync_docs_navigation.py --topic communication_parallelism --prune`; the only broken links are the pre-existing `87_Model_Internal_Parallel_Benchmark.ipynb` targets in 04/07/intro (already recorded for notebook 2_9); `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M7 `07-04` (topic: data_engineering, 12 prose pages) | 12 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, `<a id>` sets, fences, `---`, line/blank counts, trailing newline), residue scan in sources and mirrors, local-link resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose and mirrors; `glossary.md` keeps its Chinese term column (50 chars) as a bilingual mapping; H1s `00`–`06` keep their numeric prefixes, while casebook/assets/glossary/intro/walkthrough use natural English titles; all 12 mirrors regenerated with `sync_docs_navigation.py --topic data_engineering --prune`; the regenerated `casebook.md` mirror replaced the older Chinese-mirror drift; all table shapes, links, and line counts match baseline; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by four parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M7 `07-05` (topic: deployment_heterogeneous, 14 prose pages) | 14 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, `<a id>` sets, fences, `---`, line/blank counts, trailing newline), residue scan in sources and mirrors, local-link resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose and mirrors; `glossary.md` keeps its Chinese primary-term column (70 chars) as a bilingual mapping; H1s `01`–`08` keep numeric prefixes and drop the Chinese half, other pages use natural English titles; standardized the placement term as `device–edge–cloud placement` in the topic pages and the 07-0 overview, changing the 08 H1 to `Device–Edge–Cloud Placement and State Handoff`; all 14 mirrors regenerated with `sync_docs_navigation.py --topic deployment_heterogeneous --prune`, and the one-word 07-0 change was mirrored by re-running the navigation sync and reverting its out-of-scope topic mirrors; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated |
| 2026-11-28 | OpenCode | M7 `07-06` (topic: inference_optimization, 17 prose pages) | 17 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, `<a id>` sets, fences, `---`, line/blank counts, trailing newline), residual-CJK scan in sources and mirrors, math-token comparison, in-page/cross-file anchor resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose and mirrors except the topic glossary's Chinese primary-term column (169 chars) and preserved Chinese anchors/link fragments (`环境角色`, `环境与实验入口`, `单卡机制验证顺序`, `机制实验注册表`, `项目出口`, `公共结果字段`, `外部服务准备`, `低精度执行分支`, `常见异常`); added two compatibility anchors (`#环境与实验入口`, `#低精度执行分支`) in `experiment_assets.md` so inbound links from `quickstart.md` and `mini_sglang_cache_scheduling.md` keep resolving; standardized `Part02·NN`/`Part05·NN` labels to `Part 01/02/05 · NN`; normalized “accepted prefix length” across `03`/`casebook` and “operating knee” in `experiment_assets`; all heading levels, table shapes, link/image targets, fences, and line counts match the baseline except the two intentional anchors (+4 lines); all 17 mirrors regenerated with `sync_docs_navigation.py --topic inference_optimization --prune`; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by six parallel subagents and independently re-validated; pre-existing missing benchmark JSON targets in `experiment_assets` and the `87_Model_Internal_Parallel_Benchmark.ipynb` target in `08` recorded, not fixed |
| 2026-11-28 | OpenCode | M7 `07-07` (topic: llm_architecture_evolution, 16 prose pages) | 16 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, `<a id>` sets, fences, line/blank counts, trailing newline), residual-CJK scan in sources and mirrors, math-token comparison, fence-body diff, link resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose and mirrors except the topic glossary's Chinese primary-term column (155 chars); the only `<a id>` (`arch-cuda-mechanism-quickstart`) is byte-identical and its inbound link resolves; translated the `text` fence (installer stage plan) and the two Chinese comments in bash fences in `quickstart.md` while every command/flag/path stayed byte-identical, and all other fence bodies are unchanged; normalized `Part02·NN`/`Part01·NN`/`Part00·NN` labels to `Part 02 · NN`/`Part 01 · NN`/`Part 00 · NN`; aligned `10`'s shared H2 headings (`Learning Questions`, `Core Mechanism`, `Selection Conditions and Verification Evidence`, `Related Reading`) with chapters `01`–`09`; heading levels, table shapes, link/image targets, fences, and line counts match the baseline exactly; all 16 mirrors regenerated with `sync_docs_navigation.py --topic llm_architecture_evolution --prune`; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by six parallel subagents and independently re-validated; pre-existing link-label drift and absent result JSON paths recorded, not fixed |
| 2026-11-28 | OpenCode | M7 `07-08` (topic: memory_performance_tuning, 1 migration page) | 1 | Structure diff vs HEAD (H1, table shape, link targets, blank lines, trailing newline), residual-CJK scan in source and mirror, link resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in the source and mirror; kept the English half of the bilingual H1 (`Legacy Memory Optimization Route`) and translated the migration notice and five-row routing table; all 7 link targets and the table shape match the baseline; mirror regenerated with `sync_docs_navigation.py --topic memory_performance_tuning --prune`; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated directly by the coordinator (single short prose file, no subagents); committed separately from `07-07` |
| 2026-11-28 | OpenCode | M7 `07-09` (topic: model_architecture_and_training, 2 prose pages) | 2 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, blank lines, trailing newline), residual-CJK scan in sources and mirrors, math-token comparison, link resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in both pages and both mirrors; H1s reduced to their English halves; all three tables in `intro.md` kept their row/column shapes (7/6/3 data rows) and all 67 link/image targets are unchanged; the walkthrough's eight `$...$`/display-math spans and the inline-code arrow chain are intact; mirrors regenerated with `sync_docs_navigation.py --topic model_architecture_and_training --prune`; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by two parallel subagents and independently re-validated; both pages are cross-topic routes, so no `<a id>` or compatibility anchors were needed |
| 2026-11-28 | OpenCode | M7 `07-10` (topic: multimodal, 12 prose pages) | 12 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, blank lines, trailing newline), residual-CJK scan in sources and mirrors, link resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in all 12 sources and mirrors; this topic's glossary is monolingual (`术语 | 含义 | 易混`) with no English mapping column, so the term column itself was translated to canonical English; restored the `05` and `06` H1 numeric prefixes that two subagents had dropped; normalized the H2 headings in `06`, `experiment_assets`, and `walkthrough` to the title case used by `00`–`05`; all heading levels, table shapes, link/image targets, and line counts match the baseline exactly; all 12 mirrors regenerated with `sync_docs_navigation.py --topic multimodal --prune`; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by four parallel subagents and independently re-validated; no `<a id>` or compatibility anchors were needed (the topic has none) |
| 2026-11-28 | OpenCode | M7 `07-11` (topic: operator_optimization, 14 prose pages) | 14 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, fences, line/blank counts, trailing newline), residual-CJK scan in sources and mirrors (stripping link targets and anchors), math-span comparison, link and anchor resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose in 12 of 14 pages; `glossary.md` intentionally keeps its Chinese primary-term column (350 chars) as a bilingual mapping, and the remaining CJK is confined to preserved Chinese `#fragment` targets (casebook 118, formula_reference 279, quickstart/experiment_assets 12 each); added 18 compatibility `<a id="…">` anchors before the translated headings that inbound Chinese fragments target (`加速比与耗时降幅怎样计算`, `每块资源怎样限制同时驻留的任务`, `环境与实验入口`, `原生cuda工具链`, etc.), so all 21 distinct fragments and every intra-topic link resolve; heading levels, table shapes, link/image target multisets, fence counts, and blank-line structure match the baseline exactly, with the only line-count deltas being the 18 anchors; H1s `01`–`07` keep numeric prefixes and the English half, other pages use natural English titles; `Part03`/`Part04·16` labels normalized to `Part 03`/`Part 04 · 16`; all 14 mirrors regenerated with `sync_docs_navigation.py --topic operator_optimization --prune` (0 stale pruned, 0 out-of-scope rewrites) and contain the Chinese fragments/anchors only; `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by six parallel subagents and independently re-validated; the missing `05_Operator_Optimization_Delivery` link target and Chinese SVG labels are recorded, not fixed |
| 2026-11-28 | OpenCode | M7 `07-12` (topic: performance_analysis, 14 prose pages) | 14 | Structure diff vs HEAD (heading levels, table shapes, link/image targets, fences, line/blank counts, trailing newline), residual-CJK scan in sources and mirrors (stripping link targets and anchors), math-span and fence-body comparison, link/anchor resolution, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose in 13 of 14 pages; `glossary.md` intentionally keeps its Chinese primary-term column (86 chars) as a bilingual mapping, and the remaining CJK is confined to 10 preserved Chinese `#fragment` targets (formula_reference 212, 03/04/05 20/19/24, 06 34) plus the glossary's one fragment; added 10 compatibility `<a id="…">` anchors before the translated headings those fragments target (`建立可比较的时间基线`, `同一时间窗口怎样汇总`, `先定位峰值与生命周期`, `用驻留区间解释峰值`, `用算术强度比较计算与带宽约束`, `通信何时延长完成时间`, `配对比值怎样变成回归判断`, `为什么要配对、记录顺序和失败`, `结果如何进入下一步`, `配对回归、收益与失败分母`), so all fragments and every intra-topic link resolve in sources and mirrors; the pre-existing `perf-cuda-mechanism-quickstart` anchor is unchanged and all external `#perf-cuda-mechanism-quickstart` links still resolve; heading levels, table shapes, link/image target multisets, fence bodies, math spans, and blank-line structure match the baseline exactly, with the only line-count deltas being the 10 anchors; H1s `01`–`07` keep numeric prefixes with natural English titles, `casebook`/`walkthrough` keep only their English H1 halves, and other pages use natural English titles; `Part00`/`Part02`/`Part05·03` labels normalized to `Part 00`/`Part 02`/`Part 05 · 03`; all 14 mirrors regenerated with `sync_docs_navigation.py --topic performance_analysis --prune` (0 stale pruned, 0 out-of-scope rewrites); `check_source_docs_mirror.py` and `check_chapter_links.py` pass; translated by five parallel subagents and independently re-validated; SVG labels and two pre-existing label/claim drifts recorded, not fixed |
| 2026-11-28 | OpenCode | M7 `07-13` (topic: performance_optimization, 13 prose pages) | 13 | Structure diff vs HEAD (heading levels, table shapes/link/image targets, fences, HTML tag counts, line/blank counts), residual-CJK scan in sources and mirrors, anchor-resolution sweep across the whole source tree, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose in 11 of 13 pages; `glossary.md` intentionally keeps its Chinese primary-term column (111 chars) as a bilingual mapping plus 8 chars in two `#机制实验` fragments, `experiment_assets.md` has 8 chars in two added compatibility anchors, `07` has 4 chars in the `#项目实验` fragment, and `quickstart.md` has 22 chars in three `#_3-中断续装与重新进入` / `#_4-手动创建-可选` / `#_5-验证与常见问题` fragments pointing into the performance_analysis Quickstart; added `<a id="机制实验"></a>` and `<a id="项目实验"></a>` in `experiment_assets.md` so those inbound fragments resolve, and repaired three anchors in `topic_discussion/performance_analysis/quickstart.md` (`_3-中断续装与重新进入`, `_4-手动创建-可选`, `_5-验证与常见问题`) that the `07-12` batch had left unresolved after translating those headings, so a repo-wide fragment-link sweep now reports zero broken links; the pre-existing `<a id="perf-delivery-quickstart"></a>` anchor is unchanged and `docs/gpu_environment_assets.md` still resolves; heading level sequences, table shapes, link/image target multisets, fence counts, and HTML tag counts match the baseline, with the only structural deltas being the two added anchors (+4 lines) in `experiment_assets.md`; `intro.md` keeps the source U+3000 ideographic space in the topic-type blockquote, matching the `agent`/`memory_performance_tuning` precedent; H1s `01`–`07` keep numeric prefixes with natural English titles, `intro` uses `# Performance Optimization`, and `casebook`/`glossary`/`walkthrough`/`quickstart` use natural English titles; terminology follows `performance_analysis` (guardrail, exposed time, critical path, capacity gate, fixed-workload gain, single-candidate gate); all 13 mirrors regenerated with `sync_docs_navigation.py --topic performance_optimization --prune` (0 stale pruned, 0 out-of-scope rewrites) plus `--topic performance_analysis` for the anchor repair (only its `quickstart.md` mirror changed); `check_source_docs_mirror.py` and `check_chapter_links.py` pass, `check_docs_links.py` skipped (no vitepress deps); translated by five parallel subagents and independently re-validated; SVG labels and documented content drift recorded, not fixed |
| 2026-11-29 | OpenCode | M7 `07-14` (topic: post_training_optimization, 17 prose pages) | 17 | Structure diff vs HEAD (heading sequences, per-table row×column shapes, alignment rows, fence counts/bodies, link/image target multisets, math-span multisets, line/blank counts), residual-CJK scan in sources and mirrors, repo-wide fragment-link sweep, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose in 12 of 17 pages; `glossary.md` keeps its Chinese primary-term column (331 chars over 70 rows, verified byte-identical to baseline; only the five `中文主称` header cells translated) plus its `#教师反馈与独立学生训练` fragment (11); `10` (15), `casebook` (15), `experiment_assets` (29), `formula_reference` (11) and `intro` (4) / `quickstart` (7) carry only preserved link fragments and the four added compatibility anchors; added `<a id="能力提升与学生压缩使用不同参照"></a>` before the translated heading in `10`, `<a id="教师反馈与独立学生训练"></a>` in `formula_reference`, and `<a id="项目实验"></a>` / `<a id="结果版本与复现"></a>` in `experiment_assets`, so every intra-topic fragment (`casebook`→10, `glossary`→formula_reference, `intro`→experiment_assets, `quickstart`→experiment_assets) resolves; preserved the existing `sft-upgrade-conditions` (04), `verl-共享系统记录` and `stage-selection` (walkthrough) anchors and all six externally linked `pt-cpu`/`pt-sft-cuda`/`pt-rl-cuda`/`pt-verl-cuda`/`pt-distill-cuda`/`pt-delivery-cuda-quickstart` anchors referenced from dozens of Part 02 notebooks and `docs/gpu_environment_assets.md`; a repo-wide fragment sweep reports zero broken links; heading sequences, table shapes, fence bodies, link/image target multisets, and 164 inline math spans match the baseline, with the only structural deltas being the four added anchors (+2 lines each in `10` and `formula_reference`, +4 in `experiment_assets`); `intro.md` keeps the source U+3000 ideographic space in the topic-type blockquote; `01`–`10` keep the `# NN · ` prefix with natural English titles, and `intro`/`casebook`/`walkthrough` use only their English H1 halves; five ASCII double-quote pairs introduced in prose by subagents were normalized to the repository's curly-quote style; all 17 mirrors regenerated with `sync_docs_navigation.py --topic post_training_optimization --prune` (0 stale pruned, 0 out-of-scope rewrites); `check_source_docs_mirror.py` and `check_chapter_links.py` pass, `check_docs_links.py` skipped (no vitepress deps); translated by six parallel subagents and independently re-validated; SVG labels and documented content drift recorded, not fixed |
| 2026-11-29 | OpenCode | M7 `07-15` (topic: quantization_compression, 13 prose pages) + M7 close-out | 13 | Structure diff vs HEAD (heading sequences, per-table row×column shapes, alignment rows, fence counts/bodies, link/image target multisets, math-span and inline-code multisets, line/blank counts), residual-CJK scan in sources and mirrors, repo-wide fragment-link sweep, mirror check, chapter links, topic sync with `--prune` | 0 CJK in prose in 11 of 13 pages; `glossary.md` keeps its Chinese primary-term column (39 rows, verified byte-identical to baseline; only the header cell `中文主称` translated) plus one verbatim mixed-language example in the usage rules (170 CJK chars total); `experiment_assets.md` has only the two added compatibility anchors (13 chars); added `<a id="机制实验注册表"></a>` and `<a id="项目验证顺序"></a>` because `topic_discussion/inference_optimization/experiment_assets.md` and `02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb` link to those Chinese slugs; preserved all four `q-cpu`/`q-cuda-mechanism`/`q-qlora`/`q-vllm-quickstart` anchors referenced by 35 links across Part 02 notebooks and `docs/gpu_environment_assets.md`; a repo-wide fragment sweep reports zero broken links; H1s `01`–`07` keep only the English half of the source's bilingual `# NN. English \| 中文` headings (including `06`, where the Chinese half came first), and `casebook`/`experiment_assets`/`glossary`/`intro`/`quickstart`/`walkthrough` use natural English titles; a shared heading vocabulary (`Learning Questions`, `Core Mechanism`, `Selection Conditions and Validation Evidence`, etc.) was enforced across all five subagent groups; heading sequences, table shapes, fence bodies, link/image target multisets, and inline-code spans match the baseline, with the only structural deltas being the two added anchors (+4 lines) in `experiment_assets.md`; `intro.md` keeps the source U+3000 ideographic space in the topic-type blockquote; all 13 mirrors regenerated with `sync_docs_navigation.py --topic quantization_compression --prune` (0 stale pruned, 0 out-of-scope rewrites); `check_source_docs_mirror.py` and `check_chapter_links.py` pass, `check_docs_links.py` skipped (no vitepress deps); translated by five parallel subagents and independently re-validated; M7 closed at 180/180; SVG labels and documented content drift recorded, not fixed |
| 2026-11-29 | OpenCode | M8 `08-1` (team_study, 6 prose pages) + M8 close-out | 6 | Structure diff vs HEAD (heading level sequences, line/blank counts, blank-line-run distribution, leading-space and trailing-space lines, `·` bullet counts, link target multisets, `<a id>` sets), residual-CJK scan in sources and mirrors, repo-wide fragment-link sweep, mirror check, chapter links, full `--part team_study` sync | 0 CJK in 5 of 6 pages; `part2_l1_202606/intro.md` keeps 67 CJK chars that are community handles and squad names (`吃葡萄不吐葡萄皮`, `三分梦`, `月芽踏浪`, `注意力全押队`, `MoE气氛组`, `新手营`) with one-off English glosses for the three squad names, since they are proper nouns/identifiers; no inbound anchors existed, so none were added and the repo-wide fragment sweep still reports zero broken links; heading sequences, line and blank counts, blank-line-run distributions, `·` bullets and their two-space-indented continuations, the leading-space `## 6. Status` / `Completed` lines, the trailing-space lines, and all link targets match the baseline byte-for-byte; H1s translated as `# Team Study Topic`, `# Top 10 Core Fundamentals of LLM Algorithm Systems`, `# Part 2 L1 202606 Group Study Session Record`, and `# Part 2 L1/L2 202607 Group Study Cycle` (the source `口记录` typo rendered as “Session Record”; `group_topic_2.md` intentionally keeps its `##`-first structure with no H1, its ASCII-vs-full-width colons, and its uneven blank-line runs); renamed the bare `【每日竞答集锦】` label to `Daily Quiz Highlights: <url>` so it no longer parses as a malformed Markdown link; all 6 mirrors regenerated with `sync_docs_navigation.py --part team_study` (no out-of-scope changes); `check_source_docs_mirror.py` and `check_chapter_links.py` pass, `check_docs_links.py` skipped (no vitepress deps); translated by four parallel subagents and independently re-validated; M8 closed at 6/6 |
| 2026-11-29 | OpenCode | M9 `09-1` (usage guide, contributing, maintenance, page template guidelines, GPU environment assets, CNB history — 6 pages) | 6 | Structure diff vs HEAD (heading count + level sequences, per-table row×column shapes, fence counts/languages and fence bodies, ordered link/image target lists, `<a id>` sets, `---`/line/blank-line/trailing-space counts), inline-code span multisets, residual-CJK scan in all six files, repo-wide inbound-fragment sweep, local-link resolution, `git diff --check`, `check_source_docs_mirror.py`, `check_chapter_links.py` | 0 CJK in prose in all six pages; remaining CJK is only preserved anchors and Chinese link fragments (`contributing` 4, `maintenance` 32, `template_guidelines` 25); added exactly three compatibility anchors in `maintenance.md` (`#同步与验证层级`, `#常用命令`, `#模型评测与跨专题质量门槛`) so inbound links from `template_guidelines.md`, `contributing.md`, and the still-untranslated `docs/part02_result_assets.md` keep resolving — the inbound-fragment sweep reports 0 broken targets; all 20 `gpu_environment_assets.md` anchors (including the ones inside table cells), `guide.md`'s `#base-cpu`, and `template_guidelines.md`'s three anchors are byte-identical; heading levels, table shapes, fence bodies, link targets, inline-code spans, and line counts match the baseline except the three added anchor lines (+3 in `maintenance.md`), with `template_guidelines.md`'s Chinese-numeral heading prefixes rendered as Arabic (`1.`–`9.`); normalized 运行载体 to "runtime carrier" in `guide.md`; `docs/index.md`, `README.md`, the root `cnb/README.md` (M10), and all generated mirrors untouched; these pages have no generated mirror, so no regeneration was run; translated by three parallel subagents and independently re-validated. **M9 at 6/14.** |
| 2026-11-29 | OpenCode | M9 `09-2` (Part 02 result-asset contract, Part 02 visual-asset audit, cross-topic asset registry, topic visual-asset audit, three verification checklists, terminology table — 8 pages) + M9 close-out | 8 | Structure diff vs HEAD (heading count + level sequences, per-table row×column shapes, alignment rows, fence counts/languages and fence bodies, ordered link/image target lists, `<a id>` sets, `---`/line/blank-line counts), per-row cell-count check on every table, inline-code and schema-name spot checks, residual-CJK scan incl. full-width punctuation, mechanical byte-comparison of the preserved `中文规范名` / `English / 缩写` columns in `terminology.md`, repo-wide inbound-fragment sweep, local-link resolution, `git diff --check`, `check_source_docs_mirror.py`, `check_chapter_links.py` | 0 CJK in six pages; `part02_result_assets.md` keeps only 20 chars in its two preserved link fragments (`#模型评测与跨专题质量门槛`, `#project-chains-and-stable-ids--项目链与稳定身份`); `terminology.md` keeps 420 chars — 394 in the preserved Chinese term column (byte-identical to baseline across all 8 tables, only the 8 header rows translated to `Chinese canonical term \| English / abbreviation \| Recommended usage \| Avoid mixing`) plus 26 in five preserved quoted writing patterns (`中文（English）`, `激活检查点（activation checkpointing）`, `卸载`/`卸载到 CPU / NVMe`, `调用 `backward()` 执行反向传播`, `中文（English / 缩写）`) that describe the Chinese-edition convention; no inbound fragment links target any of the 8 pages, so no compatibility anchors were needed and the pre-existing `maintenance.md#模型评测与跨专题质量门槛` inbound link now resolves to a fully English page; heading sequences, per-table shapes and alignment rows, fence bodies (all `bash`/`python` commands byte-identical; only `text` flow diagrams and one Chinese `#` comment translated), link targets, line/blank counts, and cell counts match the baseline exactly (994 insertions / 994 deletions, 1:1 line replacement); H1s: `Part 02 Result Assets and Evidence Contract`, `Cross-Cutting Topic Assets and Dependency Registry`, `Verification Checklist for Fine-Tuning Projects 60–65` / `Inference Projects 66–72` / `Memory Optimization Projects 73–76`, `Terminology and Chinese–English Writing Conventions`; standardized vocabulary across the four audit/registry pages (teaching diagram, main diagram, text reduction, Chinese localization, reserved page, transition page, structural placeholder diagram, route-closure diagram, responsibility classification, manual visual review) and the topic names to the canonical `topic_discussion` H1s; these pages have no generated mirror, so no regeneration was run; `docs/index.md`, `README.md`, and the root `cnb/README.md` (M10) untouched; translated by four parallel subagents and independently re-validated. **M9 closed at 14/14.** |
| 2026-11-29 | OpenCode | M10 `10-1` (tooling and environment docs: tools README, diagram style guide, tests README, scratch README, CNB README — 5 pages) + M10 close-out | 5 | Structure diff vs HEAD (heading level sequences, ordered/unordered list counts and indentation, per-table row×column shapes and alignment rows, fence counts/languages and fence bodies, ordered link/image target lists, `<a id>` sets, line/blank-line counts), inline-code span and hex-color multisets, residual-CJK and full-width-punctuation scans, `git diff --check` | 0 CJK and 0 full-width punctuation in all five pages; structure metrics are identical to the baseline (1:1 line replacement, 155 insertions / 155 deletions); translated only human-readable text — CSS comments and the SVG `<title>`/`<desc>` placeholders in `tools/diagram_style_guide.md`, with every selector/property/value, SVG tag/attribute/coordinate, command, path, and identifier byte-identical; the default CJK font stack (`"Noto Sans CJK SC"`, `"Microsoft YaHei"`) was kept because the diagrams remain Chinese; no page has a generated mirror and no generator was run; `Chapter 0 / 1 / 2 / 3` kept as “Chapter” per the source; translated by three parallel subagents and independently re-validated. **M10 closed at 5/5.** |
| 2026-11-29 | OpenCode | M11 — regeneration and final QA | 0 new translations (28 generated mirrors rebuilt + 13 stale removed) | Full `convert_notebook.py` rebuild, full navigation sync, per-topic re-sync for five regressed topics, one-off Part 05 sub-page mirror build, `json.tool`/`nbformat` not applicable to Markdown, mirror check, chapter-link checks (docs + source), `check_docs_links.py` scan (`--skip-convert --skip-mirror-check --skip-build`), residual-CJK classifier across every in-scope source and mirror, `git diff --check`, `python -m unittest discover -s tools/tests`, second-agent spot review of one file per milestone | Full rebuild converted 218 notebooks and 36 Markdown pages and deleted 13 stale `docs/02_PyTorch_Algorithms/` pages with no source counterpart; no regenerated mirror differed from the committed translation, so the mirrors were already current. The no-arg navigation sync rewrote all topic mirrors with the plain `.ipynb → .md` rewrite, which dropped the extra `../` that `normalize_markdown_links` adds for `benchmarks/` paths; the five affected topics were re-synced with `--topic <name> --prune`, restoring byte-identical `../../../benchmarks/...` targets (recorded as Q16; tools not edited). Part 05: the four notebook mirrors were rebuilt with the standard Markdown-cell/code-cell logic but without `process_first_cell`'s filename-based title reconstruction, so the translated unnumbered H1s stay intact instead of becoming `# Inference. Service Project \| …`; the six `index.md`/`README.md` sub-pages were copied with the `sync_docs_navigation.py` rewrites; remaining CJK is only the accepted cloud banner, code string literals, and the preserved `#小模型-agentic-rl-扩展` anchor. Residual scan: 0 CJK in code comments/docstrings, 0 CJK in prose-page fences; the only non-H1 prose CJK is `docs/terminology.md` (420, preserved Chinese canonical-term column), the twelve topic glossaries (Chinese primary-term columns, 1660 total), and `team_study/part2_l1_202606/intro.md` (67, squad names/handles). `check_source_docs_mirror.py` and both `check_chapter_links.py` scopes pass. `check_docs_links.py` reports 76 broken local targets; an automated trace confirmed every one appears in the same form in the corresponding HEAD (pre-translation) source, so all are pre-existing missing assets/links, not translation regressions. Tests: 76 run, 8 skipped (“requires the CPU PyTorch foundation environment”, no torch/numpy in this interpreter), 3 failures all in `test_performance_analysis_docs.py`, which asserts Chinese headings — a known §12.5-class false positive; the test was not edited. Second-agent spot reviews covered M1–M10 (see the review note below); no translation defects were found. |

## Roadblocks and quirks

Pre-filled known items; add new ones as they appear.

| ID | Area | Observation | Action |
| --- | --- | --- | --- |
| Q1 | Generated docs | `docs/00–04`, `docs/topic_discussion`, `docs/team_study` are generated mirrors | Translate sources; regenerate; never hand-edit mirrors |
| Q2 | Homepage | `docs/index.md` is generated from the excluded `README.md` | Do not edit; preserve Chinese anchor compatibility where needed |
| Q3 | Notebook H1 | `verify.py` requires numbered `# NN. English \| Chinese` H1s in Parts 00–04 | Leave those untouched; translate Part 05 notebook H1s |
| Q4 | Validators | Several tools expect Chinese headings (`本节导读`, `## 测试`, etc.) | Treat heading/title failures as expected; do not edit tools |
| Q5 | Stale docs | `docs/02_PyTorch_Algorithms/` has stale generated pages | Do not translate; full rebuild removes them |
| Q6 | Part 05 docs | Only intro and two summary pages are synced by tooling | Produce sub-page mirrors once during M11 |
| Q7 | Diagrams | 611/649 SVGs contain Chinese text | Out of scope for now; translate alt text/captions only |
| Q8 | Cloud banner | `convert_notebook.py` injects a Chinese cloud-run block | Accepted; do not hand-edit generated output |
| Q9 | Anchors | `check_docs_links.py` ignores anchors | Manually verify changed heading anchors |
| Q10 | Code strings | Code-cell strings may be asserted elsewhere | Leave non-comment/non-docstring strings unchanged |
| Q11 | Site chrome | VitePress nav/sidebar labels in `docs/.vitepress/config.mts` remain Chinese | Out of scope for this phase |
| Q12 | Landing page | `README.md` and generated `docs/index.md` remain Chinese | English edition starts from tutorial pages; README already has an English section |
| Q13 | `verify.py` side effects | `verify.py` runs `convert_chapter0_1.py` and `convert_notebook.py --dir 03/04`, rewriting `docs/01`, `docs/03`, and `docs/04` mirrors; it also executes notebooks | Run it only as a diagnostic, then revert out-of-scope mirror changes and re-check that notebook outputs are unchanged |
| Q14 | Local Python env | The default interpreter here has no `numpy`/`torch`, so notebook-executing validators fail at import | Treat these as environment limitations, not translation defects; record the count |
| Q15 | Stored outputs | Some notebooks keep Chinese text in saved cell outputs; outputs must not be re-run or rewritten | Leave byte-identical and record the file here: 73/74/76 (02-7), 88/INF-EAGLE/INF-ITERATION-BUDGET (02-8), QUANT-QAT/TRAIN-MIXED-PRECISION-BACKWARD (02-9), PT-RL-SYSTEM/PT-ROLLOUT-LIFECYCLE/QUANT-MIXED-BIT (02-10) |
| Q16 | Navigation sync | The no-argument `sync_docs_navigation.py` rewrites every topic mirror with a plain `.ipynb → .md` replacement, which drops the extra `../` that `--topic` mode adds to `benchmarks/` links | After a full sync, re-run `sync_docs_navigation.py --topic <name> --prune` for the affected topics (inference/operator/performance_analysis/performance_optimization/post_training_optimization); do not edit the tool |
| Q17 | Broken mirror links | `check_docs_links.py` reports 76 broken local targets in `docs/`: absent benchmark result JSON/log files, the absent `authoring/**` and `asset_registry.md` pages, `87_Model_Internal_Parallel_Benchmark`, the absent `05_Operator_Optimization_Delivery` project, and several pre-existing numbering/target drifts | Every target traces to the same string in the pre-translation HEAD source, so these are not translation regressions; recorded under “Content issues” and left unfixed |
| Q18 | Tests | `tools/tests/test_performance_analysis_docs.py` asserts the Chinese headings (`1. 选择环境`, `环境与实验入口`, …) and fails after translation (2 failures + 1 IndexError derived from the same expectation) | Same false-positive class as §12.5; do not edit the test |
| Q19 | Local test env | The interpreter used for M11 has no `numpy`, `torch`, `nbformat`, or VitePress dependencies | CUDA/notebook-executing and VitePress-build checks cannot run here; their 8 unit-test skips and the skipped docs build are recorded as environment limitations |

## Decisions log

| Date | Decision | Rationale |
| --- | --- | --- |
| bootstrap | Translate sources, regenerate docs | Avoids duplicate work and docs drift |
| bootstrap | Keep numbered bilingual H1s in Parts 00–04 | Keeps `verify.py` and the docs generator working without code changes; Part 05 H1s are translated |
| bootstrap | Code cells: comments + docstrings only | Safest; avoids changing asserted strings or behavior |
| bootstrap | Exclude `README.md` and `docs/index.md` | `docs/index.md` is generated; homepage already has an English section |
| bootstrap | Accept Chinese cloud-run boilerplate | No code changes; tutorial content is still English |
| 2026-11-28 | Alphanumeric-prefixed Part 02 H1s stay byte-identical like numbered ones | Keeps the docs generator's `filename title \| Chinese subtitle` mirror title intact and matches the rest of Part 02; the single page whose H1 has no half-width ` \| ` separator (`INF-PARALLEL-DRAFTING`) is translated to English |
| 2026-11-29 | `docs/terminology.md` keeps its Chinese term column and bilingual term pairs; only explanatory prose is translated | The page is the project's canonical Chinese↔English mapping, so dropping the Chinese column would destroy the reference; matches the topic `glossary.md` precedent |
| 2026-11-29 | Docs-only pages under `docs/` are translated in place with no generator run | They have no generated mirror; `convert_notebook.py` and `sync_docs_navigation.py` never write them |
| 2026-11-29 | Part 05 notebook mirrors keep their translated, unnumbered H1; the filename-based title reconstruction is skipped | `process_first_cell` would rewrite `# Inference Service Delivery Project` as `# Inference. Service Project \| …` and re-inject a Chinese subtitle; the one-off M11 conversion applies only link normalization, python code fences, and the accepted cloud banner |
| 2026-11-29 | A full navigation sync is followed by `--topic … --prune` for the five topics that carry `benchmarks/` links | The no-arg sync path does not apply `normalize_markdown_links`' extra `../` rewrite for `benchmarks/`, so the per-topic run is needed to keep mirror links resolvable (Q16) |
| bootstrap | No separate manifest | `PROGRESS.md` is the single status source |

## Glossary additions

Add new terms discovered during translation. Later, merge them into
`docs/terminology.md` during M9.

| Chinese | English / abbreviation | Where first seen | Notes |
| --- | --- | --- | --- |
| 显存账本 | memory ledger | `00_Prerequisites/0E.md`, `18_Memory_Profiling_and_Optimization` | Matches the `Unified_Training_Memory_Ledger` naming in Part 02 |
| 对象驻留 | object residency | `00_Prerequisites/0E.md` | Lifecycle of objects that stay resident in memory |
| 复测 | re-measurement | `00_Prerequisites/0E.md` | Re-running a measurement to confirm a change or regression |
| 上游梯度 | upstream gradient | `00_Prerequisites/0B.md` | Already in `docs/terminology.md`; used consistently |
| 梯度边界 | gradient boundary | `00_Prerequisites/08_PyTorch_Grad_Hygiene_and_No_Grad` | Distinguishes `train/eval`, `no_grad`, `detach`, and `requires_grad` |
| 保序 / 内容守恒 | content conservation | `00_Prerequisites/06_PyTorch_Tensor_Layout_and_Indexing` | Used for reshape/index checks preserving elements |
| 分桶 | bucketing | `01_Hardware_Math_and_Systems/27_Communication_Scheduling_Optimization` | Gradient bucket size versus launch count in communication scheduling |
| 线程槽 / 逻辑元素槽 | thread slot / logical element slot | `01_Hardware_Math_and_Systems/15_CUDA_Execution_Model`, `18_Triton_Block_Model` | Slots are not physical threads or lanes; kept distinct from occupancy |
| 容量候选 / 硬门槛 | capacity candidate / hard gate | `01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework` | Constraint-first screening before benchmarking |
| 可见性 | visibility | `01_Hardware_Math_and_Systems/16_Warp_Block_SharedMemory_Basics` | Shared-memory write/read ordering conditions |
| 守卫 | guard | `01_Hardware_Math_and_Systems/30_Dynamic_Shape_Handling` | Applicability check on shapes, strides, types, or program state; a guard failure is not a compile error |
| 图中断 | graph break | `01_Hardware_Math_and_Systems/30_Dynamic_Shape_Handling` | Capture cannot continue across part of the program; distinct from a shape-cache miss |
| 算子合法化 | operator legalization | `01_Hardware_Math_and_Systems/32_TVM_MLIR_Deep_Practice` | Stage that checks whether operators and dtypes can enter the target |
| 逐层降级 | progressive lowering | `01_Hardware_Math_and_Systems/32_TVM_MLIR_Deep_Practice` | Successive IR-level lowering along the compile chain |
| 可执行契约 | executable contract | `01_Hardware_Math_and_Systems/34_Heterogeneous_Accelerators_and_Runtime_Constraints` | Declared device/runtime conditions versus actual loading and execution |
| 工程收口 | engineering closure | `02_PyTorch_Algorithms/2_10.md` | Closing a Part with comparable, reproducible project evidence |
| 留一基线 | leave-one-out baseline | `02_PyTorch_Algorithms/2_5.md` | Group baseline that excludes the current answer |
| 语义编号 / 语义 ID | semantic ID | `02_PyTorch_Algorithms/2_8.md`, `2_10.md` | Stable project identifier that survives file renumbering |
| 候选拓扑 | candidate topology | `02_PyTorch_Algorithms/2_6.md` | Draft structure of a speculative generation scheme |
| 训练状态驻留 | training-state residency | `02_PyTorch_Algorithms/2_3.md`, `2_9.md` | Where optimizer state, gradients, and parameters reside |
| CPU 主线 | CPU mainline | `02_PyTorch_Algorithms/00–14` notebooks | CPU-first execution path; `CPU-first` is kept when it appears as a display metadata value |
| 题目区 | problem area | `02_PyTorch_Algorithms/02`, `08`, `11`, `14` | Exercise section that learners complete before the reference answer |
| 硬件倍数对齐 | hardware multiple alignment | `02_PyTorch_Algorithms/02_SwiGLU_Activation` | Rounding an intermediate width up to a hardware-friendly multiple |
| 有效更新 | effective update | `02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment` | One optimizer parameter write-back after a complete logical batch; the unit counted by the scheduler and records |
| 逻辑批次 | logical batch | `02_PyTorch_Algorithms/02`, `13`, `15` | All samples that jointly contribute to one effective update |
| 隐式奖励 | implicit reward | `02_PyTorch_Algorithms/17_DPO_Loss_Tutorial` | Policy-minus-reference response score used by DPO |
| 组内优势 | intra-group advantage | `02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial` | Reward advantage normalized within a candidate group |
| 代理比率 | proxy ratio | `02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial` | Response-level ratio used to approximate the per-token policy ratio |
| 词元 | token | `02_PyTorch_Algorithms/15`, `17`, `18` | Text unit; identifiers such as `Token` in code stay unchanged |
| 码点 | code point | `02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization` | NF4 lookup-table representative values |
| 反量化 | dequantization | `02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization` | Restoring approximate weights from codes and scales |
| 驻留显存 | resident memory | `02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization` | Memory held across the step, as opposed to peak memory |
| 长度账本 | length ledger | `02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning` | Per-length-bucket record of sample counts and tokens |
| 受控截断 | controlled truncation | `02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning` | Truncating overflow samples under an explicit policy |
| 边界隔离序列拼接 | boundary-isolated sequence packing | `02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning` | Packing samples without crossing sample boundaries |
| 基数树 | radix tree | `02_PyTorch_Algorithms/34_SGLang_RadixAttention` | Prefix tree with compressed edges |
| 连续接受长度 | consecutive acceptance length | `02_PyTorch_Algorithms/35_Multi_Token_Decoding` | Number of consecutive MTP candidates accepted |
| 有序候选块 | ordered candidate block | `02_PyTorch_Algorithms/35_Multi_Token_Decoding` | Candidates ordered by prediction depth |
| 预测深度 | prediction depth | `02_PyTorch_Algorithms/35_Multi_Token_Decoding` | Future-position offset produced by an MTP module |
| 等待老化 | wait aging | `02_PyTorch_Algorithms/36_Decode_Scheduling` | Priority gained by a request the longer it waits |
| 准入 | admission | `02_PyTorch_Algorithms/32`, `33`, `36` | Deciding whether data, a stage, or a request may proceed |
| 失败切片 | failure slice | `02_PyTorch_Algorithms/33_Fine_Tuning_Readiness` | Failure subgroup used for stage admission |
| 布局连续性 | layout continuity | `02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim` | Intermediate activation stays sharded between paired TP layers |
| 分片连续性 | shard continuity | `02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim` | Same shard range is consumed without restoring the full tensor |
| 阶段 owner / 参数 owner | stage owner / parameter owner | `02_PyTorch_Algorithms/27_ZeRO_Optimizer_Sim` | Which rank holds a pipeline stage or the authoritative parameter |
| 容量账本 | capacity ledger | `02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control` | Per-request block accounting across the cache lifecycle |
| 尾块 | tail block | `02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control` | Partially filled block that decode appends to |
| 在途访问 | in-flight access | `02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control` | Access that keeps a shared prefix alive |
| 整段预填充 | whole prefill | `02_PyTorch_Algorithms/38_Prefill_Decode_Scheduling` | Prefill run as one uninterrupted chunk |
| 活跃解码流 | active decode stream | `02_PyTorch_Algorithms/38_Prefill_Decode_Scheduling` | Requests currently decoding alongside prefill |
| 单轮词元预算 | single-iteration token budget | `02_PyTorch_Algorithms/38_Prefill_Decode_Scheduling` | Token capacity one scheduling iteration may consume |
| 校准协议 | calibration protocol | `02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization` | Fixed calibration-input contract used to compare methods |
| 逐组表示 | per-group representation | `02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization` | Group-wise scale and integer code layout |
| 显著性代理 | saliency proxy | `02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization` | Teaching approximation of channel importance |
| 搬运量 | moved volume | `02_PyTorch_Algorithms/42_Activation_Offload` | Bytes or tensors moved between memory tiers |
| 暴露时间 | exposed time | `02_PyTorch_Algorithms/42_Activation_Offload` | Transfer time not hidden behind computation |
| 阶段显存 | phase memory | `02_PyTorch_Algorithms/42_Activation_Offload` | Peak memory of a single training phase |
| 访问范围 | access range | `02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention` | Historical positions a query may read |
| 连接账本 | connection ledger | `02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention` | Accounting of realized attention connections |
| 选择性稀疏 | selective sparsity | `02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention` | Sparsity chosen by content or retrieval |
| 路由偏斜 | routing skew | `02_PyTorch_Algorithms/46_MoE_Expert_Parallel` | Uneven token load across experts |
| 专家放置 | expert placement | `02_PyTorch_Algorithms/46_MoE_Expert_Parallel` | Assignment of experts to ranks or devices |
| 往返字节 | round-trip bytes | `02_PyTorch_Algorithms/46_MoE_Expert_Parallel` | Dispatch plus combine traffic for a route |
| 服务分层 | serving tier | `02_PyTorch_Algorithms/39_Hetero_PD_and_Serving_Tiers` | Role split between heterogeneous serving nodes |
| 热点归因 | hotspot attribution | `02_PyTorch_Algorithms/48_Communication_Hotspots_and_Mitigation` | Assigning a communication hotspot to a cause |
| 统计桶 | statistics bucket | `02_PyTorch_Algorithms/48_Communication_Hotspots_and_Mitigation` | Grouping key for aggregated communication statistics |
| 切分对象 | partitioning object | `02_PyTorch_Algorithms/49_Parallelism_Strategy_Selection` | What a parallel strategy actually splits: training state, intra-layer tensor, layers, sequence, experts, or requests |
| 饱和率 | saturation rate | `02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error` | Share of values clipped by the chosen quantization range |
| 恢复误差 | recovery error | `02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error` | Dequantization error measured against the full-precision value |
| 偏好窗口 | preference window | `02_PyTorch_Algorithms/51_Online_DPO` | Fixed set of preference pairs consumed by one DPO update |
| 版本差 | version gap | `02_PyTorch_Algorithms/51_Online_DPO` | Difference between the generating policy version and the current target policy version |
| 参数位移 | parameter displacement | `02_PyTorch_Algorithms/55_Training_Update_Dynamics` | Change written into the weights by one effective update |
| 能力保留 | retention | `02_PyTorch_Algorithms/56_Continual_Pretraining_and_Retention` | Preservation of prior capabilities during continual pretraining |
| 异轴量化 | axis-specific quantization | `02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies` | Key and Value aggregate their ranges along different dimensions |
| 高精度残留窗口 | high-precision residual window | `02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies` | Recent tokens kept in high precision alongside the quantized cache |
| 量化基段 / 残留段 | quantized base segment / residual segment | `02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies` | The low-precision body and the high-precision tail of the KV Cache |
| 转存 | flush | `02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies` | Moving the residual window into the quantized base segment |
| 恢复尺度 | restoration scale | `02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies` | Scale used to restore quantized values before attention |
| 质量等价带 | quality-equivalence band | `02_PyTorch_Algorithms/63_LoRA_Variants_Benchmark` | Pre-specified loss-difference band inside which the cheaper configuration is preferred |
| 配对重复 | paired repeat | `02_PyTorch_Algorithms/63`, `65` | Repeated measurement runs compared item by item across baseline and candidate |
| 容量阶梯 | capacity ladder | `02_PyTorch_Algorithms/65_QLoRA_Selection_Project` | Micro-batch rungs measured until the first OOM |
| 低比特激活状态 | low-bit activation state | `02_PyTorch_Algorithms/65_QLoRA_Selection_Project` | Evidence that the NF4 path was actually loaded rather than estimated |
| 采用状态 | adoption status | `02_PyTorch_Algorithms/67`, `70`, `71` | `accept` / `tune` / `reject` outcome of a candidate comparison |
| 证据闸门 | evidence gate | `02_PyTorch_Algorithms/65`, `71` | Gate that admits a candidate only when real, non-estimated evidence is complete |
| 缓存身份 | cache identity | `02_PyTorch_Algorithms/69_Prefix_Caching_Benchmark` | Identities affecting K/V computation and sharing permission for prefix reuse |
| 连续前缀命中 | continuous prefix hit | `02_PyTorch_Algorithms/69_Prefix_Caching_Benchmark` | Hits that start at block 0 and cannot skip an earlier miss |
| 状态账本 | state ledger | `02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark` | Theoretical accounting of attention history stored per architecture |
| 部署交接 | deployment handoff | `02_PyTorch_Algorithms/67`, `72` | Manifest handing a validated service configuration to the next stage |
| 回滚基线 | rollback baseline | `02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison` | Previous service configuration kept for rollback |
| 候选准入 | candidate qualification | `02_PyTorch_Algorithms/74_Profiling_Driven_End_to_End_Optimization` | Admitting a profiling-derived candidate only after evidence and re-measurement |
| 证据等级 | evidence level | `02_PyTorch_Algorithms/77`, `82` | Strength of a claim: theoretical, observational, or measured on the same workload |
| 长程覆盖 | long-range coverage | `02_PyTorch_Algorithms/78_Attention_Access_Pattern_Benchmark` | Whether distant positions stay reachable under an access pattern |
| 逐 rank 状态账本 | per-rank state ledger | `02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark` | Per-rank accounting of parameters, gradients, and optimizer state |
| 加载闸门 | load gate | `02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project` | Gate that requires a real backend load result before deployment admission |
| 候选包 | candidate bundle | `02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project` | Weights, configuration, tokenizer, and manifest proposed as one artifact |
| 服务 Profile | serving Profile | `02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark` | Combination of request pressure and service goal used as one measurement scenario |
| 有效更新吞吐 | effective update throughput | `02_PyTorch_Algorithms/85_GRPO_Groupwise_Alignment_Project` | Valid updates completed per unit time, counting only groups that yield an advantage |
| 组内至少一个通过率 | at-least-one pass rate | `02_PyTorch_Algorithms/85_GRPO_Groupwise_Alignment_Project` | Share of groups where at least one sampled response passes the verifier |
| 可验证问题 | verifiable question | `02_PyTorch_Algorithms/85_GRPO_Groupwise_Alignment_Project` | Prompt whose answer a rule-based verifier can score |
| 证据新鲜度 | evidence freshness | `02_PyTorch_Algorithms/86_DPO_Online_Benchmark` | Whether feedback or trajectories still match the current policy version |
| 生命周期检查 | lifecycle check | `02_PyTorch_Algorithms/86_DPO_Online_Benchmark` | Check that a candidate comes from the current baseline and can recover after failure |
| 注意力—FFN 解耦 | Attention–FFN disaggregation / AFD | `02_PyTorch_Algorithms/INF-AFD_Attention_FFN_Disaggregation` | Placing attention and FFN/expert roles on separate worker groups |
| 角色拓扑 | role topology | `02_PyTorch_Algorithms/INF-AFD_Attention_FFN_Disaggregation` | Rank layout of the attention and FFN worker groups |
| 载荷 | payload | `02_PyTorch_Algorithms/INF-AFD`, `INF-MOE-EXECUTION` | Activation and routing metadata crossing a role boundary |
| 能力矩阵 | capability matrix | `02_PyTorch_Algorithms/INF-AFD`, `INF-EXECUTION-DISPATCH` | Per-backend support facts that gate a deployment candidate |
| 执行分派 | execution dispatch | `02_PyTorch_Algorithms/INF-EXECUTION-DISPATCH` | Choosing the fused, compiled, or eager path for a candidate |
| 回退 | fallback | `02_PyTorch_Algorithms/INF-EXECUTION-DISPATCH` | Falling back to eager execution when a capability gate fails |
| 词元分组 | token grouping | `02_PyTorch_Algorithms/INF-MOE-EXECUTION` | Permuting route assignments by expert before expert execution |
| 专家批量执行 | expert batch execution | `02_PyTorch_Algorithms/INF-MOE-EXECUTION` | One expert processing a batch of its assigned rows |
| 运行拐点 | operating knee | `02_PyTorch_Algorithms/INF-ITERATION-BUDGET` | First batch rung where latency violates the bound or the gain saturates |
| 单轮工作量 | single-iteration workload | `02_PyTorch_Algorithms/INF-CONTINUOUS-BATCHING` | Tokens one scheduling iteration may consume |
| 候选树 | candidate tree | `02_PyTorch_Algorithms/INF-EAGLE` | Tree of draft candidates extended and verified together |
| 特征草稿器 | feature drafter | `02_PyTorch_Algorithms/INF-EAGLE` | Lightweight drafter operating on fused hidden features |
| 并行草稿 | parallel drafting | `02_PyTorch_Algorithms/INF-PARALLEL-DRAFTING` | Producing a block of candidates in one pass |
| 连续置信前缀 | consecutive confidence prefix | `02_PyTorch_Algorithms/INF-PARALLEL-DRAFTING` | Prefix accepted while the confidence stays above the threshold |
| 在策略蒸馏 | on-policy distillation | `02_PyTorch_Algorithms/DISTILL-OPD` | Student samples trajectories from its own policy; a frozen teacher scores them |
| 完成区掩码 | completion-region mask | `02_PyTorch_Algorithms/DISTILL-OPD` | Mask selecting generated completion tokens for the distillation loss |
| 广义 JSD | generalized JSD | `02_PyTorch_Algorithms/DISTILL-OPD` | Interpolated KL/JSD objective between teacher and student |
| 分层计划 | layer schedule | `02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY` | Which layers keep attention and which use recurrent state |
| 混合记忆 | hybrid memory | `02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY` | Attention plus recurrent/SSM layers in one model |
| 潜在状态 | latent state | `02_PyTorch_Algorithms/ARCH-MLA` | Compressed historical content representation |
| 吸收式路径 | absorbed path | `02_PyTorch_Algorithms/ARCH-MLA` | Folding the projection into the query/key path instead of materializing K/V |
| 蒸馏学生交付 | distilled student delivery | `02_PyTorch_Algorithms/88_Distilled_Student_Delivery_Project` | Handing a distilled student artifact to the next stage |
| 配对净胜数 | paired net win count | `02_PyTorch_Algorithms/88_Distilled_Student_Delivery_Project` | Win/loss difference over paired evaluation items |
| 质量保留 | quality retention | `02_PyTorch_Algorithms/88_Distilled_Student_Delivery_Project` | Share of the teacher's quality kept by the student |
| 请求生命周期 | request lifecycle | `02_PyTorch_Algorithms/INF-REQUEST-LIFECYCLE` | States and events from request arrival to termination |
| 状态交接 | state handoff | `02_PyTorch_Algorithms/INF-SERVING-OVERLAP` | Passing KV state, ownership, and metadata between serving roles |
| 传输—计算重叠 | transfer–compute overlap | `02_PyTorch_Algorithms/INF-SERVING-OVERLAP` | Hiding transfer time behind computation |
| 上下文并行 | context parallelism / CP | `02_PyTorch_Algorithms/PAR-CONTEXT` | Splitting the sequence across ranks that exchange K/V |
| 序列并行 | sequence parallelism | `02_PyTorch_Algorithms/PAR-CONTEXT` | Distributing sequence-wise work such as normalization and MLP activations |
| Device Mesh | device mesh | `02_PyTorch_Algorithms/PAR-MODEL-INTERNAL` | Multi-dimensional rank layout over the parallel axes |
| 副本路由 | replica routing | `02_PyTorch_Algorithms/PAR-REPLICA` | Choosing a serving replica for each request |
| 代价转移 | cost transfer | `02_PyTorch_Algorithms/PERF-CANDIDATE` | New cost introduced when one resource bottleneck is relieved |
| 候选筛选 | candidate screening | `02_PyTorch_Algorithms/PERF-CANDIDATE` | Admitting a change by target, quality, and budget |
| 组合边际 | composition margin | `02_PyTorch_Algorithms/PERF-COMPOSITION` | Added benefit of a combination over the best single item |
| 合格回退 | eligible fallback | `02_PyTorch_Algorithms/PERF-COMPOSITION` | Single item that still satisfies all gates after a rollback |
| 再归因 | re-attribution | `02_PyTorch_Algorithms/PERF-COMPOSITION` | Reassigning the bottleneck after a strategy combination |
| 装箱 | packing | `02_PyTorch_Algorithms/PERF-INPUT` | Placing multiple samples into one fixed-capacity sequence container |
| 填充率 | padding ratio | `02_PyTorch_Algorithms/PERF-INPUT` | Share of container positions that carry no real input |
| 供给不足 | supply shortfall | `02_PyTorch_Algorithms/PERF-INPUT` | Input pipeline cannot keep the compute stage fed |
| 有限队列反压 | finite-queue backpressure | `02_PyTorch_Algorithms/PERF-IO` | Waiting produced when a bounded queue is full |
| 配对重测 | paired re-measurement | `02_PyTorch_Algorithms/PERF-REGRESSION` | Repeating baseline and candidate runs as matched pairs |
| 算术强度 | arithmetic intensity | `02_PyTorch_Algorithms/PERF-ROOFLINE` | FLOPs per byte moved, deciding the roofline regime |
| 资源上界 | resource ceiling | `02_PyTorch_Algorithms/PERF-ROOFLINE` | Compute or bandwidth limit of the current machine |
| 伪量化 | fake quantization | `02_PyTorch_Algorithms/QUANT-QAT` | Simulating low-bit rounding in the forward pass |
| 直通估计器 | straight-through estimator / STE | `02_PyTorch_Algorithms/QUANT-QAT` | Passing the upstream gradient through a non-differentiable quantizer |
| 统计观察器 | statistical observer | `02_PyTorch_Algorithms/QUANT-QAT` | Running min/max statistics used to fix QAT ranges |
| 梯度反缩放 | gradient unscale | `02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD` | Dividing scaled gradients by the loss scale before the update |
| 主权重 | master weights | `02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD` | FP32 parameter copy kept by mixed-precision training |
| 事件时间线 | event timeline | `02_PyTorch_Algorithms/PERF-TRACE` | Timestamped events used to derive waits and the critical path |
| 串行通道 | serial lane | `02_PyTorch_Algorithms/PERF-TRACE` | A resource that executes its events one at a time |
| 完成链 | completion chain | `02_PyTorch_Algorithms/PERF-TRACE` | Backward chain from the last event through its predecessors |
| 奖励归因 / 信用分配 | credit assignment | `02_PyTorch_Algorithms/PT-AGENTIC-RL` | Attributing task, process, safety, or cost feedback to model actions |
| 阶段准入 | stage admission | `02_PyTorch_Algorithms/PT-AGENTIC-RL`, `PT-ROLLOUT-LIFECYCLE` | Deciding whether a trajectory may advance to the next training stage |
| 成对奖励损失 | pairwise reward loss | `02_PyTorch_Algorithms/PT-REWARD-MODEL` | Bradley–Terry-style loss over a preferred/rejected pair |
| 留出校准 | held-out calibration | `02_PyTorch_Algorithms/PT-REWARD-MODEL` | Fitting temperature on a held-out split without touching weights |
| 过度优化 | overoptimization | `02_PyTorch_Algorithms/PT-REWARD-MODEL` | Reward score rises while hidden quality stops improving |
| 终局奖励 | terminal reward | `02_PyTorch_Algorithms/PT-REWARD-SIGNAL` | Task reward placed at the terminal action position |
| 塑形奖励 | shaped reward | `02_PyTorch_Algorithms/PT-RLOO` | External reward minus the Reference KL penalty |
| 共置 / 分离部署 | colocated / disaggregated deployment | `02_PyTorch_Algorithms/PT-RL-SYSTEM` | Roles sharing a stage or split across worker pools |
| 统一处理率 | unified throughput | `02_PyTorch_Algorithms/PT-RL-SYSTEM` | End-to-end prompts or updates completed per unit time across roles |
| 轨迹准入 | rollout admission | `02_PyTorch_Algorithms/PT-ROLLOUT-LIFECYCLE` | Admitting a trajectory only if its version and policy stay compatible |
| 版本滞后 | version lag | `02_PyTorch_Algorithms/PT-ROLLOUT-LIFECYCLE` | Distance between the generating policy version and the current one |
| 行为偏离 | behavior divergence | `02_PyTorch_Algorithms/PT-ROLLOUT-LIFECYCLE` | How far the current policy's behavior has moved from the sampling policy |
| 任务蓝图 | task blueprint | `02_PyTorch_Algorithms/PT-SYNTHETIC-DATA` | Capability goal, input scope, and success conditions fixed before generation |
| 模板复写 | template rewriting | `02_PyTorch_Algorithms/PT-SYNTHETIC-DATA` | Generation that swaps a few words without adding a new task requirement |
| 验证准入 | verifier admission | `02_PyTorch_Algorithms/PT-SYNTHETIC-DATA` | Admit/review/reject decision driven by verifier evidence |
| 混合位宽 | mixed-bit allocation | `02_PyTorch_Algorithms/QUANT-MIXED-BIT` | Assigning different bit widths to layers under one error protocol |
| 保护预算 | protection budget | `02_PyTorch_Algorithms/QUANT-MIXED-BIT` | Capacity reserved to keep protected layers above a minimum bit width |
| 位宽升级 | bit-width upgrade | `02_PyTorch_Algorithms/QUANT-MIXED-BIT` | Raising a layer's precision when the error drop justifies the capacity |
| Triton program | Triton program | `03_Triton_Kernels/3_1` | Launch unit mapped to blocks and elements; kept as `program` in code |
| 尾块 | tail block | `03_Triton_Kernels/3_1`, `3_2` | Final block that covers a partial tile and needs masking |
| tiling | tiling | `03_Triton_Kernels/3_2`, `3_3` | Splitting a computation into block-sized tiles |
| 任务分配 | task assignment | `03_Triton_Kernels/3_2` | Deciding how many programs cover the output tiles |
| 块表 | block table | `03_Triton_Kernels/3_3` | Indirection mapping logical KV blocks to physical storage |
| 编译产物 | compilation artifact | `03_Triton_Kernels/3_5` | Specialized code and metadata produced for one kernel configuration |
| 特化 | specialization | `03_Triton_Kernels/3_5` | Per-shape or per-configuration compiled variant |
| fullgraph | fullgraph | `03_Triton_Kernels/3_5` | `torch.compile` full-graph capture mode; kept as an identifier |
| 分段核对 | segmented check | `03_Triton_Kernels/3_5` | Comparing intermediate segments instead of only the final output |
| 网格 | grid | `03_Triton_Kernels/01` | Launch configuration that lists the Programs for one kernel launch |
| 偏移 | offsets | `03_Triton_Kernels/01` | Element offsets relative to a pointer |
| 部分和 | partial sum | `03_Triton_Kernels/05`, `06` | Accumulator for one output tile along the K dimension |
| 流水级 | pipeline stage | `03_Triton_Kernels/06` | Software-pipeline depth used by a kernel configuration |
| 候选配置 | candidate configuration | `03_Triton_Kernels/09` | Block size, warp count, and stage count searched by autotuning |
| 原位写回 | in-place write-back | `03_Triton_Kernels/10` | Writing results back to the same positions that were read |
| 算子环境 | operator environment | `03_Triton_Kernels/01`–`10` | The `OPERATOR`/`triton-environment` quickstart environment |
| 在线 Softmax | online Softmax | `03_Triton_Kernels/11`, `13` | Streaming Softmax that merges each block into a running maximum and running sum |
| 逻辑块 / 物理页 | logical block / physical page | `03_Triton_Kernels/13` | Paged KV lookup: logical block number indexes the page table, physical page holds the data |
| 适配器路由 | adapter routing | `03_Triton_Kernels/15` | Per-row selection of the LoRA adapter used for the low-rank increment |
| 低秩增量 | low-rank increment | `03_Triton_Kernels/15` | `B(Ax)` contribution added by one adapter |
| 逐向量量化 | per-vector quantization | `03_Triton_Kernels/16` | One scale and signed code per KV vector |
| 特化条件 | specialization condition | `03_Triton_Kernels/18` | Compile-time constants and device that select one compiled artifact |
| 编译对象 | compiled object | `03_Triton_Kernels/18` | The artifact returned by the Triton JIT for one specialization |
| 暴露等待 | exposed wait | `04_CUDA_and_System_Optimization/4_4.md` | Communication or transfer time not hidden behind computation |
| 活跃／预留显存 | active / reserved memory | `04_CUDA_and_System_Optimization/4_3.md` | Live allocation versus cached reservation reported by the allocator |
| 工作集 | working set | `04_CUDA_and_System_Optimization/4_5.md` | Data a deployment must hold at the target business volume |
| 准备成本 | preparation cost | `04_CUDA_and_System_Optimization/intro.md`, `4_5.md` | One-time conversion and setup cost before steady-state use |
| 字地址 | word address | `04_CUDA_and_System_Optimization/04` | 32-bit word index used to derive a shared-memory bank number |
| 行跨度 | row stride | `04_CUDA_and_System_Optimization/04`, `07` | Number of elements between the starts of adjacent rows |
| bank 映射 | bank mapping | `04_CUDA_and_System_Optimization/04` | Mapping a word address to a shared-memory bank |
| 驻留上界 | residency upper bound | `04_CUDA_and_System_Optimization/05` | Tightest limit on resident blocks after intersecting resource bounds |
| 可驻留块数 | resident block count | `04_CUDA_and_System_Optimization/05` | Blocks the device can hold concurrently under a resource configuration |
| 驱动预留共享空间 | driver-reserved shared space | `04_CUDA_and_System_Optimization/05` | Per-block shared-memory overhead reserved by the driver |
| 提交份额 | submission share | `04_CUDA_and_System_Optimization/11` | Host submission time as a share of the serial completion-time model |
| 回放候选 | replay candidate | `04_CUDA_and_System_Optimization/11` | Workflow that passes repeatability, buffer-stability, and submission-share screening |
| 分配器缓存 | allocator cache | `04_CUDA_and_System_Optimization/12` | Reserved-but-free blocks retained by the caching allocator |
| 就地归约 | in-place reduction | `04_CUDA_and_System_Optimization/13` | Collective that writes the reduced result back into an input buffer |
| 梯度桶 | gradient bucket | `04_CUDA_and_System_Optimization/15` | Group of gradients whose readiness triggers one communication launch |
| 暴露通信 | exposed communication | `04_CUDA_and_System_Optimization/15` | Communication time not covered by computation on the critical path |
| 单腿传输 | single-leg transfer | `04_CUDA_and_System_Optimization/17` | One segment of a multi-hop state transfer (NVMe → host → GPU) |
| 数据就绪时间 | data-ready time | `04_CUDA_and_System_Optimization/17` | Time at which a consumer can begin using transferred state |
| 证据适用性 | evidence applicability | `04_CUDA_and_System_Optimization/19` | Whether a recorded measurement applies to the current workload and configuration |
| 合格请求 | qualified request | `04_CUDA_and_System_Optimization/19` | Request counted in the cost denominator after service and quality screening |
| 交付决策 | delivery decision | `05_Integrated_Projects_and_Decisions` | Recorded `accept` / `tune` / `reject` outcome for one project candidate |
| 预注册指标 | preregistered metric | `05_Integrated_Projects_and_Decisions` | Metric and threshold fixed before the measurement is run |
| 独立准入 | independent admission | `05_Integrated_Projects_and_Decisions/01` | Check of input identity and asset availability before paired measurement |
| 配对复测 | paired re-measurement | `05_Integrated_Projects_and_Decisions/01` | Baseline and candidate measured under the same workload and request set |
| 交接清单 | handoff checklist | `05_Integrated_Projects_and_Decisions/01`, `02` | Optional record of a candidate's source from an upstream Part 02 project |
| 结论边界 | conclusion boundary | `05_Integrated_Projects_and_Decisions` | Task, budget, and workload scope within which a project result holds |
| 开放实践 | open practice | `05_Integrated_Projects_and_Decisions` | Exploratory project track for other models, hardware, or scenarios |
| 专题路线 | topic roadmap | `topic_discussion/intro.md` | Cross-Part navigation layer for paths, topics, and evidence |
| 学习路线 | learning path | `topic_discussion/intro.md` | Goal-oriented sequence of topics and projects |
| 横向工程专题 | cross-cutting engineering topic | `topic_discussion/intro.md` | Engineering topic that serves several main learning paths |
| 领域专题 | domain topic | `topic_discussion/intro.md` | Application-domain path such as Agents or multimodality |
| 模型角色 | model role | `topic_discussion/intro.md` | Baseline, compatibility, performance, or production role assigned to a model |
| 执行栈 | execution stack | `topic_discussion/intro.md` | Model runtime/tool stack such as Transformers, vLLM, SGLang, llama.cpp, or TensorRT-LLM |
| 智能体任务问题链 | agent task question chain | `topic_discussion/agent/walkthrough.md` | End-to-end chain from task goal through actions and feedback to an adoption judgment |
| 就绪队列 | ready queue | `topic_discussion/agent` | Tasks whose dependencies are complete and can be scheduled |
| 验证分流 | validation triage | `topic_discussion/agent` | Routing candidate trajectories into accepted, repairable-failure, or rejected sets |
| 可修复失败 | repairable failure | `topic_discussion/agent` | Failure that can be retried or compensated without invalidating the trajectory |
| 受控环境 | controlled environment | `topic_discussion/agent` | Execution environment with fixed permissions, dependencies, resources, and reset rules |
| 幂等 | idempotency | `topic_discussion/agent` | Property that repeating an action does not duplicate its side effects |
| 提交点 | commit point | `topic_discussion/agent` | State boundary after which a retry can safely resume |
| 重规划 | replanning | `topic_discussion/agent` | Revising the remaining actions after a failure or new observation |
| 终态验证 | terminal-state validation | `topic_discussion/agent` | Checking the final state against the task's success conditions |
| 工作负载卡 | workload card | `topic_discussion/agent/experiment_assets.md` | Fixed task, tool, and success-condition record used as a comparison control |
| 有效更新 | effective update | `topic_discussion/backpropagation_training_mechanism/03` | One logical parameter update after loss reduction, accumulation, and precision decisions |
| 局部反向 | local backward | `topic_discussion/backpropagation_training_mechanism/02` | Backward computation attached to one forward operator |
| 训练状态生命周期 | training-state lifecycle | `topic_discussion/backpropagation_training_mechanism/04` | When parameters, activations, gradients, and optimizer state are created, kept, and released |
| 峰值账本 | peak ledger | `topic_discussion/backpropagation_training_mechanism/04` | Accounting of state that coexists at the memory peak |
| 重算 | recomputation | `topic_discussion/backpropagation_training_mechanism/05` | Recomputing forward state instead of keeping it resident |
| 领域续训 | domain continued training | `topic_discussion/backpropagation_training_mechanism/06` | Continued pretraining on domain data, distinct from general continual pretraining |
| 并行度乘积 | parallelism product | `topic_discussion/communication_parallelism` | Product of DP, TP, PP, and other parallel axes |
| 最慢 rank 时间 | max-rank time | `topic_discussion/communication_parallelism` | Completion time of the slowest participating rank |
| 整组调度 | gang scheduling | `topic_discussion/communication_parallelism` | Scheduling all ranks of a job together so none starts without the others |
| 放置组 | placement group | `topic_discussion/communication_parallelism` | Grouping of ranks or resources for coordinated placement |
| 链路域 | link domain | `topic_discussion/communication_parallelism` | Scope of devices sharing a communication link or fabric |
| 扩展效率 | scaling efficiency | `topic_discussion/communication_parallelism` | Achieved multi-device gain relative to the single-device baseline |
| 运行身份 | run identity | `topic_discussion/data_engineering` | Identity recorded for one pipeline execution and its outputs |
| 失败切片 | failure slice | `topic_discussion/data_engineering` | Subset of failed examples retained for diagnosis |
| 消费者清单 | consumer manifest | `topic_discussion/data_engineering` | Registered consumers and the fields they require from a dataset |
| 主机—设备搬运 | host–device transfer | `topic_discussion/data_engineering` | Data movement between host memory and device memory |
| 数据配方 | data recipe | `topic_discussion/data_engineering/03` | Source/length/difficulty composition proposed for ablation |
| 容量余量 | capacity headroom | `topic_discussion/deployment_heterogeneous` | Spare capacity available before a service misses its target |
| 能力门 | capability gate | `topic_discussion/deployment_heterogeneous` | Required device/backend capability that a candidate must pass before measurement |
| 兼容性矩阵 | compatibility matrix | `topic_discussion/deployment_heterogeneous` | Backend, device, and precision paths checked per candidate |
| 路径回退 | path fallback | `topic_discussion/deployment_heterogeneous` | Alternate execution path taken when the preferred kernel or backend is unavailable |
| 放置层 | placement layer | `topic_discussion/deployment_heterogeneous` | Device, edge, or cloud tier where an object or stage runs |
| 上行输入 | input uplink | `topic_discussion/deployment_heterogeneous` | Path that carries input data from the edge toward the serving tier |
| 首内容延迟 | first-content latency | `topic_discussion/inference_optimization/01` | Client-observed time until the first non-empty content block |
| 结束尾部 | end tail | `topic_discussion/inference_optimization/01` | Interval between the last output token and request termination |
| 内容块 | content block | `topic_discussion/inference_optimization/01` | Unit of streamed output returned by the client interface |
| 统计窗口 | statistics window | `topic_discussion/inference_optimization/01` | Fixed interval over which one metric is aggregated |
| 层内计算 | in-layer computation | `topic_discussion/inference_optimization/01` | Work inside a model layer, distinguished from queueing and scheduling |
| 执行工作区 | execution workspace | `topic_discussion/inference_optimization/01`, `04` | Temporary buffers allocated by the execution backend |
| 迭代边界 | iteration boundary | `topic_discussion/inference_optimization/05` | Point after one forward round where finished requests leave and new ones enter |
| 执行槽位 | batch slot | `topic_discussion/inference_optimization/05` | Per-iteration position occupied by one active request |
| 暴露传输时间 | exposed transfer time | `topic_discussion/inference_optimization/05` | Transfer time left on the critical path and not hidden by computation |
| 计算内核路径 | kernel path | `topic_discussion/inference_optimization/06` | Actual floating-point, low-precision, or fused implementation a request takes |
| 候选预算 | proposal budget / speculation lookahead | `topic_discussion/inference_optimization/03` | Maximum candidates a drafter may propose per round |
| 拒绝修正分布 | residual distribution | `topic_discussion/inference_optimization/03` | Normalized positive residual used to correct the first rejection |
| 追加词元 | bonus token | `topic_discussion/inference_optimization/03` | Extra target-distribution token generated after full draft acceptance |
| 有效推进量 | effective tokens per verification round | `topic_discussion/inference_optimization/03` | Committed tokens divided by target verification rounds |
| 专家分配 | token-to-expert assignment | `topic_discussion/inference_optimization/glossary` | One token entering one selected expert's computation |
| 加权恢复 | weighted combine | `topic_discussion/inference_optimization/glossary` | Multiplying expert outputs by routing weights and summing at the original positions |
| 逻辑填充 | logical padding | `topic_discussion/inference_optimization/glossary` | Extra rows added to an expert batch under an assumed row-block width |
| 滚动补位 | rolling refill | `topic_discussion/inference_optimization/05`, `experiment_assets` | Replacing finished requests between iterations instead of waiting for the whole batch |
| 门禁 | gate | `topic_discussion/inference_optimization/experiment_assets` | Precondition a Profile, driver, or asset must pass before use |
| 同源 | same-source | `topic_discussion/inference_optimization/experiment_assets` | Target and draft or quantized assets sharing one model lineage |
| 回执 | receipt | `topic_discussion/inference_optimization/experiment_assets` | Recorded accept/tune/reject result for one registered run |
| 故障域 | failure domain | `topic_discussion/inference_optimization/08` | Set of components that fail together |
| 教学引擎 | teaching engine | `topic_discussion/inference_optimization/teaching_engines` | nano-vLLM and Mini-SGLang source-reading practice engines |
| 状态回退 | state rollback | `topic_discussion/inference_optimization/03` | Revoking uncommitted speculative state; distinct from fallback (回退) |
| 单项机制归因 | controlled mechanism comparison | `topic_discussion/inference_optimization/glossary` | Comparing one declared mechanism change with all other conditions fixed |
| 组合方案比较 | configuration comparison | `topic_discussion/inference_optimization/glossary` | Comparing a declared set of configuration differences as a whole |
| 启动与稳态 | startup / steady state | `topic_discussion/inference_optimization/glossary` | Preparation-inclusive runs versus repeated post-preparation runs |
| 主干状态 | backbone state | `topic_discussion/llm_architecture_evolution/01`, `walkthrough` | The continuously updated hidden state carried along the residual stream |
| 前置归一化 | Pre-Norm | `topic_discussion/llm_architecture_evolution/01`, `06` | Normalization applied before each sub-layer branch |
| 残差主干 | residual stream / residual backbone | `topic_discussion/llm_architecture_evolution/06` | The summed state path that each sub-layer adds back into |
| 稠密前馈网络 | dense FFN | `topic_discussion/llm_architecture_evolution/07`, `09` | Per-token FFN without sparse expert routing |
| 门控线性单元 | gated linear unit | `topic_discussion/llm_architecture_evolution/07` | Gated activation family used by SwiGLU-style FFNs |
| 滑动窗口注意力 | sliding-window attention | `topic_discussion/llm_architecture_evolution/05` | Attention restricted to a nearby window of positions |
| 递推状态 | recurrent state | `topic_discussion/llm_architecture_evolution/10` | Fixed-shape state updated as new inputs arrive |
| 状态空间模型 | state space model / SSM | `topic_discussion/llm_architecture_evolution/10` | Recurrent architecture driven by state transition and input injection |
| 混合记忆架构 | hybrid memory architecture | `topic_discussion/llm_architecture_evolution/10` | Model combining explicit attention layers with recurrent layers |
| 专家容量 | expert capacity | `topic_discussion/llm_architecture_evolution/09` | Maximum assignments one expert may accept per round |
| 容量溢出 | capacity overflow | `topic_discussion/llm_architecture_evolution/09` | Assignments that exceed an expert's capacity and need dropping or rerouting |
| 分发与合并 | dispatch / combine | `topic_discussion/llm_architecture_evolution/09` | Sending tokens to experts and merging their outputs |
| 声明结构 | declared architecture | `topic_discussion/llm_architecture_evolution/08` | Structure stated by configuration or model card |
| 实例化模块 | materialized module | `topic_discussion/llm_architecture_evolution/08` | Submodule actually created in the runtime model |
| 运行路径 | runtime path | `topic_discussion/llm_architecture_evolution/08` | Execution path actually taken at run time |
| 模型快照 | model snapshot | `topic_discussion/llm_architecture_evolution/experiment_assets` | Fixed model revision, weights, and configuration used as a comparison identity |
| 模型版本 | model revision | `topic_discussion/llm_architecture_evolution/glossary` | Specific repository revision of a model |
| 架构审计卡 | architecture audit card | `topic_discussion/llm_architecture_evolution/glossary` | Record of declared architecture, materialized modules, runtime path, cost, evidence, and decision |
| 长度阶梯 | length ladder | `topic_discussion/llm_architecture_evolution/experiment_assets` | Fixed sequence-length tiers used for one comparison |
| 吸收式代理 | absorbed proxy | `topic_discussion/llm_architecture_evolution/experiment_assets` | Simplified path that approximates MLA's absorbed computation |
| 潜在状态重建 | latent-state reconstruction | `topic_discussion/llm_architecture_evolution/experiment_assets` | Rebuilding K/V from MLA's latent representation |
| 逐层表示账本 | per-layer representation ledger | `topic_discussion/llm_architecture_evolution/experiment_assets` | Per-layer accounting of representation size and state growth |
| 单因素归因 | single-factor attribution | `topic_discussion/llm_architecture_evolution/04`, `08` | Attributing a difference to one structural change with all else fixed |
| 长度档 | length tier | `topic_discussion/llm_architecture_evolution/10` | One rung of the length ladder used in a comparison |
| 层分布 | layer distribution | `topic_discussion/llm_architecture_evolution/10` | Which layers use attention versus recurrent state in a hybrid model |
| 访问窗口 | access window | `topic_discussion/model_architecture_and_training/intro` | Nearby position range an attention layer may read |
| 可见范围 | visible range | `topic_discussion/model_architecture_and_training/walkthrough` | Positions a query may attend to after mask and padding |
| 表示能力 | representational ability | `topic_discussion/model_architecture_and_training/intro` | What a state or architecture can encode and recover |
| 损失掩码 | loss mask | `topic_discussion/model_architecture_and_training/walkthrough` | Mask selecting prediction positions that contribute to the loss |
| 有效目标 | valid target | `topic_discussion/model_architecture_and_training/walkthrough` | Prediction position that carries a real supervision target |
| 训练标量 | training scalar | `topic_discussion/model_architecture_and_training/walkthrough` | Single loss value reduced from per-position losses for backward |
| 状态策略复测 | state-strategy re-measurement | `topic_discussion/model_architecture_and_training/walkthrough` | Re-measuring peak and time after a checkpoint/offload strategy change |
| 视觉表示 | visual representation | `topic_discussion/multimodal/00`, `glossary` | Feature map or visual tokens produced by the vision backbone |
| 图块词元 | patch token | `topic_discussion/multimodal/00`, `glossary` | Sequence element formed after ViT splits the image grid |
| 密集预测 | dense prediction | `topic_discussion/multimodal/01`, `glossary` | Producing class and location candidates at many spatial positions |
| 集合预测 | set prediction | `topic_discussion/multimodal/01` | Predicting an unordered set of objects without duplicate post-filtering |
| 对象查询 | object query | `topic_discussion/multimodal/01`, `glossary` | Learnable DETR query used for set prediction |
| 连接器 | connector | `topic_discussion/multimodal/03`, `glossary` | Module projecting or resampling visual features into the language-model space |
| 视觉词元 | visual token | `topic_discussion/multimodal/03`, `glossary` | Visual representation unit entering the language-model context |
| 视觉塔 | vision tower | `topic_discussion/multimodal/03` | Visual encoder stack feeding a VLM connector |
| 图像输入契约 | image input contract | `topic_discussion/multimodal/00`, `03` | Fixed image, preprocessing, representation, and task fields |
| 多模态工作负载 | multimodal workload | `topic_discussion/multimodal/glossary` | Fixed images, text, output limits, concurrency, and quality protocol |
| 视觉特征缓存 | visual feature cache | `topic_discussion/multimodal/04`, `glossary` | Reusing vision-encoder results, distinct from KV Cache reuse |
| 媒体读取 | media read | `topic_discussion/multimodal/04` | Reading and decoding media before preprocessing |
| 端到端检测延迟 | end-to-end detection latency | `topic_discussion/multimodal/glossary` | Media read, preprocessing, forward pass, and postprocessing combined |
| 表示账本 | representation ledger | `topic_discussion/multimodal/00` | Record of pixel scale, visual representation, and downstream input |
| 候选卡 | candidate card | `topic_discussion/multimodal/02`, `06` | Fixed description of a detection or VLM delivery candidate |
| 输入卡 | input card | `topic_discussion/multimodal/02`, `06` | Fixed record of image, text, template, and quality protocol |
| 固定尺寸桶 | fixed-size bucket | `topic_discussion/multimodal/05` | Predefined input-size bucket used to limit shape variation |
| 视觉基础模型 | visual foundation model | `topic_discussion/multimodal/02` | Pretrained vision backbone reused across detection or VLM tasks |
| 加速比 | speedup | `topic_discussion/operator_optimization/01`, `formula_reference` | Baseline time divided by candidate time within one timing scope |
| 耗时降幅 | latency reduction | `topic_discussion/operator_optimization/01`, `formula_reference` | Relative drop `1 − T_c/T_b`, distinct from `S − 1` |
| 配对加速比 | paired speedup | `topic_discussion/operator_optimization/05`, `formula_reference` | Per-round ratio aggregated afterward, not the ratio of group medians |
| 准备成本摊销 | setup-cost amortization | `topic_discussion/operator_optimization/05` | Minimum call count that offsets a one-time preparation cost |
| 形状分桶 | shape bucketing | `topic_discussion/operator_optimization/05` | Let a group of similar shapes reuse one compiled or tuned configuration |
| 锁页内存 | pinned memory | `topic_discussion/operator_optimization/06`, `glossary` | Host pages the OS cannot swap, required for asynchronous transfer |
| 执行身份 | execution identity | `topic_discussion/operator_optimization/05`, `07` | Matching input conditions, artifact, and actually launched kernel |
| 采用门槛 | adoption criteria | `topic_discussion/operator_optimization/07`, `glossary` | Numeric, path, and resource gates fixed before a candidate is adopted |
| 在线 Softmax 状态 | online softmax state | `topic_discussion/operator_optimization/04`, `glossary` | Row maximum, exponential sum, and output accumulator carried across KV blocks |
| 变长掩码 | variable-length mask | `topic_discussion/operator_optimization/04`, `glossary` | Excluding padded positions before Softmax normalization |
| 持久化任务分配 | persistent scheduling | `topic_discussion/operator_optimization/03`, `glossary` | A limited number of Programs looping over multiple output tiles |
| 下沉 | lowering | `topic_discussion/operator_optimization/02`, `glossary` | Progressive conversion of operations toward target implementations |
| 机器平衡点 | machine balance | `topic_discussion/performance_analysis/glossary`, `formula_reference` | Ratio of compute throughput to bandwidth bound, in FLOP/byte |
| 经验参考 | empirical reference | `topic_discussion/performance_analysis/05`, `glossary` | Throughput or bandwidth measured by a microbenchmark; not a hard upper bound |
| 瓶颈归因 | bottleneck attribution | `topic_discussion/performance_analysis/05`, `glossary` | Using timelines, resource metrics, and discriminating experiments to identify the main constraint |
| 判别实验 | discriminating experiment | `topic_discussion/performance_analysis/05` | Change one factor under fixed conditions to test whether a cause holds |
| 守护条件 | guardrail | `topic_discussion/performance_analysis/06`, `glossary` | Correctness, quality, failure-rate, or resource boundary that must hold at the same time |
| 配对比值 | paired ratio | `topic_discussion/performance_analysis/06`, `glossary` | Candidate/baseline ratio within one pair; its median is not the ratio of group medians |
| 回归通过 / 收益达标 | regression pass / benefit validation | `topic_discussion/performance_analysis/06`, `glossary` | Two separate threshold decisions: no excessive degradation versus required gain |
| 诊断记录 | diagnostic record | `topic_discussion/performance_analysis/07` | Phenomenon, raw records, cause, guardrails, and next action in one report |
| 采集开销 | collection overhead | `topic_discussion/performance_analysis/02` | Cost of tracing or profiling that must be measured and kept out of timing |
| 目标指标 | target metric | `topic_discussion/performance_optimization/glossary`, `01` | Metric a round directly aims to improve, with units, aggregation, and measurement interval |
| 候选机制 | candidate mechanism | `topic_discussion/performance_optimization/glossary`, `01` | Change proposed for a known constraint that a paired experiment can falsify |
| 主约束 | primary constraint | `topic_discussion/performance_optimization/glossary`, `02` | Resource upper bound, capacity boundary, or critical-path dependency limiting the target metric |
| 候选代价 / 代价转移 | candidate cost / cost transfer | `topic_discussion/performance_optimization/glossary`, `02` | Overhead a candidate adds, and the stage or resource it shifts that pressure to |
| 执行路径证据 | execution-path evidence | `topic_discussion/performance_optimization/glossary`, `06` | Records proving the candidate hits the target loader, kernel, data type, cache, or scheduling path |
| 单候选准入 | single-candidate gate | `topic_discussion/performance_optimization/glossary`, `06` | Independent correctness/quality/performance/capacity/cost check before a combination |
| 策略交互 / 边际收益 | strategy interaction / marginal gain | `topic_discussion/performance_optimization/glossary`, `07` | Gains that add, cancel, or contend after combining candidates, and the measured increment of one more candidate |
| 活动字节 / 矩阵分配峰值 | active bytes / matrix peak allocated | `topic_discussion/performance_optimization/glossary` | Local matrix definitions: parameter plus input-buffer bytes, and the allocated VRAM peak with several candidates resident |
| 微批量与有效批量 | microbatch / effective batch | `topic_discussion/performance_optimization/glossary`, `03` | Sample count of one forward/backward pass versus the batch after accumulation and data-parallel scaling |
| 固定负载收益 / 扩容收益 | fixed-workload gain / capacity-enabled gain | `topic_discussion/performance_optimization/glossary`, `04` | Same-input controlled improvement versus throughput gained by raising batch or concurrency in a separate capacity experiment |
| 容量门槛 | capacity gate | `topic_discussion/performance_optimization/glossary`, `06` | Hard upper limit on VRAM, memory, cache, queue, or concurrency |
| 回退目标 / 回退条件 | rollback target / rollback condition | `topic_discussion/performance_optimization/glossary`, `07` | Object restored after a failed combination and the condition that triggers restoration |
| 条件化结论 | conditional conclusion | `topic_discussion/performance_optimization/glossary` | Conclusion valid only for the verified model, input, hardware, backend, and measurement method |
| 资源账本 / 工作量账本 | resource ledger / work ledger | `topic_discussion/performance_optimization/03`, `intro` | Ledger of inputs, state, and time/capacity trade-offs; kept distinct from the Part 02 memory ledger |
| 监督位置 | supervision position | `topic_discussion/post_training_optimization/01` | Sequence position whose prediction is included in the loss |
| 标签掩码 | label mask | `topic_discussion/post_training_optimization/01` | Which predictions enter the loss, distinct from the attention mask |
| 有效监督词元 | valid supervised token | `topic_discussion/post_training_optimization/01`, `03`, `formula_reference` | Token counted in the loss denominator |
| 长样本处理 | long-sample handling | `topic_discussion/post_training_optimization/01` | Truncation, window extension, and packing for over-length samples |
| 微批量 / 累积窗口 | micro-batch / accumulation window | `topic_discussion/post_training_optimization/03` | Samples per forward-backward pass and the number of passes per update |
| 成功更新计数 / 跳过步 | successful update count / skipped step | `topic_discussion/post_training_optimization/03` | Updates that passed the numeric check versus steps dropped by overflow |
| 参数适配 | parameter adaptation | `topic_discussion/post_training_optimization/02`, `casebook` | LoRA/PEFT-style update of a small parameter subset |
| 偏好对 | preference pair | `topic_discussion/post_training_optimization/05`, `formula_reference` | Preferred/non-preferred response pair on the same prompt |
| 参考策略 / 旧策略 / 行为策略 | reference policy / old policy / behavior policy | `topic_discussion/post_training_optimization/05`–`07`, `formula_reference` | Three distinct probability roles; kept separate rather than collapsed into “reference model” |
| 组内基线 | in-group baseline | `topic_discussion/post_training_optimization/07` | GRPO mean or RLOO leave-one-out mean over responses to one prompt |
| 留一均值 | leave-one-out mean | `topic_discussion/post_training_optimization/07` | Average of the other rewards, excluding the current response |
| 可验证奖励 | verifiable reward | `topic_discussion/post_training_optimization/07` | Reward from tests, rules, or a verifier rather than a learned model |
| 轨迹生命周期 | trajectory lifecycle | `topic_discussion/post_training_optimization/08` | Admission, reservation, commit, retry, and expiry of one trajectory |
| 策略新鲜度 | policy freshness | `topic_discussion/post_training_optimization/08`, `09` | Whether the policy that generated a trajectory matches the updating policy |
| 消费状态 | consumption state | `topic_discussion/post_training_optimization/09` | Queue record of which trajectories an update has consumed |
| 独立评测 | independent evaluation | `topic_discussion/post_training_optimization/10` | Evaluation isolated from training data and frozen before the comparison |
| 能力回归 | capability regression | `topic_discussion/post_training_optimization/10` | Loss of previously held capability after an update |
| 学生压缩 | student compression | `topic_discussion/post_training_optimization/10` | Distilled student used to cut deployment cost, judged against different references |
| 教师反馈 / 独立学生训练 | teacher feedback / independent student training | `topic_discussion/post_training_optimization/formula_reference`, `glossary` | Fixed-trajectory KD versus student on-policy training |
| 量化对象 | quantization target | `topic_discussion/quantization_compression/glossary`, `01` | Weights, activations, training state, or KV Cache whose numeric representation changes |
| 量化范围 | quantization range | `topic_discussion/quantization_compression/glossary`, `02` | Upper and lower bounds applied before mapping floating-point values to discrete codes |
| 量化参数 | quantization parameters / qparams | `topic_discussion/quantization_compression/glossary`, `01` | Scale, zero point, granularity, axis, and dtype that together define the mapping |
| 量化粒度 | quantization granularity | `topic_discussion/quantization_compression/01`, `04` | Whether one set of qparams is shared per tensor, channel, or group |
| 饱和误差 / 舍入误差 | saturation error / rounding error | `topic_discussion/quantization_compression/02` | Error from clipping beyond the range versus error from mapping to the nearest code |
| 校准协议 | calibration protocol | `topic_discussion/quantization_compression/02` | Which samples, statistics, and range search fix the quantization parameters |
| 介入时序 | intervention timing | `topic_discussion/quantization_compression/02`, `intro` | Whether quantization is applied after training (PTQ) or inside it (QAT) |
| 训练辅助量化 | training-assisted quantization | `topic_discussion/quantization_compression/03` | QAT and low-bit adapter training that brings quantization error into training |
| 伪量化 | fake quantization | `topic_discussion/quantization_compression/03` | Simulating low-bit rounding in the forward pass while keeping trainable floating-point state |
| 权重量化 | weight-only quantization / W8A16 | `topic_discussion/quantization_compression/04` | Quantizing only weights while activations stay in a wider format |
| 质量回归层次 | quality regression levels | `topic_discussion/quantization_compression/04` | Local error, task metric, and holdout-set evidence as separate levels |
| 运行期量化路径 | runtime quantization path | `topic_discussion/quantization_compression/05` | FP8 or KV Cache quantization applied during execution rather than to the artifact |
| 产物与执行后端 | artifact and execution backend | `topic_discussion/quantization_compression/06`, `experiment_assets` | Loadable artifact plus the loader and backend that actually run it |
| 固定比较契约 | fixed comparison contract | `topic_discussion/quantization_compression/06` | Same model source, tokenizer, input, and run conditions across baseline and candidate |
| 结构稀疏 | structured sparsity | `topic_discussion/quantization_compression/07` | Removing whole heads, channels, or blocks rather than individual weights |
| 组队学习 | group study session / team study | `team_study/intro.md` | One cohort-based study cycle recorded in its own folder under `team_study/` |
| 学习主线 | learning mainline | `team_study/*/intro.md` | Ordered Task path for one study cycle |
| 助教出题 | teaching assistant questions | `team_study/*/intro.md` | Exercises and daily quizzes set by the TAs |
| 优秀笔记 | outstanding notes | `team_study/*/intro.md` | Community-submitted notes selected per Task |
| 复盘 | retrospective | `team_study/intro.md`, `part2_l1_202606/intro.md` | Post-session review of discussion and outcomes |
| 收尾项目 | closing project | `team_study/part2_l1_202607`, `part2_l2_202607` | Final project that closes a study cycle |
| 运行载体 | runtime carrier | `docs/guide.md`, `docs/gpu_environment_assets.md` | Host platform (CNB, Docker, cloud) that carries a Profile without adding a dependency layer |
| 唯一维护源 / 唯一维护入口 | single maintenance source / sole maintenance entry | `docs/maintenance.md`, `docs/template_guidelines.md` | The one page that owns a fact; a mirror is never a maintenance source |
| 资产总登记 | Asset Registry | `docs/guide.md`, `docs/gpu_environment_assets.md` | Index of asset ownership; target `docs/asset_registry.md` is absent upstream |
| 生成链 | generation chain | `docs/maintenance.md` | Source-to-mirror conversion plus navigation sync |
| 交付判断 | delivery judgment | `docs/gpu_environment_assets.md` | Go/no-go conclusion drawn from aggregated performance evidence |
| CPU 账本 | CPU ledger | `docs/guide.md` | CPU-side accounting that demonstrates a mechanism but is never GPU evidence |
| 单页排查脚本 | single-page troubleshooting script | `docs/contributing.md` | Ad-hoc script that diagnoses one page rather than the whole repository |
| 兼容页 | compatibility page | `docs/maintenance.md` | Legacy entry kept alive and pointed at the new entry |
| 结果资产 | result asset | `docs/part02_result_assets.md` | The JSON, artifacts, metrics, and decision fields a section produces and downstream projects reuse |
| 证据契约 | evidence contract | `docs/part02_result_assets.md` | Versioned schema that fixes the common result fields for a project family |
| 公共外层 | common envelope | `docs/part02_result_assets.md` | Shared outer structure reused across several project schemas |
| companion 记录 | companion record | `docs/part02_result_assets.md` | Normalized sidecar written next to the untouched raw result |
| 资产矩阵 | asset matrix | `docs/part02_result_assets.md` | Per-project table of assets, result paths, and contract wiring |
| 教学图 | teaching diagram | `docs/part02_visual_assets_audit.md` | Diagram that carries a section's core mechanism explanation |
| 主图 | main diagram | `docs/part02_visual_assets_audit.md` | Diagram allowed into the main-narrative position of the page |
| 路线收束图 / 决策图 | route-closure diagram / decision diagram | `docs/part02_visual_assets_audit.md`, `docs/topic_discussion_visual_assets_audit.md` | Diagram serving navigation, a comparison framework, or a decision rather than a mechanism |
| 结构占位图 / 过渡图 | structural placeholder diagram / transition diagram | `docs/part02_visual_assets_audit.md`, `docs/topic_discussion_visual_assets_audit.md` | Lowest tier; page position and final structure are not settled yet |
| 减字 | text reduction | `docs/part02_visual_assets_audit.md` | Cutting explanatory copy out of a diagram before considering redraw or localization |
| 中文化 | Chinese localization | `docs/part02_visual_assets_audit.md` | Translating diagram or page copy into Chinese; a separate phase from this translation |
| 预留页 | reserved page | `docs/part02_visual_assets_audit.md` | Placeholder page whose diagram copy still carries future-tense wording |
| 人工视觉复核 | manual visual review | `docs/part02_visual_assets_audit.md` | Human readability pass run after the static-structure check |
| 职责分级 | responsibility classification | `docs/topic_discussion_visual_assets_audit.md` | Assigning a diagram its teaching, route, or placeholder role before it enters the main text |
| 答案区回归 | answer-area regression | `docs/verification/fine_tuning_projects.md`, `inference_projects.md`, `memory_projects.md` | Running the notebook answer sections as a regression check |
| 统一旁路结果 | unified sidecar result | `docs/verification/memory_projects.md` | `*_v1.json` normalization saved next to the untouched raw result |
| 专题成熟度 | topic maturity | `docs/topic_asset_registry.md` | 1–5 score for how complete a topic's assets are, not for content difficulty |
| 部署契约 | deployment contract | `docs/topic_asset_registry.md` | Device-compatibility and selection agreement kept as a reusable topic asset |
| 去污染 | decontamination | `docs/topic_asset_registry.md` | Removing overlap between training and evaluation data |
| 标题带 | title band | `tools/diagram_style_guide.md` | The fixed title strip inherited across a page's diagram family |
| 图族规格 | diagram-family specification | `tools/diagram_style_guide.md` | The inherited canvas, margin, font, node, and arrow dimensions shared by same-role diagrams |
| 验收命令 | acceptance command | `tools/diagram_style_guide.md` | The validation command a diagram-generation or maintenance task must name |
| 正交连线 | orthogonal connector | `tools/diagram_style_guide.md` | A connector routed only along horizontal and vertical segments |
| 连线路由 | connector routing | `tools/diagram_style_guide.md` | Choosing the path between a connector's two node-boundary anchors |
| 存量问题 / 存量图 | existing issue / existing diagram | `tools/diagram_style_guide.md` | Pre-existing layout problems recorded in `svg_layout_baseline.json` |

## Content issues

Record content that looks wrong, outdated, inconsistent, or untranslatable.
Translate it faithfully anyway; do not fix it.

| File | Issue | Decision / follow-up |
| --- | --- | --- |
| `01_Hardware_Math_and_Systems/34_Heterogeneous_Accelerators_and_Runtime_Constraints.ipynb` | Related-reading label reads “09. Distributed Communication Primitives” but links to `04_.../13_Distributed_Communication_Primitives.ipynb` | Translated the label as-is (English half only); numbering mismatch left unfixed |
| `01_Hardware_Math_and_Systems/32_TVM_MLIR_Deep_Practice.ipynb` | Notebook H1 English half is “TVM / MLIR Compilation Pipeline”, while the generated docs mirror uses “TVM MLIR Deep Practice” (derived from the file name) | Left both as generated; no hand edit of mirrors |
| `02_PyTorch_Algorithms/intro.md` | The group table maps 2.3→SFT/LoRA (09–13), 2.4→preference optimization (14–16), 2.5→backpropagation (17–19), 2.6→inference intuition (20–22), but the actual group pages are 2.3 backpropagation/training control, 2.4 SFT/adaptation, 2.5 preference optimization, 2.6 inference execution | Translated both sides as-is; numbering mismatch left unfixed |
| `02_PyTorch_Algorithms/2_10.md` | “Primary owner” links for 62/64/65 point to 2.3, 84/85/86 to 2.4, and 73/74/75/76 to 2.5, following the older group numbering used in `intro.md` | Translated as-is; mismatch left unfixed |
| `02_PyTorch_Algorithms/14_LoRA_Tutorial.ipynb` | Stored stdout in cell 20 references `...lora_targets_v2.json`, while cell 22 and §5.4 use `...v3` | Outputs preserved; mismatch left unfixed |
| `02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb` | Section Guide points to “Section 15” for checking gradient accumulation; the dedicated page is notebook 11 | Translated literally; numbering left unfixed |
| `02_PyTorch_Algorithms/11_Gradient_Accumulation.ipynb` | §5.1 cites a maximum `max_memory_allocated` of about 6.48 GB while the §5.4 table reports 4844.4 MB at seq 128 | Read as the seq-256 figure; translated as-is |
| `02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb` | `LlamaMLP` docstring differs between the exercise skeleton and the reference answer | Both translated as written |
| `02_PyTorch_Algorithms/01_RMSNorm_Tutorial.ipynb`, `02_SwiGLU_Activation.ipynb` | Related-reading links use a redundant `../02_PyTorch_Algorithms/` hop from inside the same directory | Targets preserved |
| `02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb` | “P1: performance analysis and bottleneck localization” points to notebook 13 rather than the P1 page used by the label elsewhere | Target left unchanged |
| `02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.ipynb` | H1 reads “SFT Training Lifecycle” rather than matching the file name “End-to-End Fine-Tuning Experiment”; other pages use different labels for this notebook | H1 preserved; mismatch left unfixed |
| `02_PyTorch_Algorithms/21_Decoding_Strategies.ipynb` | H1 uses a fullwidth `｜` separator, and the notebook mentions stop reasons without implementing EOS handling | Separator and content preserved |
| `02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.ipynb` | The reference cell repeats `import math` three times, and its invalid-call list repeats three identical cases | Preserved as-is |
| `02_PyTorch_Algorithms/20_FlashAttention_Sim.ipynb` | Link target keeps the Chinese anchor `#机制实验注册表` in `topic_discussion/inference_optimization/experiment_assets.md` | Anchor preserved because it addresses an existing heading |
| `02_PyTorch_Algorithms/22_vLLM_PagedAttention.ipynb` | The Step 2 sentence about request length and the block table has two possible readings | Translated with the stricter reading |
| `02_PyTorch_Algorithms/23_Speculative_Decoding.ipynb` | §5.4 keeps a BF16 ULP divergence claim and a forward reference to “68”; both are unverified in this file | Translated as written |
| `02_PyTorch_Algorithms/25_Quantization_W8A16.ipynb` | §5.1 retains the original mention of “ROS” contamination checks | Translated as written |
| `02_PyTorch_Algorithms/2_8.md`, `2_9.md`, `2_10.md` | Links target files that do not exist: `75_Memory_Budget_Compression_Project.ipynb`, `87_Model_Internal_Parallel_Benchmark.ipynb`, `41_FP8_and_KV_Cache_Quantization.ipynb`, and `../topic_discussion/operator_optimization/05_cost_model_and_profiling.md` | Link targets left unchanged; broken-link list recorded here |

| `02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization.ipynb` | Cell 18 uses `PART02_ROOT` in `TrainingArguments(output_dir=...)` but only `REPO_ROOT` is defined; `RUN_LABEL = "default2"` while the prose discusses `default1`; §5.4 cites measured percentages that the notebook cannot verify | Translated as written |
| `02_PyTorch_Algorithms/28_Pipeline_Parallelism_MicroBatch.ipynb` | Related-reading links use a redundant `../02_PyTorch_Algorithms/` hop; the skeleton coerces `int(p), int(m)` while the reference answer rejects directly | Targets and both versions preserved |
| `02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim.ipynb` | Cell 14 renders the redundant `默认 default` as “Default default”; Step 5/§5.4 reference notebooks “79” and “46” by bare number | Translated as written |
| `02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning.ipynb` | §5.4 claims an RTX 5070 Ti run (`rtx5070ti_length_packing_v4`) passed checks, but no GPU outputs are stored; “P50和P95” lacks a space in the source | Translated as written |
| `02_PyTorch_Algorithms/31_LoRA_Variants_Theory.ipynb` | §5.4 cites recorded-run results (`rtx5070ti_lora_variants_v3`, DoRA merge cosine 0.99839 < 0.999) not reproducible from this notebook; H1 puts the Chinese half first | Translated as written; H1 preserved |
| `02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb` | Step 4 refers to a handoff target as “Section 13” while Related Reading links 30/62/64; the `import datasets` fallback keeps Chinese `reason` strings | Translated as written; strings left per policy |
| `02_PyTorch_Algorithms/33_Fine_Tuning_Readiness.ipynb` | H1 reads “Post-Training Admission and Stage Selection” while the file name is `Fine_Tuning_Readiness`; a `print("✅ …")` fires before the last three tests | H1 and code preserved |
| `02_PyTorch_Algorithms/34_SGLang_RadixAttention.ipynb` | Cell 4 wording “登记 `[1,2]` 后才命中两个” can mean either hit length two or two objects | Translated with the hit-length reading |
| `02_PyTorch_Algorithms/35_Multi_Token_Decoding.ipynb` | §5.4 documents a failed real-backend attempt (Triton `device kernel image is invalid`) with no baseline/candidate metrics; H1 uses a fullwidth `｜` separator | Preserved as written |

| `02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control.ipynb` | §5.4 cites a `v4_03` capacity matrix while the stored outputs are `v3`; cell 13 stdout keys (`after_unique`/`after_shared`) differ from what the code writes (`after_baseline`/`after_candidate`); execution counts are non-monotonic (3, 2, 4) | Outputs and metadata preserved |
| `02_PyTorch_Algorithms/38_Prefill_Decode_Scheduling.ipynb` | Stored output records `pair_label = "rtx5070ti_chunked_interference_v3_reverse"` while the cell default is `default`; §5.4 reports v2/v3 pairs the notebook cannot reproduce | Outputs preserved; translated as written |
| `02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization.ipynb` | Related-reading label for 82 is mixed-language in the source; §5.4 `default11` numbers are not reproducible from the notebook | Label translated to its English half; target unchanged |
| `02_PyTorch_Algorithms/41_FP8_Runtime_Low_Precision_Paths.ipynb` | Prose references a `default13` run label while §5.1 sets `RUN_LABEL = "default"`; the `run_fp8_runtime_tests` docstring says “summarize” but the function runs the tests | Translated as written |
| `02_PyTorch_Algorithms/42_Activation_Offload.ipynb` | Related Reading links the nonexistent `75_Memory_Budget_Compression_Project.ipynb`; §5.4 claims a P95 ratio of 6.01× that the stored JSON does not contain; skeleton and reference docstrings define `feasible` differently | Link target and both docstrings preserved |
| `02_PyTorch_Algorithms/43_Unified_Training_Memory_Ledger.ipynb` | Step 1 forward-references “Section 10” for the Q/K/V/P attention instance | Translated as written |
| `02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb` | §5.4 quotes 2.16×/3.52× slowdowns that follow the printed speed ratio rather than the raw ms values (0.016→0.036 implies 2.25×) | Translated as written |
| `02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb` | H1 says 线性注意力与递推状态 while inbound links elsewhere say 线性 Attention 与递推状态 | H1 preserved per §9 |
| `02_PyTorch_Algorithms/46_MoE_Expert_Parallel.ipynb` | A stray markdown cell holds only `---`; Step 5 has no blank line between the table and `#### 5.1` | Preserved to keep structure identical |
| `02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb` | The estimation helper documents time in units of `startup_latency` but the implicit “ms” relation is only in the test values | Translated as written |
| `02_PyTorch_Algorithms/48_Communication_Hotspots_and_Mitigation.ipynb` | Reference-answer `reason` dict values are user-visible Chinese strings; the bullet list follows the intro with no blank line | Strings left per policy; formatting preserved |
| `02_PyTorch_Algorithms/49_Parallelism_Strategy_Selection.ipynb` | Step 3 refers to notebook “49” by bare number; H1 Chinese half is 并行策略选型 while inbound labels elsewhere read 并行策略选择 | Translated as written; H1 preserved per §9 |
| `02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb` | Mixed Chinese/English source vocabulary for the judge (自动评审器 / 判分) | Rendered consistently as “judge” / “judging” |
| `02_PyTorch_Algorithms/51_Online_DPO.ipynb` | Step 2 defines $v_t$ as the target policy version of round $t$ while the prose speaks of the current policy version; skeleton raises `NotImplementedError` before the final `return` | Translated as written; skeleton preserved |
| `02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error.ipynb` | H1 English half reads “Quantization Range Calibration and Clipping” while the file name and mirror label read “Quantization Calibration and Error”; the skeleton raises `NotImplementedError` before `delta = …` | H1 and code preserved; mirror not hand-edited |
| `02_PyTorch_Algorithms/53_Activation_Quantization_and_SmoothQuant.ipynb` | §5.4 cites local v4 figures (NLL ratio, GB, greedy agreement) although the notebook stores no outputs | Translated as written |
| `02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb` | Source glosses `Key（键状态，K）` / `Value（值状态，V）`; §5.4 hard-codes `default18` measurements; a stored output keeps Chinese `print` labels | Glosses translated literally; output preserved |
| `02_PyTorch_Algorithms/57/58/59_Reserved_*.ipynb` | List items use a doubled `- -` marker; the reference answer returns the Chinese literal `'通用预留_extension'` while the prose now says `generic reserve` | Structure and literal preserved |
| `02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb` | Display metadata uses one `**Key:**` per line with trailing hard breaks, unlike 55/56; Step 4 table lists `TODO 1…4` without action text; cell 14 imports `os` unused | Preserved exactly |
| `02_PyTorch_Algorithms/61_Model_Architecture_Exploration.ipynb` | H1 English half is “Model Architecture Exploration” while the Chinese half is 模型架构审计; §5.1/§5.2 describe a two-checkpoint audit but §5.4–5.6 use semantic IDs and companion records | H1 preserved; translated as written |
| `02_PyTorch_Algorithms/62_Instruction_Fine_Tuning_Project.ipynb` | §5.2 cites a “historical v2” contract while linking `sft_delivery_v4.json`; v2/v4 and `measurement_version` are used inconsistently; Related Reading label “63 LoRA Variant Selection Project” targets `63_LoRA_Variants_Benchmark.ipynb` | Translated as written; target unchanged |
| `02_PyTorch_Algorithms/55_Training_Update_Dynamics.ipynb`, `56_Continual_Pretraining_and_Retention.ipynb` | Related Reading labels the same topic page differently (numbered vs unnumbered); 56 §5.1 ends a results row with a bare 峰值 (“peak”) | Labels translated as written without inventing numbers |
| `02_PyTorch_Algorithms/63_LoRA_Variants_Benchmark.ipynb` | §5.6 says the new v3 contract has no real collection record yet, while the registered evidence uses `lora_variant_selection_v2`; §5.1 mentions a 12 GB single GPU while the stored run references an external absolute data root; the source writes `Step4`/`Step5` without spaces | v2/v3 mismatch and paths preserved; step labels rendered as “Step 4” / “Step 5” |
| `02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.ipynb` | §5.6 says the v2 contract has no registered real collection, while the archived manifest is `alpaca_qwen25_15b_v1`; cell 10 calls test functions before later test functions are defined in the same cell | v1/v2 mismatch preserved; call order preserved |
| `02_PyTorch_Algorithms/65_QLoRA_Selection_Project.ipynb` | §5.1 exposes `dry_run` / `real_gpu` while §5.2–5.6 describe `prepare` / `measure` / `close`; §5.6 keeps historical v1 results while stating the v2 protocol has no new GPU data; cell 20 refers to a “section-62 entry” although 62 lists 65 as optional | Translated as written; link targets unchanged |
| `02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb` | H1 reads “Inference Measurement Baseline” while the mirror title derives “Inference Performance Comparison”; §5.4/§5.6 carry contradictory legacy `ttft_ms`/`tpot_ms` semantics and a `ready` vs `tune` conclusion | H1 and mirror preserved; contradiction translated as written |
| `02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.ipynb` | Source reads “通过后，83再检验” with a missing space before “83”; downstream notebook 83 is cited by bare number | Spacing and bare numbers preserved |
| `02_PyTorch_Algorithms/68_Speculative_Decoding_Benchmark.ipynb` | `OPTIONAL_RETEST_PROFILE_ID = 'INF-VLLM-MTP'` comment mentions vLLM 0.31 while `UPGRADE_VLLM_VERSION` is `0.25.1+cu129`; Step 3 defines the historical TPOT field as first-token-to-request-end duration divided by output intervals, which is nonstandard | Translated as written; version and definition left unfixed |
| `02_PyTorch_Algorithms/69_Prefix_Caching_Benchmark.ipynb` | The reference `write_blocks_with_lru` uses `while len(cache) > capacity_blocks` while the exercise version uses `if`, which differs if one write overshoots capacity by more than one block | Both versions preserved |
| `02_PyTorch_Algorithms/70_Serving_Scheduler_Benchmark.ipynb` | The exercise-stub docstring of `recommend_serving_scheduler_run` is already English while the reference implementation uses a Chinese docstring; `test_serving_simulation_contract` repeats the same assertion block | Both docstrings translated; duplication preserved |
| `02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.ipynb` | The cross-model GQA/MLA benchmark is observational and still at `tune`; `decision_reason` values are Chinese string literals | Strings left per policy; status preserved |
| `02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb` | H1 puts the Chinese half first; the `### 测试` heading sits at the same level as the Step headings rather than under Step 4 | H1 and heading level preserved |
| `02_PyTorch_Algorithms/73_Training_Performance_Analysis.ipynb` | Skeleton `build_training_baseline_evidence` loops over an undefined `samples` (the reference adds `samples = report['samples']`); the reference cell uses `statistics` without importing it; cell 23 repeats the registration block verbatim | Code preserved; duplication reported |
| `02_PyTorch_Algorithms/74_Profiling_Driven_End_to_End_Optimization.ipynb` | Two adjacent Prerequisite Reading links both target notebook 76 with the same English title, differing only in the Chinese subtitle; H1 says “Candidate Qualification” while the file name ends `End_to_End_Optimization` | Distinct subtitles kept as labels; targets and H1 unchanged |
| `02_PyTorch_Algorithms/75_Optimizer_Execution_Path_Benchmark.ipynb` | H1 puts the Chinese half first (`AdamW 执行路径基准 \| Optimizer Execution Path Benchmark`) | H1 byte-identical to baseline |
| `02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.ipynb` | `🛑 STOP HERE 🛑` is a single line, unlike the longer scroll hint used in sibling notebooks; stored stdout contains Chinese text | Preserved as written and byte-identically |
| `02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb` | Cell 12 calls a single needle a “smoke” while the surrounding text also requires independent task-set scores | Translated as written |
| `02_PyTorch_Algorithms/78_Attention_Access_Pattern_Benchmark.ipynb` | Cell 12 is one very long compound sentence covering five gates; cell 0 has no display metadata block | Kept as a single sentence; structure preserved |
| `02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.ipynb` | “反向 All-to-All combine” can mean the reverse-direction all-to-all or a backward-pass combine; §21 says `tune` covers router/capacity/topology “not stabilized together” while test thresholds are fixed | Translated with the reverse-direction reading; ambiguity recorded |
| `02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb` | File name says “Project” while H1 and body say “Logic Validation”; the mirror title derives from the file name | Both preserved; mirror not hand-edited |
| `02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb` | Mixes “浮点—量化” and “浮点／量化”; the registration paragraph links to `experiment_assets.md#项目验证顺序`; §5.6 describes `tune` for an over-threshold resource while stating no peak budget is enabled | Link target preserved (only residual markdown CJK besides the H1); text translated as written |
| `02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb` | Uses `## Step N` for its main steps while sibling Part 02 pages use `### Step N` | Heading levels preserved |
| `02_PyTorch_Algorithms/84_DPO_Preference_Project.ipynb` | §5.6 reports “40 preference pairs” (24 training + 16 evaluation) without separating the two sets | Translated literally |
| `02_PyTorch_Algorithms/85_GRPO_Groupwise_Alignment_Project.ipynb` | Section Guide cites historical 73.96% / 72.92% at-128-token rates while the config and Step 5 cite 51.04% at 384 tokens | Inconsistency preserved |
| `02_PyTorch_Algorithms/86_DPO_Online_Benchmark.ipynb` | Content is a post-training lifecycle/recovery page covering DPO and GRPO/RLVR, narrower than its H1 and wider than its file name; §5.6 registers `post_training_lifecycle_v6` while run defaults are `dry_run` / `replace_with_unique_label` | Translated as written; defaults and identifiers unchanged |
| `02_PyTorch_Algorithms/87_Reserved_87.ipynb` | Related Reading links `./88_Reserved_88.ipynb`, but the actual 88 is `88_Distilled_Student_Delivery_Project.ipynb` | Target left unchanged |
| `02_PyTorch_Algorithms/89_Reserved_89.ipynb` | Related Reading lists only `2_10.md`, unlike the 87 reserved template | Translated as written |
| `02_PyTorch_Algorithms/INF-PARALLEL-DRAFTING_DFlash_and_DSpark.ipynb` | Related Reading links `INF-PROPOSAL_Dynamic_Proposal_Budget.ipynb`, but the file is `INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.ipynb`; the H1 uses a fullwidth `｜` with no ` \| ` separator | Link target unchanged; the H1 is the only one in the batch translated to English so the generator title stays valid |
| `02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.ipynb` | H1 English half is “Attention, SSM and Hybrid Memory” while the mirror title derives “Attention SSM Hybrid” from the file name | Both preserved |
| `02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.ipynb` | The CPU `BASE_CONFIG` uses `rope_dim: 32` while §5.1 sets `ROPE_DIM = 64` for the same representation | Translated as written |
| `02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.ipynb` | H1 and display metadata share one line with no blank line; `## 测试` sits between the exercise code cell and the exercise tests | Structure preserved |
| `02_PyTorch_Algorithms/INF-EXECUTION-DISPATCH_Inference_Fusion_and_Backend_Dispatch.ipynb` | §5.4 says 1/32 needs about 31k/18k calls to amortize first-call costs of 454–658 ms, which those call counts do not cover | Translated as written; figure preserved |
| `02_PyTorch_Algorithms/INF-ITERATION-BUDGET_Serving_Iteration_Cost_and_Batch_Bounds.ipynb` | `RUN_LABEL = 'dry_run'` carries the comment “默认值 default”; §5.4 claims the v3 run completed all 12 shapes while the stored cell-17 output is a `RuntimeError` | Defaults, comment, claim, and output preserved |
| `02_PyTorch_Algorithms/INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.ipynb` | `RUN_LABEL = 'dry_run'` carries the same “默认值 default” comment; §5.1 cites notebook 68 by bare number; “同位置目标最大分词元” is ambiguous | Translated with the highest-probability-token-at-the-same-position reading |
| `02_PyTorch_Algorithms/INF-CONTINUOUS-BATCHING_Continuous_Batching.ipynb` | §5.4 quotes v2 measurement ranges the notebook cannot reproduce and mixes a 12-request description with a 16/32/64/96 output matrix | Translated as written |
| `02_PyTorch_Algorithms/INF-EAGLE_Feature_Drafter_and_Candidate_Tree.ipynb` | `OUTPUT_RELATIVE_PATH` repeats the `02_PyTorch_Algorithms/` prefix under the resolved project root; stored outputs keep Chinese text | Path preserved; outputs byte-identical |
| `02_PyTorch_Algorithms/88_Distilled_Student_Delivery_Project.ipynb` | The registration table describes the `hybrid_terminal_v9` run while the stored cell-19 output reports `stage: trace_check` | Output preserved byte-identically |
| `02_PyTorch_Algorithms/INF-AFD_Attention_FFN_Disaggregation.ipynb` | No registered real multi-GPU snapshot; the page keeps a “to be verified” conclusion | Translated as written |
| `02_PyTorch_Algorithms/87–89`, `ARCH-*`, `DISTILL-OPD`, `INF-AFD`, `INF-EAGLE`, `INF-EXECUTION-DISPATCH`, `INF-ITERATION-BUDGET`, `INF-PARALLEL-DRAFTING`, `INF-PROPOSAL` | `docs/.vitepress/config.mts` has no sidebar entry for these pages | Out of scope (site configuration); pre-existing navigation gap recorded |
| `02_PyTorch_Algorithms/INF-SERVING-OVERLAP_Serving_Overlap_and_State_Handoff.ipynb` | §5.4 says all three payload tiers pass the benefit gate with latency ratios 0.788/0.934/0.965, while the stored `rtx5070ti_overlap_v1` output shows 1.0438/0.9336/0.9611 (the 16 MiB tier exceeds 1) | Prose and output preserve the disagreement |
| `02_PyTorch_Algorithms/INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.ipynb` | The page states that `decode_time` includes the ending tail as an acknowledged compatibility naming quirk | Translated literally; naming left unchanged |
| `02_PyTorch_Algorithms/PAR-MODEL-INTERNAL_Model_Internal_Parallel_Benchmark.ipynb` | Step 5 says GPU validation will be completed in the final environment stage while the shipped experiment config is disabled | Translated as written |
| `02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.ipynb` | Duplicate `## 测试` headings (cells 9/10) and duplicate `## 参考代码与解析` headings (cells 12/13); trailing-newline states differ between cells | Duplicates and formatting preserved |
| `02_PyTorch_Algorithms/PERF-CANDIDATE_Constraint_to_Candidate_and_Cost_Transfer.ipynb` | The 5.2 heading calls the matrix a “single-candidate matrix” although it also runs the baseline | Translated as written |
| `02_PyTorch_Algorithms/PERF-COMPOSITION_Strategy_Interaction_and_Bottleneck_Shift.ipynb` | §5.1 says result schema v2 registers the eligible-fallback check while §5.4 describes the registered historical record as schema v1 | Both statements preserved |
| `02_PyTorch_Algorithms/PERF-INPUT_Training_Input_Pipeline_Performance.ipynb` | Code emits `accept_prefetch_for_throughput_and_tail_latency` while §5.4 and the stored output say `accept_prefetch_candidate`; the stored output also uses an older `wait=` print format | Identifiers and output preserved |
| `02_PyTorch_Algorithms/PERF-IO_Artifact_State_and_Output_IO_Critical_Path.ipynb` | `WORKLOAD_VERSION = "v3"` while the registered result and stored output are workload/schema v2; stored output contains an absolute `/data/...` path | Written as-is; output preserved |
| `02_PyTorch_Algorithms/PERF-MEMORY-TIMELINE_Memory_Residency_and_Peak_Overlap.ipynb` | Step 1 says “counted toward the model while at least one reference is live” (odd phrasing); §5.4 anchors its decision to the `..._memory_v1.json` registration while the protocol is v2 | Translated literally; identifiers preserved |
| `02_PyTorch_Algorithms/PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.ipynb` | §5.4 registers `rtx5070ti_regression_v3` while stating workload version v4; a table row says all three first-output tiers are `allclose=true` for a load matrix with 30 pairs per tier | Translated as written |
| `02_PyTorch_Algorithms/PERF-ROOFLINE_Arithmetic_Intensity_and_Resource_Ceiling.ipynb` | §5.4 compares a 2048 candidate with a 4096 reference and notes that shape and sampling contributions are not separately verified | Preserved |
| `02_PyTorch_Algorithms/QUANT-QAT_Quantization_Aware_Training.ipynb` | Step 5 heading is `###` while 5.1–5.4 are `####`; display metadata uses ideographic spaces; stored outputs contain Chinese print labels | Levels, spacing, and outputs preserved |
| `02_PyTorch_Algorithms/PERF-TRACE_Trace_Dependencies_and_Critical_Path.ipynb` | §5.4 registers `rtx5070ti_trace_v3` while stating workload version v4, and reports only 5 of 10 pairs as faster; `Profile` is capitalized mid-sentence in the source | Translated as written; identifiers and capitalization preserved |
| `02_PyTorch_Algorithms/PT-AGENTIC-RL_Environment_Trajectory_and_Credit_Assignment.ipynb` | The “Real sandbox” link targets `../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/index.md#可选扩展`; the Part 05 page is translated in M6, so the Chinese anchor is still valid | Target and anchor preserved |
| `02_PyTorch_Algorithms/PT-KTO_Binary_Feedback_Alignment.ipynb` | The reference-answer cell repeats `import math` three times; the framework-check fallback keeps the Chinese `reason` literal | Duplication and literals preserved |
| `02_PyTorch_Algorithms/PT-REWARD-MODEL_Reward_Model_Training_and_Calibration.ipynb` | §5.4 cites `rtx5070ti_reward_model_v1` while the default `RUN_LABEL` is `default`, and notes that no Brier pass threshold is configured | Translated as written; defaults unchanged |
| `02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.ipynb` | Cell 20's stored output is a failed run (`NameError: name 'build_token_rewards' is not defined`, label `rtx5070ti_reward_signal_v1`) while cells 22/23 read the successful `..._v3`; the source keywords repeat English in parentheses (`回报（Return）`) | Output preserved byte-identically; duplicate parentheticals dropped because the prose is now English |
| `02_PyTorch_Algorithms/PT-RL-SYSTEM_Rollout_Training_and_Reward_System.ipynb` | §5.4 mixes a whole-run release peak of 10086 MiB with update-stage peaks of 6392/10489 MiB, and reports “5/6 sampling points” per group; a stored output keeps Chinese print labels | Figures and output preserved; translated as written |
| `02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.ipynb` | The STOP hint mentions Colab unlike most sibling PT pages; the answer-heading cell has no trailing newline | Hint translated as written; formatting preserved |
| `02_PyTorch_Algorithms/PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.ipynb` | Cell 17 has `execution_count: 3` and a `real_gpu` output although the source default is `dry_run`; stored output keeps Chinese print labels | Metadata and output preserved |
| `02_PyTorch_Algorithms/PT-SYNTHETIC-DATA_Instruction_Generation_and_Verifier_Admission.ipynb` | The character $n$-gram example uses the Chinese phrase “三步退款”; the downstream page is cited as bare “Section 32” | Example localized to “refund” to keep English prose and the same $n=2$ illustration; bare section number preserved |
| `02_PyTorch_Algorithms/QUANT-MIXED-BIT_Mixed_Bit_Allocation.ipynb` | `RUN_MODE = "dry_run"` sits beside a `RUN_LABEL = "default3"` comment that still refers to `default2`'s v3 history; §5.4 reports an NLL ratio of 1.0494 against a 1.05 gate; the page uses `###` step headings and a Chinese stored output | Defaults, claim, heading level, and output preserved |
| `docs/02_PyTorch_Algorithms/PT-SYNTHETIC-DATA_Instruction_Generation_and_Verifier_Admission.md` | Mirror link `../topic_discussion/data_engineering/04_synthetic_data_and_trajectory_validation.md` is currently unresolved because that topic mirror has not been generated yet (only 5 of 12 `data_engineering` pages exist under `docs/`) | Pre-existing gap; `sync_docs_navigation.py --topic data_engineering` during M7 will generate it |
| `03_Triton_Kernels/3_1.md`–`3_5.md` | Each group page embeds a `*_learning_path.svg` diagram whose labels are still Chinese | Alt text translated; diagram text out of scope for this phase |
| `03_Triton_Kernels/intro.md` | The source sentence `持久化是 GEMM 分支` names “persistence” elliptically, without saying “persistent kernel” | Translated literally as “persistence is the GEMM branch” |
| `03_Triton_Kernels/3_2.md` | The source row `05、09短微基准；06独立Step5` has no spaces and no separator between the two run targets | Rendered as “05 and 09 short microbenchmarks; 06 independent Step 5” |
| `03_Triton_Kernels/3_5.md` | The source writes `LLaMA风格Block`, `因果Attention`, `共享Attention`, and `20 不读取 11 Notebook` without spaces; the English half of the H1 uses no serial comma | Rendered naturally (`LLaMA-Style Block`, `causal attention`, `shared attention`, `Notebook 11`); the given English H1 kept as-is |
| `03_Triton_Kernels/*.md` | The link label `算子优化实验 Quickstart` is a mixed-language page label | Standardized within the batch as `Operator Optimization Experiment Quickstart`; the existing corpus still has several variants |
| `03_Triton_Kernels/07_Triton_Fused_Softmax.ipynb` | H1 English half reads “Triton Fused Softmax” while the Chinese half is 融合归约与数值稳定 (fused reduction and numerical stability) | H1 preserved per §9.1 |
| `03_Triton_Kernels/03_Triton_Fused_SwiGLU.ipynb` | §5.4 lists eager/compile ratios below 1 in every table row while the prose says most small inputs make both candidates slower; cites an RTX 5070 Ti / PyTorch 2.11.0+cu128 record the read-mode notebook cannot reproduce | Translated as written; no outputs stored |
| `03_Triton_Kernels/06_Triton_Persistent_GEMM_and_Tile_Scheduling.ipynb` | §5.4 keeps RTX 5070 Ti / PyTorch 2.11.0+cu128 / Triton 3.6.0 claims and a 46-SM timing table although the notebook stores no outputs | Translated as written |
| `03_Triton_Kernels/08_Triton_Softmax_Backward.ipynb` | “Softmax 的各列概率共同满足行和为 1” is terse; translated literally as probabilities across the columns satisfying a row sum of 1 | Translated with the literal reading |
| `03_Triton_Kernels/10_Triton_Fused_RoPE.ipynb` | The benchmark call includes the candidate `clone()`, so the reported time is not pure in-place kernel time; the prose states this caveat | Kept as written |
| `03_Triton_Kernels/05_Triton_GEMM_Tutorial.ipynb` | The skeleton and reference cells repeat the same TODO commentary; forward references to notebooks 09/11/13/14 still point at pages translated in `03-2` | Duplication preserved; link targets unchanged |
| `03_Triton_Kernels/11_Triton_Flash_Attention.ipynb` | H1 English half is “Triton Flash Attention” while the Chinese half is 批量与多头前向内核 (batched multi-head forward kernel) | H1 preserved per §9.1 |
| `03_Triton_Kernels/13_Triton_PagedAttention.ipynb` | H1 English half is “Triton PagedAttention” while the Chinese half is KV Cache 间接寻址; `test_paged_input_contract` mutates `table` while building the invalid-input list | H1 and code preserved |
| `03_Triton_Kernels/14_Triton_Quantization.ipynb` | H1 English half is “Triton Quantization” while the Chinese half names W8A16 fused dequantization GEMM; the kernel shadows the `scales` parameter; the test docstring says “three-axis tail blocks” while the table says two K tails | H1, shadowing, and both descriptions preserved |
| `03_Triton_Kernels/15_Triton_Multi_LoRA.ipynb` | H1 Chinese half is “Token 路由与低秩增量”; the routing example `[2,0,1,2]` depends on 0-indexed rows | Example preserved; H1 untouched |
| `03_Triton_Kernels/16_Triton_KV_Cache_Quantized_Decode.ipynb` | The scale-overhead arithmetic gives storage ratios 0.3125 at D=16 and 1.25 at D=1, so the quantized path can be larger at D=1 | Translated with the numbers as written |
| `03_Triton_Kernels/17_Triton_Memory_Model_and_Debug.ipynb` | Keeps the literal tail example (“padding both operands with one adds an extra 28”) and the `TRITON_INTERPRET` / `tl.device_print` / Compute Sanitizer table | Translated as written |
| `03_Triton_Kernels/18_Triton_Compilation_Artifacts_and_Execution.ipynb` | `### 查看当前编译产物` sits at the same level as the TODO analysis items; a debug print keeps the Chinese span `（前 16 行）` | Heading level and string literal preserved; English anchor added for the in-page link |
| `03_Triton_Kernels/20_Triton_Llama3_Block_Project.ipynb` | A `comparisons` label string keeps Chinese `合头` while the prose says “merged heads”; §5.1 phrase “正确性和已有终端范围” is elliptical; cells 11/12 have no trailing newline and cell 0 ends with an extra blank line | String and structure preserved; phrase translated literally |
| `04_CUDA_and_System_Optimization/intro.md` | The Environment Notes table lists 05 in both the “CPU derivation and configuration” row and the “Native CUDA C++” row without saying which sections of 05 belong to which | Translated as written |
| `04_CUDA_and_System_Optimization/4_2.md` | The `08及07的CPU计划` row lists 08 before 07 while the rest of the page and the reading order discuss 07 then 08 | Order preserved as written |
| `04_CUDA_and_System_Optimization/4_3.md` | “调整后回到Task6的组件与负载复测” references Task 6, which this page does not link | Kept as plain “Task 6” |
| `04_CUDA_and_System_Optimization/4_4.md` | “13使用的后端与14的示例算法分别核对” couples the Gloo backend used in 13 with the example ring algorithm in 14, whose timing is not measured on NCCL | Translated as written |
| `04_CUDA_and_System_Optimization/intro.md`, `4_1.md`, `4_3.md`, `4_4.md` | Embedded `part04_*`/`4_*` SVGs keep Chinese labels | Alt text translated; diagram text out of scope for this phase |
| `04_CUDA_and_System_Optimization/03_Warp_Level_Primitives.ipynb` | English H1 half is “Warp-Level Reduction” while the Chinese half also names thread cooperation (`Warp 内归约与线程协作`) | H1 preserved byte-identically per §9.1; mismatch left unfixed |
| `04_CUDA_and_System_Optimization/05_CUDA_Block_Resources_and_Residency.ipynb` | The `CUDA_SOURCE` raw string in cells 6/11 contains Chinese `//` comments; they are string content, not Python comments | Left byte-identical under the string-literal policy; noted for a possible future embedded-source exception |
| `04_CUDA_and_System_Optimization/06_CUDA_Shared_Memory_Optimization.ipynb` | The `---` separator cell lacks the `🛑 STOP HERE 🛑` marker used by sibling notebooks 07/08 | Translated as written; marker not added |
| `04_CUDA_and_System_Optimization/07_Tensor_Core_MMA_Programming.ipynb` | Step 4 prose says “four mechanism fragments” while the TODO table lists five TODOs across the CPU plan and CUDA template | Translated as written; count mismatch left unfixed |
| `04_CUDA_and_System_Optimization/09_CUDA_Async_Copy_Pipeline.ipynb` | Step 3 states the two FP32 buffers occupy `2×128×4 = 1024` bytes, i.e. 1 KiB, which counts both buffers together | Translated literally; arithmetic left unfixed |
| `04_CUDA_and_System_Optimization/13_Distributed_Communication_Primitives.ipynb` | English H1 half is “Distributed Communication Primitives” while the Chinese half describes verifying collective semantics with local processes | H1 preserved byte-identically per §9.1; mismatch left unfixed |
| `04_CUDA_and_System_Optimization/16_DeepSpeed_Zero_Config.ipynb` | Heading `## 框架一致性核对（可选）` becomes `## Framework Conformance Check (Optional)`, but `tools/test_framework_conformance.py` looks for the Chinese heading | Known §12.5 validator false positive; heading translated as required |
| `04_CUDA_and_System_Optimization/17_Heterogeneous_Training_CPU_Offload_NVMe_Offload.ipynb` | Cell 23 summary ratios (`3.387`, `20.676`) are medians of per-round paired ratios and do not equal the ratio of the displayed median times | Translated as written; values not recomputed |
| `04_CUDA_and_System_Optimization/17_Heterogeneous_Training_CPU_Offload_NVMe_Offload.ipynb` | Cell 21 prints Chinese table headers (`轮次`, `阶段`, …) as string literals | Left unchanged under the string-literal policy |
| `04_CUDA_and_System_Optimization/18_CUDA_vs_Triton_vs_PyTorch.ipynb` | English H1 half is “PyTorch vs Triton vs CUDA C++” while the Chinese half describes choosing an operator path by workload | H1 preserved byte-identically per §9.1; mismatch left unfixed |
| `04_CUDA_and_System_Optimization/19_TCO_and_Hardware_Selection.ipynb` | The separator before the reference answer lacks the `🛑 STOP HERE 🛑` marker used by sibling notebooks; `_number`'s docstring says “non-negative” although `positive=True` requires positive values | Translated as written; marker and wording not changed |
| `05_Integrated_Projects_and_Decisions/intro.md` | The §5.1 table links to `./05_Operator_Optimization_Delivery/index.md`, but that directory does not exist (only projects 01–04 are present) | Link target preserved; broken link recorded |
| `05_Integrated_Projects_and_Decisions/01_Inference_Service/index.md` | Step 2 says to set `RUN_LABEL` “in layer 1” (`在第 1 层`), which likely means the first section but is ambiguous | Translated literally; wording left unfixed |
| `05_Integrated_Projects_and_Decisions/04_Quantization_Delivery/index.md` | Cites `benchmarks/workloads/part05_quantization_delivery.jsonl`, which does not exist in the repository | Path preserved; missing asset recorded |
| `05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md` | Summary-page title “Post-Training Delivery Integrated Project” differs from the child index title “MiniMind Post-Training Project” | Both translated as written; distinction preserved |
| `topic_discussion/intro.md` | `README.md` and `docs/index.md` link to `#基础与诊断入口` (Foundations and Diagnosis), but no such heading exists in the current overview; the link was already broken before translation | No matching section to anchor; compatibility anchors were added only for the two live anchors (`#横向工程专题`, `#领域专题`) |
| `topic_discussion/agent/glossary.md` | The closing paragraph says ordinary narrative uses the Chinese primary term, a Chinese-edition convention that reads oddly on an English page; the table's Chinese term column is retained as a bilingual mapping | Translated literally; term column preserved intentionally |
| `topic_discussion/agent/00_agent_workload_and_trace.md`, `02_agent_sandbox_environment.md` | Notebook labels mix short forms: “Serving 调度” for notebook 70 and “配置与 I/O” for notebook 04, while other pages use “Configuration and Run Files” | Translated literally; no cross-page normalization |
| `topic_discussion/agent/intro.md` | The topic-type blockquote keeps an ideographic space (U+3000) between “domain topic” and “Primary goal” | Preserved byte-for-byte with the source structure |
| `topic_discussion/backpropagation_training_mechanism/experiment_assets.md` | Says “the six mechanism-level GPU experiments”, but the registry lists more GPU-relevant entries; “the short-sequence case is `tune`” is also ambiguous in the source | Translated literally; counts and ambiguity left unfixed |
| `topic_discussion/backpropagation_training_mechanism/04_training_state_lifecycle.md` | Prose calls the Part 01 · 06 page “VRAM and ZeRO” while its actual title is “VRAM Calculation and ZeRO” | Both renderings preserved as written |
| `topic_discussion/backpropagation_training_mechanism/glossary.md` | Usage rules describe Chinese-first writing conventions, which read oddly on an English page; the Chinese term column is retained as a bilingual mapping | Translated literally; term column preserved intentionally |
| `topic_discussion/communication_parallelism/experiment_assets.md` | Says two RTX 3080s cover “the two-GPU baselines of the three projects”, while the topic registers four project interfaces (79, 87, 80, 81) | Translated as written; count left unfixed |
| `topic_discussion/communication_parallelism/glossary.md` | Uses `进程总数` for “world size”, while `docs/terminology.md` uses `全局进程数`; the closing line describes the Chinese-first writing convention | Chinese term column preserved verbatim; English column kept as `world size` |
| `topic_discussion/data_engineering/intro.md`, `00`–`05` | Link labels are shorter than the target notebook titles and inconsistent across pages: Part 00 · 04 appears as “Configuration and Data Entry” here and “Configuration and I/O” in the agent topic; Part 02 · 32 appears as “SFT Data Admission” while its H1 is “SFT Dataset Contract and Leakage Audit” | Labels translated as written; targets unchanged |
| `topic_discussion/data_engineering/05_post_training_data_interfaces.md` | Two different link labels point to the same evaluation/adoption target; “fake learning” has no standard English term | Translated as written; “Fake Learning” kept in quotes |
| `topic_discussion/data_engineering/experiment_assets.md` | “GPU 训练结果也不能反向证明解析和去污染正确” reads awkwardly as a reverse-proof claim | Translated literally rather than smoothed |
| `topic_discussion/deployment_heterogeneous/03_device_coordination_and_data_path.md` | The first table has four columns but its separator row contains only three cells | Preserved byte-identically; renderer may show a missing divider |
| `topic_discussion/deployment_heterogeneous/05_observability_regression_and_release.md` | The “From paired regression to release validation” section forwards readers to 06 selection/cost rather than release validation | Heading/body mismatch preserved |
| `topic_discussion/deployment_heterogeneous/01`–`02`, `casebook.md` | Link labels abbreviate target notebooks differently from their English H1s (e.g. “Single-Card Deployment Comparison” vs “Multi-Model Deployment Comparison”, “Quantized Artifact Admission” vs “Quantization Artifact Evaluation Project”) | Labels translated as written; targets unchanged |
| `topic_discussion/inference_optimization/experiment_assets.md` | Links to 15 benchmark result JSONs under `benchmarks/results/` that are absent from the repository (`inf_execution_dispatch_compile_…`, `inf_iteration_budget/…`, `inf_continuous_batching/…` ×2, `inf_proposal_…`, `inf_eagle_…`, `inf_parallel_drafting_…`, `inf_chunked_prefill/…` ×2, `inf_serving_overlap_…`, `part05_inference_service/…`, `inf_mtp_…` ×5) | Targets preserved; pre-existing missing assets, not fixed |
| `topic_discussion/inference_optimization/08_distributed_inference_and_parallelism.md` | Links to `87_Model_Internal_Parallel_Benchmark.ipynb`, but the repository contains `87_Reserved_87.ipynb` | Target preserved; pre-existing broken link (also recorded for notebooks 2_8/2_9/2_10) |
| `topic_discussion/inference_optimization/intro.md` | Labels the Part 05 exit “Inference Service Delivery Integrated Project” while the target `01_Inference_Service/index.md` H1 is “01 · Inference Service Delivery Project” and the summary page is titled differently | Label translated as written; naming inconsistency preserved |
| `topic_discussion/inference_optimization/01_request_path_and_metrics.md` | Related-reading label for notebook 66 says “Single-Card Inference Measurement Baseline” while the notebook H1 is “Inference Measurement Baseline” | Label translated faithfully; mismatch preserved |
| `topic_discussion/inference_optimization/experiment_assets.md` | The Attention row's “1/32 Token” unit is ambiguous (tokens per batch or batch size), and the root-path MoE result directory differs from the directory-style paths used by sibling experiments | Translated literally; ambiguity preserved |
| `topic_discussion/inference_optimization/glossary.md` | Maps 连续接受长度 to `accepted prefix length`, while the Part 02 glossary addition records `consecutive acceptance length`; the page also describes the Chinese-first writing convention | Used `accepted prefix length` consistently within this topic (including `03` and `casebook`); Chinese term column preserved; cross-topic alias recorded here |
| `topic_discussion/inference_optimization/experiment_assets.md` | The outbound `../quantization_compression/experiment_assets.md#机制实验注册表` link had no explicit `<a id>` and resolved only through the Chinese heading slug | **Resolved in `07-15`:** `<a id="机制实验注册表"></a>` added to `quantization_compression/experiment_assets.md`; target preserved |
| `topic_discussion/inference_optimization/quickstart.md` | The `#常见异常` anchor has no inbound link anywhere in the repository | Preserved as written for compatibility |
| `topic_discussion/inference_optimization/04_kv_cache_lifecycle_and_reuse.md` | The source glosses 块表 with the identical English term “block table” | Rendered once as “block table”; redundant gloss not repeated |
| `topic_discussion/llm_architecture_evolution/08_representative_models.md`, `casebook.md`, `walkthrough.md` | Link labels drift from the target notebooks' English H1s: 08 is labelled “Configuration and Structure Audit” (H1 “Model Configuration Choices”), 61 “Model Architecture Exploration” (H1 “Model Architecture Audit”), 71 “MLA / KV Structure Benchmark” (H1 “MLA / KV Cache Architecture Benchmark”), 44 “Local and Sparse Attention” (H1 “Local, Sliding-Window, and Sparse Attention”) | Labels translated as written; targets unchanged |
| `topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.md` | The related-reading label reads “线性注意力与递推状态”, while notebook 45's H1 elsewhere reads “线性 Attention 与递推状态” | Label translated as written; pre-existing wording drift |
| `topic_discussion/llm_architecture_evolution/quickstart.md` | Quotes the installer success message as “environment installation and pre-check complete”, but `tools/install_environment_profile.py` prints the literal Chinese sentence “环境安装与预检完成……” | Quote translated as written; tool output is out of scope and was not changed |
| `topic_discussion/llm_architecture_evolution/experiment_assets.md` | Two registered result paths are absent from the repository (`benchmarks/results/44_sparse_attention/gpu_sdpa_window_rtx5070ti_window_ladder_v2.json`, `benchmarks/results/45_linear_recurrent_state_rtx5070ti_recurrent_v2.json`); “Step1–4” leaves it ambiguous whether the range scopes only 00–08 or the whole list; the narrative says “the four experiments” while the execution-order table lists five stages (0 plus 1–4) | Paths and wording preserved; pre-existing ambiguities not fixed |
| `topic_discussion/llm_architecture_evolution/04_attention_evolution.md` | The English half of the H1 (`Attention Representation Evolution`) omits the KV Cache named in the Chinese half; the source calls position and access mask “two other classes of choice” without enumerating the first classes | H1 English half kept per §9.3; elliptical phrase translated literally |
| `topic_discussion/llm_architecture_evolution/08_representative_models.md` | Refers to “LLaMA-style” and “a given Qwen snapshot” without pinning concrete revisions, while the surrounding text requires a fixed revision | Translated as written; revisions not invented |
| `topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.md` | Two comparison tables sit back to back with no lead-in prose before the second | Structure preserved |
| `topic_discussion/llm_architecture_evolution/*.md` | Embedded SVGs (`overview_map`, `block_overview`, `attention_representation_map`, `deepseek_attention`, `moe_sparsity`, `representative_models_matrix`, etc.) keep Chinese diagram labels | Alt text translated; diagram text out of scope for this phase |
| `topic_discussion/memory_performance_tuning/intro.md` | The only page in the topic is a Chinese-first bilingual migration notice with no mechanism body; its H1 is `旧显存路线迁移说明 \| Legacy Memory Optimization Route` and the old `01–07`, `walkthrough`, and `casebook` content has been removed upstream | Kept the English H1 half and translated the notice/routing table; historical links are not redirected here |
| `topic_discussion/multimodal/glossary.md` | Unlike `07-01`…`07-09`, this topic's glossary is monolingual (`术语 \| 本专题中的含义 \| 容易混淆的对象`) with no Chinese–English mapping column | Translated the term column itself to canonical English, so the page and its mirror contain no residual CJK |
| `topic_discussion/multimodal/casebook.md` | Link label “01 Detection Paradigms” does not match the target page title “Object Detection: From YOLO to DETR” | Label translated as written; target unchanged |
| `topic_discussion/multimodal/03_vlm_architecture_and_input_contract.md` | The source mixes `视觉 token` and `视觉词元` for the same concept, and capitalizes `Prefill`/`Decode` inconsistently | Both rendered “visual token”; lowercase in prose, title case only as table stage labels |
| `topic_discussion/multimodal/05_multimodal_profiling_and_deployment.md` | Titled “Visual and Multimodal Critical Path” while covering both the detection and VLM branches; one cell says “VLM first token is slow” rather than TTFT | Title and cell translated literally; numeric H1 prefix restored |
| `topic_discussion/multimodal/01_detection_yolo_to_detr.md` | Heading “What objects a detection workload must fix” uses 对象 for workload items, not detected objects | Translated literally; ambiguity preserved |
| `topic_discussion/multimodal/02_realtime_detr_evolution.md` | Describes third-party RT-DETRv2/RT-DETRv3 repositories as “official” implementations per the source | Links and wording preserved; not independently verified |
| `topic_discussion/multimodal/experiment_assets.md` | States that no fixed dedicated GPU environment exists yet, then specifies 12 GB / 24 GB single-GPU targets; the gap is acknowledged but not resolved | Translated as written |
| `topic_discussion/multimodal/*.md` | Embedded SVGs (`multimodal_overview`, `multimodal_knowledge_map`, `cnn_vit_visual_representation`, `yolo_detr_detection_paradigms`, `rtdetr_evolution_deployment`, `vlm_architecture_input`, `vlm_workload_baseline`, and the walkthrough diagrams) keep Chinese labels | Alt text translated; diagram text out of scope for this phase |
| `topic_discussion/operator_optimization/experiment_assets.md` | One project cell says “Six wrong variants are rejected” but enumerates five cases (capacity equality, ignoring quality/evidence, capability passing as business demand, hour conversion, dropping ties) | Translated as written; count mismatch recorded |
| `topic_discussion/operator_optimization/intro.md`, `07_integration_benchmarking_and_adoption.md`, `walkthrough.md`, `experiment_assets.md` | Links target `05_Integrated_Projects_and_Decisions/05_Operator_Optimization_Delivery/index.md`, which does not exist (only projects 01–04 are present); `experiment_assets.md` also references an absent `project_config.example.yaml` | Targets preserved; same broken target as the Part 05 intro row above |
| `topic_discussion/operator_optimization/04_attention_and_inference_data_paths.md` | Visible labels drift from target page titles: “Training body 02 · Transformer Local Backward” (page title “02 Autograd and Transformer Backward”), “Part 02 · 54 KV Quantization”, and “Part 02 · 25 W8A16” | Labels translated as printed; targets unchanged |
| `topic_discussion/operator_optimization/*.md` | Embedded SVGs (`operator_optimization_task_route`, `operator_optimization_knowledge_map`, `operator_comparison_scope`, `operator_fusion_lifecycle`, `operator_memory_flow`, `operator_gemm_tile_reuse`, `operator_attention_block_state`, `operator_autotune_evidence`, `operator_tile_resource_tradeoff`, `operator_execution_path`, `operator_transfer_pipeline_timeline`, `operator_block_cost_comparison`, `operator_optimization_overview`, `operator_optimization_evidence_flow`) keep Chinese labels | Alt text translated; diagram text out of scope for this phase |
| `topic_discussion/performance_analysis/intro.md`, `01_why_profiling_matters.md` | The same notebook is labelled `Part 01 · 13 Bottleneck Localization` in `intro.md` but `Part 01 · 13 Profiling and Bottleneck Analysis` in `01`; `Part 00 · 18` is labelled `Memory Analysis` rather than the notebook's `Memory Profiling and Optimization` | Labels translated as written; pre-existing drift |
| `topic_discussion/performance_analysis/04_memory_timeline_and_residency.md` | The figure paragraph says only the interval where all four object classes are resident together is the peak interval, which does not follow directly from the `M(t)` formula and the stated illustrative sizes | Translated literally; claim preserved |
| `topic_discussion/performance_analysis/casebook.md` | Row 3's mechanism label `Main text 04: Memory Timeline and Object Residency` does not match the target page H1 `04 Memory Timeline and Residency State` | Label translated as written; target unchanged |
| `topic_discussion/performance_analysis/*.md` | Embedded SVGs (`profiling_objects_and_methods`, `profiling_task_route`, `profiling_evidence_chain`, `profiling_evidence_overview`, `reproducible_baseline_contract`, `time_breakdown_trace`, `memory_timeline_diagnosis`, `communication_overlap_map`, `benchmark_validation_board`, `action_decision_board`) keep Chinese labels | Alt text translated; diagram text out of scope for this phase |
| `topic_discussion/performance_optimization/02_observability_and_profiling.md` | Titled 资源约束与候选代价 (“Resource Constraints and Candidate Cost”), while the file name says `observability_and_profiling` and the page is not about observability; the heading text says the page “estimates” FLOPs/bytes/capacity but the body only gives qualitative hypothesis tables | Title and wording translated as written; name mismatch not fixed |
| `topic_discussion/performance_optimization/01_performance_problem_and_benchmark.md` | Says “this section turns an existing diagnosis into a comparable experiment” although the page contains no runnable experiment | Translated literally |
| `topic_discussion/performance_optimization/03_training_memory_ledger.md` | Uses 资源账本 (resource ledger) while the file name and Part 02 page use “memory ledger”; refers to a “KL constraint” for GRPO without defining it | Both renderings kept as written; term not expanded |
| `topic_discussion/performance_optimization/04_inference_memory_and_kv_cache.md` | The second table mixes “state per request” and “state per token” denominators without stating the unit; the “quantization is faster under the same request load” row presupposes a fixed-workload comparison the preceding paragraph only implies | Translated as written; denominators not unified |
| `topic_discussion/performance_optimization/06_cost_model_and_production_decision.md` | H1 says “single-candidate execution and admission” while the third table adds a post-training quality row and a multi-GPU scaling row; `模型检查产物` is ambiguous between checkpoint and generic artifact | Title and tables preserved; ambiguity recorded |
| `topic_discussion/performance_optimization/casebook.md` | Row 8 routes a confirmed single-operator compute/memory limit to `02_observability_and_profiling.md` rather than the operator topic; label “Training Resource Ledger” abbreviates the actual page title “Training Input, State, and Resource Ledger” | Labels translated as written; targets unchanged |
| `topic_discussion/performance_optimization/experiment_assets.md` | PERF-INPUT row accepts the prefetch candidate although the pinned single-process step has the lowest median and a different configuration wins each metric; the historical initial-candidate row notes cosine values slightly above 1; the “composition transitional version” is labeled v2 but still uses the v1 workload (5/20 rounds vs the current 12/24) | Values and version labels preserved, not reconciled |
| `topic_discussion/performance_optimization/quickstart.md` | §1 lists Part 05 Performance Optimization Delivery under `PERF-CUDA-MECHANISM` while §2 says Part 05 · 03 does not need the delivery control environment; the reused environment is named `llm_perf_cu128` even for the non-GPU result close-out | Translated as written; identifiers unchanged |
| `topic_discussion/performance_optimization/intro.md`, `01`–`07` | Some notebook labels abbreviate their target H1s (e.g. “02 Resource Constraints and Candidate Cost” vs the file name; “06 Single-Candidate Admission” short form in the casebook); `79` is cited by bare number | Labels translated as written; targets unchanged |
| `topic_discussion/performance_optimization/*.md` | Embedded SVGs (`performance_optimization_roadmap`, `performance_optimization_knowledge_map`, `performance_comparison_contract`, `attribution_to_candidate_hypothesis`, `training_state_peak_overlap`, `post_training_resource_paths`, `kv_capacity_concurrency_latency`, `io_critical_path`, `production_admission_gate`, `strategy_combination_decision`) keep Chinese labels | Alt text translated; diagram text out of scope for this phase |
| `topic_discussion/performance_analysis/quickstart.md` | The `07-12` batch translated the headings `## 3. 中断续装与重新进入`, `## 4. 手动创建（可选）`, `## 5. 验证与常见问题` without compatibility anchors, so the three inbound links from `performance_optimization/quickstart.md` no longer resolved | Repaired during `07-13` by adding `<a id="_3-中断续装与重新进入">`, `<a id="_4-手动创建-可选">`, `<a id="_5-验证与常见问题">`; link targets left byte-identical |
| `topic_discussion/post_training_optimization/01_sft_data_and_loss.md` | Uses an em dash in 指令—回答; the illustrative dialogue (“1+1 等于几”) is localized as “What is 1+1?” | Em dash kept as `instruction—response`; example translated literally |
| `topic_discussion/post_training_optimization/02_lora_peft_design.md` | H1 term 训练对象 (“training objects”) has no direct English noun phrase and must stay distinct from 训练目标 (“training objective”) | Rendered “the Objects Being Trained” |
| `topic_discussion/post_training_optimization/03_training_control.md` | Uses 梯度累计 (a variant of 梯度累积) in one paragraph; 一种16位浮点格式 has no space between the Chinese and the digits | Both rendered “gradient accumulation” and “a 16-bit floating-point format”; the source variant noted, not “fixed” |
| `topic_discussion/post_training_optimization/05_dpo_and_preference_optimization.md` | 参考策略 (reference policy) and 参考模型 (reference model) are used interchangeably for the same fixed comparison role | Translated literally as both terms rather than unified |
| `topic_discussion/post_training_optimization/07_grpo_and_groupwise_alignment.md` | Refers to “本专题的 GRPO 练习 / RLOO 练习” without naming the target notebooks | Rendered “the GRPO exercise in this topic”; no target invented |
| `topic_discussion/post_training_optimization/08_trajectory_lifecycle_and_environment_interaction.md` | Leaves “the range the algorithm allows” unnamed and gives no clipping threshold | Translated as written |
| `topic_discussion/post_training_optimization/09_rl_execution_system_and_efficiency.md` | Title 在线训练交付与执行系统 is broader than both the file name (`rl_execution_system_and_efficiency`) and the body, which covers only the RL loop; the illustrative pipeline numbers (30/20/25 per second, ceiling 20/s) are carried with a “schematic” caveat | Title translated as written; numbers preserved |
| `topic_discussion/post_training_optimization/10_evaluation_and_adoption_decision.md` | Heading 能力提升与学生压缩使用不同参照 is terse; 学生压缩 is read as distillation-for-compression, consistent with the following paragraph | Rendered “Capability Gains and Student Compression Use Different References”; Chinese anchor preserved |
| `topic_discussion/post_training_optimization/casebook.md` | Link labels drift from target titles: `32 数据审计` → “Data Audit” (target H1 “SFT Dataset Contract and Leakage Audit”), `04 基线与训练交付` vs `04 SFT 实验与交付`, `03 训练控制` vs `03 低资源训练`, `08 轨迹生命周期` vs `08 轨迹状态`, `09 在线执行系统` vs `09 执行恢复`; 02 is listed twice with different labels | Labels translated as printed; targets unchanged |
| `topic_discussion/post_training_optimization/experiment_assets.md` | One source cell (`格把 聊天模板…`) reads ungrammatically; the `v9_3` paragraph says “32 responses in each round” while describing v9_2/v9_3 pairs; several source double spaces around CJK | Rendered literally with normal spacing; values untouched |
| `topic_discussion/post_training_optimization/formula_reference.md` | `$T$` denotes the terminal reward position without being redefined in the preference/reward section; `$\lambda$` (GAE) and `$\lambda_{on}$` (distillation), and `$\varepsilon$` versus `$\epsilon$`, are distinguished only in prose; one source link ran straight into the following prose | All symbols and formulas preserved; one English colon inserted for readability |
| `topic_discussion/post_training_optimization/glossary.md` | Section heading 教师反馈与学生蒸馏 differs from the formula page section 教师反馈与独立学生训练; “Agent Infra” is kept as an unexpanded team name; the usage rules describe the Chinese-first writing convention | Anchor bridges the differing wording; term column and rules preserved |
| `topic_discussion/post_training_optimization/quickstart.md` | §1 `PT-DISTILL-CUDA` row says “fixed-trajectory KD and online distillation” while §2 and the walkthrough use “student on-policy distillation”; §5 requires a same-name Jupyter kernel but exempts `PT-VERL-CUDA` from kernel registration | Rendered literally; self-tension preserved |
| `topic_discussion/post_training_optimization/intro.md` | Task0 labels notebook 33 “Post-Training Admission” (its H1 is “Post-Training Admission and Stage Selection”; other translated pages use “Fine-Tuning Admission”) | Short label kept as written |
| `topic_discussion/post_training_optimization/*.md` | Embedded SVGs (`post_training_roadmap`, `sft_prediction_and_label_alignment`, `sft_data_supervision_pipeline`, `lora_peft_decision`, `sft_training_control_timeline`, `dpo_pairwise_objective`, `rlhf_ppo_system_loop`, and the walkthrough diagrams) keep Chinese labels | Alt text translated; diagram text out of scope for this phase |
| `topic_discussion/quantization_compression/01`, `02` | `01` table cell 量化参数覆盖的输入分布 → 代表性变化时的质量稳定性 is terse; `02` says “不能只‘随便取几条样本’” and calls PTQ “一次低成本分流” | Translated literally; emphasis preserved |
| `topic_discussion/quantization_compression/03_low_bit_training_adaptation.md` | States that QLoRA and QAT are “the training branches currently built” (a scope claim about the repository); keeps the `计算数据类型（compute dtype）` parenthetical | Translated as written; parenthetical kept |
| `topic_discussion/quantization_compression/04_weight_only_compression.md` | First bullet ends with `;` and the second with `.`; page 02 is cited inline as a bare number | Punctuation and bare number preserved |
| `topic_discussion/quantization_compression/06_deployment_and_benchmark_decision.md` | `Task5` / `Task6` carry no space, unlike the `Task 6` style used elsewhere; the Task5 arrow chain is inline code whose stage names had to be translated | Markers kept as `Task5:` / `Task6:`; code span translated as prose |
| `topic_discussion/quantization_compression/07_pruning_distillation_and_structured_sparsity.md` | Table row lists `Head, channel, neuron, layer, or Block` with mixed capitalization and granularity; the “object—training state—execution path—quality evidence” em-dash chain is kept | Capitalization and chain preserved |
| `topic_discussion/quantization_compression/casebook.md` | Link labels drift from target H1s: `01 Object and Error` vs “Quantization Objects, Representation, and Error”; `04 Weight Quantization` vs “Weight-Only Quantization”; `05 Runtime Quantization Path` (singular) vs “…Paths”; `06 Execution and Decision` vs “Artifact, Execution, and Workload Decision”; capital `Cache` in `Cache 账本` | Labels translated as written; targets unchanged |
| `topic_discussion/quantization_compression/experiment_assets.md` | Two registered artifact directories are absent from the repository (`benchmarks/artifacts/40_gptq_awq/default11/`, `benchmarks/artifacts/53_smoothquant/default111/`); the page mixes capitalized `Kernel`/`Serving`/`Prefill` with lowercase terms; two result JSONs lack a notebook-number prefix | Paths and capitalization preserved; pre-existing missing assets not fixed |
| `topic_discussion/quantization_compression/glossary.md` | Usage rules still describe the Chinese-first convention (“Chinese primary term (English)”) and quote the prohibited mixed-language example “比较 baseline 和 candidate 的 latency gain” verbatim | Term column kept as a bilingual mapping; example kept untranslated because it illustrates the style being prohibited |
| `topic_discussion/quantization_compression/intro.md`, `quickstart.md`, `walkthrough.md` | `intro` keeps the U+3000 ideographic space and `Part 05·04`; Task2 says “Task1 的 25 提供表示前置”; `quickstart` uses a full-width colon in `## Q-CPU：…` but half-width in the other three environment headings; `walkthrough`’s causal chain is inline code whose prose had to be translated | All preserved or translated in place without normalization |
| `topic_discussion/quantization_compression/*.md` | Embedded SVGs (`quantization_objects`, `ptq_qat_timing`, `low_bit_training_state`, `weight_only_compression`, `fp8_kv_cache`, `artifact_execution_decision`, `compression_extensions`, `quantization_symptom_diagnosis`, and the walkthrough diagrams) keep Chinese labels | Alt text translated; diagram text out of scope for this phase |
| `team_study/part2_l1_202606/intro.md` | H1 reads `组队学习口记录` (typo for `记录`); the Task1 heading is truncated (`PyTorch 入门与基础算`, missing `子`); three squad quotes use a mismatched `“新手营“`; `【每日竞答集锦】` is plain text followed by a URL, not a Markdown link | Rendered as “Group Study Session Record” and “Basic Operators”; quote pairs normalized; label rendered `Daily Quiz Highlights: <url>` so it does not parse as a malformed link |
| `team_study/part2_l1_202606/intro.md` | Community handles and squad names are proper nouns; the source also has irregular spacing in the `Task1`/`Task2` headings and duplicates Task2's notebook in the Task6 note list | Handles kept verbatim with one-off glosses for `MoE气氛组`, `注意力全押队`, `新手营`; heading spacing and the note list preserved as written |
| `team_study/part2_l1_202606/group_topic_1.md` | Attributes shared-prefix optimization to “P-MoE”; calls the inference scheduler's data structure PagedAttention; uses a rough “FFN is 2/3 of parameters” figure and a loose “halved / reduced by 75%” bandwidth claim; second-person study-note register | Translated as written; none of the claims or the register were corrected |
| `team_study/part2_l1_202606/group_topic_2.md` | Informal transcript with typos, a run-on first heading, a stray space before a Chinese comma in Q2, and an ambiguous A7 (“反向传播前传播的是没有再次归一化之前的”); the `-- gpt5.5的总结` attribution is part of A5 | Register, colon forms, blank-line runs, and attribution preserved; ambiguity left unresolved |
| `team_study/part2_l1_202607/intro.md`, `part2_l2_202607/intro.md` | Task labels do not match their notebook H1s (e.g. `2.5 反向传播与显存优化` links a page titled “Preference Optimization and Alignment”; `2.8`/`2.9` likewise); the L2 closing project is named `31 Inference Performance Comparison` but links `66_Inference_Performance_Comparison.ipynb` | Labels translated as written; targets and names unchanged |
| `docs/maintenance.md` | Translating `## 常用命令` and `## 同步与验证层级` would break inbound links from `docs/contributing.md` and `docs/template_guidelines.md`; `docs/part02_result_assets.md` (translated later in `09-2`) targets `#模型评测与跨专题质量门槛` | Added `<a id="常用命令"></a>`, `<a id="同步与验证层级"></a>`, and `<a id="模型评测与跨专题质量门槛"></a>` before the translated headings; all inbound fragments resolve |
| `docs/maintenance.md` | Links to `./guide.md#项目环境预检与安装`, but `guide.md` has no matching heading or anchor (already broken before translation) | Target preserved byte-identically; no section invented |
| `docs/maintenance.md`, `docs/template_guidelines.md`, `docs/contributing.md`, `docs/gpu_environment_assets.md` | Link to `./authoring/**`, `./asset_registry.md`, `./documentation_assets.md`, and `./automation_assets.md`, none of which exist in the repository | Targets preserved; pre-existing missing pages recorded, not created |
| `docs/template_guidelines.md` | Shared-rule bullet 中文承担解释 (“Chinese carries the explanation”) is a Chinese-edition writing convention that reads oddly on an English page | Translated literally; the rule was not rewritten |
| `docs/template_guidelines.md` | Heading prefixes use Chinese numerals (一、…九、) while sibling prose pages use Arabic numbering | Rendered as `1.`–`9.` in order; no inbound Chinese anchor targets these headings |
| `docs/gpu_environment_assets.md` | `Part 05·03、05 综合项目` and `Part 05·01 服务对照及 04 量化产物验证` leave the second project index unresolved | Rendered “Part 05 · 03, 05 integrated projects” and “Part 05 · 01 serving comparisons and 04 quantized artifact validation”; ambiguity preserved |
| `docs/gpu_environment_assets.md` | `普通 CPU 机制练习、题目与测试` makes 练习 and 题目 overlap in English (“practice, exercises, and tests”) | Translated as written |
| `docs/gpu_environment_assets.md` | Pre-existing cross-topic drift: the same 上下文切分 is “context splitting” in `topic_discussion/communication_parallelism/quickstart.md` but “context sharding” in that topic's `experiment_assets.md` | Used “context splitting” here to match the Quickstart this row links to; drift recorded, not normalized |
| `docs/cnb/README.md` | Self-declared legacy page: its blockquote says the current CNB source of truth moved to the root `cnb/README.md` and the `cnb/environment*.yml` files, yet the body still describes `cnb/environment.yml` as future work and keeps `Part 3` / `Part 0-2` numbering while the corpus now uses `Part 03` / Parts 00–02 | Translated as written; legacy status and numbering not corrected |
| `docs/contributing.md` | Welcome line carries the bilingual name `大模型算法实战教程 / LLM Algorithm Practice Lab` | Kept the English half only |
| `docs/part02_result_assets.md`, `docs/topic_asset_registry.md`, `docs/terminology.md` | Also link to `./asset_registry.md`, which does not exist (same pre-existing gap as the 09-1 pages) | Target preserved; page not created |
| `docs/part02_result_assets.md` | The project-level asset matrix lists `78` before `77`; the `mechanism-gpu-probe` row names pages 34–41 and 46–49 while the audit covers 60–86 only | Order and page ranges preserved |
| `docs/part02_result_assets.md` | “84–86 尚无稳定结果资产；先定义错误的代价较低” can be read as “defining them first makes a mistake cheaper” or “defining them wrongly first costs less” | Translated with the first reading |
| `docs/part02_result_assets.md` | The cross-entry column abbreviates topic names (后训练 / 性能 / 推理 / 量化 / 部署 / 架构 / 模型评测) while the canon appears elsewhere; the snapshot is dated 2026-09-30 with counters that may already be stale | Short forms translated as short forms; date and counters kept as written |
| `docs/part02_visual_assets_audit.md` | `30_long_context_budget.svg` is typed “Teaching diagram” in the audit table but grouped under “B. Route Consolidation Diagrams”; `31`/`32` carry their own types that also differ from the group name | Types and group membership preserved |
| `docs/part02_visual_assets_audit.md` | The “P0 First Batch Notes” list (`01 / 05 / 09 / 10 / 20 / 22 / 23 / 24 / 25`) omits `02`, yet the status update below records a text-reduction round for `02_swiglu_gate.svg`; “Reduced SVG Follow-up” and its conclusion list the same batch in different orders | Lists and orders preserved |
| `docs/part02_visual_assets_audit.md` | The audit table skips asset numbers `15`, `16`, `18`, and `21` without explaining why; `05_llama_block.svg` is called a localization candidate while other `ok` P0 rows only say terminology can be unified later | Numbers and criteria kept as written |
| `docs/topic_asset_registry.md` | The same topic appears as 模型架构演进 in the overview/maintenance tables and as 大模型架构演进 in the maturity audit | Both rendered `LLM Architecture Evolution`; source inconsistency left unfixed |
| `docs/topic_asset_registry.md` | The shared-asset table lists 数据工程 as the producer of its own data-lineage row (`数据工程、64、50`), and the architecture maintenance row runs a producer chain into the audit role without punctuation | Translated as written |
| `docs/topic_discussion_visual_assets_audit.md` | The recommended review order names `kv_cache_scheduling.svg`, while the audit table above lists `kv_cache_backend_mechanisms_zh.svg`; the named file appears in neither the table nor the cluster list | Order preserved; missing asset not invented |
| `docs/topic_discussion_visual_assets_audit.md` | “Existing Asset Clusters” names legacy topic directories (`fine_tuning_training`, `communication_parallel`, `profiling`, `compiler_graph_optimization`, `post_training_alignment`, `quantization`, `model_architecture`) that no longer exist under `topic_discussion/` | Identifiers kept unchanged |
| `docs/verification/inference_projects.md` | §5 ends “版本为 `inference-benchmark/v1`。执行：” and the next paragraph is about historical 66 results, so the “Run:” instruction dangles before the command block; the page title covers 66–72 but project 71 never appears (§4 is titled “67–72” and lists 67, 68, 69, 70, 72) | Order and omission preserved |
| `docs/verification/memory_projects.md` | §2 lists projects as 73, 76, 75, 74 rather than ascending | Order preserved |
| `docs/terminology.md` | The usage rules still describe the Chinese-edition convention (first occurrence as `中文（English / 缩写）`, `offload` rendered `卸载`, activation checkpointing rendered `激活检查点（activation checkpointing）`) | Term columns preserved byte-identically and the quoted patterns kept, since this page is the bilingual mapping reference; explanatory prose translated |
| `tools/README.md` | Says existing commands and imports keep their original paths “for now”, while the classification table presents a target layout that has not been implemented | Translated as written; the “for now” versus target-plan tension is in the source |
| `tools/diagram_style_guide.md` | The color table gives 计算/机制 and 警告/调整 the same fill `#FEF3C7` (borders differ); the minimal SVG skeleton defines no nodes for the CSS classes it ships; the guide is written for the still-Chinese diagrams | Translated as written; the default CJK font stack and Chinese-diagram assumptions kept |
| `tools/tests/README.md` | Says the training-semantics tests need “CPU PyTorch” and should “skip explicitly” when it is missing, without naming the skip mechanism | Translated as written; the skip is `unittest.skipUnless` in the test module itself |
| `cnb/README.md` | Uses `Chapter 0 / 1 / 2 / 3` while the corpus uses `Part 00`–`Part 05`; overlaps the self-declared legacy page `docs/cnb/README.md` and describes some items as future work | Wording preserved as `Chapter`; legacy status and numbering not corrected |
| `02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.ipynb`, `80_MoE_Expert_Parallel_Benchmark.ipynb` | Link targets swap the 46/47 numbering: 79 points at `46_Communication_Profiling_with_NCCL` (the file is 47), and 80 points at both `47_MoE_Expert_Parallel` (the file is 46) and `46_Communication_Profiling_with_NCCL` | Pre-existing target drift; targets preserved, not fixed |
| `02_PyTorch_Algorithms/87_Reserved_87.ipynb` | Links to `88_Reserved_88.ipynb`, which does not exist (88 is `88_Distilled_Student_Delivery_Project`) | Target preserved; pre-existing broken link |
| `02_PyTorch_Algorithms/INF-PARALLEL-DRAFTING_DFlash_and_DSpark.ipynb` | Links to `INF-PROPOSAL_Dynamic_Proposal_Budget.ipynb`, while the file is `INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.ipynb` | Target preserved; pre-existing broken link |
| `02_PyTorch_Algorithms/68_Speculative_Decoding_Benchmark.ipynb` | Related links point to five `benchmarks/results/68_*` JSON/log files that are absent from the repository | Targets preserved; pre-existing missing assets recorded by the M11 link scan |
| `tools/diagram_style_guide.md`, `tools/README.md`, `cnb/README.md`, `tools/tests/README.md`, `tools/_scratch/README.md` | M10 pages have no generated docs mirror and are not part of the VitePress navigation | Translated in place; no regeneration run |
| `05_Integrated_Projects_and_Decisions/01_Inference_Service/index.md` | The metadata line keeps the source's ideographic space U+3000 between project type and environment | Preserved byte-for-byte; the only non-ASCII character in the page |
| `03_Triton_Kernels/11_Triton_Flash_Attention.ipynb` | Display tag value reads `online Softmax` (from `` `在线 Softmax` ``) while body prose uses `Online Softmax` | Tag kept as translated; capitalization drift left as written |
| `team_study/part2_l1_202606/group_topic_1.md` | H1 reads “Top 10 Core Fundamentals of LLM Algorithm Systems”, while the link label in `team_study/part2_l1_202606/intro.md` reads “Large-Model Algorithm Systems” | Both translated as written; cross-file label drift preserved |
| `04_CUDA_and_System_Optimization/19_TCO_and_Hardware_Selection.ipynb` | Environment display value is `[CPU-first](#runtime-environment)` for `CPU 主线`, while Parts 00–02 prose uses `CPU mainline` | Intentional per the glossary (`CPU-first` is kept as a display metadata value); no change |

## How to update this file

1. Mark the file checkbox.
2. Update the dashboard counts and percentage.
3. Add a session-log row for the batch.
4. Add any new roadblock or glossary entry.
5. Update the “Last updated” and “Overall” lines at the top.
6. Keep `SPEC.md` in sync if the inventory changes.

