# Data Engineering Experiment Assets

A data engineering experiment validates identity, rules, and lineage first; it enters a GPU or serving environment only when training throughput, model quality, or retrieval service is involved. A CPU rule test cannot replace downstream effects, nor can a GPU training result prove in reverse that parsing and decontamination are correct.

## Environment and Evidence Responsibilities

| Environment | Main task | Can confirm | Cannot confirm |
|:---|:---|:---|:---|
| Python CPU environment | Parse routing, field validation, deduplication, splitting, lineage replay | Rule implementation and run identity | Model capability improvement |
| PT-SFT-CUDA | Packing, labels, training-data admission, and data-version comparison | Quality and resource changes of the current training workload | Retrieval service quality and multi-GPU scaling |
| Retrieval/serving environment | Chunking, recall, answer quality, and request cost | Serving impact of the current knowledge version | Whether a training candidate should be adopted |

## Existing Verification Entry Points

| Data stage | Entry point | Main result | Current boundary |
|:---|:---|:---|:---|
| SFT data admission | [Part 02 · 32](../../02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb), [Part 02 · 64](../../02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.ipynb) | Sample identity, contamination, length, and admission results | Covers only the post-training data branch |
| Preference and independent evaluation | [Part 02 · 50](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb) | Preference pairs, splits, and evaluation isolation | Does not cover general parsers |
| Input performance | [PERF-INPUT](../../02_PyTorch_Algorithms/PERF-INPUT_Training_Input_Pipeline_Performance.ipynb) | Whether data loading, packing, and transfers sit on the critical path | Does not judge data semantic quality |
| Integrated adoption | [Part 05 · Post-Training Delivery Integrated Project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md) | Impact of the data version on candidate delivery | Other consumers need independent protocols |

## Recommended Verification Order

1. Fix the source, license, input snapshot, and consumer contract.
2. Test parsing, deduplication, decontamination, and incremental-replay invariants on the CPU.
3. Freeze the independent evaluation snapshot and failure slices.
4. Change only the data version and run the training, retrieval, or input-performance comparison.
5. Save the quality, failure, and resource-cost records along with the rollback version, then decide to adopt, adjust, or reject.
