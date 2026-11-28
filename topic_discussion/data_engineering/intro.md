# Data Engineering

> Topic type: horizontal engineering topic　Primary goal: let training, retrieval, and evaluation use traceable, reviewable data.

Data engineering is not a subsidiary step of post-training. Training data, retrieval-augmented generation (RAG) corpora, and online knowledge bases all go through collection, parsing, cleaning, deduplication, quality assessment, version governance, and format conversion; they enter different paths only at the consumption stage: fine-tuning cares about sample format and mixture, retrieval cares about chunking, enrichment, and indexing, and performance engineering cares about length distribution, data loading, and I/O waits.

This topic owns data identity, processing rules, lineage, and quality evidence. Post-training optimization chooses the training route based on these inputs, performance optimization judges whether the data path has become a bottleneck, and inference optimization verifies the impact of retrieval data on request quality and serving cost.

## Learning Path

First establish the data identity of “source—version—processing—split—consumer”, then enter cleaning, mixture, synthesis, or post-training interfaces according to the problem. Evaluation-set isolation and downstream re-testing run through the entire path and cannot be patched in after training ends.

| Task / Topic | Question to answer at this stage | Learning entry and verification exit | Learning order | Main text entry |
|:---|:---|:---|:---|:---|
| Task0 · Data lifecycle and consumers | How does a piece of data flow from source, version, and processing rules to pre-training, post-training, and retrieval? | Core: [Part 00 · 04 Configuration and Data Entry](../../00_Prerequisites/04_Python_Config_and_Data_Entry.ipynb), [Part 02 · 32 SFT Data Admission](../../02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb) | Source identity → data version → consumer contract | [00 Data Lifecycle and Consumer Contract](./00_data_lifecycle_and_contract.md) |
| Task1 · Collection, parsing, and source contract | How do heterogeneous files become unified records that retain source and failure state? | Core: [Part 00 · 04 Configuration and Data Entry](../../00_Prerequisites/04_Python_Config_and_Data_Entry.ipynb) | Content detection → parsing routing → failure retention | [01 Collection, Parsing, and Source Contract](./01_collection_parsing_contract.md) |
| Task2 · Cleaning, deduplication, and quality filtering | How do samples pass quality admission without contaminating an independent evaluation? | Core: [Part 02 · 32 SFT Data Admission](../../02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb), [Part 02 · 50 Preference Data and Evaluation](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb) | Cleaning → deduplication → decontamination → evaluation snapshot | [02 Cleaning, Deduplication, and Quality Evidence Chain](./02_cleaning_quality_chain.md) |
| Task3 · Data mixture and difficulty progression | How do source, length, difficulty, and long-tail samples form an ablative data recipe? | Core: [Part 02 · 30 Long-Context Fine-Tuning](../../02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning.ipynb), [Part 02 · 33 Fine-Tuning Admission](../../02_PyTorch_Algorithms/33_Fine_Tuning_Readiness.ipynb) | Fixed data pool → mixture candidates → downstream ablation | [03 Data Mixture and Difficulty Progression](./03_data_mixture_and_curriculum.md) |
| Task4 · Synthetic data and trajectory validation | How do generated samples enter the data pool after passing rules, execution results, and independent review? | Core: [Part 02 · 50 Preference Data and Evaluation](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb); Extension: [Agent · 01 Trajectory Data and Validation](../agent/01_agent_trajectory_data.md) | Task blueprint → candidate generation → validation triage → version freeze | [04 Synthetic Data and Trajectory Validation](./04_synthetic_data_and_trajectory_validation.md) |
| Task5 · Post-training data interfaces | How is the same source converted into SFT, preference, and reinforcement learning data without losing identity? | Core: [Part 02 · 13 SFT Training Loop](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb), [Part 02 · 15 End-to-End Fine-Tuning](../../02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.ipynb) | Qualified samples → supervision interface → preference/trajectory interface → failure slices | [05 Post-Training Data Interfaces and Diagnosis](./05_post_training_data_interfaces.md) |
| Task6 · Pipeline and downstream validation | How can data changes be replayed, audited, and adopted based on downstream comparison? | Project: [Part 02 · 64 SFT Data Quality Project](../../02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.ipynb), [Part 05 · Post-Training Delivery Integrated Project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md) | Change list → incremental execution → downstream re-test → adopt or roll back | [06 Pipeline Lineage and Downstream Validation](./06_pipeline_lineage_and_downstream_validation.md) |

![Data engineering learning path: from source identity to downstream adoption](../../docs/public/topic_discussion/data_engineering/data_engineering_roadmap.svg)

![Data engineering knowledge map: objects, rules, consumers, and evidence](../../docs/public/topic_discussion/data_engineering/data_engineering_knowledge_map.svg)

## Extension and Cross-Topic Entries

| Usage scenario | Suggested path | Evidence provided by data engineering | Judgment made by the downstream topic |
|:---|:---|:---|:---|
| SFT or preference data | Task0 → Task2 → Task3 → Task5 → Task6 | Sample identity, splits, contamination checks, mixture, and data version | [Post-Training Optimization](../post_training_optimization/intro.md) judges whether training, alignment, and delivery are trustworthy |
| RAG corpus | Task0 → Task1 → Task2 | Parsing results, chunking inputs, source and quality records | [Inference Optimization](../inference_optimization/intro.md) judges retrieval quality, latency, and serving cost |
| Training input performance | Task0 → Task2 → Task3 | Token length, packing, preprocessing, and I/O records | [Performance Optimization](../performance_optimization/intro.md) judges whether the wait is on the critical path |
| Synthetic or tool trajectory data | Task0 → Task4 → Task6 | Task blueprints, candidate trajectories, execution feedback, and validation status | [Agent Infrastructure](../agent/intro.md) judges whether tool use and task closure are effective |

Model evaluation and data engineering share evaluation samples, but their responsibilities differ. Data engineering guarantees that sample identity, split isolation, decontamination checks, slice fields, and failed samples are traceable; model evaluation computes quality, safety, and robustness metrics and compares baselines with candidates. Passing data quality cannot replace a model adoption judgment, and a change in model score cannot in turn prove that data processing was correct.

Supplementary entry points as needed:

- Configuration, paths, and run manifests: [Part 00 · 04](../../00_Prerequisites/04_Python_Config_and_Data_Entry.ipynb);
- Tokenizer, labels, and training interfaces: [Part 02 · 13](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb) and [Part 02 · 15](../../02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.ipynb);
- Length, packing, and training budget: [Part 02 · 30](../../02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning.ipynb) and [Part 02 · 33](../../02_PyTorch_Algorithms/33_Fine_Tuning_Readiness.ipynb);
- Data quality and evaluation isolation: [Part 02 · 50](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb) and [Part 02 · 64](../../02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.ipynb).

## Experiments and Project Exit Points

| Verification level | Run conditions | Conclusions that can be confirmed | Evidence that cannot be replaced |
|:---|:---|:---|:---|
| CPU mechanism | Python, PyTorch, or a tokenizer stand-in | Fields, parsing routing, deduplication, splitting, length, and rule logic | Real training gains and serving quality |
| Single-GPU training | Transformers, Datasets, PEFT | Packing, data loading, training format, and local quality changes | Multi-GPU throughput and production stability |
| Retrieval and serving | Retrieval components and an inference backend | The impact of document processing on recall, latency, cost, and failed samples | The adoption judgment for a training candidate |
| Engineering project | Data version store, orchestrator, and observability tools | Data lineage, incremental runs, failure recovery, and reproducible delivery | Cross-run comparison when the data version is not fixed |

- To advance continuously along one piece of data: read the [data engineering question chain](./walkthrough.md);
- For an existing dataset, training result, or failed retrieval sample: read the [data engineering judgment manual](./casebook.md);
- To deliver a post-training candidate: enter the [Part 05 · Post-Training Delivery Integrated Project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md).

Any conclusion that “the data is better” must correspond to a fixed data version, an independent evaluation set, and downstream re-testing. If any one of these is missing, it can only remain a candidate pending verification.
