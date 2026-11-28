# Data Engineering Question Chain: From Raw Data to Training and RAG Evidence

Suppose a team receives a batch of web pages, PDFs, tables, and historical conversations: part of it is to be converted into SFT data, and part is to enter a RAG knowledge base. The real question is not “whether text can be read out”, but whether every downstream result can be traced back to the source, processing rules, data version, and failed samples.

![One data lifecycle branches into training, RAG, evaluation, and performance evidence](../../docs/public/topic_discussion/data_engineering/data_lifecycle_consumers.svg)

## Why the consumer of the data must be determined first

First distinguish to whom the data will ultimately be delivered. Training needs samples, labels, template, split, and evaluation isolation; RAG needs to preserve document structure, chunk, metadata, and index input; performance analysis needs length, packing, and batch ready time. They can share the source and the cleaning chain, but they cannot share the final consumption schema.

First fill in source, license, version, and consumer fields, then use [00 Data Lifecycle and Consumer Contract](./00_data_lifecycle_and_contract.md) to decide the subsequent processing rules.

## How heterogeneous sources become reviewable structured content

A file extension cannot determine the parsing path. First detect content type, encoding, language, and extractability, then route to a text, table, OCR, or media parser; at the same time save the parser version, fallback path, and failure state. Otherwise “parsing succeeded” may mask the loss of tables, order, or text in images.

The output is not a bare piece of text but a structured record with source and parsing status; see [01 Collection, Parsing, and Source Contract](./01_collection_parsing_contract.md) for the specific fields.

## How duplication, contamination, and low-quality risk are narrowed layer by layer

Cleaning, deduplication, quality filtering, and decontamination each address different problems. A high deletion ratio does not mean better quality; a filter must retain duplicate groups, thresholds, sampling review, and independent evaluation evidence before one can judge whether long-tail samples were deleted by mistake and whether the training set leaked into the evaluation set.

Only after completing [02 Cleaning, Deduplication, and Quality Evidence Chain](./02_cleaning_quality_chain.md) can sample mixture be discussed, rather than mixing unstable data directly into training.

## How data mixture and presentation order undergo ablation

Once the data is usable, the training side still has to decide the proportions of source, domain, length, difficulty, and long-tail samples, and whether to adjust them with the training stage. The output here is not a single “best recipe” but an ablative data recipe: every candidate mixture has a fixed version, a control group, a quality gate, and a cost record.

![A data recipe moves from a fixed data pool into downstream ablation](../../docs/public/topic_discussion/data_engineering/data_mixture_validation.svg)

Length and sample packing affect both training sample coverage and training throughput. [03 Data Mixture and Difficulty Progression](./03_data_mixture_and_curriculum.md) hands the two kinds of evidence to post-training and performance optimization respectively for interpretation.

## How generated samples obtain usable evidence

Scarce capabilities can be supplemented through rule-based tasks, model generation, or tool execution, but candidate samples must undergo validation that matches the task. Standard answers, unit tests, tool returns, and human preference solve different problems; validation failures must also retain the reason, to prevent observing only successful samples.

![Synthetic data enters validation triage from the task blueprint](../../docs/public/topic_discussion/data_engineering/synthetic_data_validation_flow.svg)

![Rules, execution, and human review form different validation paths](../../docs/public/topic_discussion/data_engineering/trajectory_validation_routes.svg)

Answers, preference pairs, and execution trajectories that pass [04 Synthetic Data and Trajectory Validation](./04_synthetic_data_and_trajectory_validation.md) still need deduplication, decontamination, and version freezing before they can enter the training interface.

## How qualified data is converted into post-training interfaces

SFT, preference, and reasoning data share the preconditions of traceability, decontamination, and independent evaluation; they differ in the supervision signal. SFT needs prompt/response and labels, preference data needs chosen/rejected, and reasoning data must additionally state how the process and the result are validated.

![The same data identity branches into three types of post-training interfaces](../../docs/public/topic_discussion/data_engineering/post_training_data_interfaces.svg)

[05 Post-Training Data Interfaces and Diagnosis](./05_post_training_data_interfaces.md) converts qualified data into different supervision interfaces. A drop in training loss only shows that the optimization objective has been fitted; whether the target capability is actually acquired still has to go back to independent evaluation and failed samples.

## How processing records enter downstream conclusions

Finally, verify by consumer whether the data actually improves results: training looks at independent quality and behavior regressions, RAG looks at retrieval/answer quality and failed documents, and performance looks at whether length, packing, CPU preparation, and H2D slow down the critical path. Any conclusion must be able to trace back the data version, processing rules, and input distribution.

![A data change flows from an input snapshot to a downstream adoption judgment](../../docs/public/topic_discussion/data_engineering/pipeline_lineage_flow.svg)

[06 Pipeline Lineage and Downstream Validation](./06_pipeline_lineage_and_downstream_validation.md) binds structural checks, quality checks, and downstream comparison to the same run identity. Only when the three kinds of evidence can be traced back together does the data version meet the conditions for adoption or rollback.
