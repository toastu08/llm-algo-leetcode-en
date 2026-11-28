# 06 Pipeline Lineage and Downstream Validation

The deliverable of a data pipeline is not a latest file but a replayable change: the input version, processing rules, output shards, failure records, and downstream comparison must all be traceable to the same run identity.

![Data changes flow from the input snapshot to the downstream adoption decision](../../docs/public/topic_discussion/data_engineering/pipeline_lineage_flow.svg)

## How the Run Identity Links Inputs, Rules, and Outputs

Each run fixes the input snapshot, the code or rule version, the configuration digest, and the random seed, and records checksums for output shards. An incremental run must also save a manifest of added, updated, deleted, and unprocessed objects, so that "only part of the data was processed" is not mistaken for a complete version.

| Recorded object | Minimum fields | Purpose |
|:---|:---|:---|
| Input snapshot | Source version, object count, checksum | Confirm which batch of data the comparison starts from |
| Processing rules | Rule version, parameters, dependency environment | Replay parsing, filtering, and mixture decisions |
| Output artifact | Shards, sample count, checksum, consumers | Confirm the version that training or retrieval actually read |
| Failure record | Object identity, stage, reason, retry status | Distinguish missing data from rule rejection |

## How Incremental Execution Keeps Results Consistent

Incremental execution skips only objects whose inputs and rules are both unchanged. When the parser, deduplication threshold, template, or split rule changes, the affected objects must be recomputed; a failed retry must not overwrite the original error. Deciding cache hits from the input—rule—output triple is more reliable than looking only at the file name or modification time.

## How Downstream Comparison Decides Adoption or Rollback

A data version must enter at least one real-consumer comparison: training data is checked for independent quality and capability regression, retrieval data for recall, answer quality, and failing documents, and the input pipeline for throughput and wait time. A version that passes only structural validation can continue to be validated but cannot be adopted directly.

![Structure, quality, and run cost jointly determine whether a data version stays or goes](../../docs/public/topic_discussion/data_engineering/downstream_data_gate.svg)

| Decision | Conditions that must be met | Action |
|:---|:---|:---|
| Adopt | Identity complete, rules pass, downstream quality meets the target, and cost is acceptable | Publish the data version and the consumer manifest |
| Adjust | The direction is valid, but the failure slice, mixture, or run cost still exceeds the target | Keep the evidence and produce a new candidate version |
| Reject | Contamination, quality regression, non-replayability, or an incompatible consumer contract | Roll back to the previous version and freeze the failure records |

## From a Data Version to Project Delivery

[Part 02 · 64 SFT Data Quality Project](../../02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.ipynb) validates training-data admission; [Part 05 · Post-Training Delivery Integrated Project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md) consumes a fixed data version and gives a candidate adoption decision. Retrieval or performance consumers use the same run identity but apply their own quality and cost metrics.
