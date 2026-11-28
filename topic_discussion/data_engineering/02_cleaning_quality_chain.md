# 02 Cleaning, Deduplication, and Quality Evidence Chain

## Learning Questions

Cleaning is not about making text shorter, but about using reviewable rules to remove content that cannot serve downstream tasks while preserving the evidence of "why it was removed or kept." A quality rule is worth continuing to use only after it has been validated on an independent evaluation or in downstream training/RAG results.

## What Risk Each Processing Layer Reduces

| Layer | Risk to handle | Common method | Evidence that must be saved |
|:---|:---|:---|:---|
| Normalization | null values, garbled text, residual HTML, encoding or format anomalies | decoding repair, body extraction, length and character rules | original state, rule version, and reason for change |
| Exact and approximate deduplication | exact duplicates, template duplicates, minor rewrites | hashing, fingerprints, similarity thresholds | duplicate groups, representative samples, and thresholds |
| Quality filtering | junk content, low information density, format errors | heuristics, classifiers, sampling review | quality scores, thresholds, filter reasons, and sampling results |
| Decontamination and splitting | evaluation leakage, near-duplicates from the same source, and future information | matching against the evaluation set, source or time isolation | data splits, matching rules, and exception handling |

![Cleaning, deduplication, quality filtering, and evaluation isolation form an evidence chain](../../docs/public/topic_discussion/data_engineering/data_quality_chain.svg)

## Quality Judgment Contract

| Question | What not to rely on alone | What else to check |
|:---|:---|:---|
| Whether a sample is clean | whether it passes a single regular expression | parsing status, language, length, format, and manual sampling |
| Whether deduplication is effective | the deletion ratio | duplicate groups, semantic near-duplicates, and whether long-tail samples were mistakenly deleted |
| Whether the quality score is credible | classifier scores or perplexity | downstream quality, false-deletion rate, and stability across sources |
| Whether the evaluation is credible | test-set accuracy | training/evaluation isolation, leakage checks, and version records |

## How Evaluation Data Stays Independent

Before an evaluation set enters model comparison, it must also pass identity, contamination, and slicing checks. What is fixed here is "which samples are used for comparison," not "which metric is adopted": whether the scorer is reliable, whether quality improves, and whether a candidate is adopted are still decided by the downstream evaluation protocol.

| Object of check | Content that must be fixed | Failure evidence and handling |
|:---|:---|:---|
| Data identity | dataset ID, version, source, freeze time, and sample fingerprint | stop cross-run comparison when identity is missing |
| Split relationships | training set, validation set, test set, external benchmarks, and online feedback pool | record exact duplicates, near-duplicates, same-source hits, and temporal leakage hits |
| Input protocol | prompt template, tokenizer, context concatenation, and maximum length | create a new evaluation snapshot when the protocol changes, instead of reusing old scores |
| Evaluation slices | task, domain, language, length, difficulty, and safety category | save the sample IDs, counts, and coverage gaps for each slice |
| Failed samples | unparseable, truncated, scoring failures, conflicting annotations, and undecidable cases | register the failure state separately; do not silently discard it or record it as a zero score |

Baseline and candidate must read the same evaluation snapshot. If any of the samples, splits, templates, or filter rules change, a new version must be generated and both sides' results recomputed; otherwise, score changes cannot be attributed to model changes.

## How Quality Rules Receive Downstream Validation

| Capability to supplement | Entry point | Role in this page |
|:---|:---|:---|
| SFT data and quality projects | [Part 02 · 32 SFT Data Admission and Length Audit](../../02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb), [Part 02 · 64 Data Quality Project](../../02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.ipynb) | Connect quality rules to training samples and independent validation |
| Preference data and evaluation isolation | [Part 02 · 50 Preference Data and Evaluation](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb) | Handle chosen/rejected answer quality, annotation consistency, evaluation snapshots, and leakage |
| Post-training projects | [Post-Training Optimization](../post_training_optimization/intro.md) | Validate filter rules with downstream quality and failure cases |

## When Can a Quality Rule Be Accepted

A quality rule is eligible for adoption only when the cleaning rules, duplicate relations, quality scores, sampling review, evaluation snapshot, contamination hits, and downstream results can all be traced back to the same data version. Data that is contaminated or whose processing results are unstable must not enter mixture experiments.
