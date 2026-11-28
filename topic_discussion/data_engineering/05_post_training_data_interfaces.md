# 05 Post-Training Data Interfaces and Diagnostics

## Learning Questions

Post-training data is not usable just by “pasting text together into JSONL”. SFT, preference, and reasoning data share source, version, decontamination, and evaluation isolation, but their supervision signals, format contracts, and failure modes differ. This page connects upstream data processing to interfaces that training can consume and to independent quality validation.

## What Data Interfaces Do the Three Types of Supervision Signals Need

| Data type | Minimum object | Core contract | Main risk |
|:---|:---|:---|:---|
| SFT | `prompt` / `messages`, `response`, `labels` | The chat template aligns with the label mask; irrelevant tokens are not trained | Template misalignment, answer truncation, repeated instructions |
| Preference | `prompt`, `chosen`, `rejected` | Comparable candidates under the same context; the preference source is traceable | Candidates are close in quality, label inconsistency, leakage |
| Reasoning process | Question, process, answer, validation signal | The process granularity is explainable, and the result can be checked by rules or independent evaluation | Forged process, answer leakage, fitting only the surface format |

![The same data identity is routed into three post-training interfaces](../../docs/public/topic_discussion/data_engineering/post_training_data_interfaces.svg)

## Minimum Checks Before Training

| Check | What to confirm | Handling on failure |
|:---|:---|:---|
| Field structure | Required fields, types, message order, and template | Reject writing to the training set, and retain the failure reason |
| Tokenizer and labels | Truncation, special tokens, loss mask, and target tokens | Check label alignment item by item with a small batch of samples |
| Data splits and decontamination | Isolation among training, validation, test, and external benchmarks | Record matching rules, duplicate groups, and exceptions |
| Data distribution | Domain, length, language, difficulty, and safety category | Adjust the mixture or supplement missing samples |
| Downstream quality | Independent tasks, behavior regression, and human failure samples | Do not accept a data version based on training loss alone |

## How Evaluation Data Is Handed to Post-Training Decisions

A post-training project cannot receive only a test file path. The data side needs to deliver a frozen snapshot, input protocol, slices, and failure samples, so that SFT, DPO, PPO, or GRPO candidates can be re-tested under the same input conditions.

| Deliverable | What data engineering must provide | How the post-training side uses it to decide |
|:---|:---|:---|
| Frozen evaluation snapshot | Data version, freeze time, sample ID, and content fingerprint | Whether baseline and candidate compare the same batch of samples |
| Contamination report | Exact / near hits against training, preference, trajectory, and tuning samples | Whether the current evaluation can still serve as independent evidence |
| Input protocol | Prompt or chat template, tokenizer, context and truncation rules | Whether input changes are mistaken for model changes |
| Slice inventory | Task, language, length, difficulty, safety category, and sample count | Whether the overall mean masks local regressions |
| Failure sample set | Parse failures, truncation, scoring conflicts, timeouts, and undecidable states | Whether failures trigger data supplementation, re-evaluation, or candidate rejection |

Quality metrics, judge agreement, safety gates, and `accept / tune / reject` are handled by [Post-Training Independent Evaluation and Adoption Decisions](../post_training_optimization/10_evaluation_and_adoption_decision.md); the data interface ensures that these judgments read the same uncontaminated and traceable input.

## How to Diagnose “Fake Learning”

A drop in training loss only shows that the model fits the current labels better. If independent tasks do not improve, or the output template looks correct but facts or tool results are wrong, first check data leakage, templates, label scope, duplicate samples, and evaluation coverage, rather than first increasing the number of training steps.

| Observed phenomenon | What data engineering checks first | What the post-training side verifies next |
|:---|:---|:---|
| Very low training loss, no validation gain | Duplication, contamination, splits, and label alignment | Independent evaluation and behavior regression |
| Correct format, poor content quality | Instruction/answer quality and task mixture | SFT configuration and the model's capability boundary |
| Unstable preference training | Comparability of chosen and rejected answers and label consistency | β, reference model, and objective function |
| Long reasoning process but wrong answer | Process validation, result validation, and length bias | Reward and judge design |

## When a Data Version Can Enter Training Comparison

An SFT, preference, or reasoning dataset must provide field structure, sample version, contamination checks, label checks, distribution summary, frozen evaluation snapshot, and failure sample records at the same time. [Post-training optimization](../post_training_optimization/intro.md) compares training candidates after these inputs are fixed; quality metrics, judge agreement, and adoption gates are checked uniformly by [Independent Evaluation and Adoption Decisions](../post_training_optimization/10_evaluation_and_adoption_decision.md).
