# 03 Data Mixture and Difficulty Progression

## Learning Questions

After data cleaning is complete, you still have to decide which samples enter training, at what ratio, length, and order. The goal of a data recipe is not to pursue a single ratio, but to propose verifiable candidates among target capabilities, general capabilities, training budget, and input distribution.

## What Does the Mixture Change

| Dimension | Question to answer | Evidence to retain |
|:---|:---|:---|
| Source and domain | How much do general, domain, synthetic, or high-risk samples each account for? | Source ratios, versions, and licenses |
| Length | How are long and short samples mixed, and is the target context covered? | Token length distribution, truncation rate, packing rules |
| Difficulty and long tail | Do rare tasks receive enough sampling? | Stratified labels, sampling weights, coverage |
| Order | Is there a gradual adjustment from general to specialized, or from short to long? | Stage rules, data version per stage |
| Budget | Does the data volume match the training token / step budget? | Valid tokens, repetition rate, training cost |

## From Recipe to Verifiable Experiment

First fix the model, tokenizer, training budget, evaluation set, and optimizer, then compare only one data recipe dimension. Length and packing affect both how training samples are presented and system throughput: the former belongs to data design, while CPU preparation, DataLoader, H2D, and computation overlap in the latter enter performance optimization measurement.

| Candidate | Held constant | Changed in isolation | Downstream gate |
|:---|:---|:---|:---|
| Baseline recipe | Model, training tokens, evaluation set | Current source/length ratio | Form a reproducible baseline |
| Domain enhancement | Same training budget | Domain sample weight | Domain gain does not come at the cost of an obvious general-capability regression |
| Long-context enhancement | Same training budget and template | Long-sample ratio, truncation, and packing | Length capability and throughput are recorded together |
| Difficulty-progression candidate | Same source pool and total token volume | Stage order or difficulty weight | Compare against independent evaluation and failure types |

![Data recipe enters downstream ablation from a fixed data pool](../../docs/public/topic_discussion/data_engineering/data_mixture_validation.svg)

## How the Same Recipe Receives Different Downstream Validation

The training mixture is ultimately judged by [post-training optimization](../post_training_optimization/intro.md) for model quality and alignment goals; length, packing, and input waiting are judged by [performance optimization](../performance_optimization/intro.md) for whether they slow down training; RAG document sampling and chunk strategies need to be re-tested in [inference optimization](../inference_optimization/intro.md) against retrieval quality and serving cost. They share the data version, but they do not share conclusions.

## What Results Can Support Recipe Selection

A comparable data recipe must simultaneously retain source, length, difficulty, stage rules, valid tokens, independent evaluation, performance records, and failure samples. Only when the target capability improves, general capability does not cross the regression gate, and the training cost is acceptable does the candidate recipe meet the conditions for adoption.
