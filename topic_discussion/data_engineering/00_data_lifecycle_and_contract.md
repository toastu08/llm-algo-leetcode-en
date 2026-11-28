# 00 Data Lifecycle and Consumer Contract

## Learning Questions

The same raw data can serve training, retrieval, or evaluation, but these consumers have different requirements for format, version, quality, and length. Data engineering first establishes a traceable shared processing chain, then hands the data to different consumers at the end, avoiding the mistake of treating "the file has been read" as "the data is ready for training or RAG."

## How the Shared Processing Chain Branches to Different Consumers

| Processing stage | Required output | Shared constraint | Difference across downstream consumers |
|:---|:---|:---|:---|
| Collection and parsing | raw files, source, and structured text | source, license, time, parser version | RAG preserves document structure; training preserves sample semantics |
| Cleaning and deduplication | usable text and quality signals | rule version, duplicate relations, filter reasons | training focuses on contamination and mixture ratios; retrieval focuses on chunk usability |
| Splitting and versioning | train/eval or corpus version | data version, lineage, isolation rules | the evaluation set must not flow back into training or prompts |
| Consumption interface | readable samples, chunks, or index input | schema, length, failure records | training, RAG, and evaluation use different formats |

![One data lifecycle branching to training, RAG, evaluation, and performance evidence](../../docs/public/topic_discussion/data_engineering/data_lifecycle_consumers.svg)

## Which Fields Together Define Data Identity

| Field group | Record at minimum | Purpose |
|:---|:---|:---|
| Source | source, license, time, original location, and collection method | track usability and compliance risk |
| Content | language, format, length, parsing status, and text hash | unify the input to subsequent rules |
| Processing | versions and reasons for parser, cleaning, dedup, and filter | explain why a sample was kept or removed |
| Version | dataset version, split, lineage, and evaluation isolation | keep training and results reproducible |
| Consumption | tokenizer/template, chunk or sample schema | let training, RAG, and evaluation read the data correctly |

## How Different Consumers Use the Same Data Identity

| Consumption direction | Entry point | What data engineering provides |
|:---|:---|:---|
| SFT and preference training | [Post-Training Optimization](../post_training_optimization/intro.md), [Part 02 · 32 SFT Data Admission and Length Audit](../../02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb) | samples, splits, decontamination, mixture ratios, and data version |
| RAG and serving | [Inference Optimization](../inference_optimization/intro.md) | parsing, cleaning, chunks, and index input |
| Training I/O and budget | [Performance Optimization](../performance_optimization/intro.md) | token length, packing, batch contract, and data-loading evidence |

## What Evidence Allows Data to Enter Downstream

Data can proceed to subsequent parsing, quality filtering, or training validation only when its source, processing rules, version, evaluation isolation, and consumer interface can all be located. If any one of these is missing, the failure state should be preserved rather than recording "the file is readable" as passing data admission.
