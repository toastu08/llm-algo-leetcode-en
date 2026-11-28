# Legacy Memory Optimization Route

> Status: migration entry only. The old body text is no longer maintained and has been removed; this page keeps only the mapping from historical topics to current routes.

The former “memory optimization” topic placed training activations, checkpoint / offload, inference KV Cache, quantization capacity, and distributed state on one route. They still matter, but have now moved into more specific topics according to mechanism and engineering goal.

| Former topic | Current learning entry | Problems it is suited to solve |
|:---|:---|:---|
| Training memory ledger, checkpoint, and offload | [Backpropagation and Training Mechanism](../backpropagation_training_mechanism/intro.md) → [Performance Optimization Task 2](../performance_optimization/intro.md) | Activations, optimizer state, peak memory, and the cost of training strategies |
| KV Cache capacity, paging, and reuse | [Inference Optimization](../inference_optimization/intro.md) → Performance Optimization Task 3 | Context, concurrency, TTFT / TPOT, and cache capacity |
| Low-bit representation and capacity | [Quantization and Compression](../quantization_compression/intro.md) | Precision / capacity trade-offs for weights, activations, KV Cache, and deployment artifacts |
| Multi-card state partitioning and communication cost | [Communication and Parallelism](../communication_parallelism/intro.md) | ZeRO, parallel partitioning, collectives, and scaling efficiency |
| Measurement, trace, and regression | [Performance Analysis](../performance_analysis/intro.md) → [Performance Optimization](../performance_optimization/intro.md) Task 5–6 | Baseline, evidence level, candidate comparison, and action conclusion |

The useful content of the old `01–07`, `walkthrough`, and `casebook` has been merged into the corresponding topics in the table above. New learners and maintainers of historical links should continue from the current entries; do not add body text, image collections, or case pages to this directory.
