# Performance Optimization Question Chain: From Phenomenon to Candidate Decision

Track the baseline and the changes for the same set of inputs: first determine which stage is slow or capacity-deficient, then choose a strategy that can reduce the corresponding work, and finally compare single items and combinations. Record the gain and cost of each new change, and judge whether the original limit has eased and whether other stages have become the new limit.

## Establish a Comparison Baseline and Propose Candidates

Take the constrained stage, the ruled-out causes, and the changes to compare from [Performance Analysis Diagnosis](../performance_analysis/07_diagnosis_and_action_decision.md), then fix the input, environment, measurement method, and quality requirements according to the [comparison conditions](./01_performance_problem_and_benchmark.md), changing only the configuration to be tested. When the batch size or concurrency needs to be expanded, build a separate capacity experiment; a change in work cannot be treated as a direct speedup under the same workload.

![Compare the baseline and candidates after fixing the conditions](../../docs/public/topic_discussion/performance_optimization/performance_comparison_contract.svg)

Use [resource constraints and candidate cost](./02_observability_and_profiling.md) to turn the measurements into testable hypotheses. For example, when the VRAM peak comes from saved activations, recomputation may reduce residency but increase forward computation; the expected reduction, the added cost, and the conditions under which it does not hold should all be written into the comparison.

![From attribution evidence to candidate hypotheses](../../docs/public/topic_discussion/performance_optimization/attribution_to_candidate_hypothesis.svg)

## Choose a Branch by Main Constraint

| Confirmed main constraint | Relationship to explain further | Main text entry | Evidence to bring back on returning to the main line |
|:---|:---|:---|:---|
| Input wait or training-state peak | How input supply, state lifecycle, and per-step time affect one another | [03 Training Input, State, and Resource Ledger](./03_training_memory_ledger.md) | Batch-fetch wait, exposed H2D, peak objects, per-step time, throughput, and quality |
| Request state capacity | How length, concurrency, KV allocation, and reuse affect serving metrics | [04 Inference State Capacity and KV Cache](./04_inference_memory_and_kv_cache.md) | Per-token state, peak, hits/evictions, TTFT, TPOT, P99, and quality |
| Compute, transfer, communication, or queue wait | Which event is on the critical path and whether dependencies allow overlap | [05 Compute, Communication, and I/O](./05_compute_communication_and_io.md) | Predecessor relationships, total time, exposed time, resource contention, and failure states |

### Training Input and State

The training branch first checks when the input batch becomes ready, then observes at which stages parameters, activations, gradients, optimizer state, workspace, and communication buffers are resident at the same time.

![Timeline of training input supply and state peaks](../../docs/public/topic_discussion/performance_optimization/training_state_peak_overlap.svg)

The scope of the model update and the training objective together determine the state. Full-parameter training and LoRA differ in trainable parameters; preference optimization and reinforcement learning may in turn introduce reference, reward, or value models and trajectory generation. LoRA can also be used for these trainings, so check the number of models, activations, and update state against the actual configuration.

![Resource paths for different training forms](../../docs/public/topic_discussion/performance_optimization/post_training_resource_paths.svg)

### Inference State Capacity

Request length and the number of active requests determine the logical state requirement, while the model structure and the KV representation determine the bytes per token; together they affect the actual block allocation, available concurrency, and scheduling. First compare under a fixed request workload, then scan the concurrency that the added capacity allows, recording latency, throughput, and quality separately.

![Relationship between KV capacity, concurrency, and serving latency](../../docs/public/topic_discussion/performance_optimization/kv_capacity_concurrency_latency.svg)

### Cross-Path: Compute, Communication, and I/O

Check the dependencies between transfers and subsequent computation by input, model artifact, runtime state, and output write-back. Prefetching or double buffering can shorten the total time only if it reduces the wait that was originally exposed; check host memory, link contention, and output integrity at the same time. For the specific mechanisms of training updates, request scheduling, and collective communication, see [training mechanisms](../backpropagation_training_mechanism/intro.md), [post-training optimization](../post_training_optimization/intro.md), [inference optimization](../inference_optimization/intro.md), and [communication and parallelism](../communication_parallelism/intro.md) respectively.

![I/O check path for input, artifact, state, and output](../../docs/public/topic_discussion/performance_optimization/io_critical_path.svg)

## From Single-Candidate Admission to Composite Re-measurement

[06 Single-Candidate Execution and Admission](./06_cost_model_and_production_decision.md) first checks the candidate's actual execution path, then correctness, quality, performance, capacity, and cost. A candidate that passes correctness, quality, and resource safety may enter the combination comparison; a `tune` candidate that has not yet reached the gain target needs to keep its failed items and check whether the combination can make up the gain. When correctness fails, quality exceeds the limit, or execution is unsupported, fix or disable it first; the performance gain of another item cannot offset the failure. Final adoption is decided by the combination measurement and the project gate.

![Single-candidate execution and admission decision](../../docs/public/topic_discussion/performance_optimization/production_admission_gate.svg)

[Strategy Combination and Bottleneck Shift](./07_end_to_end_performance_engineering.md) compares the baseline, single items, and combination in the same experiment and measures the marginal gain of the combination relative to the best single item. Only when applying them in sequence changes the artifact or dependencies is an order control added; then use an execution trace or a discriminating experiment to check the new limit, and keep a recoverable single item or baseline.

![From local candidates to the combination decision](../../docs/public/topic_discussion/performance_optimization/strategy_combination_decision.svg)
