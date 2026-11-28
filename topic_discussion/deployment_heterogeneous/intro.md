# Deployment and Heterogeneous Systems

> Topic type: horizontal engineering topic　Primary goal: turn model artifacts, inference backends, device capabilities, and service constraints into a re-testable deployment plan.

A model completing one forward computation does not mean it can be delivered reliably on the target device and in the target service environment. Deployment must confirm candidate identity, load capability, the actual execution path, state placement, serving topology, and fallback conditions in order, and finally compare capacity, latency, throughput, and cost under a fixed quality gate and workload.

Quantization, attention, and parallelism mechanisms provide candidate artifacts and execution constraints for deployment; this topic connects these inputs to the target runtime and devices, judging whether a candidate can execute correctly, and whether it should be adopted, tuned further, or rolled back.

## Learning Path

The main line tracks the same deployment candidate: first fix the model and artifact identity, then pass the load and device capability gates and observe the data path of requests and state; only when a single instance is insufficient are multiple devices or tiered serving introduced, and finally a delivery decision is made with regression, cost, and rollback evidence. For continuous reading, go to the [Deployment Question Chain](./walkthrough.md); when you already have a failure or a candidate, use the [Deployment and Heterogeneous Decision Handbook](./casebook.md); to check terminology differences, consult the [topic glossary](./glossary.md).

| Task / Topic | Question to answer at this stage | Learning entry and verification exit | Learning order | Main text entry |
|:---|:---|:---|:---|:---|
| Task0 · Candidate identity and deployment contract | Which files, versions, and input/output conditions together define a traceable deployment candidate? | Core: [Part 00 · 10 State and Persistence](../../00_Prerequisites/10_PyTorch_State_dict_and_Persistence.ipynb); Project: [Part 02 · 82 Quantization Artifact Admission](../../02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb) | Model source → artifact manifest and hash → tokenizer and template → input/output protocol → pre-load checks | [01 Model Artifacts and Deployment Contract](./01_model_artifact_and_deployment_contract.md) |
| Task1 · Inference backend and single-node execution | Why does the same candidate have different load conditions and execution paths on different inference backends? | Core: [Part 02 · 66 Floating-Point Serving Baseline](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb); Project: [Part 02 · 72 Single-Card Deployment Comparison](../../02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb) | Semantic reference path → backend load → capability declaration → actual data type and compute kernel → paired requests | [02 Inference Backend Compatibility and Single-Node Execution](./02_backend_compatibility_and_single_node_execution.md) |
| Task2 · Device capability and data path | Does the target device support the candidate, and where are inputs, weights, caches, and outputs moved, resident, and synchronized? | Core: [Part 01 · 34 Heterogeneous Accelerators and Runtime Constraints](../../01_Hardware_Math_and_Systems/34_Heterogeneous_Accelerators_and_Runtime_Constraints.ipynb); Extension: [Performance Optimization](../performance_optimization/intro.md) | Device capability gate → runtime and compute-kernel support → host–device path → resident objects → transfer and synchronization time | [03 Device Coordination and Data Path](./03_device_coordination_and_data_path.md) |
| Task3 · Multiple devices and tiered serving | When a single instance does not meet capacity or service goals, should it replicate, partition, separate stages, or change the device–edge–cloud placement? | Core: [Communication and Parallelism](../communication_parallelism/intro.md), [Part 02 · 39 Heterogeneous Prefill–Decode](../../02_PyTorch_Algorithms/39_Hetero_PD_and_Serving_Tiers.ipynb); Project: [Part 02 · 81 Distributed Inference](../../02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb) | Single-instance failure evidence → state and request partitioning → serving tier → state handoff → degradation and recovery | [04 Multi-Device and Service Tiers](./04_multi_device_and_service_tiers.md) |
| Task4 · Observability and release regression | How do you prove that a deployment hits the expected path, and detect quality and performance regressions after a version or environment change? | Core: [Performance Analysis](../performance_analysis/intro.md); Project: [Part 02 · 83 Quantized Serving Profile Benchmark](../../02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb) | Run identity → path events and resource records → paired regression → failure classification → block, degrade, or roll back | [05 Observability, Regression, and Release](./05_observability_regression_and_release.md) |
| Task5 · Heterogeneous candidates and cost gates | Does a quality-qualified candidate also meet capacity, service goals, cost, and maintenance constraints? | Core: [Part 01 · 33 Total Cost of Ownership Model](../../01_Hardware_Math_and_Systems/33_TCO_and_Cost_Model.ipynb); Extension: [Quantization and Compression](../quantization_compression/intro.md) | Eliminate incompatible candidates → fix the quality gate → compare effective throughput and tail latency → estimate unit cost → check rollback cost | [06 Heterogeneous Selection and Cost Decision](./06_heterogeneous_selection_and_cost_decision.md) |
| Task6 · Deployment delivery and adoption decision | Which candidate has an executable configuration, re-test evidence, a degradation path, and rollback conditions, and can enter delivery? | Project: [Part 02 · 72 Single-Card Deployment Comparison](../../02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb), [Part 02 · 81 Distributed Inference](../../02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb); Exit: [Part 05 · Inference Service Integrated Project](../../05_Integrated_Projects_and_Decisions/01_Inference_Service_Integrated_Project.md) | Summarize candidate identity → review quality and system evidence → check failures and recovery → choose adopt, tune, or reject → save the delivery manifest | [Part 05 · Inference Service Integrated Project](../../05_Integrated_Projects_and_Decisions/01_Inference_Service_Integrated_Project.md) |

![Deployment and heterogeneous learning path: from model artifact to delivery decision](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_heterogeneous_roadmap.svg)

![Deployment and heterogeneous knowledge map: artifacts, runtime, devices, serving, and evidence](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_heterogeneous_knowledge_map.svg)

## Extension and Cross-Topic Entries

### On-Demand Backfill

| Object to understand | Preferred entry | Content used in this topic |
|:---|:---|:---|
| Request stages, KV Cache, and service goals | [Inference Optimization](../inference_optimization/intro.md) | Fix the request workload, service metrics, and cache state |
| Quantized objects, artifacts, and low-precision paths | [Quantization and Compression](../quantization_compression/intro.md) | Judge whether the candidate artifact can load and whether it hits the declared path |
| Multi-GPU partitioning, communication, and topology | [Communication and Parallelism](../communication_parallelism/intro.md) | Judge the state layout and communication cost of multi-device candidates |
| Execution traces, resident objects, and regression | [Performance Analysis](../performance_analysis/intro.md) and [Performance Optimization](../performance_optimization/intro.md) | Judge where time, capacity, and cost shifts occur |
| Image, audio, and tool-call inputs | [Multimodal](../multimodal/intro.md) and [Agent Infrastructure](../agent/intro.md) | Extend input protocols, quality gates, and failure states |

### Two Types of Extension Conditions

- Edge-side or local execution needs to record the model format, CPU/GPU offload, memory ceiling, and power consumption independently; data-center serving conclusions cannot be carried over;
- Multi-device, cross-node, or edge–cloud candidates need to record topology, state handoff, network waits, and failure domains independently; single-card results can only serve as a semantic and functional baseline.

## Experiments and Project Exit Points

For a first run, first create or restore the environment according to the [experiment Quickstart](./quickstart.md), then choose the environment, model, workload, and result entry from the [experiment asset table](./experiment_assets.md). The deployment topic reuses results from inference, quantization, and communication projects, but combines this evidence only when candidate identity, run path, quality protocol, and workload are consistent.

| Evidence stage | Question to answer | Current entry |
|:---|:---|:---|
| Contract and compatibility | Do the artifact, tokenizer, template, runtime, and device capabilities match? | Main text 01, 02, 07; Part 02 · 82 |
| Real single-node execution | Can the candidate start correctly on the target backend and complete a fixed request? | Part 02 · 66, 67, 72 |
| Serving configuration and regression | Does a configuration change improve the target metric without breaking quality and stability? | Part 02 · 83; main text 05 |
| Multiple devices and tiered serving | When a single node is insufficient, does partitioning, replication, or stage separation bring a net benefit? | Part 02 · 39, 81; Communication and Parallelism experiment assets |
| Integrated delivery | Does the candidate have cost, degradation, recovery, and rollback evidence? | Part 05 · Inference Service Integrated Project |

Real deployment results must at minimum fix the model revision, tokenizer and template, artifact identity, device, driver and runtime, inference backend, actual data type, input and output lengths, concurrency, warm-up, repetition count, quality set, and failure state. Without these conditions, a result can only show that the path runs; it cannot support cross-candidate selection.
