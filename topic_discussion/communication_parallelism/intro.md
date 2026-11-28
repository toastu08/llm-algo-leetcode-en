# Communication and Parallelism

> Topic type: cross-cutting support　Primary goal: multi-device partitioning, communication coordination, reliability, and scaling decisions

Communication and parallelism studies how training state, model computation, context, experts, or serving requests are distributed across multiple devices, and how correct results are restored through data exchange. Partitioning can relieve single-device capacity or throughput constraints, but it also introduces collective communication, synchronization waits, load imbalance, and recovery cost.

This path first establishes a shared language for partitioning objects, topology, and collective communication, then enters the three branches of training state, model-internal structure, and dynamic routing, and finally forms an adoption decision through communication profiling, recovery checks, and multi-GPU benchmarks. To follow the causal relationships continuously, read the [communication and parallelism question chain](./walkthrough.md); to troubleshoot anomalies, use the [troubleshooting manual](./casebook.md); for terminology differences, consult the [topic glossary](./glossary.md).

## Learning Path

Task0–1 establish the foundations of multi-device partitioning, topology, data parallelism, and collective communication; Task2–4 handle training state, model-internal structure, and expert and serving replica routing respectively; Task5 locates exposed communication, and Task6 checks combination feasibility, recovery conditions, and final benefit.

| Task / Topic | Question to answer at this stage | Learning entry and verification exit | Learning order | Main text entry |
|:---|:---|:---|:---|:---|
| Task0 · Multi-GPU constraints, partitioning objects, and topology | How do single-device constraints determine the partitioning object and topology placement? | Core: [Part 01 · 03 GPU Architecture and Memory](../../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb) → [Part 01 · 05 Communication Topologies](../../01_Hardware_Math_and_Systems/05_Communication_Topologies.ipynb) | Single-card constraint → partitioning object → communication path → topology placement | [01 Why Parallel and Communication](./01_why_parallel_and_communication.md) |
| Task1 · Data parallelism, collective communication, and synchronization | How do local computation results form a consistent update through collective communication? | Core: [Part 01 · 20 NCCL and AllReduce](../../01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.ipynb) | Local gradient → collective communication semantics → payload → synchronization frequency → link time | [02 Data Parallel and Synchronization](./02_data_parallel_and_synchronization.md) |
| Task2 · Training-state sharding and ZeRO | How do capacity and communication cost change when training state goes from replication to sharding? | Core: [Part 01 · 06 VRAM Calculation and ZeRO](../../01_Hardware_Math_and_Systems/06_VRAM_Calculation_and_ZeRO.ipynb) → [Part 02 · 27 ZeRO Optimizer Sim](../../02_PyTorch_Algorithms/27_ZeRO_Optimizer_Sim.ipynb) | Full replication → state sharding → temporary aggregation → peak lifecycle → synchronization cost | [03 State Sharding and ZeRO](./03_state_sharding_and_zero.md) |
| Task3 · Model-internal partitioning, context parallelism, and device mesh | How are layer, tensor, and sequence partitioning organized into an executable device mesh? | Core: [Part 02 · 28 Pipeline Parallelism MicroBatch](../../02_PyTorch_Algorithms/28_Pipeline_Parallelism_MicroBatch.ipynb), [Part 02 · 29 Tensor Parallelism Sim](../../02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim.ipynb), [Part 02 · PAR-CONTEXT Context Parallelism](../../02_PyTorch_Algorithms/PAR-CONTEXT_Context_and_Sequence_Parallelism.ipynb) | Layer partitioning → tensor / Head partitioning → sequence partitioning → process group → device mesh | [04 Model and Context Partitioning](./04_pipeline_and_tensor_parallel.md) |
| Task4 · Expert parallelism and serving replica routing | How does dynamic routing distribute tokens or requests and control the load long tail? | Core: [Part 01 · 22 MoE Parameter and Compute](../../01_Hardware_Math_and_Systems/22_MoE_Parameter_and_Compute.ipynb) → [Part 02 · 46 MoE Expert Parallel](../../02_PyTorch_Algorithms/46_MoE_Expert_Parallel.ipynb), as well as [Part 02 · PAR-REPLICA Replica Routing](../../02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.ipynb) | Routing object → capacity / queue → data exchange → load skew → slowest execution unit | [05 Dynamic Routing and Load](./05_expert_parallel_and_communication_hotspots.md) |
| Task5 · Communication scheduling, profiling, and communication–computation overlap | How do communication calls enter the critical path, and which parts can be covered by computation? | Core: [Part 01 · 27 Communication Scheduling Optimization](../../01_Hardware_Math_and_Systems/27_Communication_Scheduling_Optimization.ipynb) → [Part 02 · 47 Communication Profiling with NCCL](../../02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb) → [Part 02 · 48 Communication Hotspots and Mitigation](../../02_PyTorch_Algorithms/48_Communication_Hotspots_and_Mitigation.ipynb) | Ready time → communication timeline → exposed communication → hotspot attribution → scheduling and overlap | [06 Communication Profiling and Overlap](./06_communication_profiling_and_overlap.md) |
| Task6 · Combined parallelism, reliability, and adoption decision | Under what capacity, topology, recovery, and benefit evidence is a combined candidate worth adopting? | Core: [Part 01 · 26 Parallel Strategy Decision Framework](../../01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.ipynb) → [Part 01 · 28 Fault Tolerance and Checkpointing](../../01_Hardware_Math_and_Systems/28_Fault_Tolerance_and_Checkpointing.ipynb) → [Part 00 · 20 Performance Evidence and Experiment Design](../../00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.ipynb) → [Part 02 · 49 Parallelism Strategy Selection](../../02_PyTorch_Algorithms/49_Parallelism_Strategy_Selection.ipynb) | Candidate hard gate → parallelism combination → recovery conditions → fixed baseline → scaling efficiency → adoption decision | [07 Benchmark and Parallel Decision](./07_benchmark_and_parallel_decision.md) |

![Communication and parallelism learning path: from multi-GPU division of labor to system decisions](../../docs/public/topic_discussion/communication_parallelism/communication_parallel_roadmap.svg)

![Communication and parallelism knowledge map: from partitioning objects to multi-GPU evidence](../../docs/public/topic_discussion/communication_parallelism/communication_parallel_knowledge_map.svg)

## Extension and Cross-Topic Entries

### On-Demand Backfill

| Supplementary topic | Notebook entry | Suggested timing |
|:---|:---|:---|
| Optimizer state and training lifecycle | [Part 00 · 11 PyTorch Optimizers and Loss](../../00_Prerequisites/11_PyTorch_Optimizers_and_Loss.ipynb) → [Part 00 · 12 Training Lifecycle](../../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.ipynb) | Task2; when parameters, gradients, optimizer state, and update boundaries cannot be explained |
| CUDA Stream and asynchronous execution | [Part 01 · 17 CUDA Stream and Asynchrony](../../01_Hardware_Math_and_Systems/17_CUDA_Stream_and_Asynchrony.ipynb) | Task5; when it cannot be explained why computation and communication can be concurrent |
| Multi-stream and event dependencies | [Part 01 · 29 CUDA Stream Advanced Scheduling](../../01_Hardware_Math_and_Systems/29_CUDA_Stream_Advanced_Scheduling.ipynb) | Task5; when multi-stream, event, and complex dependency timelines need to be analyzed |

### Cross-Topic Entries

Request queuing, continuous batching, and Prefill / Decode routing enter [Inference Optimization](../inference_optimization/intro.md); capacity, critical path, and scaling efficiency attribution enter [Performance Analysis](../performance_analysis/intro.md) and [Performance Optimization](../performance_optimization/intro.md); device, communication backend, and runtime compatibility enter [Deployment and Heterogeneous Systems](../deployment_heterogeneous/intro.md).

## Experiments and Project Exit Points

For the first run, first create or restore the environment according to the [experiment Quickstart](./quickstart.md), then choose the experiment ID, execution environment, comparison object, and result path from the [experiment asset table](./experiment_assets.md); for cross-topic software versions and hardware snapshots, consult the [GPU environment asset table](../../docs/gpu_environment_assets.md). Mechanism experiments confirm partitioning, collective communication, routing, and overlap behavior; project experiments re-fix the real model, input, topology, and execution stack.

| Evidence stage | Question to answer | Output and entry |
|:---|:---|:---|
| Mechanism evidence | Do partitioning, communication, routing, and communication–computation overlap occur as expected? | Mechanism results of Part 02 · 27–29, 46–48, PAR-CONTEXT, and PAR-REPLICA |
| Training-state project | Do DDP, FSDP, or ZeRO improve the trainable scale and per-step performance? | `PAR-TRAINING-STATE` / [Part 02 · 79](../../02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.ipynb) |
| Model-internal project | How are TP, PP, CP, and the device mesh combined, and do they meet the layout and scaling goals? | `PAR-MODEL-INTERNAL` / [Part 02 · 87](../../02_PyTorch_Algorithms/87_Model_Internal_Parallel_Benchmark.ipynb) |
| Expert-parallel project | Are EP capacity, overflow, All-to-All, and the slowest rank stable? | `PAR-MOE-EXPERT` / [Part 02 · 80](../../02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.ipynb) |
| Distributed inference project | Do serving replicas, model parallelism, or PD disaggregation meet the throughput and tail-latency goals? | `PAR-DISTRIBUTED-INFERENCE` / [Part 02 · 81](../../02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb) |
| Adoption decision | Do correctness, reliability, scaling efficiency, and cost reach the thresholds at the same time? | [Part 02 · 49 Parallelism Strategy Selection](../../02_PyTorch_Algorithms/49_Parallelism_Strategy_Selection.ipynb) and [main text 07](./07_benchmark_and_parallel_decision.md) |
