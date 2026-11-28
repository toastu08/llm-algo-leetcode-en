# Backpropagation and Training Mechanics

> Topic type: foundational support　Capability outcome: check gradients and training state, and establish correctness evidence before comparing performance

A training update first establishes dependencies through the forward pass, then obtains the supervision signal from the loss, and finally generates gradients through the backward pass and writes them back to the parameters. Parameters, activations, saved tensors, gradients, and optimizer state are created, kept resident, and released at different stages; together these relationships determine whether an update is correct, where peak memory occurs, and how much extra cost recomputation or data movement will add.

Pretraining, continual pretraining, and post-training change the data source, supervision scope, participating models, and distributed scale, yet they share the same set of training semantics: the computation graph, local backward computation, effective updates, numerical stability, and the training-state lifecycle. After completing this topic, you should be able to draw the training dependency graph, check the supervision and update conditions, build a state-lifecycle ledger, and confirm that gradient and numerical behavior are correct before comparing performance.

## Learning Path

The following training-mechanics route can be studied independently. When you need to connect model architecture with training dependencies, you can also choose the combined reading order in [Model Architecture and Training](../model_architecture_and_training/intro.md).

Use the table below to study in Task order; to understand one training update continuously, go to the [training-mechanics question chain](./walkthrough.md); when you encounter empty gradients, inconsistent updates, or abnormal peak memory, use the [training-mechanics question index](./casebook.md); for terminology differences, consult the [topic glossary](./glossary.md); for cross-page formulas and symbols, consult the [formula index](./formula_reference.md). Task0–4 establish the shared training mechanics, Task5 compares recomputation and data movement, and Task6 checks whether a candidate can enter a real performance comparison.

| Task / Topic | Question to answer at this stage | Learning entry and verification exit | Learning order | Main text entry |
|:---|:---|:---|:---|:---|
| Task0 · Training loop and gradient signal | How do parameters pass through the forward pass, loss, backward pass, and update to form a complete training loop? | Core: [Part 00 · 09 Modules and Parameters](../../00_Prerequisites/09_PyTorch_nn_Module_Basics.ipynb) → [Part 00 · 12 Training Lifecycle](../../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.ipynb) | Initial parameter state → forward dependencies → loss → gradients → post-update state | [01 Training Loop and Computation Graph](./01_training_loop_and_computation_graph.md) |
| Task1 · Computation graph, VJP, and gradient boundaries | How does automatic differentiation propagate the upstream gradient along the computation graph, and where is the graph retained, accumulated, or cut off? | Core: [Part 00 · 07 Autograd](../../00_Prerequisites/07_PyTorch_Autograd_and_Backward.ipynb) → [Part 00 · 08 Gradient Boundaries](../../00_Prerequisites/08_PyTorch_Grad_Hygiene_and_No_Grad.ipynb) | Local derivative → VJP → branch merge → accumulate / cut off | [02 Autograd and Transformer Backward Pass](./02_autograd_and_transformer_backward.md) |
| Task2 · Transformer local backward and saved state | Which forward states do the activation, loss, Attention, and residual path each depend on? | Core: [Part 02 · 09 Activation and Loss Backward](../../02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.ipynb) → [Part 02 · 10 Attention Backward](../../02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.ipynb) | Local operator → saved state → backward consumers → gradient comparison | [02 Autograd and Transformer Backward Pass](./02_autograd_and_transformer_backward.md) |
| Task3 · Loss reduction, gradient accumulation, and effective update | How do loss reduction, micro-batches, mixed precision, and the update clock jointly determine one effective update? | Core: [Part 02 · 11 Gradient Accumulation](../../02_PyTorch_Algorithms/11_Gradient_Accumulation.ipynb) → [Part 02 · TRAIN-MIXED-PRECISION-BACKWARD Mixed-Precision Backward](../../02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.ipynb) → [Part 02 · 12 Optimizers and Scheduling](../../02_PyTorch_Algorithms/12_Optimizer_Updates_and_Learning_Rate_Scheduling.ipynb) → [Part 02 · 55 Training Update Dynamics](../../02_PyTorch_Algorithms/55_Training_Update_Dynamics.ipynb) | Supervision scope → effective token denominator → accumulated gradients → step / skip → scheduling clock → parameter displacement | [03 Loss Reduction, Gradient Accumulation, and Effective Update](./03_loss_reduction_gradient_accumulation_effective_update.md) |
| Task4 · Training-state lifecycle and peak ledger | When are parameters, gradients, optimizer state, activations, and workspace created, kept resident, consumed, and released? | Core: [Part 00 · 18 Memory Ledger](../../00_Prerequisites/18_Memory_Profiling_and_Optimization.ipynb) | State bytes → creation and last-consumption times → stage overlap → baseline peak | [04 Training State Lifecycle](./04_training_state_lifecycle.md) |
| Task5 · Recomputation, data movement, and residency strategy | What state do activation checkpointing and offload change respectively, and is the cost borne by computation or transfer? | Core: [Part 02 · 19 Activation Checkpointing](../../02_PyTorch_Algorithms/19_Activation_Checkpointing.ipynb) and [Part 02 · 42 Activation Offload](../../02_PyTorch_Algorithms/42_Activation_Offload.ipynb) → [Part 02 · 43 Unified Training Memory Ledger](../../02_PyTorch_Algorithms/43_Unified_Training_Memory_Ledger.ipynb) | Baseline lifecycle → two parallel paths of recomputation / data movement → post-strategy peak and added time | [05 Activation Checkpointing and Offload](./05_checkpointing_and_offload.md) |
| Task6 · Correctness, numerical stability, and performance evidence | Once the gradient and update semantics hold, how do you decide whether a candidate strategy is both correct and worth adopting? | Core: [Part 00 · 19 Anomaly Localization](../../00_Prerequisites/19_Debugging_and_Anomaly_Localization.ipynb) → [Part 00 · 20 Experiment Design](../../00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.ipynb) | Consistent input → consistent gradient → valid update → quality gate → performance re-measurement | [06 Correctness and Performance Evidence](./06_correctness_and_performance_evidence.md) |

![Backpropagation and training mechanics learning path](../../docs/public/topic_discussion/backpropagation_training_mechanism/backprop_training_roadmap.svg)

## Extension and Cross-Topic Entries

The learning path explains the reading order; the knowledge map below instead explains how two mechanism chains converge: the training signal follows backward dependencies to form update semantics, saved state follows the lifecycle into state strategy, and both are jointly constrained by correctness and performance evidence.

![Backpropagation and training mechanics knowledge map](../../docs/public/topic_discussion/backpropagation_training_mechanism/backprop_training_knowledge_map.svg)

### What pretraining and post-training each change

The shared trunk serves two application paths: pretraining and continual pretraining use full-sequence supervision and long-horizon training, while post-training introduces response-only masks, adapters, preference pairs, rollouts, and reward signals. The two paths change supervision and system scale, but not the basic semantics of the computation graph, effective updates, and the state lifecycle.

| Application path | Inputs and training state that change | Mechanism entry |
| --- | --- | --- |
| Pretraining / continual pretraining | Full-sequence supervision, long-horizon checkpoints, domain evaluation, and a general retention set | [Part 02 · 55 Update Dynamics](../../02_PyTorch_Algorithms/55_Training_Update_Dynamics.ipynb) → [Part 02 · 56 Continual Pretraining](../../02_PyTorch_Algorithms/56_Continual_Pretraining_and_Retention.ipynb) |
| Post-training | Response-only masks, adapters, preference pairs, rollouts, rewards, and values | [Part 02 · 2.4 Supervised Fine-Tuning](../../02_PyTorch_Algorithms/2_4.md) → [Post-Training Optimization](../post_training_optimization/intro.md) |

### What to read first when you hit these problems

| Knowledge gap | Backfill entry | When to use it |
| --- | --- | --- |
| The forward representation of Attention | [Part 02 · 04 Attention](../../02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb) | When you need to revisit the inputs and outputs of Q/K/V, Softmax, and the residual path in Task2 |
| dtype, FP16, and BF16 | [Part 01 · 01 Data Types and Mixed Precision](../../01_Hardware_Math_and_Systems/01_Data_Types_and_Precision.ipynb) | When analyzing gradient range, scaling, and finite values in Task6 |
| ZeRO and multi-GPU state sharding | [Part 01 · 06 Memory Calculation and ZeRO](../../01_Hardware_Math_and_Systems/06_VRAM_Calculation_and_ZeRO.ipynb) | When extending the Task4 ledger to multi-GPU training |
| Gradient synchronization and communication | [Communication and Parallelism](../communication_parallelism/intro.md) | When single-GPU gradient semantics already hold and you need to analyze All-Reduce or Reduce-Scatter |

### Cross-Topic Entries

| Follow-up question | Topic to enter | Record handed to the next topic |
| --- | --- | --- |
| Training objectives and project delivery for SFT, DPO, and GRPO | [Post-Training Optimization](../post_training_optimization/intro.md) | Supervision signals, effective updates, and gradient safety |
| Peak memory, timeline tracing, throughput, and strategy selection | [Performance Optimization](../performance_optimization/intro.md) | State lifecycle, strategy targets, and correctness gates |
| Backward kernels, fusion, and recomputation | [Operator Optimization](../operator_optimization/intro.md) | Local gradient dependencies and saved tensors |
| State sharding, gradient synchronization, and scaling efficiency | [Communication and Parallelism](../communication_parallelism/intro.md) | Single-GPU gradient semantics and the training-state ledger |

## Experiments and Project Exit Points

| Project entry | Mechanism record used | Experiment result produced |
|:---|:---|:---|
| [Part 02 · 73 Training Baseline](../../02_PyTorch_Algorithms/73_Training_Performance_Analysis.ipynb) | Supervision scope, effective updates, and the state ledger | Quality, throughput, per-step time, and peak under a fixed workload |
| [Part 02 · 74 Candidate Admission and Handover](../../02_PyTorch_Algorithms/74_Profiling_Driven_End_to_End_Optimization.ipynb) | Timeline, dominant state, and candidate constraints | Bottleneck attribution, candidate selection, and re-measurement conditions |
| [Part 02 · 76 Strategy Comparison](../../02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.ipynb) | Checkpointing, offload, and the unified memory ledger | Quality–capacity–time conclusions for single and combined strategies |

### Environment and Verification

For the first run, prepare the environment according to the [experiment Quickstart](./quickstart.md), then confirm the page, result paths, and verification status from the [experiment asset table](./experiment_assets.md). Single-GPU mechanism experiments use `TRAIN-CUDA-MECHANISM`; in Notebook 5.1, set `RUN_MODE`, `RUN_LABEL`, the Profile ID, and this page's workload parameters. Project experiments also need to fix the model, data split, effective batch, data type, number of optimizer steps, and random seed.

| Experiment level | Applicable content | Conclusion that can be confirmed |
| --- | --- | --- |
| CPU mechanism | Computation graph, local gradients, supervision, ledger, and strategy logic of Task0–5 | Numerical relationships, state transitions, and input contracts are correct |
| Single-GPU | Gradient accumulation, mixed precision, activation checkpointing, and offload | Update consistency, peak memory, and the real cost reflected in per-step time |
| Training performance projects | Part 02 · 73, 74, 76 | Whether a candidate strategy is worth adopting under a fixed workload |
