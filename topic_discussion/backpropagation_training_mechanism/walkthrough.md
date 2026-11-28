# Backpropagation and Training Mechanics Question Chain

A training update is not as simple as "calling `backward()` once"; it is a continuous chain of dependencies:

`parameters and inputs → forward state → supervision loss → local backward and gradient accumulation at branches → effective update → state release and candidate judgment`

## Confirm the training loop from the loss

The parameters must participate in the forward computation, and the loss must depend on those parameters, so that the backward pass propagates the supervision signal to `.grad` and the optimizer can change the parameters used by the next forward pass. First draw this dependency, then check the training/evaluation mode and whether the parameters are trainable.

![Dependencies, state, and update boundaries in one training update](../../docs/public/topic_discussion/backpropagation_training_mechanism/training_update_loop.svg)

[01 Training Loop and Computation Graph](./01_training_loop_and_computation_graph.md) breaks the global dependencies into objects and stages that can be checked item by item.

## Confirm gradient sources from the local backward

The backward pass combines the upstream gradient with the local derivative at each local operator. Branches, residual paths, and shared parameters cause multiple contributions to be summed at the same input or parameter; forward states needed by the local backward must remain saved until the corresponding consumer finishes its computation.

[02 Autograd and Transformer Backward Pass](./02_autograd_and_transformer_backward.md) explains the relationship between VJP, saved tensors, and Transformer local gradients.

## Make the loss weight correspond to one effective update

Label shifting, the loss mask, and the number of valid tokens determine what the gradient represents; micro-batches, gradient accumulation, loss scaling, and the scheduler clock determine when this gradient is actually written into the parameters. Micro-batches of different lengths cannot divide the loss only by the accumulation count; they must align with the effective-token denominator.

![Target positions, loss reduction, and the effective update](../../docs/public/topic_discussion/backpropagation_training_mechanism/supervision_effective_update.svg)

[03 Loss Reduction, Gradient Accumulation, and Effective Update](./03_loss_reduction_gradient_accumulation_effective_update.md) connects the loss computation scope to the update clock.

## Find the state still resident at the peak

Static byte counts cannot explain the runtime peak. Parameters, activations, saved tensors, gradients, optimizer state, and workspace form capacity pressure together only when they overlap in the same stage. First mark the creation, last-consumption, and release times, then choose a strategy.

[04 Training State Lifecycle](./04_training_state_lifecycle.md) uses a stage ledger to distinguish object size from peak contribution.

## Compare the cost of recomputation and data movement

Activation checkpointing reduces long-term residency by saving less and recomputing more; offload trades data movement for a change in residency location. Both must keep outputs and gradients consistent, and the memory saved must be compared with the added time under the same workload.

![The capacity–time trade-off of activation checkpointing and offload](../../docs/public/topic_discussion/backpropagation_training_mechanism/checkpointing_offload_comparison.svg)

[05 Activation Checkpointing and Offload](./05_checkpointing_and_offload.md) gives the selection conditions for the two paths.

## Constrain performance judgment with correctness evidence

First check the inputs and supervision, gradients, update semantics, finite values, and quality; only after these conditions hold can peak memory, per-step time, and throughput be used to judge a candidate. Better performance cannot offset incorrect gradients or quality degradation.

![Evidence gates from correctness to the performance decision for training candidates](../../docs/public/topic_discussion/backpropagation_training_mechanism/training_evidence_gates.svg)

[06 Correctness, Numerical Stability, and Performance Evidence](./06_correctness_and_performance_evidence.md) turns the mechanism checks into a re-measurable candidate record.
