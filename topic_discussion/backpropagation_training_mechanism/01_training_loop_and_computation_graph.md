# 01. Training Loop and Computation Graph

## Learning Questions

The loss can be computed, so why might the parameters still not be updated? In one training round, the model parameters must affect the predictions, the predictions then form a loss together with the targets, and only then can backpropagation derive the corresponding gradients. The optimizer uses these gradients and its own state to update the parameters, and only the next forward pass reads the updated values.

## Core Mechanism

The model forward pass produces prediction scores (logits) and intermediate activations; activations are the features computed by each layer, and only the parts that the backward pass still needs to read must continue to be retained. Parameters are the values that training adjusts, while buffers hold the module's other state, such as statistics; parameter gradients are usually written to `.grad`, which is a different object from the parameters themselves.

| Stage | Main inputs | What changes | Objects retained for later |
|:---|:---|:---|:---|
| Initialization | model structure, random seed, dtype | parameters receive initial values | parameters and module state |
| Forward pass | batch, parameters, buffers | produces logits and intermediate activations | saved tensors needed by the backward pass |
| Loss computation | logits, labels, masks | turns the supervision target into a scalar or per-item errors | the loss node and its dependencies |
| Backward pass | loss, upstream gradient, saved tensors | forms and merges gradients along the backward edges | parameter `.grad` |
| Parameter update | parameters, gradients, optimizer state | updates the parameters and the optimizer state | the new state used by the next update |
| Validation | fixed model, validation batch | computes the loss and task metrics | aggregated metrics, not written into training gradients |

The key to this chain is not the API order but the dependency relations: the loss must be connected to the parameters to be trained; if a local backward process needs a forward input or output, the corresponding state must be retained until it is consumed; a parameter update can only happen after the target accumulation window is complete.

### How the computation graph organizes gradients

Nodes in the computation graph represent tensors or operators, and edges represent numerical dependencies. Backpropagation starts from the loss, combines the upstream gradient with the local derivative, and then passes it along the backward paths to the inputs and parameters.

When the graph has branches, the same tensor may receive gradients from multiple paths; with residual paths or shared parameters, these contributions must be added at the merge point. Therefore, the order in which the code is written cannot directly stand in for the gradient dependency graph.

| Graph structure | Backward meaning | Common check |
|:---|:---|:---|
| Single chain | gradients pass layer by layer | whether each layer's shape and local derivative match |
| Branch | the same input receives multiple gradient contributions | whether the merge point performs the sum |
| Residual path | the identity path and the transformation branch propagate back together | whether the main path stays differentiable |
| Shared parameter | a parameter is used in multiple places | whether `.grad` accumulates the contributions of all usage sites |
| Graph cut | one dependency does not participate in the current backward pass | whether the scope of `detach` and `no_grad` matches expectations |
| Frozen parameter | the current parameter receives no training gradient | freezing a parameter does not necessarily block gradients to that module's inputs |

### Why saved state enters the training cost

Not all forward-pass outputs have to be retained. Only the inputs, outputs, or statistics that the local backward process still needs to read count as saved state. Their size and residency time together determine activation pressure; if recomputation or fusion is chosen, the mathematical gradients can stay unchanged, but the save points and read paths change.

Therefore, when analyzing a training problem, confirm in order:

1. whether the loss is connected to the target parameters;
2. which branches the gradients pass through and where they merge;
3. which forward states each local backward process needs;
4. when the parameter gradients finish accumulating and enter the update.

![Dependencies, state, and update boundaries within one training update](../../docs/public/topic_discussion/backpropagation_training_mechanism/training_update_loop.svg)

## Verification and Next Steps

When tracing back from the loss to the parameters, first confirm the dependencies are still in place, then check whether gradients are produced and reach the optimizer. Next, [02 Autograd and Transformer Backward](./02_autograd_and_transformer_backward.md) breaks down local derivatives, gradient merging, and saved forward state; how long state is kept and how much memory it occupies is covered in [04 Training State Lifecycle](./04_training_state_lifecycle.md).

## Related Reading

| Material | Purpose |
|:---|:---|
| [Part 00 · 07 PyTorch Autograd and Backward](../../00_Prerequisites/07_PyTorch_Autograd_and_Backward.ipynb) | Check leaf tensors, the computation graph, and gradient accumulation. |
| [Part 00 · 09 Modules and Parameters](../../00_Prerequisites/09_PyTorch_nn_Module_Basics.ipynb) | Review parameters, buffers, and training/validation modes. |
| [Part 00 · 12 Data Interface and Training Lifecycle](../../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.ipynb) | Review the minimal interface for batches, updates, and validation. |
| [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767) | Understand the chain rule, computation graphs, and automatic differentiation in a unified framework. |
| [torch.autograd](https://docs.pytorch.org/docs/stable/autograd) | Check PyTorch's computation graph and Autograd interface. |
