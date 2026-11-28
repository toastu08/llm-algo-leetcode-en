# 02. Autograd and Transformer Backward

## Learning Questions

The loss has already propagated back to some intermediate result; how do you continue to derive its effect on the inputs and parameters? Autograd executes each operation's local backward along the forward dependencies, passing the gradient received from later computations to the current inputs. What the forward pass must save depends on which values this differentiation step still needs.

## Core Mechanism

Start with a scalar example: $y=x^2$, and the loss is $L=3y$. At $x=2$, the upstream gradient of the loss with respect to $y$ is 3, the local derivative of the current operation is $2x=4$, so $\partial L/\partial x=12$. A backward pass that delivers only 3 is not enough; it must also know how the current operation depends on $x$, so differentiating the square needs the original input.

| Object | Meaning it expresses | Common misconception |
|:---|:---|:---|
| Leaf tensor | a graph starting point not produced by a tracked operation; when gradients are required, results usually accumulate in `.grad` | leaf identity alone does not mean gradients are already enabled |
| `grad_fn` | the operation that produced the current tensor, and the backward entry point | it is not a gradient value |
| Upstream gradient | the derivative of the loss with respect to the current operator's output | it is not the current operation's own local derivative |
| Local derivative | the derivative of the current operation with respect to its input | it must be combined with the upstream gradient into a VJP |
| Saved tensors | forward state that the local backward still needs to read; written as `saved_tensors` in the API | the more is saved, the higher the residency cost |

When the inputs and outputs are vectors, the Jacobian matrix collects the local derivatives of each output component with respect to each input component. Let the local operator be $y=f(x)$, denote the upstream gradient by $\bar y=\partial L/\partial y$, and the Jacobian by $J_f(x)$. The vector-Jacobian product (VJP) combines the upstream contributions into the input gradient; with column-vector notation it is written as:

$$
\bar x=\frac{\partial L}{\partial x}=J_f(x)^\mathsf{T}\bar y.
$$

A custom `autograd.Function` explicitly pairs `forward()` and `backward()`: the forward pass determines the outputs and the saved state, and the backward pass returns $\bar x$ from $\bar y$. Analytic gradients or a PyTorch reference implementation can check the formula, and `gradcheck` can check the local implementation with numerical differences.

### Branches, residual paths, and shared parameters

The local backward does not always run along a single chain. If $y=f(x)+h(x)$, the two branches share the input $x$, and the input gradient is the sum of the two VJPs:

$$
\bar x=J_f(x)^\mathsf{T}\bar y+J_h(x)^\mathsf{T}\bar y.
$$

A residual path is the special case in which one of the branches is the identity mapping; shared parameters require the same parameter to accumulate gradients from all usage sites. When checking these structures, compare the total gradient after the merge rather than looking at any single local branch.

### Local backward in the Transformer

Taking a single Attention Head as an example, $Q$, $K$, and $V$ are the query, key, and value, $d$ is the Head dimension, and $S$, $P$, and $O$ denote the scaled scores, the Softmax probabilities, and the output, respectively:

$$
S=\frac{QK^\mathsf{T}}{\sqrt d},\qquad
P=\operatorname{softmax}(S),\qquad
O=PV.
$$

Given the output gradient $dO$, the local backward relations are:

$$
dV=P^\mathsf{T}dO,\qquad dP=dOV^\mathsf{T},
$$

$$
dS=P\odot\left[dP-\operatorname{rowsum}(dP\odot P)\right],
$$

$$
dQ=\frac{dSK}{\sqrt d},\qquad dK=\frac{dS^\mathsf{T}Q}{\sqrt d}.
$$

Here $\odot$ denotes element-wise multiplication, and `rowsum` sums within each Softmax row. The relations above describe attention without Dropout; when a mask is used, exclude invalid scores before computing the Softmax, and make the score gradients at excluded positions zero. Fusion and recomputation can change the saved state and kernel boundaries, but the final gradients should still match the reference path. See the [formula index](./formula_reference.md) for the cross-page symbol conventions.

| Local mechanism | Main backward relation | Common saved state | Primary check |
|:---|:---|:---|:---|
| Activation function | upstream gradient multiplied by the local gate or derivative | input or output | gating positions and finite values |
| Cross-entropy | the loss returns to the logits through Softmax / LogSoftmax | logits, targets, and reduction information | label alignment, reduction, and numerical stability |
| Attention | two backward branches: `dO → dV` and `dO → dP → dS → dQ/dK` | Q, K, V, probabilities, or equivalent statistics | shapes, masks, scaling, and `gradcheck` |
| Residual path / normalization | the identity path and the transformation branch merge | branch inputs, normalization statistics | gradient merging and the statistics axis |

### Saved state and execution path of the Attention backward pass

Explicit Attention usually needs Q, K, V, and the Softmax-related state; the probability matrix contains two sequence dimensions, so long sequences amplify the saving and I/O costs. FlashAttention-style implementations change how state is accessed through tiling, online Softmax, and local recomputation, rather than changing the gradient definition.

| Implementation choice | Full probability matrix | Main benefit | Verification to keep |
|:---|:---|:---|:---|
| Direct implementation | usually saved explicitly | intuitive to implement | outputs and `dQ/dK/dV` |
| Fused backward implementation | minimize intermediate write-backs | fewer kernel boundaries and HBM round trips | gradient consistency with the reference implementation |
| Recomputation | rebuild part of the state during the backward pass | less long-term residency | outputs and gradients match before and after recomputation |
| FlashAttention style | does not materialize the full probability matrix | lower I/O and saving costs | mask, scaling, statistics, and numerical error |

![State and I/O comparison between a direct implementation and a FlashAttention-style backward pass](../../docs/public/topic_discussion/backpropagation_training_mechanism/attention_backward_impl_compare.svg)

## Verification and Next Steps

The local formulas explain how to compute gradients, and the saved state explains where the backward pass reads its data; the parameter `.grad` then accumulates the contributions that finally reach the parameters. To connect these gradients to multiple micro-batches and the optimizer, you also need to determine the loss weights and the number of updates; continue with [03 Loss Reduction, Gradient Accumulation, and Effective Updates](./03_loss_reduction_gradient_accumulation_effective_update.md).

## Related Reading

| Material | Purpose |
|:---|:---|
| [Part 00 · 07 PyTorch Autograd and Backward](../../00_Prerequisites/07_PyTorch_Autograd_and_Backward.ipynb) | Check the VJP, leaf tensors, and gradient accumulation. |
| [Part 00 · 08 Gradient Boundaries and State Control](../../00_Prerequisites/08_PyTorch_Grad_Hygiene_and_No_Grad.ipynb) | Check `detach()`, `no_grad()`, and freezing boundaries. |
| [Part 02 · 09 Activation and Loss Backward](../../02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.ipynb) | Compare local gradients with Autograd. |
| [Part 02 · 10 Attention Backward and Custom Autograd](../../02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.ipynb) | Compare Q/K/V gradients and saved state. |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Review the forward structure of Attention and the causal mask. |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | Understand how tiling and I/O awareness change the execution paths of the forward and backward passes. |
| [FlashAttention-2](https://arxiv.org/abs/2307.08691) | Continue to understand parallel partitioning and kernel organization. |
