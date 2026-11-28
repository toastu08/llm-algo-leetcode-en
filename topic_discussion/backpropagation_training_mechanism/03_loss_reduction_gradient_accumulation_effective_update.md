# 03. Loss Reduction, Gradient Accumulation, and Effective Updates

## Learning Questions

If you process two sequences in the same way, take the mean loss for each, and then add them, why can the resulting gradients differ from training on the whole batch? The weight of each prediction target, the way micro-batches are accumulated, and the timing of the optimizer update together determine what training objective one parameter update represents.

## Core Mechanism

Autoregressive training uses the vocabulary scores (logits) at the current position to predict the next token, and label shifting aligns the predictions with the targets. First determine which target positions participate in the loss, also called the supervision scope here: pretraining usually uses all valid prediction positions in the text, while supervised fine-tuning (SFT) that trains only the response span excludes prompt targets, and padding or other positions that do not participate in training must also be excluded by rule. The loss mask marks whether a position is valid, and `ignore_index` makes the loss function ignore targets with the specified index.

| Object | Question it decides | Consequence of getting it wrong |
|:---|:---|:---|
| Label shifting | which token the current logits predict | misaligned prediction targets |
| Loss mask | which positions participate in supervision | prompts or invalid positions contaminate the gradients |
| `ignore_index` | which targets do not enter the aggregation | padding positions are counted in the loss |
| Valid token count | the actual denominator of the loss | the gradient scales of different batches are not comparable |
| Loss reduction | how per-item losses are aggregated | `mean` and `sum` produce different gradient scales |

### How the loss denominator affects the gradient scale

A micro-batch is the portion of data actually processed at one time, and an accumulation window combines multiple micro-batches into one logical update. The following computes each valid target token with equal weight and adds no class or sample weights. Let $m_{k,i}\in\{0,1\}$ indicate whether position $i$ in the $k$-th micro-batch participates in the loss, let $\ell_{k,i}$ be the per-item loss at that position, and let the total number of valid targets in the window be $N=\sum_{k,i}m_{k,i}>0$. Loss reduction combines these terms into one scalar:

$$
L=\frac{1}{N}\sum_{k,i}m_{k,i}\ell_{k,i}.
$$

For example, if two micro-batches have 2 and 6 valid targets and their mean losses are 1 and 3, equal weighting per token gives $(2\times1+6\times3)/8=2.5$; averaging the two micro-batches directly gives 2, which gives the short micro-batch a larger weight. Sequences stored with the same length may still have different $N$ because their loss masks differ. A window with no valid targets cannot be substituted into this average formula and still produce an update; see the [formula index](./formula_reference.md) for the complete symbol conventions.

### How multiple backward passes form one update

Keeping the parameter $\theta$ and the definitions of the per-item losses unchanged, differentiating the expression above batch by batch and then summing gives the gradient of the same objective:

$$
g=\nabla_\theta L
=\frac{1}{N}\sum_{k,i}m_{k,i}\nabla_\theta\ell_{k,i}.
$$

$g$ is the real gradient handed to the optimizer at the end of the window; each micro-batch in the window contributes only part of the numerator, and the parameters stay unchanged until the window ends.

| Level | Meaning | Relation that must hold |
|:---|:---|:---|
| Micro-batch | the data actually processed by one forward pass and one backward pass | satisfies the device capacity limit |
| Accumulation window | the multiple micro-batches over which parameter gradients keep accumulating | no parameter update before the window ends |
| Effective batch | all samples or valid tokens covered by one logical update | uses the same statistical basis as the baseline |
| Optimizer step | uses the accumulated gradients to update the parameters and internal state | performed after the complete window passes the numerical check; skipped steps are recorded separately |
| Scheduler step | advances the learning-rate state | follows the clock chosen in advance; the successful-update count is tracked separately from the micro-batch count |

Only when every micro-batch has the same number of valid targets does taking `mean` per batch and then dividing by the number of accumulation steps correspond to the equal-weight objective here. When the valid target counts differ, weight each batch by its count's share of the window total, or accumulate the loss numerators and use a single denominator. Whether batch-wise computation also changes random behavior or batch-dependent operations must be checked separately in the actual implementation.

### Order of gradient processing before the update

Mixed precision makes part of the computation use lower precision, and gradient clipping limits the magnitude of the overall gradient. When loss scaling is needed, let the positive scaling factor be $s$, so $\widetilde L=sL$ and $\widetilde g=sg$, and restore the gradient with $g=\widetilde g/s$ before the update. Keep the scaling consistent within one accumulation window, and restore and check only after accumulation is complete, so that gradients of different scales are not mixed.

On the `GradScaler` path, which includes a non-finite check, detecting NaN or infinite values can skip the current optimizer step; an ordinary optimizer call does not automatically gain the same protection. If the learning-rate schedule counts successful updates, advance it only after confirming that this update was executed, not once per micro-batch. The exact order can be compared with the [PyTorch AMP accumulation example](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).

Their dependency relations with gradient accumulation can be summarized as:

```text
mixed-precision forward pass
→ scale the loss and run the backward pass (when FP16 requires it)
→ accumulate gradients
→ restore the gradient scale
→ finite-value / overflow check
→ gradient clipping
→ optimizer update
→ learning-rate scheduler update
→ clear gradients
```

BF16 usually does not depend on `GradScaler`; FP16 needs scaling protection more. Whichever dtype is used, gradient clipping should act on the real gradient that is about to be used for the update, not on the local fragment of each micro-batch.

![Target positions, loss reduction, and the effective update](../../docs/public/topic_discussion/backpropagation_training_mechanism/supervision_effective_update.svg)

## Verification and Next Steps

When checking whether two micro-batches represent the same logical update, compare target positions, loss weights, parameter gradients, and the successful-update count at the same time. Then, in [04 Training State Lifecycle](./04_training_state_lifecycle.md), place the parameters, saved tensors, and accumulated gradients back into their corresponding stages, and analyze which simultaneously existing objects the peak comes from.

## Related Reading

| Material | Purpose |
|:---|:---|
| [Part 00 · 11 Optimizers and Loss](../../00_Prerequisites/11_PyTorch_Optimizers_and_Loss.ipynb) | Review loss reduction, the optimizer, and the scheduler clock. |
| [Part 00 · 12 Data Interface and Training Lifecycle](../../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.ipynb) | Review labels, batches, and the minimal training loop. |
| [Part 02 · 13 SFT Supervision and Loss](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb) | Compare the response-only supervision scope with the valid-token loss. |
| [Part 02 · 12 Optimizer Updates and Learning Rate Scheduling](../../02_PyTorch_Algorithms/12_Optimizer_Updates_and_Learning_Rate_Scheduling.ipynb) | Compare the optimizer and scheduler update counts. |
| [Part 02 · 11 Gradient Accumulation](../../02_PyTorch_Algorithms/11_Gradient_Accumulation.ipynb) | Compare the full batch with the accumulation window. |
| [Part 02 · 09 Activation and Loss Backward](../../02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.ipynb) | Review cross-entropy, labels, and local gradients. |
| [Part 02 · TRAIN-MIXED-PRECISION-BACKWARD Mixed-Precision Backward](../../02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.ipynb) | Compare scaling, the finite-value check, and skip semantics. |
| [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) | Check `ignore_index` and loss reduction. |
| [Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html) | Check `autocast`, `GradScaler`, and gradient-scale restoration. |
| [clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) | Check the input and call position of gradient clipping. |
