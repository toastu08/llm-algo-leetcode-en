# 03 · Training Control and Low-Resource SFT

The supervision objective has determined which tokens participate in the loss, and the parameter plan has determined which weights are updated; the next step is to organize the two into actual training. When memory can hold only a small batch, the backward computation can be run several times before one parameter update is performed. But “four micro-batches were run” and “four updates succeeded” are two different things: gradient accumulation, the loss denominator, and numerical overflow change how far one training run actually advances.

## Multiple Micro-Batches Form One Update

A micro-batch is the batch of samples processed by one forward and one backward pass; an accumulation window is the range between two parameter-update boundaries over which gradients are combined. Within a window, each micro-batch computes its loss and then accumulates the gradients onto the parameters. Only after the window ends is one optimizer update performed and the gradients cleared. If each window contains four micro-batches, successfully completing one window usually corresponds to only one parameter update rather than four; the effective batch describes how many samples this update combined, and it also depends on the micro-batch size and on the number of devices participating in data parallelism.

Different response lengths in turn make the number of valid supervision tokens differ across micro-batches. Loss reduction means summing or averaging the losses at these positions according to the agreed convention. Suppose two micro-batches have 2 and 6 valid targets and mean losses of 1 and 3, respectively. With equal weighting per token, the mean loss over the whole window is:

$$
L=\frac{2\times1+6\times3}{2+6}=2.5.
$$

Here $L$ denotes the mean loss over the 8 targets in the window. Averaging the two micro-batch losses directly instead gives 2, which gives the short micro-batch too much weight. Gradient accumulation should also be consistent with the chosen reduction; simply “dividing each micro-batch loss by the accumulation count” corresponds to the target mean only when the corresponding weights are equal.

![After the micro-batches accumulate, a numerical check forms a successful update or a skipped step](../../docs/public/topic_discussion/post_training_optimization/sft_training_control_timeline.svg)

## Numerical Checks and the Successful-Update Count

Mixed precision lets different computations and states use different numeric types, reducing part of the storage and compute cost while preserving the necessary numerical precision. FP16 is a 16-bit floating-point format; when gradient scaling is used, the loss is first scaled up to reduce the risk of small gradients underflowing, and after the backward pass it is unscaled to restore the gradient scale. If the gradient norm is clipped by convention, that should also happen after the scale is restored. When the check finds non-finite values such as infinity or NaN, the optimizer may skip this update: although the window has already processed data, the parameters do not change as planned.

A learning-rate schedule, validation, and saving designed around successful update steps should follow this count, not advance with the micro-batch count alone. When a step is skipped, the training records must distinguish the data already processed from the updates already committed. Resuming training also requires restoring both, otherwise samples may be skipped or trained twice, or the learning rate may be advanced to the wrong position.

## Low-Resource Methods Act on Different Parts

Activations are the intermediate results produced by the forward computation that the backward computation may need. Gradient accumulation mainly reduces the activation peak of that forward and backward pass by shrinking the individual micro-batch; it still keeps the parameter gradients that need to be accumulated. LoRA reduces the trainable parameters and the corresponding optimizer state, QLoRA further reduces the weight residency of the frozen base, and mixed precision changes the types of part of the computation and storage.

These methods can be combined, but what they reduce is different parts. For example, when the base weights already fit but long-sequence activations fill the memory, reducing the LoRA rank alone may not solve the problem; reducing the micro-batch, or using activation checkpointing to store fewer intermediate results and recompute them during the backward pass, acts on the activations more directly. When comparing combined schemes, the amount of supervision and the update budget must also stay comparable.

## How Training Tools Organize These Steps

The tools are responsible for executing and managing the process described above, while the training objective is still determined by the labels, the reduction, and the update arrangement. When choosing a custom loop or an off-the-shelf trainer, the key point is whether it can express the supervision and resume behavior that are needed.

| Tool | Role in training | Relation to other tools |
|:---|:---|:---|
| Transformers Trainer | Organizes training, validation, saving, and resuming | Wraps the common training loop |
| Accelerate | Assists a custom loop with mixed precision and multi-device execution | Keeps more loop control |
| TRL | Provides trainers for SFT, preference, and reward optimization | Organizes the post-training process by objective |
| PEFT | Injects, trains, and saves adapters | Manages the parameter update scope rather than replacing the full loop |
| LLaMA-Factory / Axolotl, etc. | Orchestrate the data, the training method, and the execution backend through configuration | You still need to understand the expanded training arrangement when using them |
| Unsloth | Provides low-memory training implementations on supported models and hardware | Determines the actual cost together with the chosen model, precision, and adapter configuration |

For the principles of the accumulation window and effective updates, see the [backpropagation topic](../backpropagation_training_mechanism/03_loss_reduction_gradient_accumulation_effective_update.md), and practice with [Part 02 · 11 Gradient Accumulation](../../02_PyTorch_Algorithms/11_Gradient_Accumulation.ipynb) and [Part 02 · 12 Optimizer Updates and Learning Rate Scheduling](../../02_PyTorch_Algorithms/12_Optimizer_Updates_and_Learning_Rate_Scheduling.ipynb). After determining how updates advance, continue in [SFT Baseline and Delivery](./04_end_to_end_experiment.md) to check whether the saved parameters and the training progress can be restored.
