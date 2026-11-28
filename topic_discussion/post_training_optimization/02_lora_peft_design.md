# 02 · LoRA, PEFT, and the Objects Being Trained

Training the model on the same batch of demonstrations can update all weights, or it can train only a small number of selected or newly added parameters, the latter being called parameter-efficient fine-tuning (PEFT). Low-rank adaptation (LoRA) is one such method: freeze the original model as the base and express the weight increment as the product of two smaller matrices. These low-rank parameters, saved separately from the base, together with their configuration form the adapter of this page; they change the number of trainable parameters, and they also change what has to be saved and loaded after training.

## Adding a Low-Rank Branch to a Linear Layer

Let the frozen linear-layer weight be $W_0\in\mathbb R^{d_{out}\times d_{in}}$ and the input vector be $x\in\mathbb R^{d_{in}}$. LoRA learns two matrices $A\in\mathbb R^{r\times d_{in}}$ and $B\in\mathbb R^{d_{out}\times r}$, where the low-rank dimension $r$ is usually much smaller than the input and output dimensions. After adjusting the increment with a scaling coefficient $s$, the output vector $y\in\mathbb R^{d_{out}}$ is:

$$
y=W_0x+sB(Ax).
$$

The input passes through both the original linear layer and the low-rank branch, and the results of the two paths are added. During training, $W_0$ is frozen and the gradients update $A,B$; standard LoRA commonly uses $s=\alpha/r$, where $\alpha$ is the scaling parameter. Full-parameter fine-tuning can change every element of the original weights, whereas LoRA confines the increment to this low-rank form.

For example, when both the input and output dimensions are 1024 and the rank is 8, the original weight has $1024^2=1{,}048{,}576$ parameters, while the two LoRA matrices total only $8(1024+1024)=16{,}384$. This example counts only a single linear layer and ignores the bias; it shows why the trainable parameters that the optimizer must maintain decrease. The frozen base still takes part in the forward pass, and training still needs the relevant activations, that is, the intermediate results produced by the forward pass that the backward computation may need, so reducing the trainable parameters to one sixty-fourth of the original does not mean that peak memory drops in the same proportion.

![The parameter plan connects training and delivery; LoRA's frozen path and low-rank path are added to form the output](../../docs/public/topic_discussion/post_training_optimization/lora_peft_decision.svg)

## What Module Scope, Rank, and Scaling Each Change

Adding LoRA to only a few of the linear-projection modules limits the positions where the increment can act; expanding the scope of the target modules gives more computation a learnable increment. Raising the rank expands the low-rank increment space that each target module can express, while also adding parameters and optimizer state. Scaling decides how large this branch's influence on the output is, and it is not the same variable as the rank.

When comparing different module scopes at a fixed rank, the total parameter count usually changes as well. If the goal is to compare allocations under the same budget, the total parameter count must first be aligned, and then “fewer modules with a higher rank” can be compared with “more modules with a lower rank”. Variants such as rsLoRA and DoRA change the scaling or the parameterization again, and when comparing them it is also necessary to distinguish which item is being changed.

## Base Quantization and Adapter Updates

QLoRA combines base quantization with LoRA: the frozen base is stored in a low-bit form and converted to the corresponding compute data type at run time according to the implementation, while the adapter still carries the trainable increment. It mainly reduces the residency of the base weights, whereas quantization error, activations, and the actual execution path continue to affect quality and memory. A LoRA versus QLoRA comparison should therefore keep the adapter, the data, and the effective update budget as consistent as possible, leaving the base representation as the main difference.

| Method | Base weights | Trainable part | Difference when saving and loading |
|:---|:---|:---|:---|
| Full-parameter fine-tuning | Take part in the update | Original model weights | Save the updated model |
| LoRA | Frozen | Low-rank increment of the selected modules | The adapter must match the base; it can be merged when the conditions are met |
| QLoRA | Frozen in a low-bit form | Adapter increment | The quantization configuration and the loading path must also match |

## How to Restore This Adaptation After Saving

When $A,B$ are saved separately, reloading them also requires the original base as well as the target modules, the rank, and the scaling configuration. If the increment is merged as $W'=W_0+sBA$, inference can use the merged weights; merging and re-quantizing a low-bit base must be handled according to the supported implementations, and the outputs must be checked again.

For the computation and the parameter counts, see [Part 02 · 14 LoRA](../../02_PyTorch_Algorithms/14_LoRA_Tutorial.ipynb); for the base representation and the parameterization differences, see [Part 02 · 26 QLoRA](../../02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization.ipynb) and [Part 02 · 31 LoRA Variants](../../02_PyTorch_Algorithms/31_LoRA_Variants_Theory.ipynb) respectively. After deciding which parameters to update, carry the parameter plan together with the [supervision objective](./01_sft_data_and_loss.md) into [training control](./03_training_control.md) and check how the loss forms an actual update.
