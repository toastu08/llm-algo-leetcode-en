# Backpropagation and Training Mechanics Formula Index and Symbol Conventions

This page consolidates the gradient, effective update, state lifecycle, and strategy cost formulas shared by 2.3 and this topic. Each body page continues to explain formula provenance, validity conditions, and mechanism relationships, while the notebooks map formulas to code, TODOs, tests, and experiment records.

## How to use

When reading a formula, confirm four things in order: which objective the gradient is taken with respect to; whether the loss is reduced per sample, per Token, or over the accumulation window; whether the parameters really complete one update; and whether the state savings introduce recomputation, transfer, or waiting. Cross-page comparisons follow the symbols on this page; local derivations and implementations still return to the corresponding body text and mechanism notebook.

## Shared symbols

| Symbol | Meaning | Common granularity |
|:---|:---|:---|
| $L$ | Current training objective or loss | Sample, Token, or accumulation window |
| $x,y$ | Operator input and output; specific pages may further write them as objects such as Q, K, V, and logits | Tensor |
| $\bar y=\partial L/\partial y$ | Upstream gradient received from the output | Tensor |
| $J_f(x)$ | Jacobian matrix of function $f$ at $x$ | Local operator |
| $g$ / $g_u$ | Parameter gradient; $g_u$ denotes the gradient used by the $u$-th effective update | Parameter or parameter group |
| $m_{k,i}$ | Effective supervision mask of the $k$-th micro-batch at position $i$, taking the value 0 or 1 | Token |
| $N$ | Total number of effective supervision positions in the current accumulation window | Accumulation window |
| $s$ | Mixed-precision loss scaling factor | Update step |
| $\theta_u$ | Model parameters before the $u$-th effective update | Parameter |
| $\eta_u$ | Learning rate used by the $u$-th effective update | Update step |
| $\mathcal U(g_u)$ | Update direction formed by the optimizer from the gradient and internal state | Parameter |
| $b_i$ | Number of bytes in the $i$-th deduplicated storage block | Independent storage |
| $a_i(t)$ | Whether state $i$ is resident in phase $t$; 1 if resident, otherwise 0 | Training phase |
| $B_{out},B_{in}$ | Effective bandwidth of the move-out and move-back directions | Transfer link |
| $T_{overlap}$ | Transfer time that can be covered by other computation | Critical path |

## Local backward passes and gradient accumulation at branches

| Mechanism | Canonical expression | Validity conditions and observables | Body text and code entry points |
|:---|:---|:---|:---|
| Vector–Jacobian product | $\bar x=J_f(x)^\mathsf{T}\bar y$ | $y=f(x)$; check the output gradient, input gradient, and shapes | [02 Autograd and Transformer Backward](./02_autograd_and_transformer_backward.md), [Part 00 · 07](../../00_Prerequisites/07_PyTorch_Autograd_and_Backward.ipynb) |
| Gradient accumulation at branches | $y=f(x)+h(x)$, $\bar x=J_f(x)^\mathsf{T}\bar y+J_h(x)^\mathsf{T}\bar y$ | The same input or shared parameter accumulates contributions from every use site | [02 Autograd and Transformer Backward](./02_autograd_and_transformer_backward.md), [Part 02 · 09](../../02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.ipynb) |
| Attention forward pass | $S=QK^\mathsf{T}/\sqrt d$, $P=\operatorname{softmax}(S)$, $O=PV$ | $d$ is the dimension of each Attention Head; the mask acts on $S$ before Softmax | [Part 02 · 10 Attention Backward](../../02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.ipynb) |
| Attention backward pass | $dV=P^\mathsf{T}dO$, $dP=dOV^\mathsf{T}$<br>$dS=P\odot[dP-\operatorname{rowsum}(dP\odot P)]$<br>$dQ=dSK/\sqrt d$, $dK=dS^\mathsf{T}Q/\sqrt d$ | Each Softmax row is differentiated independently; check the mask, scaling, `dQ/dK/dV`, and `gradcheck` | [02 Autograd and Transformer Backward](./02_autograd_and_transformer_backward.md), [Part 02 · 10](../../02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.ipynb) |

## Supervision reduction and effective updates

| Mechanism | Canonical expression | Granularity and update conditions | Body text and code entry points |
|:---|:---|:---|:---|
| Effective Token loss | $L=\dfrac{1}{N}\sum_{k,i}m_{k,i}\ell_{k,i}$, $N=\sum_{k,i}m_{k,i}$ | Accumulate the loss numerator and the effective Token count first, then perform one unified reduction | [03 Loss Reduction, Gradient Accumulation, and Effective Updates](./03_loss_reduction_gradient_accumulation_effective_update.md), [Part 02 · 13 SFT](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb) |
| Accumulation-window gradient | $g=\nabla_\theta L=\dfrac{1}{N}\sum_{k,i}m_{k,i}\nabla_\theta\ell_{k,i}$ | Micro-batches of different lengths use the same effective Token denominator; parameters are not written back before the window ends | [Part 02 · 11 Gradient Accumulation](../../02_PyTorch_Algorithms/11_Gradient_Accumulation.ipynb) |
| Loss scaling and restoration | $\widetilde L=sL$, $\widetilde g=s g$, $g=\widetilde g/s$ | FP16 commonly uses a dynamic $s$; finite-value checks and clipping act on the restored true gradient | [Part 02 · Mixed-Precision Backward](../../02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.ipynb) |
| Effective parameter update | $\theta_{u+1}=\theta_u-\eta_u\mathcal U(g_u)$, with the condition $\operatorname{finite}(g_u)=1$ | This page adopts the convention of skipping steps on non-finite gradients and counting the learning rate by successful updates; the training loop or the AMP update logic must implement it, and not all optimizers do so automatically | [Part 02 · 12 Optimizer and Scheduling](../../02_PyTorch_Algorithms/12_Optimizer_Updates_and_Learning_Rate_Scheduling.ipynb), [Part 02 · 55 Update Dynamics](../../02_PyTorch_Algorithms/55_Training_Update_Dynamics.ipynb) |

## Training-state lifecycle and peaks

| Mechanism | Canonical expression | Granularity and observables | Body text and code entry points |
|:---|:---|:---|:---|
| Phase residency volume | $M_t=\sum_i a_i(t)b_i$ | $i$ enumerates deduplicated storage, and $a_i(t)$ indicates whether it is resident; activations and saved tensors that share storage are not added twice | [04 Training-State Lifecycle](./04_training_state_lifecycle.md), [Part 02 · 43 Memory Ledger](../../02_PyTorch_Algorithms/43_Unified_Training_Memory_Ledger.ipynb) |
| Theoretical peak | $M_{peak}=\max_t M_t$ | Recorded separately from CUDA allocated/reserved; the theoretical ledger is used to explain the dominant objects | [04 Training-State Lifecycle](./04_training_state_lifecycle.md), [Part 00 · 18 Memory Ledger](../../00_Prerequisites/18_Memory_Profiling_and_Optimization.ipynb) |
| Checkpoint savings | $\Delta M_{ckpt}=M_{saved,base}-M_{saved,ckpt}$ | Baseline and candidate use the same model, inputs, accumulation window, and measurement boundary | [05 Activation Checkpointing and Offload](./05_checkpointing_and_offload.md), [Part 02 · 19](../../02_PyTorch_Algorithms/19_Activation_Checkpointing.ipynb) |
| Checkpoint added time | $\Delta T_{ckpt}=T_{ckpt}-T_{base}$ | The added time mainly comes from backward recomputation and scheduling overhead; also check that outputs and gradients agree | [Part 02 · 19 Activation Checkpointing](../../02_PyTorch_Algorithms/19_Activation_Checkpointing.ipynb) |

## Offload transfer and exposed time

| Mechanism | Canonical expression | Granularity and observables | Body text and code entry points |
|:---|:---|:---|:---|
| Theoretical round-trip time | $T_{roundtrip}\approx bytes/B_{out}+bytes/B_{in}$ | `bytes` is the amount of state actually moved out and moved back before the backward pass | [05 Activation Checkpointing and Offload](./05_checkpointing_and_offload.md), [Part 02 · 42](../../02_PyTorch_Algorithms/42_Activation_Offload.ipynb) |
| Exposed transfer time | $T_{exposed}=\max(0,T_{roundtrip}-T_{overlap})$ | Only transfers not covered by computation count toward the critical path; the move-back must precede the consumption point | [Part 02 · 42 Activation Offload](../../02_PyTorch_Algorithms/42_Activation_Offload.ipynb), [Part 02 · 76 Strategy Comparison](../../02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.ipynb) |

## Formula boundaries with other topics

| Formula object | Owning location |
|:---|:---|
| SFT, DPO, GRPO, PPO, rewards, and advantages | [Post-training optimization formula index](../post_training_optimization/formula_reference.md) |
| All-Reduce, Reduce-Scatter, parallel partitioning, and scaling efficiency | [Communication and parallelism](../communication_parallelism/intro.md) |
| Throughput, latency, quantiles, Roofline, and regression thresholds | [Performance analysis](../performance_analysis/intro.md) |
| Quantization ranges, scaling, calibration error, and low-bit representation | [Quantization and compression](../quantization_compression/intro.md) |
