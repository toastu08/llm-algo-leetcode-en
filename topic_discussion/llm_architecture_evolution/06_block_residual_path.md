# 06 Block and Residual Stream

## Learning Questions

The input and output of a block have the same shape, so why can the values still become unstable after many layers are stacked? The residual connection adds the outputs of attention and the feed-forward network to the existing hidden state; the increment of each addition, the normalization placement, and the number of layers jointly affect how state and gradients propagate.

## Core Mechanism

### How a sub-layer modifies the existing hidden state

If every sub-layer overwrote the hidden state directly, a deep model would find it hard to preserve existing information and would be more prone to gradient attenuation or amplification. The residual stream lets sub-layers learn incremental updates, while Pre-Norm controls the scale before the branch reads the main stream.

![A single Pre-Norm block first completes the attention residual addition, then computes the feed-forward increment and completes the second addition](../../docs/public/topic_discussion/llm_architecture_evolution/block_residual_stability.svg)

### A Pre-Norm block contains two residual updates

Let the hidden state entering block $l$ be $h_l$, where $l$ is the block index, $\mathrm{Norm}$ denotes the normalization before that branch, and $\mathrm{Attn}$ and $\mathrm{MLP}$ denote attention and the per-token feed-forward, respectively. First obtain the attention increment $a_l$, then compute the feed-forward increment $m_l$ from the already updated state:

$$
a_l=\mathrm{Attn}(\mathrm{Norm}(h_l)),\qquad
m_l=\mathrm{MLP}(\mathrm{Norm}(h_l+a_l)),\qquad
h_{l+1}=h_l+a_l+m_l.
$$

The second branch reads $h_l+a_l$, not the original $h_l$. That the three shapes can be added only shows that the interfaces match; the size of the increment relative to the main stream also changes with depth. The norm in the table measures the overall size of a tensor, and the root mean square (RMS) measures the square root of the mean of squared elements, used to compare the numerical scale of each layer.

Residual scaling, branch initialization, and extra normalization all control how fast the increment is written. When comparing block variants, fix the depth, hidden dimension, parameter budget, and training batch, then observe stability; running a single block cannot expose depth-accumulation problems.

| Stage | Change of the main-stream state | Quantity to observe | Key constraint |
|:---|:---|:---|:---|
| Attention update | `h ← h + a` | `‖a‖ / ‖h‖`, attention output range | Context access, position mechanism, attention representation |
| MLP update | `h ← h + m` | `‖m‖ / ‖h+a‖`, gated activation range | Channel expansion, gated activation, dense FFN or MoE |
| Multi-layer stacking | Repeat the two incremental updates | Inter-layer activation RMS, gradient norm, non-finite values | Residual scaling, depth, initialization, and numerical precision |

## Selection Conditions and Verification Evidence

A Transformer block variant must be checked simultaneously for structural validity, parameter count/FLOPs, activation and gradient scale, training stability, and target-task quality. Residual scaling or extra normalization forms strong stability evidence only under the same training protocol.

For the mapping from components to a Transformer block, see [Part 00 · 13](../../00_Prerequisites/13_Transformer_Block_Dataflow_and_Residual_Stream.ipynb); the two residual updates and the configuration audit are covered in [Part 02 · 05](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb) and [Part 02 · 08](../../02_PyTorch_Algorithms/08_Architecture_Tricks.ipynb), respectively; multi-layer stability evidence is taken up by [Part 02 · 60](../../02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb).

## Related Reading

- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- [DeepNet](https://arxiv.org/abs/2203.00555)
- [LLaMA](https://arxiv.org/abs/2302.13971)
