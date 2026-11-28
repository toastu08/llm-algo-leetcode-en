# 03 Normalization Evolution

## Learning Questions

Whether the same set of features first has the mean subtracted or is only scaled by magnitude gives a branch different inputs; placing normalization before or after the residual addition also changes the gradient path. Normalization needs to consider "how to compute it" and "where to place it" separately; these two choices cannot be arranged into a single chain of replacements.

## Core Mechanism

### Why deep states need scale constraints

As Transformer blocks are stacked, activation scale, residual addition, and gradient propagation affect one another. Batch normalization (BatchNorm) uses statistics across samples and dimensions; layer normalization (LayerNorm), in common Transformer usage, operates on the feature dimension of a single token and therefore does not depend on the length or content of other sequences in the same batch. They suit different statistical scopes, but this does not justify asserting that sequence models can never use batch statistics.

![Normalization computation form and placement before or after a branch are two composable choice dimensions](../../docs/public/topic_discussion/llm_architecture_evolution/norm_evolution.svg)

### What centering and RMS scaling each change

The normalization core of LayerNorm first subtracts the feature mean and then scales by the standard deviation; RMS normalization (RMSNorm) skips this centering step and instead scales by the square root of the mean square. For example, $[1,3]$ becomes $[-1,1]$ after subtracting the mean, while its RMSNorm denominator is $\sqrt{5+\epsilon}$. Whether the overall offset is retained is the actual difference between the two forms; learnable scaling or bias then further changes the output.

For an input vector $x\in\mathbb{R}^d$, $d$ is the number of features and $\epsilon>0$ is a small constant that stabilizes the denominator. The normalization core of RMSNorm is $x / \sqrt{\frac{1}{d}\sum_i x_i^2+\epsilon}$, and a learnable scaling parameter is then multiplied feature by feature. Pre-Norm places the chosen form before the branch, and Post-Norm places it after the residual merge; for example, the placement of either LayerNorm or RMSNorm can be discussed. Deep stability still needs to be judged together with initialization, learning rate, and residual scale.

| Scheme | Statistic or transform | Role in the Transformer block | Main trade-off |
|:---|:---|:---|:---|
| BatchNorm | Depends on batch statistics | Stabilizes activations in vision networks | Unnatural for variable-length sequences and small batches |
| LayerNorm | Centers and scale-normalizes each token | Does not depend on statistics of other samples in the same batch | Includes mean computation; affine parameters are configured per implementation |
| RMSNorm | Scales only by the root mean square | Retains the scale constraint with a simpler computation | Does not perform explicit centering |
| Pre-Norm | Normalization before the sublayer | A more direct residual backbone; deep optimization is usually more stable | Sublayer outputs still keep accumulating into the residual stream |

## Selection Conditions and Verification Evidence

Normalization choices should be observed together with activation scale, gradient norm, training loss, overflow or NaN, and inference cost. A reduction in operators for a single forward pass cannot replace training stability evidence; cross-model comparisons also cannot attribute all differences to the normalization form.

See [Part 00 · 15](../../00_Prerequisites/15_Normalization_Techniques.ipynb) for the normalization axis and statistics; the local difference between LayerNorm and RMSNorm is verified by [Part 02 · 01](../../02_PyTorch_Algorithms/01_RMSNorm_Tutorial.ipynb); after pre-normalization enters the residual path, [Part 02 · 05](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb) and [Part 02 · 60](../../02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb) check the intra-block relationship and multi-layer stability, respectively.

## Related Reading

- [Layer Normalization](https://arxiv.org/abs/1607.06450)
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [DeepNet](https://arxiv.org/abs/2203.00555)
