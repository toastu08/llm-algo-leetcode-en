# 01 Decoder-only Backbone

## Learning Questions

Given a piece of text, how does the model predict subsequent tokens one at a time? A decoder-only model turns token IDs into hidden states (a set of features for each position) and then passes them through multiple decoder blocks to produce prediction scores. A causal mask restricts each position to reading only itself and previously permitted positions, preventing training from seeing the content to be predicted ahead of time.

## Core Mechanism

### How next-token prediction organizes input and output

Autoregressive generation predicts the next token conditioned on existing tokens. For example, given A, B, and C, training can simultaneously compute the loss for predicting B after A and for predicting C after A/B; at generation time, it selects a new token after the existing prefix and then continues to the next round. The output head gives unnormalized scores (logits) for each candidate in the vocabulary, and probability conversion and sampling rules then determine the output.

An encoder-decoder first encodes the input and then hands the input representation to the generation side through cross-attention; a decoder-only model instead organizes context and prediction within the same causal sequence. The two are choices of task and structure, not an upgrade relationship in which the latter necessarily replaces the former.

| Structure | Information path | Typical objective | Main cost |
|:---|:---|:---|:---|
| Encoder-decoder | Encoder representations enter the decoder through cross-attention | Translation, conditional generation | Two backbones and a cross-module interface are more complex |
| Decoder-only | All tokens enter the same set of Transformer blocks along a causal path | Next-token prediction, generation | Long-context attention and state costs keep growing |

### How a Transformer block updates the backbone state

Taking a common pre-norm block as an example, attention mixes information across different tokens, and the feed-forward network (FFN, also often called MLP) transforms features position by position; the outputs of the two branches are each added back to the backbone, and this continuously summed state path is called the residual stream. Normalization controls the feature scale read by each branch, and stacking multiple blocks forms the model depth. The figure below expands only one block; the full model also includes repeated blocks and a vocabulary output head.

![Attention, feed-forward, and two residual updates in a single decoder block](../../docs/public/topic_discussion/llm_architecture_evolution/block_overview.svg)

Once the model snapshot is fixed, training forward passes and generation use the same set of model parameters, but the saved state serves different purposes: training usually processes a sequence in parallel and retains intermediate quantities that the backward pass still needs; generation first processes the existing prompt, a stage called prefill, then decodes token by token, and caches historical keys and values (KV Cache) for new queries to read. Module composition and the state saved at each execution stage must therefore be described separately.

| Component | Structural responsibility | Training state | Generation state | Subsequent evolution question |
|:---|:---|:---|:---|:---|
| Normalization + residual | Stabilizes deep state updates | Activations and intermediates required by the backward pass | Backbone state of the current token | Pre-Norm, RMSNorm, residual scaling |
| Attention | Reads context and mixes token information | Q/K/V and attention intermediates | Historical KV or recurrent state | MHA/GQA/MLA, sparse access, hybrid memory |
| MLP / FFN | Recombines the channel representation of a single token | Gating and intermediate activations | Intermediate activations of the current step | SwiGLU, MoE, sparse expert activation |
| Output head | Maps hidden states to vocabulary scores | Token-level training objective | Next-token logits | Weight sharing, sampling, and the generation loop |

## Selection Conditions and Verification Evidence

"Adopting a decoder-only structure" determines only the backbone paradigm; it cannot directly imply training stability, long-context quality, or inference speed. A structure audit also needs to record the number of Transformer blocks, the hidden dimension, the normalization placement, the attention representation, the MLP type, the context length, and the execution backend, and then verify quality and cost with the corresponding evidence.

Start by establishing the minimal interface with [Part 02 · 00 PyTorch Warmup](../../02_PyTorch_Algorithms/00_PyTorch_Warmup.ipynb), then assemble the two residual updates in [Part 02 · 05 LLaMA3 Block](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb); configuration auditing continues in [Part 02 · 08](../../02_PyTorch_Algorithms/08_Architecture_Tricks.ipynb), and the multi-layer stability comparison continues in [Part 02 · 60](../../02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb).

## Related Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- [Mistral 7B](https://arxiv.org/abs/2310.06825)
