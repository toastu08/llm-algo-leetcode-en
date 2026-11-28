# Architecture Evolution Question Chain: From Transformer Blocks to Model Audit

This question chain breaks "I cannot tell what a new model changed" into six questions that can be answered in sequence. Each stage produces the structural evidence the next stage needs, instead of listing features by model name.

![Architecture topic overview: from input and Transformer blocks to attention, MoE, and structural audit](../../docs/public/topic_discussion/llm_architecture_evolution/overview_map.svg)

## How to use this set of diagrams

First use the overview map to locate the structural layer where the problem lies, then read along the question chain below; the arrows in the diagrams indicate reading and audit dependencies, not that one structure is necessarily better than another.

## Stage 1: How does the input become a computable state?

First confirm the tokens, embeddings, positions, and hidden dimension: what the shape of the input tensor is, where position information enters, and whether the output head shares weights with the input embedding. The corresponding pages are [01 Decoder-Only Backbone](./01_transformer_decoder.md) and [02 Tokenization and Input Representation](./02_tokenization_embedding.md).

**Output:** a record of the shapes and parameter ownership for "token ID → hidden state → output scores".

## Stage 2: How does a Transformer block retain and update the backbone state?

Then follow the residual path to check the order of pre-normalization, post-normalization, the attention branch, and the MLP branch, and confirm which hidden state each sublayer reads and writes. The corresponding pages are [06 Transformer Block and Residual Backbone](./06_block_residual_path.md) and [Part 02 · 05 LLaMA3 Block](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb).

![Decoder block: backbone relationships among normalization, attention, MLP, and residual](../../docs/public/topic_discussion/llm_architecture_evolution/block_overview.svg)

**Output:** a dataflow diagram of one Transformer block, plus the tensor contract before and after each residual addition.

## Stage 3: How is KV represented, and how are historical tokens accessed?

First separate the two questions: MHA, MQA, GQA, and MLA change the Q/K/V attention heads or the stored representation of the KV; RoPE, windows, local attention, and sparse attention change the positional relationships and which historical tokens are visible. Read in order [04 Attention Representation](./04_attention_evolution.md), [ARCH-MLA](../../02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.ipynb), [05 RoPE and Position Encoding](./05_rope_position_encoding.md), [Part 02 · 44](../../02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb).

![Attention representation: structural relationships among attention heads, KV representation, and access range](../../docs/public/topic_discussion/llm_architecture_evolution/deepseek_attention.svg)

**Output:** a two-part comparison: the KV representation ledger for MHA / GQA / MLA, plus the connection count and information reachability of global / local / sparse access ranges.

## Stage 4: How are representations extended stably?

Normalization determines the scale and the stability conditions of the residual; FFN / SwiGLU determines the per-token channel transformation. Only by putting them back into the same Transformer block can you explain why a model uses RMSNorm, SwiGLU, or a particular intermediate dimension. The corresponding pages are [03 Normalization Evolution](./03_norm_evolution.md) and [07 MLP / FFN Evolution](./07_mlp_ffn_evolution.md).

**Output:** a record of the Norm placement, activation type, FFN width, and their parameter / compute cost.

## Stage 5: What problems do capacity expansion and memory replacement each solve?

As the total parameter count of the dense FFN keeps growing, MoE uses a router, Top-k, and expert capacity to control the activation path of each token; this is a capacity and token-dispatch problem. As the full KV history becomes a burden for long sequences, linear attention or an SSM switches to a recurrent state; this is a memory-interface problem. The corresponding pages are [09 MoE and Sparsity](./09_moe_sparsity_evolution.md), [10 Linear Attention, SSM, and Hybrid Memory](./10_linear_attention_ssm_and_hybrid.md), [Part 02 · 45](../../02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb), [ARCH-HYBRID-MEMORY](../../02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.ipynb), and [77 Long-Sequence Memory Architecture Benchmark](../../02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb).

![MoE sparsity: router, experts, and token path](../../docs/public/topic_discussion/llm_architecture_evolution/moe_sparsity.svg)

**Output:** two comparable ledgers: the capacity, overflow, and communication trade-offs of the dense FFN / MoE, and the length, quality, and cost trade-offs of explicit KV / recurrent state.

## Stage 6: How do you turn a structural description into a reviewable judgment?

Finally, do not just say "the model uses a certain structure". Use the model configuration, paper, or source code to confirm which component it replaced, then record the quality metrics, resource cost, and evidence level that this replacement affects. Continue with [08 Representative Models and Structural Audit](./08_representative_models.md), the [Architecture Troubleshooting Handbook](./casebook.md), and [Part 02 · 61](../../02_PyTorch_Algorithms/61_Model_Architecture_Exploration.ipynb).

![Representative model matrix: writing component replacements as comparable structural fields](../../docs/public/topic_discussion/llm_architecture_evolution/representative_models_matrix.svg)

**Output:** a model architecture audit card: `baseline component → actual replacement → expected gain → cost → verified evidence → open question`.
