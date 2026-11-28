# 08 Representative Models and Architecture Audit

## Learning Questions

Two models with similar names may use different attention heads, experts, or vocabularies; the same model may also be executed by different backends. Only by first reducing the name to a fixed-revision configuration and then checking the modules actually created and how they run can you distinguish changes in structure, training capability, and implementation path.

## Core Mechanism

### From model names back to structure fields

The module tree refers to the submodules actually created in the model and their containment relationships; weight shapes help cross-check projection dimensions, head counts, and expert counts. When a configuration claims to have eight KV heads, you must look at that field and also verify whether the key/value projections and module implementations were created according to it. A structure audit proceeds item by item along the input, decoder block, attention, position, feed-forward, and memory interfaces.

| Audit layer | Fields to cross-check | Common misjudgments |
|:---|:---|:---|
| Input representation | Tokenizer, vocabulary, embeddings, weight tying | Writing a vocabulary change as a Transformer block change |
| Transformer block backbone | Decoder-only, Pre-Norm, residual order, layer count | Inferring the residual path from the model name alone |
| Attention | MHA/MQA/GQA/MLA, KV attention heads, attention access pattern | Conflating KV compression with sparse access |
| Position mechanism | RoPE parameters, scaling, training length and target length | Judging usable context from the declared length alone |
| FFN and sparsity | Dense FFN, SwiGLU, MoE, shared experts, Top-k | Inferring the per-token cost from the total parameter count alone |
| Memory interface | Full KV, local KV, recurrent state, hybrid layers | Calling SSM an attention variant outright |
| Instantiation result | Configuration, module tree, weight shapes, runtime path | Treating a configuration declaration as evidence of actual execution |

### Using representative models to build a frame of reference

Representative models serve to observe structural combinations, not to attach fixed labels to model families. The same family changes attention, MoE, context, and deployment strategy across generations, so the final judgment must return to the configuration and weights of a fixed revision.

| Frame of reference | Structural questions it is suited to observe | Entry point in this topic |
|:---|:---|:---|
| LLaMA-style dense decoder | How normalization, RoPE, SwiGLU, and residual combine in a given snapshot | [Decoder backbone](./01_transformer_decoder.md), [Normalization](./03_norm_evolution.md), [Residual](./06_block_residual_path.md) |
| Mistral snapshot with windowed access | How window size and the inter-layer access arrangement change long-sequence reads | [Position and access pattern](./05_rope_position_encoding.md), [Part 02 · 44 access patterns](../../02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb) |
| A given dense or MoE Qwen snapshot | How the vocabulary, dense/expert branches, and module configuration correspond | [Input representation](./02_tokenization_embedding.md), [MoE](./09_moe_sparsity_evolution.md) |
| DeepSeek snapshot with MLA | Which states and computations the latent KV and expert mechanisms each change | [Attention representation](./04_attention_evolution.md), [Part 02 · ARCH-MLA](../../02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.ipynb) |
| Inference/chat-derived models | Whether the base modules also change when capability and generation method change | [Post-training optimization](../post_training_optimization/intro.md); still cross-check the actual configuration and modules |

![Representative model structure matrix: from the model name back to the input, Transformer block, attention, FFN, and memory interfaces](../../docs/public/topic_discussion/llm_architecture_evolution/representative_models_matrix.svg)

## Selection Conditions and Verification Evidence

A structure audit gathers evidence at three layers: "declared—instantiated—runtime." When only one of them is complete, the conclusion must stay at the corresponding evidence level.

| Evidence layer | What is inspected | Conclusions that can be drawn |
|:---|:---|:---|
| Declared layer | Model card, paper, `config.json` | Which structures and parameters the model claims to adopt |
| Instantiated layer | Module tree, weight names and shapes, load logs | Which modules the current model snapshot actually contains |
| Runtime layer | Profiling records, state sizes, execution backend path, output quality | What actually executes in the target environment, and whether the cost meets expectations |

When auditing, fix the model revision, tokenizer version, data type, and execution backend; write the key structure fields, sources, conflict items, and unverified items into the same record. Base models and post-training-derived models should be registered separately, to avoid mistakenly attributing capability changes to Transformer block changes.

| Audit record | What must be written clearly |
|:---|:---|
| Baseline components | State the comparison object with the decoder block, MHA, dense FFN, or explicit KV as the baseline |
| Actual replacement | The structures, configuration values, and sources that the current model snapshot truly instantiates |
| Goal and cost | The quality, context, capacity, or communication problem it aims to change, as well as the computation, memory, communication, and quality risks it may add |
| Evidence level | Theoretical estimate, CPU mechanism test, single-GPU measurement, or multi-GPU / online benchmark |
| Decision | Adopt, keep validating, or do not adopt, as well as the next piece of evidence still missing |

- [Part 02 · 08 Architecture Techniques](../../02_PyTorch_Algorithms/08_Architecture_Tricks.ipynb): read the configuration, module tree, and structural invariants.
- [Part 02 · 61 Model Architecture Audit](../../02_PyTorch_Algorithms/61_Model_Architecture_Exploration.ipynb): consolidate the declared, instantiated, and runtime evidence.
- [Part 02 · 71 MLA and KV Representation Project](../../02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.ipynb): cross-check the attention representation and state cost.
- [Part 02 · 77 Long-Sequence Memory Architecture Benchmark](../../02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb): compare explicit KV, recurrent state, and hybrid memory.
- [Part 02 · 78 Attention Access Pattern Project](../../02_PyTorch_Algorithms/78_Attention_Access_Pattern_Benchmark.ipynb): verify the access pattern and length cost.

## Related Reading

- [LLaMA](https://arxiv.org/abs/2302.13971): a structural reference for modern dense decoders.
- [Mistral 7B](https://arxiv.org/abs/2310.06825): a reference for windowed access and long-context efficiency.
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115): a reference for multilingual and engineering configuration.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388): a reference for the dual dense and MoE routes.
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434): a structural reference for MLA and MoE.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437): a structural reference for larger-scale MoE systems.
