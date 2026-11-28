# 04 Attention Representation Evolution

## Learning Questions

When decoding a new token, every query head reads historical keys and values. If there are many query heads, does every head need an independent key-value representation? Head sharing and latent representation change the number of stored heads and the way history is encoded, respectively, so we must first distinguish how they read the same stretch of history.

Queries (Q) and keys (K) form attention scores, and values (V) are combined into the output by normalized weights. The historical key-value cache (KV Cache) stores the K/V that later queries need, or the corresponding encoding; position and the access mask determine how scores are computed and which positions are visible, and these are two other classes of choice.

## Core Mechanism

### Does every query head need its own keys and values

Multi-head attention (MHA) learns a separate projection for each head and stores the corresponding K/V; these values are not duplicate copies of the same data. Multi-query attention (MQA) lets all query heads share one set of K/V, and grouped-query attention (GQA) lets each group of query heads share one set. The query heads still compute their outputs separately; the sharing happens in the representation of keys and values.

Take a single layer and a single request as an example. If the history length is $S$, the number of KV heads is $H_{kv}$, both K/V head dimensions are $d$, and each element occupies $b$ bytes, the logical cache is $2SH_{kv}db$ bytes. Fixing $S=1024,d=64,b=2$, eight KV heads require 2 MiB, two heads require 0.5 MiB, and one head requires 0.25 MiB. This is a constructed ledger that ignores layout padding, metadata, and allocator reservation; it is not a measured memory footprint.

Multi-head latent attention (MLA) changes the encoding instead: it compresses the key-value information that the heads need into a shared low-dimensional latent vector, rather than simply shrinking each head independently. A concrete path may also store a positional component and participate in the attention computation through reconstruction or an equivalent rewrite. Its state should be computed separately according to the actual latent dimension and positional component.

| Comparison condition to fix | Object observed | Why it cannot be ignored |
|:---|:---|:---|
| Number of layers, hidden dimension, per-head dimension | Representation size of the single-layer KV | Otherwise different model scales mask the structural difference |
| Sequence length, batch, generation length | Growth of the historical state | The KV Cache is a state that grows over the request lifetime |
| Data type, execution backend, hardware | Actual memory footprint and latency | Theoretical bytes do not equal the real execution cost |
| Task quality constraint | Output quality after sharing or compression | A smaller state does not automatically mean usable |

![Independent per-head representation, query-head sharing, and latent representation are parallel choices for storing history](../../docs/public/topic_discussion/llm_architecture_evolution/attention_representation_map.svg)

### What head sharing and latent representation change separately

The table below compares only how K/V are stored. All of these schemes can access history under the same causal mask; “which tokens can be accessed” is a question of local, windowed, and sparse attention, not a question of attention-head sharing.

| Structure | State stored | Structural change | Main benefit | Trade-off to verify |
|:---|:---|:---|:---|:---|
| MHA | Full K/V for each attention head | The same number of Q, K, and V attention heads | A clear representational baseline | KV state and bandwidth grow with the number of attention heads |
| MQA | One shared set of K/V | All Q attention heads read the same set of K/V | Fewer KV heads at the same head dimension | Task quality after sharing must be verified |
| GQA | A small number of shared KV groups | Multiple Q attention heads map to one KV group | A compromise between state cost and quality | The number of groups must be verified per model and task |
| MLA | Compressed latent KV | Stores a latent state, which then participates in attention as needed | Changes the state representation size per token | Projection, reconstruction, and execution-backend support add extra paths |

MQA/GQA reduce the number of independent KV heads, while MLA changes the encoding and computation path of historical information; all of them can work within the same causal visibility range. Shrinking the access window is another variable, and its reduction in reads cannot be used to explain the benefit of head sharing itself.

## Selection Conditions and Verification Evidence

First compute the theoretical state ledger with one set of structural parameters, then decide whether to run a real model comparison. For variants of the same family whose training and implementation conditions are comparable, relative trade-offs can be discussed; for different public model snapshots, the results can only be recorded as cross-model observations, and the difference cannot be attributed to a single attention change.

| Evidence level | Question it can answer | Entry point and evidence to keep |
|:---|:---|:---|
| Theoretical ledger | Why the KV representation of MHA/GQA/MLA changes with length and number of attention heads | [Part 02 · 04](../../02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb): grouping relations, state formula, and boundary tests |
| Representation mechanism | Whether attention-head sharing, the latent/positional component, and the read path are correct | [ARCH-MLA](../../02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.ipynb): configuration, state byte count, and representation invariants |
| Architecture comparison | Whether state compression preserves quality and changes capacity and cost in the target path | [Part 02 · 71](../../02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.ipynb): baseline, candidate, evidence level, and decision |

Real execution measurements must also fix the model revision, data type, context length, batch, and execution backend. The KV lifecycle, TTFT, TPOT, and throughput are verified further in [Inference Optimization](../inference_optimization/intro.md), while state, bandwidth, and implementation overhead are attributed in [Performance Optimization](../performance_optimization/intro.md).

## Related Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): the baseline of multi-head attention.
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150): the original motivation for MQA.
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245): the sharing granularity and training entry point of GQA.
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434): a representative architecture case of MLA.
- [Part 02 · 44 Local, Sliding-Window, and Sparse Attention](../../02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb): continue to learn “which historical tokens are accessible”.
- [Part 02 · 45 Linear Attention and Recurrent State](../../02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb): continue to learn “how to recur when the full history is not stored”.
