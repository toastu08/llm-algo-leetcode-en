# 05 RoPE and Long-Context Positioning

## Learning Questions

Content scores computed only from queries and keys do not directly encode token indices and distances. A position mechanism lets order participate in the computation; beyond the training length, it is also necessary to check how the model handles position relations it has rarely seen. Rotary position embedding (RoPE), position vectors, and relative position bias take different approaches, and their conditions for length extension also differ.

## Core Mechanism

### How order information enters the attention scores

Absolute position can add a position vector to the input, while relative position bias adjusts the attention scores directly by distance. RoPE rotates the features of queries (Q) and keys (K), so that the position term introduced by the rotation is determined by relative distance. Changing the position or frequency mapping can adjust the angular change at long distances, but it may also change the position relations formed during training, so quality must be re-verified.

![RoPE length extension: training range, frequency scaling, and extrapolation evidence](../../docs/public/topic_discussion/llm_architecture_evolution/rope_extension_paths.svg)

### Rotation frequency and distance jointly determine the angle

RoPE divides the features into two-dimensional rotation subspaces according to the pairing rule specified by the implementation; a pair is not necessarily two adjacent dimensions in storage. Let the rotation frequency of the $i$-th feature pair be $\theta_i$; position $p$ then corresponds to the angle $p\theta_i$. For example, for a query at position 2 and a key at position 5, the relative angle introduced by the rotation corresponds to $3\theta_i$; when all absolute positions are shifted, this position difference does not change.

At the same distance, the angle in a low-frequency subspace changes more slowly, while a high-frequency subspace changes faster. Scaling positions or adjusting frequencies changes the way different distances are resolved, but whether a given set of frequencies preserves the information the task requires still has to be observed through quality on a length ladder.

Length extension cannot be judged by comparing only the maximum length in the configuration. At minimum, distinguish three ranges — within the training length, just beyond the training length, and the target maximum length — and fix the same text, tokenizer, and access pattern; otherwise changes in the position mechanism, sparse attention, and KV capacity are mixed into the same result.

| Path | What it changes | Main benefit | Main risk |
|:---|:---|:---|:---|
| Absolute position encoding | The input position vector | Intuitive to implement | A fixed table extrapolates poorly |
| Relative position bias | The attention scores | Expresses distance directly | Many forms and implementation paths |
| RoPE | The rotation angle of each Q/K dimension | Tightly integrated with the attention computation | Frequency behavior changes beyond the training length |
| Interpolation / scaling | The position or frequency mapping | Expands the usable context | Short-range resolution and long-range quality must be re-verified |

## Selection Conditions and Verification Evidence

A long-context judgment requires at least a length ladder, markers for inside and outside the training length, retrieval or reasoning quality, prefill cost, and KV/state capacity. Verifying only that the model “can accept” a long input does not prove that it can still use distant information reliably.

First verify the rotation and frequency dimensions in [Part 02 · 03 RoPE](../../02_PyTorch_Algorithms/03_RoPE_Tutorial.ipynb), then isolate the access-range variable with [Part 02 · 44 Local and Sparse Attention](../../02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb). [Part 02 · 78 Attention Access Patterns](../../02_PyTorch_Algorithms/78_Attention_Access_Pattern_Benchmark.ipynb) compares access ranges, and [Part 02 · 77 Long-Sequence Memory Architectures](../../02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb) compares memory interfaces; a real conclusion about length extension also requires fixing the model's position settings and quality evaluation.

## Related Reading

- [RoFormer](https://arxiv.org/abs/2104.09864)
- [ALiBi](https://arxiv.org/abs/2108.12409)
- [LongRoPE](https://arxiv.org/abs/2402.13753)
