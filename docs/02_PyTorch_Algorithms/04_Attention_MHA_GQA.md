# 04. Attention MHA GQA | 多头注意力

**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `basic implementation`, `Attention`, `MHA/GQA` | **Audience:** learners who have mastered tensor operations

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Attention is the core sublayer in a Transformer decoder block that writes context information into the current representation. The input main state forms Q, K, and V: Q is used to query relevant positions, K is used to match positions, and V provides the content to be aggregated. The multi-head mechanism lets the model read context from different representation subspaces, and the differences among multi-head attention (MHA), grouped-query attention (GQA), and multi-query attention (MQA) are essentially about how query heads and KV heads are organized and shared.

This structure presents different problems in different scenarios: during training it must handle the intermediate state that backpropagation depends on; at runtime it must pay attention to computation, memory access, and state retention; and during model design it must weigh the organization of attention heads, representational capacity, and resource cost. This section establishes a common vocabulary for Q/K/V, MHA/GQA/MQA, and KV state, and later topics on architecture, operators, training, inference, and systems will all reuse these concepts.

**Keywords:** `Attention`, `GQA`, `KV Cache`

---
<a id="runtime-environment"></a>

## Runtime Environment

The basic exercises use [BASE-CPU](../guide.md#base-cpu) and do not require a GPU.

## Prerequisite Reading

First be able to write basic attention and understand how RoPE acts on Q/K, then compare the impact of MHA, KV Cache, and GQA on historical state and read cost.

- [P0: 05. PyTorch Tensor Fundamentals](../00_Prerequisites/05_PyTorch_Tensor_Fundamentals.md)
- [P0: 16. Attention Mechanism Intro](../00_Prerequisites/16_Attention_Mechanism_Intro.md)
- [03. RoPE Tutorial](../02_PyTorch_Algorithms/03_RoPE_Tutorial.md)

---
## Step 1: How attention produces the current result and the historical state

In a decoder-only Transformer, attention is the sublayer that reads context in each decoder block: the main state from the previous layer enters attention via the Q/K/V representations, and positional relations are added to Q/K by the preceding [RoPE](../02_PyTorch_Algorithms/03_RoPE_Tutorial.md). On the one hand, Q, K, and V complete the relevance computation and context aggregation for the current round; on the other hand, they let K/V become the historical state that can still be read in the next round. The figure below starts from the attention sublayer in the decoder block and traces the current result and the cross-round state separately.

![Attention computation path and KV state reuse](../public/02_PyTorch_Algorithms/04_attention_heads.svg)

## Step 2: Attention head sharing choices across MHA, GQA, and MQA

Now observe Q/K/V using a unified dimensional accounting. `B` is the batch size, `S_q` is the number of current query tokens, and `S_k` is the number of readable key tokens including history. `H` is the number of query heads, `H_kv` is the number of KV heads that retain K/V, and `D` is the feature width of each attention head; GQA lets multiple query heads share fewer KV heads, while MQA keeps only one set of KV heads. GQA requires that `H` is divisible by `H_kv`, and each group of query heads reads the same set of K/V. Latent attention (MLA) further changes the cached content rather than only reducing the number of KV heads.

$$ \text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{D}}+ M\right)V $$

The formula above is computed per single query head, where $K^T$ denotes the transpose; the additive mask $M$ is zero at visible positions and negative infinity at invisible positions. Full prefill usually has `S_q=S_k`, while single-step decode with a history cache has `S_q=1`. For a single layer and a single token, the number of ordinary K/V state elements is proportional to `2 × H_kv × D`. The table below puts attention head sharing and state compression under the same comparison accounting:

| Observation target | Relationship of MHA / GQA / MQA | Representative state | Resource implication |
| --- | --- | --- | --- |
| KV representation | MHA: `H_kv=H`; GQA: `1<H_kv<H`; MQA: `H_kv=1` | `[B,H_kv,S_k,D]` | The fewer `H_kv`, the less ordinary K/V stored per token |
| Q and K/V computation | Q uses `H`; ordinary K/V use `H_kv` | Q: `[B,H,S_q,D]` | Query representation and KV storage can use different organizations |
| Attention weights | Q is compared with the currently readable K and normalized | `[B,H,S_q,S_k]` or an equivalent tiled computation | Computation and temporary state grow as the sequence lengthens |
| Context output | Weights aggregate V, then query heads are merged | `[B,S_q,H×D]` | Obtains the context representation of the current token |
| KV Cache | Historical state grows along the sequence | Ordinary K/V or latent state | The per-token state volume depends on the representation choice |

![Q, K, V tensor shape flow](../public/02_PyTorch_Algorithms/04_attention_tensor_shapes.svg)
## Step 3: What state the same attention structure leaves behind in training and inference

The structural choice of attention affects both training and inference, but the state left behind differs: training saves or recomputes intermediate results for backpropagation; inference keeps readable historical state for subsequent tokens. Only by distinguishing these two lifecycles can you judge whether a change reduces computation, reduces temporary activations, or reduces long-term KV residency.

| Mechanism level | Main impact during training | Main impact during inference | Quantity to observe |
| --- | --- | --- | --- |
| Attention computation | Q/K/V, scores, Softmax, and aggregation results can become backward dependencies | Prefill processes the entire input, and temporary computation grows with length | Computation volume, activations, temporary tensors, memory access |
| MHA / GQA / MQA | `H_kv` changes the K/V projections and the organization of intermediate tensors | `H_kv` determines the size of the ordinary KV state per token | KV head count, shapes, bytes |
| Compact historical representation | Compressed state still participates in the model's internal representation | Changes the cached content and read path per token | Compression dimension, quality, and reconstruction cost |
| Historical state management | Activation checkpointing, offload, and similar techniques handle state needed for the backward pass | Paging, reuse, eviction, and capacity governance handle the KV lifecycle | Lifecycle, peak memory, read bandwidth, hit rate |
## Step 4: Implement attention head sharing and cache appending

The problem area provides the projection layers, KV head replication, and output projection skeleton, and the mask is passed in by the caller; the CPU exercise does not include RoPE rotation. You will complete four mechanisms: multi-head rearrangement, compact KV appending, causal aggregation, and output merging; the tests cover MHA/GQA/MQA, single-step decode equivalence, causal visibility, and invalid configurations respectively.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1: Build query and KV multi-head representations<br>`GroupedQueryAttention.forward` | Build multi-head representations for queries and KVs | `xq=[B,H,S,D]`, `xk/xv=[B,H_kv,S,D]` | MHA, GQA, and MQA outputs and KV head counts are correct |
| TODO 2: Append compact historical state<br>`GroupedQueryAttention.forward` | Append unexpanded historical K/V | Append along the sequence dimension; the cache always stores `H_kv` KV heads | Prefill + single-step decode matches the full forward pass |
| TODO 3: Complete causal attention<br>`GroupedQueryAttention.forward` | Complete scaling, causal masking, Softmax, and V aggregation | The mask can be broadcast to the attention scores | Outputs are finite, and future tokens do not change the output at the current position |
| TODO 4: Merge query heads<br>`GroupedQueryAttention.forward` | Merge query heads and enter the output projection | `[B,H,S,D] → [B,S,H×D]` | Output shape aligns with the main state |

```python
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
```


```python
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Replicate the KV heads of shape [B, H_kv, S, D] n_rep times,
    producing [B, H_kv * n_rep, S, D] to match the number of Query heads.
    When n_rep == 1 (that is, MHA), return the original tensor directly.
    """
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states.unsqueeze(2).expand(-1, -1, n_rep, -1, -1)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)

class GroupedQueryAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_kv_heads: int = None):
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0:
            raise ValueError("hidden_dim 和 num_heads 必须为正整数")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim 必须能被 num_heads 整除")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        
        # GQA/MQA requires that Query heads can be evenly distributed across KV heads.
        if self.num_kv_heads <= 0 or num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) 必须能被 num_kv_heads ({self.num_kv_heads}) 整除"
            )
        
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.head_dim = hidden_dim // num_heads
        
        # Q is always projected by num_heads; K/V are projected by num_kv_heads to support MHA, GQA, and MQA.
        self.q_proj = nn.Linear(hidden_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_dim, bias=False)

    def forward(
        self, 
        x: torch.Tensor, 
        attention_mask: torch.Tensor = None, 
        kv_cache: tuple[torch.Tensor, torch.Tensor] = None
    ):
        """
        Forward pass.

        Args:
            x: Input tensor of shape [batch, seq_len, hidden_dim]
            attention_mask: Additive mask that must be broadcastable to [batch, num_heads, seq_len, total_kv_len].
                        The causal mask compares the global positions of queries and keys; visible positions are usually 0,
                        masked positions are -inf, and it is broadcast to scores.
            kv_cache: Cached (K, V) tensors of shape
                      ([batch, num_kv_heads, cached_seq_len, head_dim], ...).
    
        Returns:
            Output tensor [batch, seq_len, hidden_dim], and the updated KV Cache
        """
        batch_size, seq_len, _ = x.shape
        
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        
        # ==========================================
        # TODO 1: Reshape the projection results into the multi-head format.
        # ==========================================
        # xq = [B, H, S, D]; xk = [B, H_kv, S, D]; xv = [B, H_kv, S, D]
        # xq = ???
        # xk = ???
        # xv = ???
        raise NotImplementedError("请完成 TODO 1：xq、xk、xv")

        # ==========================================
        # TODO 2: If a history Cache is given, place it before the current K/V along the sequence dimension.
        # ==========================================
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            # Only concatenate the unexpanded KV to avoid inflating the GQA cache to the MHA size.
            # xk = ???
            # xv = ???
            raise NotImplementedError("请完成 TODO 2：追加 xk、xv")
            
        new_kv_cache = (xk, xv)
        
        # Temporarily expand KV only for the current Attention computation; do not write the expanded result back to the Cache.
        xk = repeat_kv(xk, self.num_queries_per_kv)
        xv = repeat_kv(xv, self.num_queries_per_kv)
        
        # ==========================================
        # TODO 3: Compute the scaled scores, normalize the masked scores, and aggregate V.
        # ==========================================
        # scores = [B, H, S_query, S_key]; probs are normalized along the last dimension.
        # scores = ???
        
        if attention_mask is not None:
            scores = scores + attention_mask
            
        # probs = ???
        # output = ???
        raise NotImplementedError("请完成 TODO 3：scores、probs、output")
        
        
        # ==========================================
        # TODO 4: Convert [B, H, S, D] back to [B, S, H×D], then pass it to the output projection.
        # ==========================================
        # output = ???
        raise NotImplementedError("请完成 TODO 4：合并 output")
        
        return self.o_proj(output), new_kv_cache

```

## Tests

The tests check the MHA/GQA/MQA outputs and KV head counts, the equivalence of prefill and single-step decode, causal visibility, and invalid configurations respectively.

```python
# Split the tests by mechanism to locate MHA/GQA outputs, KV cache, and parameter contract separately.
def causal_mask(seq_len: int) -> torch.Tensor:
    """Build an additive causal mask that allows seeing the current and historical positions."""
    mask = torch.zeros(1, 1, seq_len, seq_len)
    return mask.masked_fill(torch.triu(torch.ones_like(mask, dtype=torch.bool), diagonal=1), float('-inf'))

def _build_attention_fixture():
    """Build Attention test inputs and dimensions with a fixed random seed."""
    torch.manual_seed(41)
    batch_size, seq_len, hidden_dim, num_heads = 2, 16, 128, 4
    x = torch.randn(batch_size, seq_len, hidden_dim)
    return x, hidden_dim, num_heads

def test_mha_output_contract():
    """Verify the MHA output shape, finite values, and complete KV heads."""
    x, hidden_dim, num_heads = _build_attention_fixture()
    mha = GroupedQueryAttention(hidden_dim, num_heads, num_kv_heads=num_heads)
    out, cache = mha(x, attention_mask=causal_mask(x.shape[1]))
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert cache[0].shape[1] == num_heads

def test_gqa_output_contract():
    """Verify that GQA can still complete the forward pass after retaining fewer KV heads."""
    x, hidden_dim, num_heads = _build_attention_fixture()
    gqa = GroupedQueryAttention(hidden_dim, num_heads, num_kv_heads=2)
    out, cache = gqa(x, attention_mask=causal_mask(x.shape[1]))
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert cache[0].shape[1] == 2

def test_mqa_output_contract():
    """Verify that MQA stores only one KV head and that the output still meets the model contract."""
    x, hidden_dim, num_heads = _build_attention_fixture()
    mqa = GroupedQueryAttention(hidden_dim, num_heads, num_kv_heads=1)
    out, cache = mqa(x, attention_mask=causal_mask(x.shape[1]))
    assert out.shape == x.shape
    assert cache[0].shape[1] == 1

def test_kv_cache_decode_equivalence():
    """Verify that Cache Decode after Prefill matches the last token of the full forward pass."""
    x, hidden_dim, num_heads = _build_attention_fixture()
    prefill_len = 5
    mha = GroupedQueryAttention(hidden_dim, num_heads, num_kv_heads=num_heads)
    x_prefill = x[:, :prefill_len]
    full_out, _ = mha(x_prefill, attention_mask=causal_mask(prefill_len))
    _, cache = mha(x_prefill[:, :-1], attention_mask=causal_mask(prefill_len - 1))
    decode_out, new_cache = mha(x_prefill[:, -1:], attention_mask=torch.zeros(1, 1, 1, prefill_len), kv_cache=cache)
    assert new_cache[0].shape == (x.shape[0], num_heads, prefill_len, hidden_dim // num_heads)
    assert torch.allclose(full_out[:, -1:], decode_out, atol=1e-5, rtol=1e-4)

def test_causal_mask_blocks_future():
    """Verify that changing future inputs does not change the causal Attention output of the first token."""
    x, hidden_dim, num_heads = _build_attention_fixture()
    mha = GroupedQueryAttention(hidden_dim, num_heads)
    changed_future = x.clone()
    changed_future[:, 1:] += 1000.0
    mask = causal_mask(x.shape[1])
    original, _ = mha(x, attention_mask=mask)
    changed, _ = mha(changed_future, attention_mask=mask)
    assert torch.allclose(original[:, :1], changed[:, :1], atol=1e-5, rtol=1e-4)

def test_attention_config_contract():
    """Verify that invalid combinations of hidden/head/KV head are rejected."""
    for bad_args in [(130, 4, 2), (128, 3, 1), (128, 4, 3)]:
        try:
            GroupedQueryAttention(*bad_args)
        except ValueError:
            continue
        raise AssertionError(f"非法配置未被拒绝: {bad_args}")

def test_attention_mechanisms():
    """Aggregate the MHA, GQA, MQA, causal visibility, Cache Decode, and parameter contract tests."""
    try:
        test_mha_output_contract()
        test_gqa_output_contract()
        test_mqa_output_contract()
        test_kv_cache_decode_equivalence()
        test_causal_mask_blocks_future()
        test_attention_config_contract()
        print("✅ Attention 机制测试通过：MHA/GQA/MQA、因果 mask、KV Cache 与参数契约均符合预期。")
    except NotImplementedError:
        print("请先完成 TODO 部分的代码！")
        raise
    except Exception as error:
        print(f"❌ Attention 测试失败: {type(error).__name__}: {error}")
        raise


test_attention_mechanisms()

```

🛑 **STOP HERE** 🛑

Please finish the problem area and pass the tests before continuing to the reference code and explanation.
## Reference Code and Explanation

### Code

```python
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Replicate the KV heads of shape [B, H_kv, S, D] n_rep times,
    producing [B, H_kv * n_rep, S, D] to match the number of Query heads.
    When n_rep == 1 (that is, MHA), return the original tensor directly.
    """
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states.unsqueeze(2).expand(-1, -1, n_rep, -1, -1)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)

class GroupedQueryAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_kv_heads: int = None):
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0:
            raise ValueError("hidden_dim 和 num_heads 必须为正整数")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim 必须能被 num_heads 整除")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads

        # GQA/MQA requires that Query heads can be evenly distributed across KV heads.
        if self.num_kv_heads <= 0 or num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) 必须能被 num_kv_heads ({self.num_kv_heads}) 整除"
            )
        
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.head_dim = hidden_dim // num_heads
        
        self.q_proj = nn.Linear(hidden_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_dim, bias=False)

    def forward(
        self, 
        x: torch.Tensor, 
        attention_mask: torch.Tensor = None, 
        kv_cache: tuple[torch.Tensor, torch.Tensor] = None
    ):
        """
        Forward pass.

        Args:
            x: Input tensor of shape [batch, seq_len, hidden_dim]
            attention_mask: Additive mask that must be broadcastable to [batch, num_heads, seq_len, total_kv_len].
                        The causal mask compares the global positions of queries and keys; visible positions are usually 0,
                        masked positions are -inf, and it is broadcast to scores.
            kv_cache: Cached (K, V) tensors of shape
                      ([batch, num_kv_heads, cached_seq_len, head_dim], ...).
    
        Returns:
            Output tensor [batch, seq_len, hidden_dim], and the updated KV Cache
        """
        batch_size, seq_len, _ = x.shape
        
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        
        # TODO 1: Split the projections into Query heads and KV heads separately.
        xq = xq.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        xk = xk.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        xv = xv.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # First concatenate the historical cache with the current step, then decide whether the KV heads need to be expanded.
        # Only cache the unexpanded KV to preserve the memory advantage of GQA.
        # TODO 2: Concatenate the unexpanded historical Cache along the seq_len dimension.
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            xk = torch.cat([k_cache, xk], dim=2)
            xv = torch.cat([v_cache, xv], dim=2)
            
        new_kv_cache = (xk, xv)
        
        xk = repeat_kv(xk, self.num_queries_per_kv)
        xv = repeat_kv(xv, self.num_queries_per_kv)
        
        # TODO 3: Compute Scaled Dot-Product Attention, masking, and Value aggregation.
        scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)
        
        if attention_mask is not None:
            scores = scores + attention_mask
            
        probs = F.softmax(scores, dim=-1)
        output = torch.matmul(probs, xv)
        
        # TODO 4: Restore the shape [B, S, H*D].
        #output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        
        return self.o_proj(output), new_kv_cache

```

### Explanation

#### TODO 1: Build multi-head representations for queries and KVs

- Queries use `H` attention heads, and K/V use `H_kv` KV heads. The two kinds of projections must be rearranged into `[B,H,S,D]` and `[B,H_kv,S,D]` respectively.
- All three configurations, MHA, GQA, and MQA, check the output shape and the number of KV heads.

#### TODO 2: Append the unexpanded historical K/V

- Historical state is appended along the sequence dimension, and query sharing is expanded only during the current attention computation. The cache always retains `H_kv` KV heads and must not be replicated to the number of query heads in advance.
- After prefill, single-step decoding aligns with the last-token result of the full forward pass.

#### TODO 3: Complete causal attention

- After scaling and the causal constraint, the relevance scores are normalized along the key sequence dimension and aggregate V. The current position cannot read future tokens, and the output must remain finite.
- When future tokens change, the output at the current position remains unchanged.

#### TODO 4: Merge query heads

- The context results of the individual query heads are merged and then enter the output mapping. The interface must restore `[B,H,S,D]` to `[B,S,H×D]`.
- The tests check the final output shape and the finiteness of the values.
---
## Related Reading

From the original attention paper, this section can return to a real model implementation and then continue into decoding, KV Cache management, and inference performance analysis.

- [Attention Is All You Need original paper](https://arxiv.org/abs/1706.03762)
- [LLaMA model implementation in Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)
- [21. Decoding Strategies](../02_PyTorch_Algorithms/21_Decoding_Strategies.md)
- [22. vLLM and PagedAttention](../02_PyTorch_Algorithms/22_vLLM_PagedAttention.md)
- [P1: Profiling and Bottleneck Analysis](../01_Hardware_Math_and_Systems/13_Profiling_and_Bottleneck_Analysis.md)
---