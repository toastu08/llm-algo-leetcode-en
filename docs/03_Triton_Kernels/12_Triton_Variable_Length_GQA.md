# 12. Triton Variable Length GQA | Triton 变长解码与分组查询注意力

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `variable-length sequence`, `GQA/MQA` | **Audience:** learners who understand attention and tensor indexing

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/12_Triton_Variable_Length_GQA.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

In the same batch, some requests have accumulated only 3 historical positions while others already have 7; the model may also let several query heads share one KV head. How can each query head read the correct K/V without letting padded positions dilute the weights of the real context?

Starting from one new query per request, this section implements grouped-query attention (GQA) decoding under a contiguous KV layout. Head sharing and the valid length are two independent conditions: the former decides which K/V copy to read, and the latter decides which positions enter normalization; the output still keeps one vector for each query head.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.

## Prerequisite Reading

First distinguish the numbers of query heads and KV heads, then review normalization and boundary masking.

- [Part 02 · 04 MHA and GQA](../02_PyTorch_Algorithms/04_Attention_MHA_GQA.md): sharing KV heads is not the same as merging query heads.
- [11 Blockwise attention forward](./11_Triton_Flash_Attention.md): the relationship between scores, weights, and the weighted output.

## Step 1: Why there are still multiple outputs after sharing KV heads

During decoding, each request has only one new query. Q has shape $(B,H_q,D)$, and K/V has shape $(B,H_{kv},T_{max},D)$; B is the number of requests, $H_q,H_{kv}$ are the numbers of query heads and KV heads, D is the feature dimension per head, and $T_{max}$ is the maximum context length reserved by the cache tensor. The real length of each request is given by L, and the current query computes attention over these L given positions.

Let the number of query heads per group be $G=H_q/H_{kv}$, requiring G to be a positive integer. Zero-based query head h corresponds to KV head $g=\lfloor h/G\rfloor$. For example, with $H_q=4,H_{kv}=2$, heads 0 and 1 read KV head 0, and heads 2 and 3 read KV head 1; queries in the same group can still differ, so their weights and outputs can differ too. Multi-head attention (MHA) corresponds to G=1, MQA with a single KV head corresponds to $H_{kv}=1$, and GQA lies between the two. What sharing reduces is the number of stored K/V heads, not the number of output heads; this educational kernel, launched separately per query head, also does not automatically merge all queries of a group into one K/V load. Sharing the same cache logically and reducing actual data reads in the implementation are two different things.

![Four query heads read two KV heads in groups and output independently](../public/03_Triton_Kernels/12_gqa_head_groups.svg)

## Step 2: How the same cache capacity holds different valid lengths

Each Program handles one query head h of one request b: first select the KV head g, then use only positions $0\le t<L_b$. For valid positions, the score, weight, and output are

$$
s_t=\frac{\sum_{d=0}^{D-1}Q_{b,h,d}K_{b,g,t,d}}{\sqrt D},\qquad
w_t=\frac{e^{s_t-m}}{\sum_{u=0}^{L_b-1}e^{s_u-m}},\qquad
O_{b,h,d}=\sum_{t=0}^{L_b-1}w_tV_{b,g,t,d},
$$

where m is the maximum valid score in this row. With T_max=7, request 0 with L=3 only allows positions 0–2 into the denominator, while request 1 with L=7 uses all positions; the two have the same tensor capacity but different normalization ranges. Zero-filling the padded K at load time is not enough: a zero dot product becomes $e^0$ and still increases the denominator. Therefore, before computing the maximum and the exponential sum, set invalid scores to negative infinity so that their weights are zero.

![Different normalization ranges for three and seven valid positions in the same seven-slot cache](../public/03_Triton_Kernels/12_gqa_valid_lengths.svg)

## Step 3: How head numbering and request length jointly constrain the reduction

Flatten the query heads of the B requests in order; Program ID p corresponds to $b=\lfloor p/H_q\rfloor$ and $h=p\bmod H_q$. For example, with $H_q=4,H_{kv}=2$, Program 5 corresponds to request 1, query head 1, and KV head 0; the head start of K must use the cache region of request 1 and cannot be located by the KV head number alone. Writing the group division as a modulo by mistake would map query head 1 to KV head 1; with only one head the two numberings may coincide, so this difference would not be visible.

Decoding that loads a whole segment hands the current context to a single Program, unlike keeping the online state across K/V blocks. Both computation axes can be padded to a power of two: zero-padding the feature axis does not change the dot product, while the position axis must mask both the load and the scores. The input uses FP32, and the exponent is taken after subtracting the maximum; even if all valid scores are negative, the zero scores of padded positions cannot replace the masked value. Head mapping does not decide the physical storage layout of the cache. Contiguously padded K/V keeps one capacity segment per request and head, and the position axis is normalized only within the real context; if the actual input has a stride, addressing must follow that layout and cannot assume contiguity from the shape alone.

<a id="mechanism-practice"></a>

## Step 4: Implement head mapping, length masking, and the weighted output

The skeleton provides input checks, contiguization, and the launch configuration. Complete three kernel mechanism points and use PyTorch SDPA with the KV heads expanded per request as the reference; additionally check that changing the padded cache does not affect the output and that shared heads do not cause output heads to be merged.

This exercise uses CUDA FP32, with a capacity of 1–128 and a head dimension of 1–64; K/V is already given in context order, with no new keys/values appended and no paging introduced. Non-contiguous inputs are explicitly made contiguous, and the lengths are an integer vector on the same device; empty dimensions, out-of-range lengths, and autograd inputs are rejected before launch.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `variable_gqa_kernel` head mapping | Map query heads in groups to KV heads | Use integer division and do not mix requests | MHA/GQA/MQA and different KV constants |
| TODO 2 · `variable_gqa_kernel` valid weights | Mask invalid scores first, then take the stable exponent | Padding does not enter the denominator, and weights sum to one | Variable length, all-negative scores, and padding perturbation |
| TODO 3 · `variable_gqa_kernel` weighted reduction | Merge V along the position dimension | Independent output for each query head | SDPA, single position, and non-contiguous input |


```python
import math
import torch
import triton
import triton.language as tl

```


```python
@triton.jit
def variable_gqa_kernel(
    Q, K, V, LENGTHS, O,
    H_Q: tl.constexpr, H_KV: tl.constexpr, MAX_T: tl.constexpr, D: tl.constexpr,
    GROUP_SIZE: tl.constexpr, SM_SCALE: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
): 
    pid = tl.program_id(0)
    batch = pid // H_Q
    q_head = pid % H_Q
    # TODO 1: Query heads in the same group read the same KV head.
    # kv_head = ???  # Use q_head and GROUP_SIZE.
    tl.static_assert(False, "TODO 1：补全 kv_head 并移除此断言")
    valid_length = tl.load(LENGTHS + batch)
    positions = tl.arange(0, BLOCK_T)
    dims = tl.arange(0, BLOCK_D)
    q = tl.load(Q + (batch * H_Q + q_head) * D + dims, mask=dims < D, other=0).to(tl.float32)
    k_offsets = ((batch * H_KV + kv_head) * MAX_T + positions[:, None]) * D + dims[None, :]
    k_mask = (positions[:, None] < valid_length) & (dims[None, :] < D)
    k = tl.load(K + k_offsets, mask=k_mask, other=0).to(tl.float32)
    scores = tl.sum(k * q[None, :], axis=1) * SM_SCALE
    # TODO 2: Masking precedes the maximum and exponential-sum reductions.
    # scores = ???  # Use positions and valid_length to exclude padded positions.
    # weights = ???  # Use the masked scores; subtract the row maximum before taking the exponent.
    tl.static_assert(False, "TODO 2：补全 scores、weights 并移除此断言")
    weights = weights / tl.sum(weights, axis=0)
    v_offsets = ((batch * H_KV + kv_head) * MAX_T + positions[:, None]) * D + dims[None, :]
    v = tl.load(V + v_offsets, mask=k_mask, other=0).to(tl.float32)
    # TODO 3: Reduce only along the position axis and keep the feature axis.
    # output = ???  # Use weights and v, summing along the position axis.
    tl.static_assert(False, "TODO 3：补全 output 并移除此断言")
    tl.store(O + (batch * H_Q + q_head) * D + dims, output, mask=dims < D)


def triton_variable_gqa(q, k, v, context_lens):
    """Compute variable-length decoding GQA under a contiguous KV layout."""
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError('q 必须为 [B,Hq,D]，k/v 必须为形状相同的 [B,Hkv,T,D]')
    if any(size == 0 for tensor in (q, k, v) for size in tensor.shape):
        raise ValueError("输入维度必须非空")
    if any(tensor.requires_grad for tensor in (q, k, v)):
        raise ValueError("本接口仅支持前向计算")
    batch, q_heads, dim = q.shape
    kv_batch, kv_heads, max_t, kv_dim = k.shape
    if batch != kv_batch or dim != kv_dim or kv_heads < 1 or q_heads % kv_heads:
        raise ValueError('batch/head_dim 必须匹配，且 Hq 必须能被 Hkv 整除')
    if not (q.is_cuda and k.is_cuda and v.is_cuda and context_lens.is_cuda):
        raise ValueError('所有输入必须位于 CUDA 设备')
    if not (q.device == k.device == v.device == context_lens.device):
        raise ValueError('所有输入必须位于同一 CUDA 设备')
    if not (q.dtype == k.dtype == v.dtype == torch.float32):
        raise TypeError('本练习仅支持 float32 输入')
    if context_lens.shape != (batch,) or context_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError('context_lens 必须是长度为 batch 的整数张量')
    if max_t < 1 or dim < 1 or dim > 64 or max_t > 128:
        raise ValueError('本练习要求 1 <= max_t <= 128 且 1 <= head_dim <= 64')
    if torch.any((context_lens < 1) | (context_lens > max_t)).item():
        raise ValueError('每个 context_len 必须位于 [1, max_t]')
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    lengths = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    out = torch.empty_like(q)
    block_t = triton.next_power_of_2(max_t)
    block_d = triton.next_power_of_2(dim)
    with torch.cuda.device(q.device):
        variable_gqa_kernel[(batch * q_heads,)](
            q, k, v, lengths, out, q_heads, kv_heads, max_t, dim, q_heads // kv_heads, 1.0 / math.sqrt(dim),
            block_t, block_d, num_warps=4,
        )
    return out

```

## Correctness Tests


```python
def reference_variable_gqa(q, k, v, context_lens):
    """Use PyTorch SDPA to check the GQA output of contiguous KV request by request."""
    batch_size, q_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    group_size = q_heads // kv_heads
    outputs = []
    for batch in range(batch_size):
        length = int(context_lens[batch].item())
        expanded_k = k[batch, :, :length].repeat_interleave(group_size, dim=0)
        expanded_v = v[batch, :, :length].repeat_interleave(group_size, dim=0)
        out = torch.nn.functional.scaled_dot_product_attention(
            q[batch].unsqueeze(1), expanded_k, expanded_v, dropout_p=0.0,
        ).squeeze(1)
        outputs.append(out)
    return torch.stack(outputs)


def _check_gqa(q, k, v, lengths):
    """Compare the per-request reference, output attributes, and invariance of all inputs."""
    originals = [x.clone() for x in (q, k, v, lengths)]
    actual = triton_variable_gqa(q, k, v, lengths)
    expected = reference_variable_gqa(q, k, v, lengths)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert actual.shape == q.shape and actual.dtype == q.dtype and actual.device == q.device
    assert torch.isfinite(actual).all() and actual.is_contiguous()
    for x, original in zip((q, k, v, lengths), originals):
        torch.testing.assert_close(x, original, atol=0, rtol=0)
    return actual


def test_variable_length_gqa():
    """Check the three head relationships, length tails, numerical stability, and non-contiguous views."""
    if not torch.cuda.is_available():
        print("SKIPPED: GQA 数值测试需要 NVIDIA GPU。")
        return
    torch.manual_seed(17)
    count = 0
    for hq, hkv in [(4, 4), (4, 2), (4, 1), (6, 2)]:
        for max_t, dim in [(1, 1), (13, 7), (128, 64)]:
            q = torch.randn(2, hq, dim, device="cuda")
            k = torch.randn(2, hkv, max_t, dim, device="cuda")
            lengths = torch.tensor([1, max_t], device="cuda", dtype=torch.int64)
            _check_gqa(q, k, torch.randn_like(k), lengths); count += 1
    q = torch.randn(2, 4, 14, device="cuda")[..., ::2]
    k = torch.randn(2, 2, 13, 14, device="cuda")[..., ::2]
    v = torch.randn_like(k)
    lengths = torch.tensor([3, 0, 7, 0], device="cuda", dtype=torch.int32)[::2]
    original = _check_gqa(q, k, v, lengths); count += 1
    for batch, length in enumerate(lengths.tolist()):
        k[batch, :, length:] = 1000
        v[batch, :, length:] = -1000
    changed = _check_gqa(q, k, v, lengths); count += 1
    torch.testing.assert_close(original, changed, atol=0, rtol=0)
    # With uniform scores, each request and KV head has a different constant; check the group mapping.
    q = torch.zeros(2, 4, 7, device="cuda")
    k = torch.zeros(2, 2, 13, 7, device="cuda")
    v = torch.arange(4, device="cuda", dtype=torch.float32).view(2, 2, 1, 1).expand_as(k).contiguous()
    actual = _check_gqa(q, k, v, lengths); count += 1
    expected = torch.arange(4, device="cuda", dtype=q.dtype).view(2, 2, 1).repeat_interleave(2, dim=1).expand_as(q)
    torch.testing.assert_close(actual, expected)
    # Large all-negative magnitudes cannot be exponentiated directly, and padded zero scores must not enter the denominator.
    q = torch.full_like(q, 20); k = torch.full_like(k, -20)
    _check_gqa(q, k, v, lengths); count += 1
    # Shared KV must not force queries in the same group to output the same values.
    q = torch.tensor([[[1.], [-1.]]], device="cuda")
    k = torch.tensor([[[[-2.], [2.]]]], device="cuda")
    v = torch.tensor([[[[0.], [10.]]]], device="cuda")
    actual = _check_gqa(q, k, v, torch.tensor([2], device="cuda", dtype=torch.int32)); count += 1
    assert actual[0, 0, 0] > actual[0, 1, 0] + 5
    print(f"PASSED: GQA {count} 组数值、布局与机制不变量核对。")


def test_gqa_input_contract():
    """Reject empty inputs, invalid groups, out-of-range lengths, and type/device mismatches."""
    if not torch.cuda.is_available():
        print("SKIPPED: GQA 输入约束测试需要 NVIDIA GPU。")
        return
    q = torch.randn(2, 4, 7, device="cuda")
    k = torch.randn(2, 2, 13, 7, device="cuda"); v = torch.randn_like(k)
    lengths = torch.tensor([3, 13], device="cuda", dtype=torch.int32)
    bad = [(q[0], k, v, lengths), (q, k[0], v, lengths), (q, k, v[..., :6], lengths),
           (q[:, :3], k, v, lengths), (q[:0], k[:0], v[:0], lengths[:0]),
           (q[:, :0], k, v, lengths), (q, k[:, :0], v[:, :0], lengths),
           (q.cpu(), k, v, lengths), (q, k.cpu(), v, lengths),
           (q, k, v.cpu(), lengths), (q, k, v, lengths.cpu()),
           (q.half(), k.half(), v.half(), lengths), (q, k, v, lengths.float()),
           (q, k, v, lengths[:1]), (q, k, v, torch.tensor([0, 13], device="cuda")),
           (q, k, v, torch.tensor([3, 14], device="cuda")),
           (q.clone().requires_grad_(), k, v, lengths), (q, k.clone().requires_grad_(), v, lengths),
           (q, k, v.clone().requires_grad_(), lengths)]
    for max_t, dim in [(129, 7), (13, 65)]:
        other_q = torch.zeros(2, 4, dim, device="cuda")
        other_k = torch.zeros(2, 2, max_t, dim, device="cuda")
        bad.append((other_q, other_k, other_k, lengths))
    for index, args in enumerate(bad):
        try:
            triton_variable_gqa(*args)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"GQA 非法输入 {index} 未被拒绝")
    print(f"PASSED: GQA {len(bad)} 组输入约束核对。")


test_variable_length_gqa()
test_gqa_input_contract()

```

## Reference Code and Analysis

### Code


```python
@triton.jit
def variable_gqa_kernel(
    Q, K, V, LENGTHS, O,
    H_Q: tl.constexpr, H_KV: tl.constexpr, MAX_T: tl.constexpr, D: tl.constexpr,
    GROUP_SIZE: tl.constexpr, SM_SCALE: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
): 
    pid = tl.program_id(0)
    batch = pid // H_Q
    q_head = pid % H_Q
    # TODO 1: Query heads in the same group read the same KV head.
    kv_head = q_head // GROUP_SIZE
    valid_length = tl.load(LENGTHS + batch)
    positions = tl.arange(0, BLOCK_T)
    dims = tl.arange(0, BLOCK_D)
    q = tl.load(Q + (batch * H_Q + q_head) * D + dims, mask=dims < D, other=0).to(tl.float32)
    k_offsets = ((batch * H_KV + kv_head) * MAX_T + positions[:, None]) * D + dims[None, :]
    k_mask = (positions[:, None] < valid_length) & (dims[None, :] < D)
    k = tl.load(K + k_offsets, mask=k_mask, other=0).to(tl.float32)
    scores = tl.sum(k * q[None, :], axis=1) * SM_SCALE
    # TODO 2: Masking precedes the maximum and exponential-sum reductions.
    scores = tl.where(positions < valid_length, scores, -float('inf'))
    scores = scores - tl.max(scores, axis=0)
    weights = tl.exp(scores)
    weights = weights / tl.sum(weights, axis=0)
    v_offsets = ((batch * H_KV + kv_head) * MAX_T + positions[:, None]) * D + dims[None, :]
    v = tl.load(V + v_offsets, mask=k_mask, other=0).to(tl.float32)
    # TODO 3: Reduce only along the position axis and keep the feature axis.
    output = tl.sum(weights[:, None] * v, axis=0)
    tl.store(O + (batch * H_Q + q_head) * D + dims, output, mask=dims < D)


def triton_variable_gqa(q, k, v, context_lens):
    """Compute variable-length decoding GQA under a contiguous KV layout."""
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError('q 必须为 [B,Hq,D]，k/v 必须为形状相同的 [B,Hkv,T,D]')
    if any(size == 0 for tensor in (q, k, v) for size in tensor.shape):
        raise ValueError("输入维度必须非空")
    if any(tensor.requires_grad for tensor in (q, k, v)):
        raise ValueError("本接口仅支持前向计算")
    batch, q_heads, dim = q.shape
    kv_batch, kv_heads, max_t, kv_dim = k.shape
    if batch != kv_batch or dim != kv_dim or kv_heads < 1 or q_heads % kv_heads:
        raise ValueError('batch/head_dim 必须匹配，且 Hq 必须能被 Hkv 整除')
    if not (q.is_cuda and k.is_cuda and v.is_cuda and context_lens.is_cuda):
        raise ValueError('所有输入必须位于 CUDA 设备')
    if not (q.device == k.device == v.device == context_lens.device):
        raise ValueError('所有输入必须位于同一 CUDA 设备')
    if not (q.dtype == k.dtype == v.dtype == torch.float32):
        raise TypeError('本练习仅支持 float32 输入')
    if context_lens.shape != (batch,) or context_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError('context_lens 必须是长度为 batch 的整数张量')
    if max_t < 1 or dim < 1 or dim > 64 or max_t > 128:
        raise ValueError('本练习要求 1 <= max_t <= 128 且 1 <= head_dim <= 64')
    if torch.any((context_lens < 1) | (context_lens > max_t)).item():
        raise ValueError('每个 context_len 必须位于 [1, max_t]')
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    lengths = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    out = torch.empty_like(q)
    block_t = triton.next_power_of_2(max_t)
    block_d = triton.next_power_of_2(dim)
    with torch.cuda.device(q.device):
        variable_gqa_kernel[(batch * q_heads,)](
            q, k, v, lengths, out, q_heads, kv_heads, max_t, dim, q_heads // kv_heads, 1.0 / math.sqrt(dim),
            block_t, block_d, num_warps=4,
        )
    return out

```

### Analysis

#### TODO 1: Map query heads to groups by integer division

- `q_head // GROUP_SIZE` selects the same KV head for each consecutive group of G query heads; MHA has a group size of 1, and the KV head number in MQA is always 0.
- The KV offset also includes the request number and the reserved length, so KV heads with the same number in different requests must not be mixed. The constant-KV test independently checks this mapping.

#### TODO 2: Exclude padded scores first, then normalize

- The score mask uses the current request's `valid_length`, not the maximum length in the batch. Invalid scores are negative infinity, their exponent is zero, and they do not enter the denominator.
- Subtract the row maximum, take the exponent, and finally divide by the exponential sum. All-negative scores and padded-value perturbations check stability and masking, rather than testing only normal random inputs.

#### TODO 3: The position reduction keeps query heads and features

- Multiply the V at each position by that query head's weight, then sum along the position axis; the result is a D-dimensional vector written back separately for each query head.
- Expanding KV heads in the reference path only re-checks the values; it is not how the candidate kernel is implemented. The cost of making an input view contiguous also cannot be counted as a benefit of head sharing.

## Related Reading

Head sharing and the storage layout can be understood separately; next, keep tracing cache addresses and precision.

- [13 PagedAttention](./13_Triton_PagedAttention.md): change contiguous KV into table lookups from logical blocks to physical pages.
- [16 KV Cache quantized decode](./16_Triton_KV_Cache_Quantized_Decode.md): after reading the cache, how scaling and dequantization affect the attention result.
