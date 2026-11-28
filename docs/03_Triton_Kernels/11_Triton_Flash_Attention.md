# 11. Triton Flash Attention | 批量与多头前向内核

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `FlashAttention`, `online Softmax` | **Audience:** learners who understand matrix multiplication and Softmax

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/11_Triton_Flash_Attention.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A query row must see every key before normalization can complete, but we do not want to write the entire attention score matrix to GPU memory first. Reading only one K/V block at a time, how do we keep the contributions already computed? When a later block produces a larger score, why must the old contributions be adjusted as well?

Online Softmax connects multiple K/V blocks through the per-row maximum, denominator, and weighted sum. Starting from the range owned by one Q block, this section explains how these states are merged, and how the causal condition and the sequence tail together restrict the valid positions.


<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.

## Prerequisite Reading

First understand normalization along a row, then review why the full attention matrix can be left unsaved.

- [07 Fused Softmax](./07_Triton_Fused_Softmax.md): row maximum, exponential sum, and padded positions.
- [Part 02 · 20 FlashAttention simulation](../02_PyTorch_Algorithms/20_FlashAttention_Sim.md): blockwise computation and merging of the online state.

## Step 1: How one Q block walks through all K/V blocks

The query Q has shape $(B,H,S_q,D)$, and the key K and value V have shape $(B,H,S_k,D)$. B is the batch size, H is the number of attention heads, $S_q,S_k$ are the sequence lengths of the query and the keys, and D is the feature dimension per head. Each head computes independently: the dot product of Q and K determines the query's score for each position, and the normalized weights then produce a weighted sum of V. The transpose and Softmax here both happen inside the same batch and the same head; Softmax normalizes along the key positions. The scale factor uses the real D, avoiding the dot-product magnitude growing with the dimension. The zero columns padded in during blocking do not add real dimensions, so the padded width cannot replace D.

$$
O=\operatorname{softmax}(QK^\mathsf{T}/\sqrt{D})V.
$$

One dimension of the 2D grid selects a Q sequence block, and the other selects the batch and head. With $B=2,H=3,S_q=70$ and a Q block width of 32, the grid is $(3,6)$: Program $(2,4)$ handles query positions 64–69 of batch 1, head 1, and the remaining Q rows are only used for padding. It keeps this Q block, reads all K/V blocks of that head in turn, and writes its output only after the loop ends; different heads do not share normalization state.

![One Q block reads the K/V of the same batch and same head block by block](../public/03_Triton_Kernels/11_flashattention_q_kv_tiles.svg)

## Step 2: How to keep old contributions when a new maximum appears

For one query row, use m to store the maximum score processed so far, l to store the exponential sum relative to m, and a vector a to store the sum of weighted V under the same reference. The initial state is $m=-\infty,l=0,a=0$. The current K/V block brings a score vector s and the corresponding value vectors $v_j$; first find the new common reference, then merge the two parts. After the loop ends the output is $a/l$. Subtracting the maximum each time keeps the effective exponent no greater than 1; the historical denominator and the historical weighted sum must be multiplied by the same correction factor to preserve their ratio. Only one block's local scores and the per-row state are kept here; the full $S_q\times S_k$ score matrix is not written back to GPU memory.

$$
\begin{aligned}
m'&=\max(m,\max_j s_j),&\alpha&=e^{m-m'},&p_j&=e^{s_j-m'},\\
l'&=\alpha l+\sum_jp_j,&a'&=\alpha a+\sum_jp_jv_j.
\end{aligned}
$$

Consider an example with only two keys and a scalar V: the first block has score 0 and value 2, with state $(m,l,a)=(0,1,2)$; the second block has score $\ln2$ and value 4, the new reference becomes $\ln2$, the old state is multiplied by $1/2$, giving $l'=1.5,a'=5$ and output $10/3$. If only the denominator is corrected and the old a is not, the result is 4 instead of the correct weighted average.

![When the maximum changes, the historical denominator and weighted sum use the same correction factor](../public/03_Triton_Kernels/11_online_softmax_rescale.svg)

## Step 3: How the tail block and causal constraints exclude invalid positions

When loading out-of-range Q/K/V features, pad with zeros to avoid accessing elements that do not exist; but the scores at out-of-range key positions must be set to $-\infty$ so that their exponential weights are zero. If only K is zero-padded, the zero scores from the dot product still enter the denominator and pull down the weights of valid positions. For example, if there are only 3 real keys and the block width is 64, the other 61 positions must not participate in normalization. Causal mode further requires key position $j\le i$: query position 2 can only see keys 0, 1, and 2, and cannot read future values to change the current output. Causal self-attention here requires Q/K to have equal length; non-causal mode allows the two lengths to differ. The valid sequence is non-empty, so every real query row has at least one valid key, and no custom mask that blocks an entire row is involved.

FP16 and BF16 are both 16-bit floating-point formats, but they differ in range and precision. Using FP32 for the row state reduces reduction error; if the exponential weights are cast back to V's type before the second matrix multiplication, the weights are rounded again. Zero-padding the feature dimension does not change the real dot product, and the scale still uses the real D rather than the padded computation width.

<a id="mechanism-practice"></a>

## Step 4: Implement blocked attention and check the online state

Input checks, K/V loading, and the launch configuration are given. Complete four computations: Q addressing, valid scores, online state, and output write-back. The tests compare against PyTorch SDPA and also check head isolation, uniform weights, and that future values do not affect the historical output.

The input is a contiguous 4D FP16/BF16 tensor of the same dtype on the same device, with a head dimension of 1–128; the computation width is padded to a power of two of at least 16. Only dense forward with an equal number of heads is implemented; autograd, dropout, and GQA are not supported.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `flash_attn_fwd_kernel` Q addressing | Locate Q from the batch, head, and query row | No crossing heads; sequence and feature tails padded with zeros | Multiple batches, multiple heads, short head dimension |
| TODO 2 · `flash_attn_fwd_kernel` score masking | Scale the dot product and exclude invalid keys | Zero weight for tail and future positions | Unequal-length non-causal and causal invariants |
| TODO 3 · `flash_attn_fwd_kernel` state merging | Update the maximum, denominator, and weighted sum | Both historical sums use the same correction factor | New maximum across blocks vs. SDPA |
| TODO 4 · `flash_attn_fwd_kernel` output write-back | Normalize and write the Q rows it owns | Do not write out-of-range rows or padded features | Sequence tail block and all output attributes |


```python
import math
import torch
import triton
import triton.language as tl

```


```python
@triton.jit
def flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    seqlen_q, seqlen_k, head_dim, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, IS_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    # TODO 1: Complete Q's address and valid-element mask, then load by the mask.
    # q_ptrs = ???  # Use pid_bh, seqlen_q, offs_m, head_dim, and offs_d.
    # q_mask = ???  # Constrain both offs_m and offs_d.
    # q = ???  # Fill invalid elements with zero.
    tl.static_assert(False, "TODO 1：补全 Q 加载并移除此断言")

    acc = tl.zeros((BLOCK_M, BLOCK_DMODEL), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    num_n_blocks = tl.cdiv(seqlen_k, BLOCK_N)

    for block_n in range(0, num_n_blocks):
        current_n = block_n * BLOCK_N + offs_n
        kv_mask = (current_n[:, None] < seqlen_k) & (offs_d[None, :] < head_dim)
        k_ptrs = K_ptr + (pid_bh * seqlen_k + current_n[:, None]) * head_dim + offs_d[None, :]
        v_ptrs = V_ptr + (pid_bh * seqlen_k + current_n[:, None]) * head_dim + offs_d[None, :]
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

        # TODO 2: Compute the scaled scores and combine the key tail with the causal constraint.
        # scores = ???  # Use q, k, and sm_scale.
        # valid_keys = ???  # Constrain current_n first, then restrict key positions by IS_CAUSAL.
        # scores = ???  # Set invalid keys to negative infinity.
        tl.static_assert(False, "TODO 2：补全分数掩码并移除此断言")

        # TODO 3: Update the common maximum and merge the history and current block under the same reference.
        # m_new = ???  # Use m_i and the row maximum of the current scores.
        # p = ???  # Exponent of the current scores relative to m_new.
        # alpha = ???  # Correction factor from the historical reference m_i to m_new.
        # l_new = ???  # Row sum of the historical l_i and the current p.
        # acc = ???  # Historical acc and p-weighted v; cast to v.dtype before the matrix multiplication.
        tl.static_assert(False, "TODO 3：补全在线状态并移除此断言")
        m_i = m_new
        l_i = l_new

    # TODO 4: Normalize the accumulator, then write back along the real query rows and feature boundary.
    # out = ???  # Use acc and l_i.
    # out_ptrs = ???  # Use the output address corresponding to Q.
    # out_mask = ???  # Constrain both offs_m and offs_d.
    # tl.store(???, ???, mask=???)
    tl.static_assert(False, "TODO 4：补全输出写回并移除此断言")


def triton_flash_attention(q, k, v, *, is_causal=False):
    """Compute dense forward attention for contiguous 4D Q/K/V without modifying the inputs."""
    if not isinstance(is_causal, bool):
        raise TypeError("is_causal must be bool")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q/K/V must have shape [batch, heads, sequence, head_dim]")
    if any(size == 0 for tensor in (q, k, v) for size in tensor.shape):
        raise ValueError("Q/K/V dimensions must be nonempty")
    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("Q/K/V batch and head dimensions must match")
    if q.shape[-1] != k.shape[-1] or k.shape[-1] != v.shape[-1]:
        raise ValueError("Q/K/V head_dim must match")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError("K/V sequence lengths must match")
    if not q.is_cuda or q.device != k.device or q.device != v.device:
        raise ValueError("Q/K/V must be on the same CUDA device")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Q/K/V must share FP16 or BF16 dtype")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("Q/K/V must be contiguous")
    if q.requires_grad or k.requires_grad or v.requires_grad:
        raise ValueError("This educational kernel is forward-only and does not support autograd")

    batch, heads, seqlen_q, head_dim = q.shape
    seqlen_k = k.shape[-2]
    if not 0 < head_dim <= 128:
        raise ValueError("head_dim must be in [1, 128]")
    if is_causal and seqlen_q != seqlen_k:
        raise ValueError("Causal self-attention requires equal Q/K sequence lengths")

    block_m, block_n = 32, 64
    block_dmodel = max(16, triton.next_power_of_2(head_dim))
    output = torch.empty_like(q)
    grid = (triton.cdiv(seqlen_q, block_m), batch * heads)
    with torch.cuda.device(q.device):
        flash_attn_fwd_kernel[grid](
            q, k, v, output, seqlen_q, seqlen_k, head_dim,
            1.0 / math.sqrt(head_dim), block_m, block_n, block_dmodel, is_causal,
            num_warps=4,
        )
    return output

```

## Correctness Tests


```python
def _check_attention(q, k, v, is_causal=False):
    """Compare the reference output, tensor attributes, and input invariance."""
    originals = [tensor.clone() for tensor in (q, k, v)]
    actual = triton_flash_attention(q, k, v, is_causal=is_causal)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    tolerance = 5e-3 if q.dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert actual.shape == q.shape and actual.dtype == q.dtype and actual.device == q.device
    assert actual.is_contiguous() and torch.isfinite(actual).all()
    for original, tensor in zip(originals, (q, k, v)):
        torch.testing.assert_close(tensor, original, atol=0, rtol=0)
    return actual


def test_triton_flash_attention():
    """Check the sequence tail block, head-dimension padding, head isolation, and causal invariants."""
    if not torch.cuda.is_available():
        print("SKIPPED: Attention 数值测试需要 NVIDIA GPU。")
        return
    torch.manual_seed(42)
    cases = [((2, 3, 70, 70, 48), True), ((1, 2, 73, 73, 64), True),
             ((1, 2, 67, 81, 32), False), ((1, 1, 1, 1, 32), True),
             ((1, 2, 3, 5, 1), False), ((1, 2, 7, 7, 7), True),
             ((1, 1, 33, 65, 16), False), ((1, 1, 5, 129, 96), False),
             ((1, 1, 35, 35, 128), True)]
    dtypes = [torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)
    else:
        print("SKIPPED: 此设备未验证 BF16。")
    for dtype in dtypes:
        for (batch, heads, sq, sk, dim), causal in cases:
            q = torch.randn(batch, heads, sq, dim, device="cuda", dtype=dtype)
            k = torch.randn(batch, heads, sk, dim, device="cuda", dtype=dtype)
            _check_attention(q, k, torch.randn_like(k), causal)
        # Zero scores make the weights uniform; different batches and heads use different constant V.
        q = torch.zeros(2, 3, 5, 32, device="cuda", dtype=dtype)
        k = torch.zeros(2, 3, 65, 32, device="cuda", dtype=dtype)
        v = torch.arange(6, device="cuda", dtype=dtype).view(2, 3, 1, 1).expand_as(k).contiguous()
        actual = _check_attention(q, k, v)
        torch.testing.assert_close(actual, v[:, :, :5], atol=2e-2, rtol=2e-2)
        # The second block has larger scores, so the historical denominator and weighted sum must be rescaled together.
        q = torch.ones(1, 1, 2, 32, device="cuda", dtype=dtype)
        k = torch.ones(1, 1, 129, 32, device="cuda", dtype=dtype)
        k[:, :, :64] = -1
        v = torch.full_like(k, 4); v[:, :, :64] = 2
        _check_attention(q, k, v)
        q = torch.randn(1, 2, 70, 32, device="cuda", dtype=dtype)
        k, v = torch.randn_like(q), torch.randn_like(q)
        original = _check_attention(q, k, v, True)
        v[:, :, 35:] += 10
        changed = _check_attention(q, k, v, True)
        torch.testing.assert_close(original[:, :, :35], changed[:, :, :35], atol=0, rtol=0)
    print(f"PASSED: Attention {len(dtypes) * 13} 组数值与机制不变量核对。")


def test_attention_input_contract():
    """Reject invalid shapes, types, layouts, and autograd inputs before launch."""
    if not torch.cuda.is_available():
        print("SKIPPED: Attention 输入约束测试需要 NVIDIA GPU。")
        return
    q = torch.randn(1, 2, 3, 32, device="cuda", dtype=torch.float16)
    bad = [((q.squeeze(0), q, q), {}), ((q, q[:, :1], q), {}),
           ((q, q[..., :16].contiguous(), q), {}), ((q, q, q[:, :, :2]), {}),
           ((q.cpu(), q, q), {}), ((q, q.cpu(), q), {}), ((q, q, q.cpu()), {}),
           ((q.float(), q.float(), q.float()), {}), ((q, q.float(), q), {}),
           ((q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)), {}),
           ((q.clone().requires_grad_(), q, q), {}), ((q, q.clone().requires_grad_(), q), {}),
           ((q, q, q.clone().requires_grad_()), {}), ((q[:, :, :0], q, q), {}),
           ((q[:0], q[:0], q[:0]), {}), ((q[:, :0], q[:, :0], q[:, :0]), {}),
           ((q, q[:, :, :0], q[:, :, :0]), {}), ((q, q, q), {"is_causal": 1}),
           ((q[:, :, :2], q, q), {"is_causal": True})]
    wide = torch.empty(1, 1, 1, 129, device="cuda", dtype=q.dtype)
    bad.append(((wide, wide, wide), {}))
    for index, (args, kwargs) in enumerate(bad):
        try:
            triton_flash_attention(*args, **kwargs)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"非法输入 {index} 未被拒绝")
    print(f"PASSED: Attention {len(bad)} 组输入约束核对。")


test_triton_flash_attention()
test_attention_input_contract()

```

## Reference Code and Analysis

### Code

```python
@triton.jit
def flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    seqlen_q, seqlen_k, head_dim, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, IS_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    q_ptrs = Q_ptr + (pid_bh * seqlen_q + offs_m[:, None]) * head_dim + offs_d[None, :]
    q_mask = (offs_m[:, None] < seqlen_q) & (offs_d[None, :] < head_dim)
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_DMODEL), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    num_n_blocks = tl.cdiv(seqlen_k, BLOCK_N)

    for block_n in range(0, num_n_blocks):
        current_n = block_n * BLOCK_N + offs_n
        kv_mask = (current_n[:, None] < seqlen_k) & (offs_d[None, :] < head_dim)
        k_ptrs = K_ptr + (pid_bh * seqlen_k + current_n[:, None]) * head_dim + offs_d[None, :]
        v_ptrs = V_ptr + (pid_bh * seqlen_k + current_n[:, None]) * head_dim + offs_d[None, :]
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

        scores = tl.dot(q, tl.trans(k)) * sm_scale
        valid_keys = current_n[None, :] < seqlen_k
        if IS_CAUSAL:
            valid_keys = valid_keys & (current_n[None, :] <= offs_m[:, None])
        scores = tl.where(valid_keys, scores, float("-inf"))

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        p = tl.exp(scores - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_new = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
        l_i = l_new

    out = acc / l_i[:, None]
    out_ptrs = Out_ptr + (pid_bh * seqlen_q + offs_m[:, None]) * head_dim + offs_d[None, :]
    out_mask = (offs_m[:, None] < seqlen_q) & (offs_d[None, :] < head_dim)
    tl.store(out_ptrs, out, mask=out_mask)


def triton_flash_attention(q, k, v, *, is_causal=False):
    """Compute dense forward attention for contiguous 4D Q/K/V without modifying the inputs."""
    if not isinstance(is_causal, bool):
        raise TypeError("is_causal must be bool")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q/K/V must have shape [batch, heads, sequence, head_dim]")
    if any(size == 0 for tensor in (q, k, v) for size in tensor.shape):
        raise ValueError("Q/K/V dimensions must be nonempty")
    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("Q/K/V batch and head dimensions must match")
    if q.shape[-1] != k.shape[-1] or k.shape[-1] != v.shape[-1]:
        raise ValueError("Q/K/V head_dim must match")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError("K/V sequence lengths must match")
    if not q.is_cuda or q.device != k.device or q.device != v.device:
        raise ValueError("Q/K/V must be on the same CUDA device")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Q/K/V must share FP16 or BF16 dtype")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("Q/K/V must be contiguous")
    if q.requires_grad or k.requires_grad or v.requires_grad:
        raise ValueError("This educational kernel is forward-only and does not support autograd")

    batch, heads, seqlen_q, head_dim = q.shape
    seqlen_k = k.shape[-2]
    if not 0 < head_dim <= 128:
        raise ValueError("head_dim must be in [1, 128]")
    if is_causal and seqlen_q != seqlen_k:
        raise ValueError("Causal self-attention requires equal Q/K sequence lengths")

    block_m, block_n = 32, 64
    block_dmodel = max(16, triton.next_power_of_2(head_dim))
    output = torch.empty_like(q)
    grid = (triton.cdiv(seqlen_q, block_m), batch * heads)
    with torch.cuda.device(q.device):
        flash_attn_fwd_kernel[grid](
            q, k, v, output, seqlen_q, seqlen_k, head_dim,
            1.0 / math.sqrt(head_dim), block_m, block_n, block_dmodel, is_causal,
            num_warps=4,
        )
    return output

```

### Analysis

#### TODO 1: Locate the Q rows of one batch and one head

- `pid_bh` is flattened by `batch * heads`; the row address first skips all queries of that head, then adds the query row and feature offsets; K/V use the same head identity, but the sequence length uses `seqlen_k`.
- The rows and features of Q are masked separately. Zero padding only makes the load safe; it does not replace the later probability masking of key positions.

#### TODO 2: Let only valid keys participate in normalization

- The dot product accumulates along the feature dimension, then divides by the real `sqrt(head_dim)`; feature padding is not a new input dimension.
- The key tail and the causal condition are intersected, and invalid scores are set to negative infinity. Only zero-padding K produces zero scores but cannot remove their exponential weight.

#### TODO 3: Merge the online state under a common reference

- The new maximum considers both the history and the current block, and `p` uses the new reference; `alpha` moves the old denominator and the old weighted sum to the new reference together.
- `acc` merges the unnormalized weighted V; blocks cannot be Softmaxed first and then averaged. The cross-block new-maximum case exposes the error of forgetting the correction factor.

#### TODO 4: Normalize the output after the loop ends

- `acc / l_i` is computed only after all K/V blocks are processed, when the denominator contains every valid key; output rows correspond one-to-one with Q.
- The write-back masks both the sequence tail block and padded features. The tests check values, finiteness, shape, dtype, device, and input invariance, not just that the program finished running.

## Related Reading

Compare the online state computation with the official implementation, then study how K/V paging changes addressing.

- [Triton official: fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html): compare further with the blockwise implementation of FlashAttention-2; the official example's backward and hardware optimization go beyond the scope of this page's forward exercise.
- [13 PagedAttention](./13_Triton_PagedAttention.md): access physical KV pages through a logical block table.
