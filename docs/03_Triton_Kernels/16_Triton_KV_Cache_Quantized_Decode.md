# 16. Triton KV Cache Quantized Decode | Triton KV Cache 量化解码

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `KV Cache`, `INT8` | **Audience:** learners who understand attention and symmetric quantization

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/16_Triton_KV_Cache_Quantized_Decode.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Changing each cache element from four bytes to one byte does not necessarily mean the cache shrinks by four times: the scale must also be stored, and reading it back can only approximately restore the value. How does quantization change K/V, and which two kinds of error affect the attention output?

The K or V vector of each token and each head stores an INT8 code and an FP32 scale separately, which are restored to floating point on read. This section connects encoding, scales, and the attention data path, and explains how representation error propagates and how scale overhead affects the real storage ratio.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.

## Prerequisite Reading

First understand the quantization granularity of the cache, then review how the effective length constrains decode normalization.

- [Part02·54 KV Cache Quantization Strategies](../02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.md): scale granularity and the impact of K and V errors.
- [12 Variable-Length GQA Decode](./12_Triton_Variable_Length_GQA.md): valid positions and reductions in a contiguous cache; the head counts here correspond one-to-one, and GQA is not included.

## Step 1: How one cache vector is stored as a code and a scale

The query Q has shape $(B,H,D)$, and the contiguous K/V cache has shape $(B,H,T,D)$; B is the number of requests, H is the number of heads, T is the number of reserved positions, and D is the feature width of each head. For a vector x at a fixed request, head, and position, take the maximum absolute value along the D dimension to generate the scale and integer code:

$$
s=\max\left(\frac{\max_d|x_d|}{127},10^{-8}\right),\qquad
z_d=\operatorname{clip}\left(\operatorname{round}_{away}(x_d/s),-127,127\right),\qquad
\widehat x_d=z_ds.
$$

The scale lower bound ensures that a zero vector does not divide by zero; the code is signed INT8 and does not use -128. Rounding uses the nearest integer with half values away from zero, for example 0.5 becomes 1 and -0.5 becomes -1; truncation or the default round-half-to-even cannot be substituted for it. K and V are quantized separately, and each vector stores one scale, not shared across heads or positions. For example, x=[127,-127,0.5,-0.5] gives s=1 and z=[127,-127,1,-1], and both half values change on reconstruction. Therefore a correct code does not mean lossless restoration; it defines the K/V that subsequent decoding actually sees.

![Each KV vector generates an integer code and a scale separately and is reconstructed on read](../public/03_Triton_Kernels/16_kv_vector_quantization.svg)

## Step 2: At which step do the K and V scales participate in decoding

Each Program processes one request and one head. The effective length L determines which positions participate in the computation; the code read from INT8 K is first multiplied by its own K scale and restored to FP32, then forms scores through a dot product with the query. Subtract the maximum from the valid scores, exponentiate and normalize, then read INT8 V and its V scale, restore V, and perform the weighted reduction:

$$
s_t=\frac{\sum_d q_d(z^K_{t,d}s^K_t)}{\sqrt D},\qquad
w_t=\operatorname{softmax}_{t<L}(s_t),\qquad
o_d=\sum_{t<L}w_t(z^V_{t,d}s^V_t).
$$

The K error changes the scores first and then affects the relative weights of all positions; the V error directly changes the weighted data, and the two scales cannot be swapped. For example, if the K scale at a position is 0.1 and the V scale is 0.01, using the K scale when reading V would amplify the reconstructed value at that position tenfold. Both the position tail and the feature padding must be masked. Invalid positions not only skip reading the cache and scale, but their scores must also be negative infinity, so that padded zero dot products do not enter the denominator; the scale load mask should use the same effective length as the corresponding vector.

![The K scale enters scoring and the V scale enters the weighted reduction; the two cannot be mixed](../public/03_Triton_Kernels/16_kv_scales_attention.svg)

## Step 3: How quantization error and scale overhead affect the output and capacity

Per-vector encoding defines the reconstructed values $\widehat K,\widehat V$. For finite inputs, nearest-integer rounding keeps the reconstruction error of a single component at about half a scale or less, with floating-point rounding added on top. Correct quantized cache decoding should compute $F(Q,\widehat K,\widehat V)$, where F denotes attention; its difference from the original $F(Q,K,V)$ comes from the change in representation. If a program does not even compute attention over the same reconstructed cache correctly, then there is also an indexing, scale, or reduction error, and it cannot all be explained as quantization error.

Let the number of cache vectors be R=BHT; the original FP32 K/V occupies $8RD$ bytes, and the codes and scales occupy $2R(D+4)$ bytes. When D=16 the ratio is 0.3125, while when D=1 the ratio is 1.25, becoming larger after adding scales. Scale overhead grows with the number of vectors, and the one byte of an INT8 element alone is not the whole story. This comparison is between the two cache representations covering all reserved T positions, not the process peak memory. If the original cache, a temporary copy, and the quantized result are all retained at the same time, the actual process usage may be significantly larger; if all historical positions are re-quantized on every call, the conversion cost is also paid repeatedly. Appending to and reusing a persistent cache is therefore another data-lifecycle concern to consider.

<a id="mechanism-practice"></a>

## Step 4: Implement per-vector quantization and two-way scale restoration

The skeleton provides input checks, cache shape restoration, and launch. Complete the three kernel mechanisms: encoding and scale, K restoration and valid weights, and V restoration and reduction. The tests first check the standalone encoding formula, then verify the implementation with the reconstructed cache; the original floating-point cache is used only to observe quantization error separately.

The input is finite CUDA FP32, with capacity 1–128 and head dimension 1–64; non-contiguous inputs are made contiguous explicitly, and empty contexts, out-of-range lengths, and inputs requiring automatic differentiation are rejected before launch. The wrapper re-quantizes the given cache on every call and only demonstrates encoding and decoding; it does not implement persistent INT8 cache appending.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `quantize_rows_kernel` encoding | Row scale, rounding, and INT8 saturation | Positive scale, half values away from zero, range [-127,127] | Zero rows, positive and negative half values, non-whole-block width |
| TODO 2 · `quantized_decode_kernel` K and weights | Restore K, scoring, and normalization | K scale broadcast by position, invalid positions excluded from the denominator | Reconstructed-cache reference, variable length and padding perturbation |
| TODO 3 · `quantized_decode_kernel` V and output | Restore V, position-weighted reduction | Use the V scale, output dimension unchanged | Different K/V magnitudes, zero V, and the byte formula |


```python
import math
import torch
import triton
import triton.language as tl

```


```python
@triton.jit
def quantize_rows_kernel(X, Q, S, ROWS: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    x = tl.load(X + row * D + dims, mask=dims < D, other=0).to(tl.float32)
    # TODO 1: Independent scale for each vector, half values away from zero.
    # scale = ???  # Row absolute maximum divided by 127, lower bound 1e-8.
    # scaled = ???  # Use x and scale.
    # rounded = ???  # Nearest integer, with positive and negative half values away from zero.
    # quantized = ???  # Clamp to [-127,127], then convert to INT8.
    tl.static_assert(False, "TODO 1：补全量化编码并移除此断言")
    tl.store(Q + row * D + dims, quantized, mask=dims < D)
    tl.store(S + row, scale)


@triton.jit
def quantized_decode_kernel(Q, KQ, VQ, SK, SV, LENGTHS, O,
                            H: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
                            BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, SCALE: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // H
    head = pid % H
    valid_length = tl.load(LENGTHS + batch)
    positions = tl.arange(0, BLOCK_T)
    dims = tl.arange(0, BLOCK_D)
    q = tl.load(Q + (batch * H + head) * D + dims, mask=dims < D, other=0).to(tl.float32)
    row_base = (batch * H + head) * T + positions
    cache_offsets = row_base[:, None] * D + dims[None, :]
    cache_mask = (positions[:, None] < valid_length) & (dims[None, :] < D)
    kq = tl.load(KQ + cache_offsets, mask=cache_mask, other=0).to(tl.float32)
    sk = tl.load(SK + row_base, mask=positions < valid_length, other=1.0).to(tl.float32)
    # TODO 2: After restoring K, compute stable weights for valid positions.
    # k = ???  # kq times the sk of each position.
    # scores = ???  # Dot with q along the features, then multiply by SCALE.
    # scores = ???  # Set to negative infinity when positions exceed valid_length.
    # weights = ???  # Subtract the maximum, exponentiate, and normalize by position.
    tl.static_assert(False, "TODO 2：补全K恢复与权重并移除此断言")
    vq = tl.load(VQ + cache_offsets, mask=cache_mask, other=0).to(tl.float32)
    sv = tl.load(SV + row_base, mask=positions < valid_length, other=1.0).to(tl.float32)
    # TODO 3: V uses its own scale, independent of the K scale.
    # v = ???  # vq times the sv of each position.
    # output = ???  # Weight v by weights, then reduce along the position axis.
    tl.static_assert(False, "TODO 3：补全V恢复与归约并移除此断言")
    tl.store(O + (batch * H + head) * D + dims, output, mask=dims < D)


def quantize_kv_rows(x):
    """Quantize contiguous two-dimensional float32 rows into symmetric INT8 and return a per-row scale."""
    if x.ndim != 2 or any(size == 0 for size in x.shape) or x.shape[1] > 64:
        raise ValueError("量化输入须为非空二维张量，行宽1–64")
    if not x.is_cuda or x.dtype != torch.float32:
        raise ValueError("量化输入须为CUDA FP32")
    if x.requires_grad or torch.any(~torch.isfinite(x)).item():
        raise ValueError("量化输入须有限且不要求自动求导")
    rows, dim = x.shape
    x = x.contiguous()
    quantized = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    scales = torch.empty((rows,), device=x.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(dim)
    with torch.cuda.device(x.device):
        quantize_rows_kernel[(rows,)](x, quantized, scales, rows, dim, block_d, num_warps=4)
    return quantized, scales


def triton_quantized_kv_decode(q, k, v, context_lens):
    """Quantize the contiguous KV Cache and compute the single-step attention output with the INT8 cache."""
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError('q 必须为 [B,H,D]，k/v 必须为形状相同的 [B,H,T,D]')
    if any(size == 0 for tensor in (q, k, v) for size in tensor.shape):
        raise ValueError("输入维度须非空")
    if any(tensor.requires_grad for tensor in (q, k, v)):
        raise ValueError("本接口仅支持前向")
    batch, heads, dim = q.shape
    if k.shape[:2] != (batch, heads) or k.shape[-1] != dim:
        raise ValueError('q、k、v 的 batch、head 和特征维度必须匹配')
    if not (q.is_cuda and k.is_cuda and v.is_cuda and context_lens.is_cuda):
        raise ValueError('所有输入必须位于 CUDA 设备')
    if not (q.device == k.device == v.device == context_lens.device):
        raise ValueError('所有输入必须位于同一 CUDA 设备')
    if not (q.dtype == k.dtype == v.dtype == torch.float32):
        raise TypeError('本练习仅支持 float32 输入')
    max_t = k.shape[2]
    if not (1 <= max_t <= 128 and 1 <= dim <= 64):
        raise ValueError('本练习要求 1 <= max_t <= 128 且 1 <= head_dim <= 64')
    if context_lens.shape != (batch,) or context_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError('context_lens 必须是长度为 batch 的整数张量')
    if torch.any((context_lens < 1) | (context_lens > max_t)).item():
        raise ValueError('每个 context_len 必须位于 [1, max_t]')
    if torch.any(~torch.isfinite(q)).item():
        raise ValueError("查询须有限")
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    kq, sk = quantize_kv_rows(k.view(-1, dim))
    vq, sv = quantize_kv_rows(v.view(-1, dim))
    kq = kq.view(batch, heads, max_t, dim)
    vq = vq.view(batch, heads, max_t, dim)
    sk = sk.view(batch, heads, max_t)
    sv = sv.view(batch, heads, max_t)
    lengths = context_lens.to(dtype=torch.int32).contiguous()
    output = torch.empty_like(q)
    block_t = triton.next_power_of_2(max_t)
    block_d = triton.next_power_of_2(dim)
    with torch.cuda.device(q.device):
        quantized_decode_kernel[(batch * heads,)](
            q, kq, vq, sk, sv, lengths, output, heads, max_t, dim, block_t, block_d,
            1.0 / math.sqrt(dim), num_warps=4,
        )
    cache_bytes = sum(t.numel() * t.element_size() for t in (kq, vq, sk, sv))
    original_bytes = (k.numel() + v.numel()) * k.element_size()
    return output, cache_bytes, original_bytes

```

## Correctness Tests


```python
def reference_kv_decode(q, k, v, context_lens):
    """FP32 direct-attention reference per request and per head."""
    out = torch.empty_like(q)
    for batch, length in enumerate(context_lens.tolist()):
        scores = torch.einsum('hd,htd->ht', q[batch], k[batch, :, :length]) / math.sqrt(q.shape[-1])
        out[batch] = torch.einsum('ht,htd->hd', scores.softmax(-1), v[batch, :, :length])
    return out


def reference_quantization(x):
    """A standalone Torch formula defines half values away from zero without using the default round."""
    scales = (x.abs().amax(dim=-1) / 127).clamp_min(1e-8)
    normalized = x / scales[..., None]
    rounded = normalized.sign() * (normalized.abs() + 0.5).floor()
    return rounded.clamp(-127, 127).to(torch.int8), scales


def test_kv_row_quantization():
    """Exactly check the codes, scales, reconstruction bound, and layout."""
    if not torch.cuda.is_available():
        print("SKIPPED: KV量化需要NVIDIA GPU。")
        return
    torch.manual_seed(18);count = 0
    for dim in (1, 2, 7, 16, 48, 64):
        for amplitude in (0., 1e-9, 1., 100.):
            x = torch.randn(3, dim * 2, device="cuda")[:, ::2] * amplitude
            original = x.clone();encoded, scales = quantize_kv_rows(x)
            expected, reference_scales = reference_quantization(x)
            torch.testing.assert_close(encoded, expected, atol=0, rtol=0)
            torch.testing.assert_close(scales, reference_scales, atol=1e-12, rtol=1e-6)
            error = (encoded.float() * scales[:, None] - x).abs()
            assert torch.all(error <= scales[:, None] * 0.5001 + x.abs() * 1e-6)
            assert encoded.dtype == torch.int8 and scales.dtype == torch.float32
            assert encoded.device == x.device and scales.device == x.device and encoded.shape == x.shape
            assert scales.shape == (x.shape[0],) and (scales > 0).all()
            torch.testing.assert_close(x, original, atol=0, rtol=0);count += 1
    x = torch.tensor([[127., -127., .5, -.5, 1.5, -1.5, 0.]], device="cuda")
    encoded, scales = quantize_kv_rows(x)
    torch.testing.assert_close(encoded, torch.tensor([[127, -127, 1, -1, 2, -2, 0]], device="cuda", dtype=torch.int8))
    torch.testing.assert_close(scales, torch.ones_like(scales));count += 1
    print(f"PASSED: KV量化 {count}组编码、尺度与重建界。")


def _check_quantized_decode(q, k, v, lengths):
    """Strictly compare the same reconstructed cache, and independently record the original-cache error and representation bytes."""
    originals = [t.clone() for t in (q, k, v, lengths)]
    actual, cache_bytes, original_bytes = triton_quantized_kv_decode(q, k, v, lengths)
    kq, sk = reference_quantization(k);vq, sv = reference_quantization(v)
    expected = reference_kv_decode(q, kq.float() * sk[..., None], vq.float() * sv[..., None], lengths)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    assert actual.shape == q.shape and actual.dtype == q.dtype and actual.device == q.device
    assert torch.isfinite(actual).all() and actual.is_contiguous()
    rows, dim = k.numel() // k.shape[-1], k.shape[-1]
    assert cache_bytes == 2 * rows * (dim + 4) and original_bytes == 8 * rows * dim
    for value, original in zip((q, k, v, lengths), originals):torch.testing.assert_close(value, original, atol=0, rtol=0)
    float_reference = reference_kv_decode(q, k, v, lengths)
    return actual, (actual - float_reference).abs().max().item(), cache_bytes / original_bytes


def test_quantized_kv_decode():
    """Check the decode implementation, quantization error, length masking, and storage formula separately."""
    if not torch.cuda.is_available():
        print("SKIPPED: KV解码需要NVIDIA GPU。")
        return
    torch.manual_seed(18);count = 0;errors = [];ratios = []
    for max_t, dim in [(1, 1), (7, 2), (19, 7), (19, 16), (65, 48), (128, 64)]:
        q = torch.randn(2, 2, dim, device="cuda") * 0.3
        k = torch.randn(2, 2, max_t, dim, device="cuda")
        v = torch.randn_like(k) * 0.1
        lengths = torch.tensor([1, max_t], device="cuda", dtype=torch.int32)
        actual, error, ratio = _check_quantized_decode(q, k, v, lengths)
        errors.append(error);ratios.append(ratio);count += 1
    assert ratios[0] > 1 and ratios[-1] < 1  # Scale overhead cannot be ignored.
    q = torch.randn(2, 2, 14, device="cuda")[..., ::2] * 0.3
    k = torch.randn(2, 2, 19, 14, device="cuda")[..., ::2]
    v = torch.randn_like(k) * 0.03  # A different magnitude from K, so that swapping scales does not happen to be close.
    lengths = torch.tensor([3, 0, 11, 0], device="cuda", dtype=torch.int64)[::2]
    original, error, _ = _check_quantized_decode(q, k, v, lengths);errors.append(error);count += 1
    for batch, length in enumerate(lengths.tolist()):k[batch, :, length:] = 10;v[batch, :, length:] = -10
    changed, _, _ = _check_quantized_decode(q, k, v, lengths);count += 1
    torch.testing.assert_close(original, changed, atol=0, rtol=0)
    actual, _, _ = _check_quantized_decode(q, k, torch.zeros_like(v), lengths);count += 1
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)
    # The quality observation threshold applies only to this group of fixed-magnitude random inputs; the implementation tolerance of the reconstruction reference is not relaxed.
    assert max(errors) < 0.02, errors
    print({"status": "passed", "decode_cases": count, "max_abs_error_vs_original_for_fixed_cases": max(errors),
           "storage_ratios": ratios, "implementation_reference": "same reconstructed KV"})


def test_kv_input_contract():
    """Check the shapes, ranges, and finite values of the row-quantization and decode interfaces."""
    if not torch.cuda.is_available():
        print("SKIPPED: KV输入约束需要NVIDIA GPU。")
        return
    row = torch.zeros(2, 7, device="cuda")
    bad_rows = [row[0], row[:0], row[:, :0], row.cpu(), row.half(), row.clone().requires_grad_(),
                torch.zeros(2, 65, device="cuda"), torch.full_like(row, float('nan'))]
    q = torch.zeros(2, 2, 7, device="cuda");k = torch.zeros(2, 2, 19, 7, device="cuda");v = torch.zeros_like(k)
    lengths = torch.tensor([3, 19], device="cuda", dtype=torch.int32)
    good = (q, k, v, lengths);bad = []
    for index in range(4):
        args = list(good);args[index] = args[index].cpu();bad.append(tuple(args))
    replacements = [(0, q[0]), (1, k[0]), (2, v[..., :6]), (0, q[:0]), (0, q[:, :0]),
                    (0, q.half()), (1, k.half()), (3, lengths.float()), (3, lengths[:1]),
                    (3, torch.tensor([0, 19], device="cuda")), (3, torch.tensor([3, 20], device="cuda")),
                    (0, q.clone().requires_grad_()), (1, k.clone().requires_grad_()), (2, v.clone().requires_grad_()),
                    (0, torch.full_like(q, float('inf'))), (1, torch.full_like(k, float('nan'))),
                    (2, torch.full_like(v, float('inf')))]
    for index, value in replacements:
        args = list(good);args[index] = value;bad.append(tuple(args))
    for t, dim in [(129, 7), (19, 65)]:
        other_q = torch.zeros(2, 2, dim, device="cuda");other_k = torch.zeros(2, 2, t, dim, device="cuda")
        bad.append((other_q, other_k, other_k, lengths))
    cases = [(quantize_kv_rows, (value,)) for value in bad_rows] + [(triton_quantized_kv_decode, args) for args in bad]
    for index, (function, args) in enumerate(cases):
        try:
            function(*args)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"KV非法输入{index}未拒绝")
    print(f"PASSED: KV量化与解码 {len(cases)}组输入约束。")


test_kv_row_quantization()
test_quantized_kv_decode()
test_kv_input_contract()

```

## Reference Code and Analysis

### Code


```python
@triton.jit
def quantize_rows_kernel(X, Q, S, ROWS: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    x = tl.load(X + row * D + dims, mask=dims < D, other=0).to(tl.float32)
    # TODO 1: Independent scale for each vector, half values away from zero.
    absmax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(absmax / 127.0, 1.0e-8)
    scaled = x / scale
    rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
    quantized = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
    tl.store(Q + row * D + dims, quantized, mask=dims < D)
    tl.store(S + row, scale)


@triton.jit
def quantized_decode_kernel(Q, KQ, VQ, SK, SV, LENGTHS, O,
                            H: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
                            BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, SCALE: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // H
    head = pid % H
    valid_length = tl.load(LENGTHS + batch)
    positions = tl.arange(0, BLOCK_T)
    dims = tl.arange(0, BLOCK_D)
    q = tl.load(Q + (batch * H + head) * D + dims, mask=dims < D, other=0).to(tl.float32)
    row_base = (batch * H + head) * T + positions
    cache_offsets = row_base[:, None] * D + dims[None, :]
    cache_mask = (positions[:, None] < valid_length) & (dims[None, :] < D)
    kq = tl.load(KQ + cache_offsets, mask=cache_mask, other=0).to(tl.float32)
    sk = tl.load(SK + row_base, mask=positions < valid_length, other=1.0).to(tl.float32)
    # TODO 2: After restoring K, compute stable weights for valid positions.
    k = kq * sk[:, None]
    scores = tl.sum(k * q[None, :], axis=1) * SCALE
    scores = tl.where(positions < valid_length, scores, -float('inf'))
    scores = scores - tl.max(scores, axis=0)
    weights = tl.exp(scores)
    weights = weights / tl.sum(weights, axis=0)
    vq = tl.load(VQ + cache_offsets, mask=cache_mask, other=0).to(tl.float32)
    sv = tl.load(SV + row_base, mask=positions < valid_length, other=1.0).to(tl.float32)
    # TODO 3: V uses its own scale, independent of the K scale.
    v = vq * sv[:, None]
    output = tl.sum(weights[:, None] * v, axis=0)
    tl.store(O + (batch * H + head) * D + dims, output, mask=dims < D)


def quantize_kv_rows(x):
    """Quantize contiguous two-dimensional float32 rows into symmetric INT8 and return a per-row scale."""
    if x.ndim != 2 or any(size == 0 for size in x.shape) or x.shape[1] > 64:
        raise ValueError("量化输入须为非空二维张量，行宽1–64")
    if not x.is_cuda or x.dtype != torch.float32:
        raise ValueError("量化输入须为CUDA FP32")
    if x.requires_grad or torch.any(~torch.isfinite(x)).item():
        raise ValueError("量化输入须有限且不要求自动求导")
    rows, dim = x.shape
    x = x.contiguous()
    quantized = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    scales = torch.empty((rows,), device=x.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(dim)
    with torch.cuda.device(x.device):
        quantize_rows_kernel[(rows,)](x, quantized, scales, rows, dim, block_d, num_warps=4)
    return quantized, scales


def triton_quantized_kv_decode(q, k, v, context_lens):
    """Quantize the contiguous KV Cache and compute the single-step attention output with the INT8 cache."""
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError('q 必须为 [B,H,D]，k/v 必须为形状相同的 [B,H,T,D]')
    if any(size == 0 for tensor in (q, k, v) for size in tensor.shape):
        raise ValueError("输入维度须非空")
    if any(tensor.requires_grad for tensor in (q, k, v)):
        raise ValueError("本接口仅支持前向")
    batch, heads, dim = q.shape
    if k.shape[:2] != (batch, heads) or k.shape[-1] != dim:
        raise ValueError('q、k、v 的 batch、head 和特征维度必须匹配')
    if not (q.is_cuda and k.is_cuda and v.is_cuda and context_lens.is_cuda):
        raise ValueError('所有输入必须位于 CUDA 设备')
    if not (q.device == k.device == v.device == context_lens.device):
        raise ValueError('所有输入必须位于同一 CUDA 设备')
    if not (q.dtype == k.dtype == v.dtype == torch.float32):
        raise TypeError('本练习仅支持 float32 输入')
    max_t = k.shape[2]
    if not (1 <= max_t <= 128 and 1 <= dim <= 64):
        raise ValueError('本练习要求 1 <= max_t <= 128 且 1 <= head_dim <= 64')
    if context_lens.shape != (batch,) or context_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError('context_lens 必须是长度为 batch 的整数张量')
    if torch.any((context_lens < 1) | (context_lens > max_t)).item():
        raise ValueError('每个 context_len 必须位于 [1, max_t]')
    if torch.any(~torch.isfinite(q)).item():
        raise ValueError("查询须有限")
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    kq, sk = quantize_kv_rows(k.view(-1, dim))
    vq, sv = quantize_kv_rows(v.view(-1, dim))
    kq = kq.view(batch, heads, max_t, dim)
    vq = vq.view(batch, heads, max_t, dim)
    sk = sk.view(batch, heads, max_t)
    sv = sv.view(batch, heads, max_t)
    lengths = context_lens.to(dtype=torch.int32).contiguous()
    output = torch.empty_like(q)
    block_t = triton.next_power_of_2(max_t)
    block_d = triton.next_power_of_2(dim)
    with torch.cuda.device(q.device):
        quantized_decode_kernel[(batch * heads,)](
            q, kq, vq, sk, sv, lengths, output, heads, max_t, dim, block_t, block_d,
            1.0 / math.sqrt(dim), num_warps=4,
        )
    cache_bytes = sum(t.numel() * t.element_size() for t in (kq, vq, sk, sv))
    original_bytes = (k.numel() + v.numel()) * k.element_size()
    return output, cache_bytes, original_bytes

```

### Analysis

#### TODO 1: Store a per-vector scale and a signed code

- Take the maximum absolute value along the feature dimension; the scale lower bound prevents division by zero on zero rows; positive and negative half values use floor/ceil respectively to stay away from zero, and are finally saturated to [-127,127].
- The codes are checked item by item against a standalone Torch formula, and the half-value construction checks rule differences that the default round may hide; the reconstruction bound and the scale bytes are verified together.

#### TODO 2: Restore K first, then form valid-position weights

- The K code at each position is multiplied by its own K scale and then dotted with Q; padded scores are set to negative infinity, and a stable Softmax is computed after subtracting the maximum.
- The strict reference uses K/V reconstructed by the same encoding rules, and a loose quantization-error threshold is not substituted for an implementation check. Changing the padded data should not change the real context result.

#### TODO 3: Restore the weighted data with V's own scale

- After reading the V code and V scale, multiply them per position, then sum along positions by the attention weights; the scale axis and the head and request addresses must be consistent.
- Tests with different K/V magnitudes and zero V can expose a scale swap or a missing multiplication. The representation bytes must include the K and V scales; becoming larger after compression when D=1 is also a valid result.

## Related Reading

Quantized representation, paged addressing, and weight fusion answer different questions respectively.

- [13 PagedAttention](./13_Triton_PagedAttention.md): how a logical context locates physical KV pages.
- [14 W8A16 GEMM](./14_Triton_Quantization.md): after the quantized object becomes weights, how dequantization is fused into the multiply-add.
