# 14. Triton Quantization | Triton W8A16 融合反量化矩阵乘法

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `W8A16`, `matrix multiplication` | **Audience:** learners who understand matrix multiplication and symmetric quantization

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/14_Triton_Quantization.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The weights are already compressed to INT8, but the input is still FP16. Restoring the whole floating-point weight first and then doing the matrix multiplication would produce a full intermediate tensor; can you restore only the weights the current output block needs and consume them immediately? And which compute axis should a per-column scale follow?

W8A16 uses 8-bit integer weights and 16-bit floating-point inputs. This section explains how dequantization is folded into the GEMM along the column scale, K-dimension accumulation, and tail-block boundaries, and distinguishes a change in weight representation from a change in the multiplication implementation.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.
- **Performance measurement (optional):** reuse the above environment and run [performance measurement](#performance-measurement).

## Prerequisite Reading

First understand how quantized values are restored, then review how an output block accumulates along the K dimension.

- [Part02·25 W8A16](../02_PyTorch_Algorithms/25_Quantization_W8A16.md): integer weights, scales, and reconstruction error.
- [05 Triton GEMM](./05_Triton_GEMM_Tutorial.md): output tiling, the K loop, and tail-block masking.

## Step 1: Why restore weights on demand instead of writing out the whole matrix first

The input is $X\in\mathbb R^{M\times K}$, the integer weights are $Q\in\mathbb Z^{K\times N}$, and the positive scale vector is $s\in\mathbb R^N$. M is the number of input rows, K is the reduction length, and N is the number of output channels. The zero point is fixed at zero and each column shares one scale, so the reconstructed weights are $\widehat W_{k,n}=Q_{k,n}s_n$; the output is

$$
Y_{m,n}=\sum_{k=0}^{K-1}X_{m,k}\widehat W_{k,n}.
$$

The explicit path first generates the full FP16 reconstruction matrix and then hands it to the GEMM; the fused path reads the current Q sub-block, multiplies by the column scale, rounds to FP16, and takes part directly in the multiply-accumulate of the current block, without producing the full reconstruction matrix as output. What is fused is dequantization and matrix multiplication, not a conversion of the whole computation into integer multiplication; the input and the reconstructed weights still participate in the dot product as FP16, and the accumulator uses FP32. An INT8 weight element is smaller than an FP16 one, but the scales must still be stored and dequantization still executed. Whether it is faster depends on the shape and on the read and compute costs, and cannot be judged from the weight byte count alone. The middle block in the figure represents the logical data flow and does not specify which level of on-chip storage the compiler actually uses.

![The difference between explicitly reconstructing the full weights and restoring blocks for direct multiply-accumulate](../public/03_Triton_Kernels/14_w8a16_dequant_flow.svg)

## Step 2: How one output block consumes quantized weights along the K dimension

Each Program is responsible for one block of M rows and N columns of the output; after fixing these two index sets, it reads X and Q segment by segment along the K dimension. The scale is decided only by the output column, so the same output block still uses the same slice of scales in different K rounds; the reduction position k must not be used to index a vector of length N.

For example, with output columns 64–127, K=70, and a K block width of 64: the first round processes k=0–63, the second round has only k=64–69 valid, and both rounds read the scales $s_{64:128}$. The second round pads the K tails of X and Q with zeros, keeps the existing accumulator, and then adds the contribution of the six effective positions. If the accumulator were reset each round, only the last six terms would remain. The output block size and the K block width separately decide the rows and columns and the reduction interval of each round. The M tail affects only the effective input rows, the N tail affects the weight columns, the scale load, and the output write-back, and the K tail affects both multiplication inputs; these masks must each follow their own axis. The input and the integer weights may be strided views, and a logical column number must not be treated directly as a contiguous element offset.

![Two rounds of K sub-blocks use the same output-column scales and merge into one accumulator](../public/03_Triton_Kernels/14_w8a16_k_column_scale.svg)

## Step 3: How to separate implementation error from weight quantization error

First fix the given Q and s, compare the fused output with the result of "GEMM after reconstructing the FP16 weights", and check the indexing, scale broadcasting, and accumulation. Both paths use the same reconstruction rounding: compute $Qs$ in FP32 first, then convert to FP16. FP32 accumulation cannot remove the quantization error the weights already carry, nor can it restore the FP16 reconstruction rounding.

If the original weights W are also given, the difference between $XW$ and $X\widehat W$ reflects the effect of the quantized representation itself; with only Q and s, that information cannot be fully recovered from the reconstruction matrix. A per-column single-scale representation differs from a multi-scale representation grouped along K, and the indexing and restoration conditions of the two cannot be interchanged.

<a id="mechanism-practice"></a>

## Step 4: Implement column dequantization, blocked accumulation, and tail-block write-back

The skeleton provides the shape checks, the strided addressing, and the launcher. Complete three kernel mechanism points; the tests use an FP16 GEMM reconstructed from the same Q/s as the reference, and cover non-square matrices, tail blocks in all three directions, different column scales, and non-contiguous views. After completing the variable hints, remove the corresponding local assertions.

This problem uses a 16×64 output block and a 64-wide K block; X is FP16, the weights are INT8, and the positive scales may be FP16 or FP32. The matrices may be strided views, and the scales are made contiguous first; before launch the checks cover the shapes, scale finiteness, and automatic differentiation requirements. The original W is not given, and neither quantization parameter search nor model quality is evaluated.

| TODO / Function | Mechanism to implement | Constraints that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `w8a16_gemm_kernel` dequantization | multiply by the output-column scale and convert to FP16 | the column correspondence is correct; multiply in FP32 first, then round | non-uniform scales, non-contiguous scales |
| TODO 2 · `w8a16_gemm_kernel` accumulation | keep the dot-product sum along all K sub-blocks | zero-pad the K tails of both inputs and do not reset the historical sum | multiple K rounds, a non-multiple K, and zero weights |
| TODO 3 · `w8a16_gemm_kernel` write-back | compute the output addresses and mask the tails | M and N are constrained separately | small matrices, MN tails, and output attributes |


```python
import statistics
import time
import torch
import triton
import triton.language as tl


def dequantized_weight(weights, scales):
    """Dequantize by column in FP32, then round to the FP16 compute weights used in this problem."""
    return (weights.float() * scales.float()[None, :]).half()

```


```python
@triton.jit
def w8a16_gemm_kernel(
    x_ptr, w_int8_ptr, scales_ptr, y_ptr, M, N, K,
    stride_xm, stride_xk, stride_wk, stride_wn, stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    scales = tl.load(scales_ptr + offs_n, mask=offs_n < N, other=0).to(tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for block_k in range(tl.cdiv(K, BLOCK_K)):
        offs_k = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        w_ptrs = w_int8_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0)
        w_int8 = tl.load(w_ptrs, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0)
        # TODO 1: The column scales stay unchanged across all K rounds.
        # w_fp16 = ???  # Use w_int8 and scales, broadcast by column, and control the rounding explicitly.
        tl.static_assert(False, "TODO 1：补全 w_fp16 并移除此断言")
        # TODO 2: Keep the contribution of the previous K sub-blocks.
        # acc = ???  # Add the dot product of the current x and w_fp16 while keeping the historical acc.
        tl.static_assert(False, "TODO 2：补全 acc 并移除此断言")
    # TODO 3: Write back only the real output rows and columns.
    # y_ptrs = ???  # Use the output row and column indices and the output strides.
    # tl.store(???, ???, mask=???)  # Mask the M and N tails at the same time.
    tl.static_assert(False, "TODO 3：补全输出写回并移除此断言")


def triton_w8a16_gemm(x, w_int8, scales):
    """Compute the forward multiplication of a strided FP16 input with INT8 column-quantized weights."""
    if x.ndim != 2 or w_int8.ndim != 2 or scales.ndim != 1:
        raise ValueError("X/Q须为二维，scales须为一维")
    m, k = x.shape
    if min(m, k, *w_int8.shape) < 1 or w_int8.shape[0] != k or scales.shape[0] != w_int8.shape[1]:
        raise ValueError("输入非空，K与尺度长度必须匹配")
    if not x.is_cuda or w_int8.device != x.device or scales.device != x.device:
        raise ValueError("全部输入必须位于同一CUDA设备")
    if x.dtype != torch.float16 or w_int8.dtype != torch.int8 or scales.dtype not in (torch.float16, torch.float32):
        raise TypeError("输入为FP16、权重为INT8、尺度为FP16或FP32")
    if x.requires_grad or scales.requires_grad:
        raise ValueError("本接口仅支持前向计算")
    if torch.any(~torch.isfinite(scales) | (scales <= 0)).item():
        raise ValueError("尺度必须有限且为正")
    n = w_int8.shape[1]
    scales = scales.contiguous()
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        w8a16_gemm_kernel[(triton.cdiv(m, 16), triton.cdiv(n, 64))](
            x, w_int8, scales, output, m, n, k,
            *x.stride(), *w_int8.stride(), *output.stride(),
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=64,
        )
    return output

```

## Correctness Tests


```python
def _check_w8(x, weights, scales):
    """Check the GEMM with the same reconstructed weights, the output attributes, and input invariance."""
    originals = [t.clone() for t in (x, weights, scales)]
    actual = triton_w8a16_gemm(x, weights, scales)
    expected = x @ dequantized_weight(weights, scales)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=1e-2)
    assert actual.shape == (x.shape[0], weights.shape[1]) and actual.dtype == x.dtype and actual.device == x.device
    assert actual.is_contiguous() and torch.isfinite(actual).all()
    for value, original in zip((x, weights, scales), originals):
        torch.testing.assert_close(value, original, atol=0, rtol=0)
    return actual


def test_w8a16_gemm():
    """Check the three-axis tail blocks, K accumulation, column scales, extreme integers, and strided inputs."""
    if not torch.cuda.is_available():
        print("SKIPPED: W8A16测试需要NVIDIA GPU。")
        return
    torch.manual_seed(42)
    count = 0
    for dtype in (torch.float16, torch.float32):
        for m, n, k in [(1, 1, 1), (3, 7, 5), (16, 64, 64), (17, 65, 70), (32, 256, 128), (5, 129, 137)]:
            x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.2
            w = torch.randint(-128, 128, (k, n), device="cuda", dtype=torch.int8)
            scales = torch.linspace(0.001, 0.03, n, device="cuda", dtype=dtype)
            _check_w8(x, w, scales); count += 1
    x = torch.randn(7, 140, device="cuda", dtype=torch.float16)[:, ::2]
    w = torch.randint(-128, 128, (65, 70), device="cuda", dtype=torch.int8).t()
    scales = torch.linspace(0.001, 0.03, 130, device="cuda")[::2]
    _check_w8(x, w, scales); count += 1
    w.zero_();actual = _check_w8(x, w, scales); count += 1
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)
    # With all-one input and integer weights, the output is decided by the column scales, so random error cannot hide a wrong axis.
    x = torch.ones(2, 70, device="cuda", dtype=torch.float16)
    w = torch.ones(70, 65, device="cuda", dtype=torch.int8)
    scales = torch.linspace(0.01, 0.2, 65, device="cuda")
    actual = _check_w8(x, w, scales); count += 1
    torch.testing.assert_close(actual.float(), (70 * scales.half().float()).expand(2, -1), atol=1e-2, rtol=1e-3)
    print(f"PASSED: W8A16 {count}组数值、布局与机制检查。")


def test_w8_input_contract():
    """Reject illegal shapes, types, scales, and automatic differentiation inputs before launch."""
    if not torch.cuda.is_available():
        print("SKIPPED: W8A16输入约束需要NVIDIA GPU。")
        return
    x = torch.ones(2, 7, device="cuda", dtype=torch.float16)
    w = torch.ones(7, 3, device="cuda", dtype=torch.int8)
    s = torch.ones(3, device="cuda")
    bad = [(x[0], w, s), (x, w[0], s), (x, w, s[None]), (x[:0], w, s),
           (x, w[:6], s), (x, w, s[:2]), (x.cpu(), w, s), (x, w.cpu(), s),
           (x, w, s.cpu()), (x.float(), w, s), (x, w.float(), s), (x, w, s.long()),
           (x.clone().requires_grad_(), w, s), (x, w, s.clone().requires_grad_())]
    for value in (0., -1., float('nan'), float('inf')):
        invalid = s.clone(); invalid[0] = value;bad.append((x, w, invalid))
    for index, args in enumerate(bad):
        try:
            triton_w8a16_gemm(*args)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"W8A16非法输入{index}未拒绝")
    print(f"PASSED: W8A16 {len(bad)}组输入约束检查。")


test_w8a16_gemm()
test_w8_input_contract()

```

## Reference Code and Analysis
### Code

```python
@triton.jit
def w8a16_gemm_kernel(
    x_ptr, w_int8_ptr, scales_ptr, y_ptr, M, N, K,
    stride_xm, stride_xk, stride_wk, stride_wn, stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    scales = tl.load(scales_ptr + offs_n, mask=offs_n < N, other=0).to(tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for block_k in range(tl.cdiv(K, BLOCK_K)):
        offs_k = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        w_ptrs = w_int8_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0)
        w_int8 = tl.load(w_ptrs, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0)
        # TODO 1: The column scales stay unchanged across all K rounds.
        w_fp16 = (w_int8.to(tl.float32) * scales[None, :]).to(tl.float16)
        # TODO 2: Keep the contribution of the previous K sub-blocks.
        acc += tl.dot(x, w_fp16)
    # TODO 3: Write back only the real output rows and columns.
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def triton_w8a16_gemm(x, w_int8, scales):
    """Compute the forward multiplication of a strided FP16 input with INT8 column-quantized weights."""
    if x.ndim != 2 or w_int8.ndim != 2 or scales.ndim != 1:
        raise ValueError("X/Q须为二维，scales须为一维")
    m, k = x.shape
    if min(m, k, *w_int8.shape) < 1 or w_int8.shape[0] != k or scales.shape[0] != w_int8.shape[1]:
        raise ValueError("输入非空，K与尺度长度必须匹配")
    if not x.is_cuda or w_int8.device != x.device or scales.device != x.device:
        raise ValueError("全部输入必须位于同一CUDA设备")
    if x.dtype != torch.float16 or w_int8.dtype != torch.int8 or scales.dtype not in (torch.float16, torch.float32):
        raise TypeError("输入为FP16、权重为INT8、尺度为FP16或FP32")
    if x.requires_grad or scales.requires_grad:
        raise ValueError("本接口仅支持前向计算")
    if torch.any(~torch.isfinite(scales) | (scales <= 0)).item():
        raise ValueError("尺度必须有限且为正")
    n = w_int8.shape[1]
    scales = scales.contiguous()
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        w8a16_gemm_kernel[(triton.cdiv(m, 16), triton.cdiv(n, 64))](
            x, w_int8, scales, output, m, n, k,
            *x.stride(), *w_int8.stride(), *output.stride(),
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=64,
        )
    return output

```

### Analysis

#### TODO 1: The scale follows the weight output column

- `scales[None, :]` broadcasts along the K direction, and each column uses its own scale. INT8 is converted to FP32 first and then multiplied by the scale and rounded to FP16, matching the reference reconstruction order.
- The load masks for the tail blocks in the three directions are already given, and the N tail of the scales must also be masked; non-uniform scales and strided views verify that the scale axis and the addresses are not hard-coded.

#### TODO 2: Fully accumulate all K sub-blocks

- Each round's dot product is added to the existing FP32 accumulator and must not overwrite it. The K tails of both X and Q are zero-filled, which guarantees that the padded terms contribute nothing to the product.
- The multi-round and non-multiple-K cases check that the state is preserved; this problem verifies agreement with a floating-point multiplication using the same quantized weights, not the model quality before and after weight compression.

#### TODO 3: Write back within the real output range

- The output address consists of the M and N indices and their respective strides; the accumulated result is rounded to FP16, and out-of-range rows and columns are masked separately.
- The tests with less than one output block and with tails in all three directions cover boundaries that the default full-block shape does not show, and the output attributes must also match the interface.

<a id="performance-measurement"></a>

## Performance Measurement (optional)

Measure separately the FP16 GEMM with pre-reconstructed weights, the explicit dequantization followed by GEMM on every call, and the complete fused interface of this section. The fused interface includes the scale safety check and the output allocation, and the host wait inside the check is counted; it is not a bare kernel timing. The first compilation and input preparation are left outside the timing, and five rounds of samples are kept for each of the three paths without merging the first two references into one baseline.


```python
def benchmark_w8a16_gemm():
    """Compare complete calls with different preparation scopes, and do not claim a general speedup from a single shape."""
    if not torch.cuda.is_available():
        print("SKIPPED: W8A16 benchmark需要NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(42)
    m, n, k = 256, 512, 512
    x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.2
    w = torch.randint(-128, 128, (k, n), device="cuda", dtype=torch.int8)
    s = torch.rand(n, device="cuda") * 0.01 + 0.001
    cached = dequantized_weight(w, s)
    paths = {"cached_fp16_gemm": lambda: x @ cached,
             "explicit_dequant_gemm": lambda: x @ dequantized_weight(w, s),
             "validated_fused_interface": lambda: triton_w8a16_gemm(x, w, s)}
    reference = paths["cached_fp16_gemm"]()
    for call in paths.values():
        torch.testing.assert_close(call(), reference, atol=2e-2, rtol=1e-2)
        for _ in range(3):call()
    samples = []; names = list(paths); iterations = 20
    for repeat in range(5):
        order = names[repeat % 3:] + names[:repeat % 3]
        row = {"repeat": repeat + 1, "order": order}
        for name in order:
            torch.cuda.synchronize();start = time.perf_counter()
            for _ in range(iterations):paths[name]()
            torch.cuda.synchronize();row[name + "_ms"] = (time.perf_counter() - start) * 1000 / iterations
        samples.append(row)
    result = {"status": "measured", "shape_mnk": [m, n, k], "dtype": str(x.dtype),
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "triton": triton.__version__,
              "warmup": 3, "iterations": iterations, "repeats": 5,
              "timing": "host wall-clock with synchronized window boundaries; per-path preparation differs as named",
              "medians_ms": {name: statistics.median(row[name + "_ms"] for row in samples) for name in names}, "samples": samples}
    print(result)
    return result


benchmark_w8a16_gemm()

```

## Related Reading

Continue by distinguishing weight storage precision from runtime compute precision.

- [16 KV Cache Quantized Decode](./16_Triton_KV_Cache_Quantized_Decode.md): when the quantized object becomes the cache, how reconstruction and attention error are checked separately.
- [Part02·41 FP8 Runtime Path](../02_PyTorch_Algorithms/41_FP8_Runtime_Low_Precision_Paths.md): the difference between low-precision storage and the actual multiplication path.
