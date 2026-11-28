# 04. Triton Fused RMSNorm | Triton 融合均方根归一化

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `RMSNorm`, `reduction` | **Audience:** learners who understand tensor reductions

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/04_Triton_Fused_RMSNorm.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A row of features shares one normalization scale, and each position also has its own scaling weight. Where does the next row of a multidimensional tensor start, does padding a column change the denominator, and how does the weight correspond to the respective column?

RMSNorm broadcasts the scale obtained by reducing the entire row back to each column, then multiplies by the per-column weight. Row addresses, the real row width, and weight indexing jointly determine the output; this section develops their relationships through multidimensional inputs and non-divisible row widths.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** Use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA-enabled PyTorch, and Triton.
- **Performance measurement (optional):** reuse the above environment and run [performance measurement](#performance-measurement).

## Prerequisite Reading

First understand two-dimensional logical rows and memory strides, then review the reduction and weights in RMSNorm.

- [Part 03 · 02 Two-dimensional layouts](./02_Triton_Layouts_and_Memory_Access.md): Coordinates, strides, and contiguous storage.
- [Part 02 · 01 RMSNorm](../02_PyTorch_Algorithms/01_RMSNorm_Tutorial.md): Mean-square reduction, epsilon, and per-column scaling.

## Step 1: How the full-row scale and per-column weights jointly determine the output

The last dimension of the input has $N$ features, and each index combination of the remaining dimensions corresponds to a row, called a logical row. Aggregating the multiple numbers in a row into a single result is called a reduction, for example summing the squares of each column. For each row, first compute the shared scale, then multiply column by column by the weight $\gamma$ of length $N$:

$$
s=\frac{1}{N}\sum_{j=0}^{N-1}x_j^2,\qquad r=(s+\epsilon)^{-1/2},\qquad y_i=x_i r\gamma_i.
$$

$s$ is the mean square, $r$ is the reciprocal square root shared by the entire row, and $\epsilon$ (epsilon) is a positive stabilizing term that prevents the denominator from being zero for zero input. Applying the same row scale to every column of that row is called broadcasting. RMSNorm does not subtract the mean. For example, the sum of squares of $x=(1,2,3)$ is 14, and the scale uses $14/3$; if $\gamma=(1,0,-1)$, the second output is zero and the third changes sign. A correct reduction does not guarantee correct weight usage; the two must be checked separately.

![In-row reduction produces a shared scale, and per-column weights participate in the output](../public/03_Triton_Kernels/04_rmsnorm_row_scale.svg)

## Step 2: How a multidimensional tensor maps to logical rows

A Program handles one logical row: it first locates the row start, then reads the column positions of that row. A contiguous shape $(2,3,4)$ can be viewed as six rows of four columns: the row starts are 0, 4, 8, 12, 16, and 20 in order. The original first-dimension stride of 12 crosses a group of three rows and cannot be used as the spacing between these six rows; otherwise, starting from the third Program, the input range may be exceeded.

After converting a non-contiguous input into contiguous storage, row starts can advance by the real column count $N$; if the original view is read directly, its actual strides are needed. Contiguization changes the storage layout but not the shape semantics of the original tensor. The weight varies only with the column number and does not follow the row start offset. The same weight applies to every row, while the sum of squares of a row is computed independently for each row.

![Flattening a multidimensional tensor into logical rows does not change the number of columns within a row](../public/03_Triton_Kernels/04_rmsnorm_logical_rows.svg)

## Step 3: Why padding columns must not change the reduction denominator

When the row width is $N=3$ and the compute block width is 4, the loaded result can be $(1,2,3,0)$. The sum of squares after zero-padding is still 14, but the denominator must be 3; dividing by the block width of 4 would scale the entire row incorrectly. Write-back also covers only the three valid columns. Padding lets the program use a regular block width without increasing the real feature count.

Squaring and accumulation use 32-bit floating point (FP32) to avoid overflow during the squaring stage for larger 16-bit floating-point inputs (FP16). For example, when the input is 1000, the square is $10^6$, which cannot be squared in FP16 first and then converted. Compute the mean square first, then add epsilon; zero input therefore yields zero output, while smaller inputs are more sensitive to epsilon. As the row width grows, handling the entire row also increases the resource requirements of a single Program, and the numerical formula itself does not prescribe a fixed upper bound on the row width.

<a id="mechanism-practice"></a>

## Step 4: Implement row-level RMSNorm and check weights and boundaries

The input is a non-empty CUDA FP16/FP32 tensor with at least one dimension, and the last dimension is no larger than 4096; the weight is a one-dimensional contiguous tensor on the same device and of the same type, with length equal to the row width, and epsilon is a finite positive number. Contiguization and the launcher are provided; fill in the three TODOs for reading, reduction, and scaled write-back; remove the corresponding local assertion after filling in the variables.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `_rmsnorm_fwd_fused` | Read input by row and weight by column | The row spacing is N, and padded columns are zero | One-, two-, and three-dimensional inputs, non-contiguous input, and a 127-column tail block |
| TODO 2 / `_rmsnorm_fwd_fused` | Reduce to obtain the shared scale | FP32 squaring and accumulation, divide by N, then add epsilon | 3-column counterexample, zero input, large values, and two epsilon settings |
| TODO 3 / `_rmsnorm_fwd_fused` | Broadcast the scale, multiply by the weight, and write back | Each column uses its own weight, and only valid columns are written | Non-uniform/zero/negative weights, output attributes, and input unchanged |


```python
import math
import statistics

import torch
import triton
import triton.language as tl
import triton.testing
def reference_rmsnorm(x, weight, eps=1e-6):
    """After FP32 reduction and scaling, convert the last-dimension RMSNorm result back to the input type."""
    xf = x.float()
    inverse_rms = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * inverse_rms * weight.float()).to(x.dtype)

```


```python
@triton.jit
def _rmsnorm_fwd_fused(X_ptr, Y_ptr, W_ptr, N, eps,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < N

    # TODO 1: Read features by row and weights by column; padded columns contribute zero.
    # x = ???  # Current row start, column offsets, and valid positions.
    # w = ???  # The weight varies only with the column index; invalid positions are filled with zero.
    tl.static_assert(False, "TODO 1：请填写 x、w，并移除此断言")

    # TODO 2: Compute the sum of squares in FP32, divide by the real column count, then add epsilon.
    # x_f32 = ???
    # sum_sq = ???  # Reduce over the current row.
    # inverse_rms = ???  # Use the real N and eps.
    tl.static_assert(False, "TODO 2：请填写行尺度，并移除此断言")

    # TODO 3: Broadcast the row scale to each column, multiply by the weight, and write back to valid positions.
    # normalized = ???  # The row scale and per-column weights participate in the computation together.
    # Write the result to the current row, writing only valid columns.
    tl.static_assert(False, "TODO 3：请填写缩放写回，并移除此断言")


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor,
                   eps: float = 1e-6) -> torch.Tensor:
    """Normalize the last dimension of a CUDA FP16/FP32 tensor; the row width in this problem is 1–4096."""
    if not (x.is_cuda and weight.is_cuda) or x.device != weight.device:
        raise ValueError("输入和权重必须位于同一 CUDA 设备")
    if x.ndim == 0 or x.numel() == 0:
        raise ValueError("输入须非空且至少一维")
    if x.dtype not in (torch.float16, torch.float32) or weight.dtype != x.dtype:
        raise ValueError("输入和权重须使用相同的 float16 或 float32 类型")
    columns = x.shape[-1]
    if weight.ndim != 1 or weight.numel() != columns or not weight.is_contiguous():
        raise ValueError("权重须为连续的一维张量，长度等于最后一维")
    if columns > 4096:
        raise ValueError("本练习限定最后一维不超过 4096；不是硬件通用上限")
    if isinstance(eps, bool) or not isinstance(eps, (float, int)):
        raise ValueError("epsilon 须为有限正数")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("epsilon 须为有限正数")
    # Regardless of the original number of dimensions, each logical row of the contiguous copy has exactly columns elements.
    contiguous_x = x.contiguous()
    out = torch.empty_like(contiguous_x)
    rows = x.numel() // columns
    with torch.cuda.device(x.device):
        _rmsnorm_fwd_fused[(rows,)](
            contiguous_x, out, weight, columns, float(eps),
            BLOCK_SIZE=triton.next_power_of_2(columns), num_warps=4,
        )
    return out

```

## Correctness Tests


```python
def test_triton_rmsnorm():
    """Check multidimensional row addresses, non-uniform weights, epsilon, padding, and input protection."""
    if not torch.cuda.is_available():
        print("SKIPPED: RMSNorm 正确性测试需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(0)
    numeric_cases = 0
    shapes = [(1,), (3,), (8, 127), (32, 1024), (2, 3, 4), (2, 4096)]
    for dtype in (torch.float16, torch.float32):
        for shape in shapes:
            x = torch.randn(shape, device="cuda", dtype=dtype)
            weight = torch.linspace(-1.5, 2.0, shape[-1], device="cuda", dtype=dtype)
            before_x, before_weight = x.clone(), weight.clone()
            for eps in (1e-6, 0.25):
                actual = triton_rmsnorm(x, weight, eps)
                expected = reference_rmsnorm(x, weight, eps)
                assert actual.shape == x.shape and actual.dtype == dtype
                assert actual.device == x.device and actual.is_contiguous()
                atol, rtol = (2e-3, 2e-3) if dtype == torch.float16 else (1e-6, 1e-5)
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol,
                                           msg=f"shape={shape}, dtype={dtype}, eps={eps}")
                torch.testing.assert_close(x, before_x, atol=0, rtol=0)
                torch.testing.assert_close(weight, before_weight, atol=0, rtol=0)
                numeric_cases += 1
        for special in ("zero", "large", "strided"):
            x = torch.zeros((2, 3), device="cuda", dtype=dtype)
            if special == "large":
                x = torch.full((2, 3), 1000.0, device="cuda", dtype=dtype)
            elif special == "strided":
                x = torch.randn((3, 2), device="cuda", dtype=dtype).t()
                assert not x.is_contiguous()
            weight = torch.tensor([1.0, 0.0, -2.0], device="cuda", dtype=dtype)
            actual = triton_rmsnorm(x, weight)
            assert actual.shape == x.shape and actual.dtype == dtype and actual.device == x.device
            torch.testing.assert_close(actual, reference_rmsnorm(x, weight), atol=2e-3, rtol=2e-3,
                                       msg=f"special={special}, dtype={dtype}")
            numeric_cases += 1
    x = torch.ones((2, 4), device="cuda")
    weight = torch.ones(4, device="cuda")
    invalid = [
        (x.cpu(), weight.cpu(), 1e-6), (x, weight[:3], 1e-6),
        (x, weight.view(2, 2), 1e-6), (x, weight.half(), 1e-6),
        (x, torch.ones(8, device="cuda")[::2], 1e-6),
        (x[:0], weight, 1e-6), (x[0, 0], weight[:1], 1e-6),
        (x.long(), weight.long(), 1e-6),
        (torch.ones((1, 4097), device="cuda"), torch.ones(4097, device="cuda"), 1e-6),
    ] + [(x, weight, eps) for eps in (0, -1, float("nan"), float("inf"), True)]
    for features, scale, eps in invalid:
        try:
            triton_rmsnorm(features, scale, eps)
        except ValueError:
            continue
        raise AssertionError(f"未拒绝非法输入：shape={features.shape}, eps={eps}")
    print(f"PASSED: RMSNorm {numeric_cases} 个数值用例与 {len(invalid)} 个非法输入。")
    return {"status": "passed", "numeric_cases": numeric_cases,
            "invalid_cases": len(invalid)}


test_triton_rmsnorm()

```

## Reference Code and Analysis

### Code


```python
@triton.jit
def _rmsnorm_fwd_fused(X_ptr, Y_ptr, W_ptr, N, eps,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < N

    # TODO 1: Read features by row and weights by column; padded columns contribute zero.
    x = tl.load(X_ptr + row * N + columns, mask=mask, other=0.0)
    w = tl.load(W_ptr + columns, mask=mask, other=0.0)

    # TODO 2: Compute the sum of squares in FP32, divide by the real column count, then add epsilon.
    x_f32 = x.to(tl.float32)
    sum_sq = tl.sum(x_f32 * x_f32, axis=0)
    inverse_rms = tl.rsqrt(sum_sq / N + eps)

    # TODO 3: Broadcast the row scale to each column, multiply by the weight, and write back to valid positions.
    normalized = x_f32 * inverse_rms * w.to(tl.float32)
    tl.store(Y_ptr + row * N + columns, normalized, mask=mask)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor,
                   eps: float = 1e-6) -> torch.Tensor:
    """Normalize the last dimension of a CUDA FP16/FP32 tensor; the row width in this problem is 1–4096."""
    if not (x.is_cuda and weight.is_cuda) or x.device != weight.device:
        raise ValueError("输入和权重必须位于同一 CUDA 设备")
    if x.ndim == 0 or x.numel() == 0:
        raise ValueError("输入须非空且至少一维")
    if x.dtype not in (torch.float16, torch.float32) or weight.dtype != x.dtype:
        raise ValueError("输入和权重须使用相同的 float16 或 float32 类型")
    columns = x.shape[-1]
    if weight.ndim != 1 or weight.numel() != columns or not weight.is_contiguous():
        raise ValueError("权重须为连续的一维张量，长度等于最后一维")
    if columns > 4096:
        raise ValueError("本练习限定最后一维不超过 4096；不是硬件通用上限")
    if isinstance(eps, bool) or not isinstance(eps, (float, int)):
        raise ValueError("epsilon 须为有限正数")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("epsilon 须为有限正数")
    # Regardless of the original number of dimensions, each logical row of the contiguous copy has exactly columns elements.
    contiguous_x = x.contiguous()
    out = torch.empty_like(contiguous_x)
    rows = x.numel() // columns
    with torch.cuda.device(x.device):
        _rmsnorm_fwd_fused[(rows,)](
            contiguous_x, out, weight, columns, float(eps),
            BLOCK_SIZE=triton.next_power_of_2(columns), num_warps=4,
        )
    return out

```

### Analysis

#### TODO 1: Use row addresses and column weights separately

- After contiguization, each row has N features, and the row address advances by `row * N`; the same weight varies only with the column.
- The input and weight are loaded by row and column addresses respectively, and padded positions are set to zero; multidimensional and non-contiguous inputs check the row mapping, and non-uniform weights check the column pairing.

#### TODO 2: Compute the reciprocal square root from the real feature count

- The mean-square denominator is the valid column count N; convert to FP32 before squaring, and add epsilon to the mean square rather than to the sum of squares.
- After computing the sum of squares, compute `rsqrt(sum_sq / N + eps)`; a non-divisible row width, large values, zero input, and different epsilons check the denominator, precision, and the stabilizing term respectively.

#### TODO 3: Broadcast the row scale and scale by column

- Every column shares the row scale but must be multiplied by its own weight, and then written back only to valid columns.
- `x_f32 * inverse_rms * w` forms the output; zero and negative weights check per-column scaling, and the input-unchanged and output-attribute assertions check the write-back contract.

<a id="performance-measurement"></a>

## Performance Measurement (optional)

The benchmark uses contiguous FP16 inputs and non-uniform weights, checks the output first, then alternates five rounds of warmup before timing. A full call includes output allocation; if non-contiguous input is used, the contiguous copy is also part of the call cost. First compilation and host-to-GPU input transfer (H2D) are not counted, and the PyTorch reference is an explicit FP32 reduction expression that does not represent the optimal speed of a mature RMSNorm kernel.


```python
def benchmark_rmsnorm(rows=1024, columns=1024, warmup_ms=10, repeat_ms=50, repeats=5):
    """After independently checking the current inputs, alternately measure the full GPU call; excludes H2D and first compilation."""
    if not torch.cuda.is_available():
        print("SKIPPED: benchmark 需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    x = torch.randn((rows, columns), device="cuda", dtype=torch.float16)
    weight = torch.linspace(-1.5, 2.0, columns, device="cuda", dtype=x.dtype)
    torch.testing.assert_close(triton_rmsnorm(x, weight), reference_rmsnorm(x, weight), atol=2e-3, rtol=2e-3)
    calls = {"reference": lambda: reference_rmsnorm(x, weight), "triton": lambda: triton_rmsnorm(x, weight)}
    pairs = []
    for repeat in range(repeats):
        order = ("reference", "triton") if repeat % 2 == 0 else ("triton", "reference")
        row = {"repeat": repeat + 1, "order": list(order)}
        for key in order:
            row[key + "_ms"] = triton.testing.do_bench(
                calls[key], warmup=warmup_ms, rep=repeat_ms,
            )
        row["speedup"] = row["reference_ms"] / row["triton_ms"]
        pairs.append(row)
    result = {"status": "measured", "evidence_scope": "local_full_call_microbenchmark",
              "shape": [rows, columns], "dtype": str(x.dtype),
              "device": torch.cuda.get_device_name(x.device), "torch": torch.__version__,
              "triton_version": triton.__version__, "warmup_ms": warmup_ms,
              "repeat_ms": repeat_ms, "repeats": repeats,
              "timing": "triton.testing.do_bench; GPU-resident inputs; output allocation included",
              "reference": "eager PyTorch teaching expression",
              "median_paired_speedup": statistics.median(p["speedup"] for p in pairs),
              "pairs": pairs}
    print(result)
    return result


benchmark_rmsnorm()

```

## Related Reading

Continue comparing the numerical requirements of row reductions, or move on to matrix tiling:

- [07 Fused Softmax](./07_Triton_Fused_Softmax.md): Row reduction of the maximum and the sum of exponentials.
- [05 GEMM](./05_Triton_GEMM_Tutorial.md): From row-level computation to two-dimensional output blocks.
