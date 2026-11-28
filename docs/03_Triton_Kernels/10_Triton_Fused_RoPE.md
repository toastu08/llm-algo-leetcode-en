# 10. Triton Fused RoPE | Triton 融合旋转位置编码

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `RoPE`, `position encoding` | **Audience:** learners who understand two-dimensional rotation and tensor indexing

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/10_Triton_Fused_RoPE.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Multiple attention heads at the same position share the rotation angle while each has its own feature values. How can each Program find the corresponding position and head, rotate two adjacent components together, and avoid destroying the original values still needed when writing back?

In the adjacent-pair version of rotary position embedding (RoPE), the input is already the query or key features and the position angle table is also given. This section connects angle addressing, paired rotation, and in-place write-back, and explains why a shared angle does not mean mixing head features.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.
- **Performance measurement (optional):** reuse the above environment and run [performance measurement](#performance-measurement).

## Prerequisite Reading

First be able to locate 2D data with strides, then review the relationship between position angles and feature pairs.

- [02 Layouts and Matrix Transpose](./02_Triton_Layouts_and_Memory_Access.md): coordinates, strides, and contiguous storage.
- [Part02·03 RoPE](../02_PyTorch_Algorithms/03_RoPE_Tutorial.md): position frequencies and the rotation of adjacent feature pairs.

## Step 1: Why two adjacent components must be rotated together

The input $X$ has shape $(S,H,D)$, denoting the number of sequence positions, the number of attention heads, and the feature dimension per head, respectively; a head is an independent feature vector, and D must be even. For a fixed position p and head h, the i-th feature pair is $a=X_{p,h,2i}$ and $b=X_{p,h,2i+1}$. Given the angle $\theta_{p,i}$ for that position and feature pair, the output is

$$
a'=a\cos\theta_{p,i}-b\sin\theta_{p,i},\qquad
b'=a\sin\theta_{p,i}+b\cos\theta_{p,i}.
$$

For example, with $(a,b)=(1,2)$ and an angle of $\pi/2$, $(\cos\theta,\sin\theta)=(0,1)$, giving $(-2,1)$. Both outputs depend on the original a and b; if a is overwritten first and the modified value is then used to compute b', it is no longer the same rotation. The rotation corresponding to valid sine and cosine values preserves the length of each feature pair, but does not mix the values of different attention heads.

![Two original components of the same pair jointly produce two rotated outputs](../public/03_Triton_Kernels/10_rope_pair_rotation.svg)

## Step 2: How a Program finds both the head vector and the position angle

Each Program is responsible for one head at one position, giving $SH$ instances in total. ID t corresponds to position $p=\lfloor t/H\rfloor$ and head $h=t\bmod H$; the head vector of a contiguous input starts at tD. The angle table does not contain the head dimension and has shape $(S,D/2)$, so the in-table offset of the i-th pair is $p(D/2)+i$, not $t(D/2)+i$.

For example, with H=2 and D=6, Programs 2 and 3 process the two heads of position 1, with input start offsets 12 and 18, but the angle table rows they read both start at offset 3. Using the same angle for two heads is called broadcasting; it does not mean the two heads read the same features. After the logical block is padded to a regular width, only feature pairs with $i<D/2$ are read and written back.

![Different heads at the same position read their own features and share the angle table row](../public/03_Triton_Kernels/10_rope_token_head_frequency.svg)

## Step 3: Why in-place write-back must preserve both original values

In-place means the result is written back to the same storage location of the input. Each feature pair is handled by a unique Program; both original values are loaded first, and both results are computed before write-back, so that a new even component does not leak into the computation of the odd component. If the input is copied first and a new storage is returned, even with identical values it no longer has the address relationship of an in-place modification. A non-contiguous view can also define an in-place rotation, but the addressing must follow the real stride; a contiguous layout is only one form of address simplification. The angle table may have an independent copy, but the feature write-back must not overwrite angles that other Programs still need to read, or the originally independent rotations between heads would create read-write dependencies.

Floating-point rotation can first perform the intermediate multiply-adds in FP32 and then round to the input type. The geometric length is preserved only when the angle pairs are valid, that is, $\cos^2\theta+\sin^2\theta=1$; two arbitrary numeric tables need not satisfy this relationship. Rounding produces a small length deviation, whereas overwriting the original value first is a different kind of error, not a precision phenomenon of the same kind.

<a id="mechanism-practice"></a>

## Step 4: Implement position addressing, paired rotation, and in-place write-back

The input X is a contiguous, non-empty 3D CUDA FP16/FP32 tensor, and D is an even number from 2 to 256; cos/sin both have shape `(S,D/2)` and the same type, either the input type or FP32. The skeleton provides input checks, the Program ID, and feature loading; complete the three mechanism points. The frequency table stays unchanged and does not share storage with X; no input requires automatic differentiation.

The in-place result must reference X's original storage; the angle table may be rearranged into a contiguous layout; an angle table that shares storage with X is rejected conservatively. The tests use real angles and check the values, the paired length, and the return address separately; the interface itself does not scan for the unit-circle relationship.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Locate the angle table row<br>`fused_rope_kernel` | Recover the position from the Program ID and generate the frequency offset | Different heads at the same position share the angle without using another position | Multiple positions, multiple heads, and non-contiguous angle tables compared |
| TODO 2: Compute both components at once<br>`fused_rope_kernel` | Compute the rotation from the same pair of original values | Correct signs and input pairing, FP32 intermediate computation | Zero angle, quarter turn, and paired-length checks |
| TODO 3: Write back only valid feature pairs<br>`fused_rope_kernel` | Write the even and odd components in place | Complete both computations first; the tail is protected by the mask | Non-power-of-2 dimensions, return address, and reference value checks |


```python
import math
import statistics
import torch
import triton
import triton.language as tl
import triton.testing


def reference_rope(x, cos, sin):
    """Perform the adjacent-pair rotation in FP32, then write a new tensor of the same type as the input."""
    even, odd = x[..., 0::2].float(), x[..., 1::2].float()
    cosine, sine = cos[:, None, :].float(), sin[:, None, :].float()
    out = torch.empty_like(x)
    out[..., 0::2] = even * cosine - odd * sine
    out[..., 1::2] = even * sine + odd * cosine
    return out

```


```python
@triton.jit
def fused_rope_kernel(t_ptr, cos_ptr, sin_ptr, seq_len, n_heads, head_dim,
                      BLOCK_SIZE: tl.constexpr):
    """One Program rotates one head's features at one position and writes valid pairs back in place."""
    pid = tl.program_id(0)
    t_offset = pid * head_dim
    half_dim = head_dim // 2
    pairs = tl.arange(0, BLOCK_SIZE // 2)
    mask = pairs < half_dim
    evens, odds = 2 * pairs, 2 * pairs + 1
    x_evens = tl.load(t_ptr + t_offset + evens, mask=mask, other=0.0).to(tl.float32)
    x_odds = tl.load(t_ptr + t_offset + odds, mask=mask, other=0.0).to(tl.float32)

    # TODO 1: Select the angle table row by position ID; the head ID does not enter the table row offset.
    # token_idx = ???  # Use pid and n_heads.
    # freq_offset = ???  # Use token_idx, half_dim, and pairs.
    tl.static_assert(False, "TODO 1：补全上方实现并移除此断言")
    cos_vals = tl.load(cos_ptr + freq_offset, mask=mask, other=0.0).to(tl.float32)
    sin_vals = tl.load(sin_ptr + freq_offset, mask=mask, other=0.0).to(tl.float32)

    # TODO 2: Compute both rotated components from the same pair of original values.
    # out_evens = ???
    # out_odds = ???  # Both use the original x_evens and x_odds.
    tl.static_assert(False, "TODO 2：补全上方实现并移除此断言")

    # TODO 3: Write back the two valid components of the current head.
    # tl.store(???, ???, mask=???)  # Even component.
    # tl.store(???, ???, mask=???)  # Odd component.
    tl.static_assert(False, "TODO 3：补全上方实现并移除此断言")


def triton_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Rotate contiguous 3D CUDA FP16/FP32 features in place; the frequency table may be non-contiguous."""
    if x.ndim != 3 or x.numel() == 0:
        raise ValueError("X 须为非空三维张量")
    seq_len, n_heads, head_dim = x.shape
    if not 2 <= head_dim <= 256 or head_dim % 2:
        raise ValueError("本练习要求 D 为2–256的偶数")
    if cos.shape != (seq_len, head_dim // 2) or sin.shape != cos.shape:
        raise ValueError("cos/sin 形状须为 (S,D/2)")
    if not x.is_cuda or cos.device != x.device or sin.device != x.device:
        raise ValueError("三个输入须在同一 CUDA 设备")
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError("X 须为 FP16 或 FP32")
    if cos.dtype != sin.dtype or cos.dtype not in (x.dtype, torch.float32):
        raise TypeError("cos/sin 须同类型，使用 X 的类型或 FP32")
    if not x.is_contiguous():
        raise ValueError("原位接口要求 X 连续，不隐式复制特征")
    if x.requires_grad or cos.requires_grad or sin.requires_grad:
        raise ValueError("原位教学接口不建立自动微分图")
    if any(table.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for table in (cos, sin)):
        raise ValueError("角度表不能与 X 共享存储")
    cosine, sine = cos.contiguous(), sin.contiguous()
    with torch.cuda.device(x.device):
        fused_rope_kernel[(seq_len * n_heads,)](
            x, cosine, sine, seq_len, n_heads, head_dim,
            BLOCK_SIZE=triton.next_power_of_2(head_dim),
        )
    return x

```

## Correctness Tests


```python
def _check_rope_case(x, cos, sin):
    """Compare the rotation values, paired length, in-place address, and unchanged frequency table."""
    original, cos_before, sin_before = x.clone(), cos.clone(), sin.clone()
    expected = reference_rope(original, cos, sin)
    actual = triton_apply_rope(x, cos, sin)
    tolerance = 4e-3 if x.dtype == torch.float16 else 1e-5
    assert actual.data_ptr() == x.data_ptr()
    assert actual.shape == original.shape and actual.dtype == original.dtype and actual.device == original.device
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual.float().view(*x.shape[:-1], -1, 2).square().sum(-1),
                               original.float().view(*x.shape[:-1], -1, 2).square().sum(-1),
                               atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(cos, cos_before, atol=0, rtol=0)
    torch.testing.assert_close(sin, sin_before, atol=0, rtol=0)


def test_fused_rope():
    """Check the two feature types, position/head mapping, tail block, angles, and frequency layout."""
    if not torch.cuda.is_available():
        print("SKIPPED: RoPE 正确性测试需要 NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(42)
    cases = 0
    for dtype in (torch.float16, torch.float32):
        for dim in (2, 6, 48, 64, 96, 128, 256):
            x = torch.randn(3, 2, dim, device="cuda", dtype=dtype)
            angles = torch.randn(3, dim // 2, device="cuda")
            _check_rope_case(x, angles.cos().to(dtype), angles.sin().to(dtype))
            cases += 1
        for angle in (0.0, math.pi / 2):
            x = torch.randn(2, 3, 6, device="cuda", dtype=dtype)
            angles = torch.full((2, 3), angle, device="cuda")
            _check_rope_case(x, angles.cos().to(dtype), angles.sin().to(dtype))
            cases += 1
        x = torch.randn(3, 2, 6, device="cuda", dtype=dtype)
        angles = torch.randn(3, 6, device="cuda")
        _check_rope_case(x, angles.cos()[:, ::2], angles.sin()[:, ::2])
        cases += 1
    print(f"PASSED: RoPE {cases} 组数值、原位地址与旋转长度核对。")
    return {"status": "passed", "numeric_cases": cases}


def test_rope_input_contract():
    """Reject errors in shape, type, device, feature layout, automatic differentiation, and angle aliasing."""
    if not torch.cuda.is_available():
        print("SKIPPED: RoPE 输入约束需要 NVIDIA GPU。")
        return {"status": "skipped"}
    x = torch.ones((2, 2, 8), device="cuda")
    cos, sin = torch.ones((2, 4), device="cuda"), torch.zeros((2, 4), device="cuda")
    alias = x.flatten()[:8].view(2, 4)
    bad = [(x.cpu(), cos, sin), (x, cos.cpu(), sin), (x, cos, sin.cpu()),
           (x[0], cos, sin), (x[:0], cos[:0], sin[:0]),
           (x[:, :, :7], cos, sin), (torch.ones((2, 2, 258), device="cuda"), cos, sin),
           (x, cos[:1], sin), (x, cos, sin[:, :3]),
           (x.double(), cos, sin), (x, cos.half(), sin),
           (x.transpose(0, 1), cos, sin),
           (x.clone().requires_grad_(True), cos, sin),
           (x, cos.clone().requires_grad_(True), sin),
           (x, alias, sin), (x, cos, alias)]
    for index, args in enumerate(bad, 1):
        try:
            triton_apply_rope(*args)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"非法输入 {index} 未被拒绝")
    print(f"PASSED: RoPE {len(bad)} 组输入约束核对。")
    return {"status": "passed", "invalid_cases": len(bad)}


test_fused_rope()
test_rope_input_contract()

```

## Reference Code and Analysis

### Code

```python
@triton.jit
def fused_rope_kernel(t_ptr, cos_ptr, sin_ptr, seq_len, n_heads, head_dim,
                      BLOCK_SIZE: tl.constexpr):
    """One Program rotates one head's features at one position and writes valid pairs back in place."""
    pid = tl.program_id(0)
    t_offset = pid * head_dim
    half_dim = head_dim // 2
    pairs = tl.arange(0, BLOCK_SIZE // 2)
    mask = pairs < half_dim
    evens, odds = 2 * pairs, 2 * pairs + 1
    x_evens = tl.load(t_ptr + t_offset + evens, mask=mask, other=0.0).to(tl.float32)
    x_odds = tl.load(t_ptr + t_offset + odds, mask=mask, other=0.0).to(tl.float32)

    # TODO 1: Select the angle table row by position ID; the head ID does not enter the table row offset.
    token_idx = pid // n_heads
    freq_offset = token_idx * half_dim + pairs
    cos_vals = tl.load(cos_ptr + freq_offset, mask=mask, other=0.0).to(tl.float32)
    sin_vals = tl.load(sin_ptr + freq_offset, mask=mask, other=0.0).to(tl.float32)

    # TODO 2: Compute both rotated components from the same pair of original values.
    out_evens = x_evens * cos_vals - x_odds * sin_vals
    out_odds = x_evens * sin_vals + x_odds * cos_vals

    # TODO 3: Write back the two valid components of the current head.
    tl.store(t_ptr + t_offset + evens, out_evens, mask=mask)
    tl.store(t_ptr + t_offset + odds, out_odds, mask=mask)


def triton_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Rotate contiguous 3D CUDA FP16/FP32 features in place; the frequency table may be non-contiguous."""
    if x.ndim != 3 or x.numel() == 0:
        raise ValueError("X 须为非空三维张量")
    seq_len, n_heads, head_dim = x.shape
    if not 2 <= head_dim <= 256 or head_dim % 2:
        raise ValueError("本练习要求 D 为2–256的偶数")
    if cos.shape != (seq_len, head_dim // 2) or sin.shape != cos.shape:
        raise ValueError("cos/sin 形状须为 (S,D/2)")
    if not x.is_cuda or cos.device != x.device or sin.device != x.device:
        raise ValueError("三个输入须在同一 CUDA 设备")
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError("X 须为 FP16 或 FP32")
    if cos.dtype != sin.dtype or cos.dtype not in (x.dtype, torch.float32):
        raise TypeError("cos/sin 须同类型，使用 X 的类型或 FP32")
    if not x.is_contiguous():
        raise ValueError("原位接口要求 X 连续，不隐式复制特征")
    if x.requires_grad or cos.requires_grad or sin.requires_grad:
        raise ValueError("原位教学接口不建立自动微分图")
    if any(table.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for table in (cos, sin)):
        raise ValueError("角度表不能与 X 共享存储")
    cosine, sine = cos.contiguous(), sin.contiguous()
    with torch.cuda.device(x.device):
        fused_rope_kernel[(seq_len * n_heads,)](
            x, cosine, sine, seq_len, n_heads, head_dim,
            BLOCK_SIZE=triton.next_power_of_2(head_dim),
        )
    return x

```

### Analysis

#### TODO 1: Locate the angle by position rather than head ID

- The Program ID encodes both the position and the head; only dividing by the number of heads yields the angle table row; heads at the same position read different features but share that row's angle.
- `token_idx * half_dim + pairs` generates the frequency offset; the multiple-position, multiple-head, and non-contiguous frequency table cases check the table row and the pairing relationship.

#### TODO 2: Compute the rotation from the two original values

- The even output uses the minus sign and the odd output uses the plus sign; both depend on the same pair of original values, and the already written-back result cannot replace the input.
- The two formulas are computed in FP32; the zero-angle, quarter-turn, and paired-length checks constrain identity, direction, and the rotation invariant, respectively.

#### TODO 3: Write out both components in place with a mask

- Each valid feature pair is written back by a unique Program; a padded position has no write permission even if a value is computed.
- The two stores share the pair mask; dimensions that are not powers of 2, such as 6/48/96, check the tail, and the identical address and unchanged frequency table check the in-place contract.

<a id="performance-measurement"></a>

## Performance Measurement (optional)

Compare two complete calls that preserve the input: the PyTorch reference allocates a new output, and the Triton candidate first copies the features and then rotates the copy in place. The candidate time therefore includes the clone and is not the pure in-place kernel time; the frequency table is already on the GPU, and the first compilation and input transfer are excluded. Both paths use the same FP32 intermediate-computation convention; the reference expression is not a mature fused backend.

Each round alternates the measurement order, keeping five rounds of duration and the per-round ratio; check the values before timing, and the candidate is not required to be faster.


```python
def benchmark_fused_rope(warmup_ms=25, repeat_ms=100, repeats=5):
    """Compare complete RoPE calls that preserve the input, explicitly including the candidate's feature copy."""
    if not torch.cuda.is_available():
        print("SKIPPED: RoPE benchmark 需要 NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(42)
    x = torch.randn(512, 8, 64, device="cuda", dtype=torch.float16)
    angles = torch.randn(512, 32, device="cuda")
    cos, sin = angles.cos(), angles.sin()
    torch.testing.assert_close(triton_apply_rope(x.clone(), cos, sin), reference_rope(x, cos, sin), atol=4e-3, rtol=4e-3)
    calls = {"torch": lambda: reference_rope(x, cos, sin),
             "triton": lambda: triton_apply_rope(x.clone(), cos, sin)}
    samples = []
    for repeat in range(repeats):
        order = ["torch", "triton"] if repeat % 2 == 0 else ["triton", "torch"]
        elapsed = {name: triton.testing.do_bench(calls[name], warmup=warmup_ms, rep=repeat_ms) for name in order}
        samples.append({"repeat": repeat + 1, "order": order, "torch_ms": elapsed["torch"],
                        "triton_ms": elapsed["triton"], "speedup": elapsed["torch"] / elapsed["triton"]})
    result = {"status": "measured", "shape": list(x.shape), "dtype": str(x.dtype),
              "frequency_dtype": str(cos.dtype), "device": torch.cuda.get_device_name(x.device),
              "torch": torch.__version__, "triton": triton.__version__,
              "warmup_ms": warmup_ms, "repeat_ms": repeat_ms, "repeats": repeats,
              "timing": "CUDA event windows; candidate clone and reference output allocation included; compilation/H2D excluded",
              "torch_ms": statistics.median(s["torch_ms"] for s in samples),
              "triton_ms": statistics.median(s["triton_ms"] for s in samples),
              "median_paired_speedup": statistics.median(s["speedup"] for s in samples), "samples": samples}
    print(result)
    return result


benchmark_fused_rope()

```

## Related Reading

Put the rotated queries and keys into blockwise attention and continue observing how they participate in scoring and normalization.

- [11 FlashAttention](./11_Triton_Flash_Attention.md): how queries, keys, and values participate in the blockwise forward computation.
