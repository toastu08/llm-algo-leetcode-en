# 07. Tensor Core MMA Programming | Tensor Core 矩阵乘加编程

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Tensor Core`, `WMMA`, `MMA` | **Audience:** learners who understand matrix multiplication and warp cooperation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/07_Tensor_Core_MMA_Programming.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Having each thread accumulate one output independently, and having an entire warp complete one matrix sub-block cooperatively, are two different ways of organizing computation. How does the latter determine who handles which output block, and how does it keep multiple segments of K-dimension products in the same result?

Along the input sub-blocks, the matrix fragments distributed across the warp, and the output accumulator, you can understand the cooperation boundary of WMMA. FP16 inputs, FP32 accumulation, and the correct matrix strides must hold at the same time; being able to compile or obtaining the correct shape is not enough to show that the output values are correct.
<a id="runtime-environment"></a>

## Runtime Environment

- **CPU plan:** Compute the output grid and the number of K-dimension segments with the imports already on this page.
- **GPU exercise:** Use the [operator optimization environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) to run the [matrix fragment exercise and tests](#mechanism-practice); requires a WMMA-capable NVIDIA GPU and CUDA PyTorch.
- **Toolchain conditions:** A local CUDA Toolkit (`nvcc`) and a compatible C++ compiler.

Without a GPU, only the GPU numerical part is skipped; a missing toolchain, a compilation failure, or a runtime failure keeps its error. The code uses a fixed 16×16×16 sub-block, and the input dimensions must meet the alignment requirements of this page; performance and actual instruction analysis are checked by independent measurements.

## Prerequisite Reading

First understand input sub-block reuse and the scope of warp cooperation, then change scalar multiply-add into matrix-fragment operations.

- [Part 04 · 06 Shared-Memory GEMM](./06_CUDA_Shared_Memory_Optimization.md)
- [Part 04 · 03 In-Warp Reduction](./03_Warp_Level_Primitives.md)
## Step 1: How one warp takes charge of one matrix sub-block

Let $A\in\mathbb{R}^{M\times K}$ and $B\in\mathbb{R}^{K\times N}$, with the target $C=AB$. A Tensor Core is a hardware unit in the GPU that executes specific matrix operations, and the shapes and numeric formats it supports depend on the target architecture. Matrix multiply-add (MMA) accumulates products into an existing matrix; WMMA is CUDA's warp-level matrix operation interface, not another kind of hardware unit. Taking a 16×16×16 sub-block as an example, one warp reads one 16×16 block of A and B each round and adds the product into a 16×16 output accumulator.

When the matrices are $M=32,N=48,K=64$, the output is split into six sub-blocks in two rows and three columns. Each sub-block completes four rounds of multiply-add along the K direction; FP16 inputs take part in the matrix computation first, and the results are kept in an FP32 accumulator. The output blocks are independent of one another, while the K segments keep accumulating.

![Independent output sub-blocks and the WMMA data path that accumulates continuously along the K dimension](../public/04_CUDA_and_System_Optimization/wmma_output_tiles_and_accumulation.svg)
## Step 2: Why a matrix fragment must be operated on by a complete warp

A matrix fragment (fragment) represents matrix data distributed across the threads of a warp. How the internal elements are assigned to the lanes is determined by the interface implementation; you cannot treat it as each thread owning a complete copy of the matrix, nor assume that a particular lane always holds a particular coordinate. Loading, matrix multiply-add, and write-back are all performed jointly by the complete warp with consistent arguments.

In a row-major matrix, the leading dimension is the number of elements between the starts of two adjacent rows. The row stride of A is K, and the row strides of B and C are N; they are not the fixed width of the current sub-block. When loading the second K segment, the column start of A increases by 16, and the row start of B also increases by 16. For the FP16 inputs on this page, the interface's row-stride and start-address alignment requirements must also be met; a contiguous view may also lose the required alignment because of a storage offset.

![The difference between a matrix sub-block start and the row stride of the original matrix](../public/04_CUDA_and_System_Optimization/07_wmma_tile_start_and_leading_dimension.svg)

## Step 3: Why the accumulator may be cleared only before the K loop

One output block must add the products of all K segments. The accumulator is cleared first, the first round produces the contribution of the first segment, each later round keeps accumulating on the existing value, and only after completion is it written back:

$$
C_{\mathrm{tile}}\leftarrow A_{\mathrm{tile}}B_{\mathrm{tile}}+C_{\mathrm{tile}}.
$$

If it were cleared again each round, only the product of the last K segment would remain; if several warps mistakenly use the same output start, other output blocks would also be missed. For a 32×48 output, the third column sub-block starts at column 32, and its write-back stride is still 48 rather than the sub-block width of 16. When every dimension is a positive multiple of 16, one complete warp can process one complete output block, and all cooperative calls follow the same path. Non-divisible shapes cannot be copied directly: masking out a few of the threads would break warp-level cooperation; padding and edge paths must be designed separately.

<a id="mechanism-practice"></a>

## Step 4: Implement output tiling, matrix loading, and accumulation across segments

Complete the four mechanism fragments in the CPU grid plan and in the complete CUDA template. The inputs are same-device, contiguous FP16 matrices aligned to 32 bytes, M/N/K are positive multiples of 16, and the output is FP32. The input checks, the extension compilation cache, and launching on the current device and current stream are already given; the variables default to `None`, and an actual call stops at the corresponding TODO without scanning the source comments.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `mma_tile_plan` → `plan` | Output grid and number of K segments | x maps to output columns, y maps to output rows | Non-square grids, multiple K rounds, and invalid dimensions |
| TODO 2 / `build_cuda_source` → `origin_statements` | Output sub-block ownership | Each block exclusively owns one 16×16 region | Multiple rows, multiple columns, and non-uniform inputs |
| TODO 3 / `load_statements` | Load the A and B matrix fragments | Correct K offset and real row stride | Non-square matrices and different K lengths |
| TODO 4 / `mma_statement` | Add this round's product into the accumulator | Retain the contributions of earlier K segments | Multi-segment constant and random inputs |
| TODO 5 / `store_statement` | Write out the complete FP32 sub-block | Row-major layout with the real output row stride | Output values, shape, dtype, and device |

```python
from functools import lru_cache
from string import Template
import shutil
import torch
from torch.utils.cpp_extension import CUDA_HOME, load_inline
```


```python
def mma_tile_plan(m, n, k, tile=16):
    """Compute the output grid and the number of K iterations for the fixed WMMA sub-block."""
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (m, n, k, tile)):
        raise ValueError("矩阵维度和子块宽度必须为正整数")
    if tile != 16 or any(value % tile for value in (m, n, k)):
        raise ValueError("固定 16×16×16 实现要求各维度为 16 的倍数")
    # TODO 1: Compute the grid and the number of reduction rounds.
    # Hint: in plan, grid_x maps to n, grid_y maps to m, and k_tiles maps to k.
    plan = None
    if plan is None:
        raise NotImplementedError("请完成 TODO 1：plan")
    return plan


def build_cuda_source():
    """Fill the named mechanism fragments into the complete WMMA kernel and launcher."""
    # TODO 2: Determine the row and column indices of the current output sub-block.
    # Hint: origin_statements defines tile_m and tile_n, corresponding to blockIdx.y and blockIdx.x respectively.
    origin_statements = None
    if origin_statements is None:
        raise NotImplementedError("请完成 TODO 2：origin_statements")
    # TODO 3: Load this round's A and B fragments.
    # Hint: load_statements uses tile_m, tile_n, tile_k, k, and n; the row stride must not be written as the fixed sub-block width.
    load_statements = None
    if load_statements is None:
        raise NotImplementedError("请完成 TODO 3：load_statements")
    # TODO 4: Accumulate this round's product.
    # Hint: mma_statement uses a_frag, b_frag, and the existing c_frag, without clearing the accumulator.
    mma_statement = None
    if mma_statement is None:
        raise NotImplementedError("请完成 TODO 4：mma_statement")
    # TODO 5: Write out the current output fragment.
    # Hint: store_statement uses the output start, the real row stride n, and the row-major layout.
    store_statement = None
    if store_statement is None:
        raise NotImplementedError("请完成 TODO 5：store_statement")
    template = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <mma.h>

using namespace nvcuda;

__global__ void wmma_gemm_kernel(const __half* a, const __half* b, float* c,
                                int m, int n, int k) {
    $origin_statements

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int tile_k = 0; tile_k < k; tile_k += 16) {
        $load_statements
        $mma_statement
    }

    $store_statement
}

torch::Tensor wmma_gemm_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "inputs must be on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf,
                "inputs must use float16");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "inputs must be rank-2 matrices");
    TORCH_CHECK(a.size(1) == b.size(0), "incompatible matrix dimensions");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous");
    c10::cuda::CUDAGuard guard(a.device());
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(a.data_ptr()) % 32 == 0 &&
                reinterpret_cast<std::uintptr_t>(b.data_ptr()) % 32 == 0, "WMMA pointers must be 32-byte aligned");

    const int m = static_cast<int>(a.size(0));
    const int k = static_cast<int>(a.size(1));
    const int n = static_cast<int>(b.size(1));
    TORCH_CHECK(m > 0 && n > 0 && k > 0, "matrix dimensions must be positive");
    TORCH_CHECK(m % 16 == 0 && n % 16 == 0 && k % 16 == 0,
                "M, N, and K must be multiples of 16");

    auto c = torch::empty({m, n}, a.options().dtype(torch::kFloat32));
    const dim3 grid(n / 16, m / 16);
    wmma_gemm_kernel<<<grid, 32, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
        c.data_ptr<float>(), m, n, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}
'''
    return Template(template).substitute(
        origin_statements=origin_statements, load_statements=load_statements,
        mma_statement=mma_statement, store_statement=store_statement,
    )


@lru_cache(maxsize=2)
def build_wmma_extension(source, major, minor):
    """Compile the complete source for the target architecture; compilation or toolchain errors do not turn into skips."""
    if major < 7:
        raise RuntimeError("WMMA 核对需要支持该接口的设备")
    if CUDA_HOME is None or shutil.which("nvcc") is None:
        raise RuntimeError("未找到 CUDA Toolkit/nvcc")
    if shutil.which("c++") is None and shutil.which("g++") is None:
        raise RuntimeError("未找到 C++ 主机编译器")
    return load_inline(
        name="tutorial_wmma_gemm_v3",
        cpp_sources=r'''
#include <torch/extension.h>
torch::Tensor wmma_gemm_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor wmma_gemm(torch::Tensor a, torch::Tensor b) {
    return wmma_gemm_cuda(a, b);
}
''',
        cuda_sources=source, functions=["wmma_gemm"], with_cuda=True,
        extra_cflags=["-O3"], extra_cuda_cflags=[f"-arch=sm_{major}{minor}", "-O3"],
    )


def wmma_gemm(a, b):
    """Compute the aligned and contiguous FP16 matrix multiplication and return an FP32 output."""
    if not (a.is_cuda and b.is_cuda) or a.device != b.device:
        raise ValueError("输入必须位于同一 CUDA 设备")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("输入须为可相乘的二维矩阵")
    if a.dtype != torch.float16 or b.dtype != torch.float16 or not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("输入须为连续 FP16 矩阵")
    if a.data_ptr() % 32 or b.data_ptr() % 32:
        raise ValueError("WMMA 输入地址须按 32 字节对齐")
    mma_tile_plan(a.shape[0], b.shape[1], a.shape[1])
    with torch.cuda.device(a.device):
        extension = build_wmma_extension(build_cuda_source(), *torch.cuda.get_device_capability(a.device))
        return extension.wmma_gemm(a, b)
```

## Tests

```python
def test_mma_tile_plan():
    """Check non-square grids, K segmentation, and the fixed sub-block constraint."""
    for dims, target in (
        ((32, 48, 64), {"grid_x": 3, "grid_y": 2, "k_tiles": 4}),
        ((16, 16, 16), {"grid_x": 1, "grid_y": 1, "k_tiles": 1}),
        ((48, 16, 32), {"grid_x": 1, "grid_y": 3, "k_tiles": 2}),
    ):
        assert mma_tile_plan(*dims) == target
    invalid = ((17, 16, 16), (16, 17, 16), (16, 16, 17),
               (0, 16, 16), (-16, 16, 16), (16.0, 16, 16),
               (True, 16, 16), (16, 16, 16, 8))
    for args in invalid:
        try:
            mma_tile_plan(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法分块计划应被拒绝：{args}")


def test_wmma_gemm_correctness():
    """Check multiple output blocks, multiple K segments, non-uniform values, input constraints, and the current stream."""
    test_mma_tile_plan()
    if not torch.cuda.is_available():
        print("SKIPPED: 已核对 CPU 分块计划，未执行 WMMA GPU 测试。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    cases = []
    for m, n, k in ((16, 16, 16), (32, 48, 64), (48, 32, 16), (16, 64, 48)):
        cases.append((torch.randn(m, k, device="cuda", dtype=torch.float16),
                      torch.randn(k, n, device="cuda", dtype=torch.float16)))
    cases.extend((
        (torch.zeros(32, 32, device="cuda", dtype=torch.float16),
         torch.ones(32, 48, device="cuda", dtype=torch.float16)),
        (torch.eye(32, device="cuda", dtype=torch.float16),
         torch.randn(32, 48, device="cuda", dtype=torch.float16)),
        (torch.ones(32, 64, device="cuda", dtype=torch.float16),
         torch.ones(64, 48, device="cuda", dtype=torch.float16)),
        (torch.arange(32 * 64, device="cuda", dtype=torch.float16).reshape(32, 64) / 1024,
         torch.arange(64 * 48, device="cuda", dtype=torch.float16).reshape(64, 48) / 2048),
    ))
    for a, b in cases:
        actual = wmma_gemm(a, b)
        expected = (a.cpu().double() @ b.cpu().double()).float()
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-3, rtol=2e-3)
        assert actual.shape == (a.shape[0], b.shape[1])
        assert actual.dtype == torch.float32 and actual.device == a.device

    valid = torch.ones(16, 16, device="cuda", dtype=torch.float16)
    offset = torch.ones(257, device="cuda", dtype=torch.float16)[1:].reshape(16, 16)
    invalid = ((valid.cpu(), valid), (valid.float(), valid),
               (valid.t(), valid), (valid[:0], valid),
               (valid[:, :15].contiguous(), valid[:15]),
               (offset, valid), (valid.flatten(), valid))
    for a, b in invalid:
        try:
            wmma_gemm(a, b)
        except ValueError:
            pass
        else:
            raise AssertionError("非法 WMMA 输入应在编译与启动前被拒绝")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        a = torch.full((32, 64), 0.5, device="cuda", dtype=torch.float16)
        b = torch.full((64, 48), 2, device="cuda", dtype=torch.float16)
        consumed = wmma_gemm(a, b) + 1
    stream.synchronize()
    torch.testing.assert_close(consumed, torch.full_like(consumed, 65), atol=0, rtol=0)
    print({"status": "passed", "gpu_cases": len(cases), "invalid_cases": len(invalid), "current_stream": "passed"})
    return {"status": "passed"}


test_wmma_gemm_correctness()
```

---

🛑 **STOP HERE** 🛑

Complete the exercise section before consulting the reference implementation.
## Reference Code and Analysis

### Code

```python
def mma_tile_plan(m, n, k, tile=16):
    """Compute the output grid and the number of K iterations for the fixed WMMA sub-block."""
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (m, n, k, tile)):
        raise ValueError("矩阵维度和子块宽度必须为正整数")
    if tile != 16 or any(value % tile for value in (m, n, k)):
        raise ValueError("固定 16×16×16 实现要求各维度为 16 的倍数")
    # TODO 1: Compute the grid and the number of reduction rounds.
    # Hint: in plan, grid_x maps to n, grid_y maps to m, and k_tiles maps to k.
    plan = {"grid_x": n // tile, "grid_y": m // tile, "k_tiles": k // tile}
    if plan is None:
        raise NotImplementedError("请完成 TODO 1：plan")
    return plan


def build_cuda_source():
    """Fill the named mechanism fragments into the complete WMMA kernel and launcher."""
    # TODO 2: Determine the row and column indices of the current output sub-block.
    # Hint: origin_statements defines tile_m and tile_n, corresponding to blockIdx.y and blockIdx.x respectively.
    origin_statements = "const int tile_m = blockIdx.y; const int tile_n = blockIdx.x;"
    if origin_statements is None:
        raise NotImplementedError("请完成 TODO 2：origin_statements")
    # TODO 3: Load this round's A and B fragments.
    # Hint: load_statements uses tile_m, tile_n, tile_k, k, and n; the row stride must not be written as the fixed sub-block width.
    load_statements = "wmma::load_matrix_sync(a_frag, a + tile_m * 16 * k + tile_k, k);\nwmma::load_matrix_sync(b_frag, b + tile_k * n + tile_n * 16, n);"
    if load_statements is None:
        raise NotImplementedError("请完成 TODO 3：load_statements")
    # TODO 4: Accumulate this round's product.
    # Hint: mma_statement uses a_frag, b_frag, and the existing c_frag, without clearing the accumulator.
    mma_statement = "wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);"
    if mma_statement is None:
        raise NotImplementedError("请完成 TODO 4：mma_statement")
    # TODO 5: Write out the current output fragment.
    # Hint: store_statement uses the output start, the real row stride n, and the row-major layout.
    store_statement = "wmma::store_matrix_sync(c + tile_m * 16 * n + tile_n * 16, c_frag, n, wmma::mem_row_major);"
    if store_statement is None:
        raise NotImplementedError("请完成 TODO 5：store_statement")
    template = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <mma.h>

using namespace nvcuda;

__global__ void wmma_gemm_kernel(const __half* a, const __half* b, float* c,
                                int m, int n, int k) {
    $origin_statements

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int tile_k = 0; tile_k < k; tile_k += 16) {
        $load_statements
        $mma_statement
    }

    $store_statement
}

torch::Tensor wmma_gemm_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "inputs must be on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf,
                "inputs must use float16");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "inputs must be rank-2 matrices");
    TORCH_CHECK(a.size(1) == b.size(0), "incompatible matrix dimensions");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous");
    c10::cuda::CUDAGuard guard(a.device());
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(a.data_ptr()) % 32 == 0 &&
                reinterpret_cast<std::uintptr_t>(b.data_ptr()) % 32 == 0, "WMMA pointers must be 32-byte aligned");

    const int m = static_cast<int>(a.size(0));
    const int k = static_cast<int>(a.size(1));
    const int n = static_cast<int>(b.size(1));
    TORCH_CHECK(m > 0 && n > 0 && k > 0, "matrix dimensions must be positive");
    TORCH_CHECK(m % 16 == 0 && n % 16 == 0 && k % 16 == 0,
                "M, N, and K must be multiples of 16");

    auto c = torch::empty({m, n}, a.options().dtype(torch::kFloat32));
    const dim3 grid(n / 16, m / 16);
    wmma_gemm_kernel<<<grid, 32, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
        c.data_ptr<float>(), m, n, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}
'''
    return Template(template).substitute(
        origin_statements=origin_statements, load_statements=load_statements,
        mma_statement=mma_statement, store_statement=store_statement,
    )


@lru_cache(maxsize=2)
def build_wmma_extension(source, major, minor):
    """Compile the complete source for the target architecture; compilation or toolchain errors do not turn into skips."""
    if major < 7:
        raise RuntimeError("WMMA 核对需要支持该接口的设备")
    if CUDA_HOME is None or shutil.which("nvcc") is None:
        raise RuntimeError("未找到 CUDA Toolkit/nvcc")
    if shutil.which("c++") is None and shutil.which("g++") is None:
        raise RuntimeError("未找到 C++ 主机编译器")
    return load_inline(
        name="tutorial_wmma_gemm_v3",
        cpp_sources=r'''
#include <torch/extension.h>
torch::Tensor wmma_gemm_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor wmma_gemm(torch::Tensor a, torch::Tensor b) {
    return wmma_gemm_cuda(a, b);
}
''',
        cuda_sources=source, functions=["wmma_gemm"], with_cuda=True,
        extra_cflags=["-O3"], extra_cuda_cflags=[f"-arch=sm_{major}{minor}", "-O3"],
    )


def wmma_gemm(a, b):
    """Compute the aligned and contiguous FP16 matrix multiplication and return an FP32 output."""
    if not (a.is_cuda and b.is_cuda) or a.device != b.device:
        raise ValueError("输入必须位于同一 CUDA 设备")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("输入须为可相乘的二维矩阵")
    if a.dtype != torch.float16 or b.dtype != torch.float16 or not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("输入须为连续 FP16 矩阵")
    if a.data_ptr() % 32 or b.data_ptr() % 32:
        raise ValueError("WMMA 输入地址须按 32 字节对齐")
    mma_tile_plan(a.shape[0], b.shape[1], a.shape[1])
    with torch.cuda.device(a.device):
        extension = build_wmma_extension(build_cuda_source(), *torch.cuda.get_device_capability(a.device))
        return extension.wmma_gemm(a, b)
```

### Analysis

#### TODO 1: Compute the column grid, row grid, and K rounds separately

- The number of output columns N determines `grid_x`, the number of rows M determines `grid_y`, and the reduction length K determines the number of accumulation rounds per block; all three are converted using the fixed 16-element sub-block.
- The CPU case requires a 32×48 output to map to 3 columns and 2 rows and K=64 to map to 4 rounds, which can separately expose swapped rows and columns and a hard-coded K round count of 1.

#### TODO 2: Only one warp is responsible for each output sub-block

- `tile_m` and `tile_n` take the row and column block indices respectively, and multiplying by 16 gives the output start. One warp in each block is responsible for its own 16×16 region, and all blocks must not repeatedly write the starting region.
- Element-by-element comparison of non-uniform inputs with multiple rows and columns can expose block indices written as zero or overlapping sub-blocks; a case with only one output block cannot check this ownership adequately.

#### TODO 3: Address offset and row stride are two different quantities

- A is located by row block and K segment, and B by K segment and column block; the row strides used in loading are still K and N of the complete matrices, not the sub-block side length of 16.
- The non-square case with a 32×48 output and K=64 changes both the offset and the row stride, which can expose loads that mistakenly use a fixed 16 or confuse K and N.

#### TODO 4: Accumulate this round's product into the existing result

- The matrix multiply-add reads and updates the existing `c_frag`, and the initialization is placed before the K loop so that the next round does not lose the earlier products.
- The all-ones matrix with K=64 requires four rounds of accumulation, with each entry equal to 64; computing only one round or clearing every round undercounts the contribution. Numerical checking is not the same as having collected matrix instruction or performance evidence.

#### TODO 5: Write back with the real output stride

- The output start is determined jointly by the row and column blocks, and write-back uses FP32 row-major layout with stride N. The layout inside the sub-block and the stride of the complete matrix must both be correct.
- Comparison of all elements and attributes of the non-square output checks for misalignment or omissions; the non-default-stream case separately checks the preparation, call, and consumption dependencies on the current stream, and multi-stream speedup must not be inferred from it.

## Related Reading

Compare another tiling implementation, or continue studying how inputs arrive at the computation earlier.

- [Part 03 · 05 Triton GEMM](../03_Triton_Kernels/05_Triton_GEMM_Tutorial.md): compare Program-level tiling expression with warp-level matrix fragments.
- [Part 04 · 09 Asynchronous Copy Pipeline](./09_CUDA_Async_Copy_Pipeline.md): preparation, wait, and reuse of shared buffers.