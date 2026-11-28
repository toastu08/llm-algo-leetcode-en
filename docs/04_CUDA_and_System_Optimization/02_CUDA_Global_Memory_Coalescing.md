# 02. CUDA Global Memory Coalescing | CUDA 全局内存合并访问
**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `CUDA C++`, `global memory`, `thread mapping` | **Audience:** readers who understand CUDA thread indexing and want to analyze the memory addresses accessed by threads

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/02_CUDA_Global_Memory_Coalescing.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide
When the threads of a warp access adjacent addresses and when they access addresses several elements apart, both produce correct results, but the memory transactions are not the same. This section first compares the two address mappings, then implements a contiguous copy kernel; the tests check the boundary results and do not treat correctness tests as performance conclusions.

<a id="runtime-environment"></a>
## Runtime Environment

- **GPU exercise:** Use the [operator optimization environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [contiguous copy exercise and tests](#mechanism-practice); requires an NVIDIA GPU and CUDA-enabled PyTorch.
- **Toolchain requirement:** A local CUDA Toolkit (`nvcc`) and a compatible C++ host compiler.

## Prerequisite Reading
First review thread indexing, then see how the addresses of adjacent threads determine memory coalescing.

- [01. CUDA Kernel Introduction](./01_CUDA_Custom_Kernel_Intro.md)

## Step 1: How addresses within one warp are coalesced

An NVIDIA GPU organizes 32 threads into a warp, and the number within the warp is called a lane; active threads are the threads currently participating in that instruction. When the threads of a warp each read one FP32 element, the hardware must cover the address range requested by these threads. Contiguous access lets multiple threads share the same memory transaction; access across a large stride may use only a few bytes of each transaction. To analyze memory access, first write out the address corresponding to each lane, then see which transaction ranges these addresses fall into.

A sector here is the 32-byte storage sector used to count covered addresses; it is not an element, and it is not equal to one complete HBM read or write. Taking 32 active threads, 4 bytes read per thread, and counting in 32-byte sectors as an example: when the start is aligned, 32 consecutive elements cover 128 bytes and involve 4 sectors; shifting everything by one element crosses into a fifth sector; if adjacent threads are 32 elements apart, 32 sectors are involved. This is an address derivation under the given access model, not a hardware count collected on this page.

![Sector model for contiguous and strided addresses](../public/04_CUDA_and_System_Optimization/coalescing_lane_sectors.svg)

## Step 2: How row-column mapping changes address spacing

The element address of a row-major matrix is `row * cols + col`. When the row is fixed and lanes correspond to columns, adjacent threads access adjacent elements; when the column is fixed and lanes correspond to rows, adjacent addresses are one whole row apart. Both formulas can compute the correct result, but they form different memory-access footprints, and correctness tests cannot distinguish their memory-access efficiency.


Coalesced memory access and vectorization are also not the same concept: the former compares the addresses of multiple threads, while the latter lets one instruction process multiple adjacent elements. Reading a `float4` per thread requires satisfying alignment and boundary conditions; even with a vector type, a large address stride between threads can still touch many sectors. The vector type itself cannot replace the checks on thread addresses and bounds.


| Mapping | Lane address (in elements) | Condition to check |
| --- | --- | --- |
| Fixed row, increasing column | `base + lane` | Row-start alignment, number of valid columns |
| Fixed column, increasing row | `base + lane * cols` | Row stride, number of valid rows |
## Step 3: Contiguous access still needs tail handling

In a one-dimensional copy, each thread determines one element from the block start and its number within the block. With 256 threads per block processing 257 elements, for example, only the first thread of the second block corresponds to valid input, and the remaining threads must not read or write back. Contiguous addresses for valid threads do not automatically make out-of-bounds threads safe.

When comparing contiguous and strided access, the amount of valid data must also be held fixed. A correct copy shows that the element mapping and bounds hold; deciding which mapping is more efficient requires measuring elapsed time or access transactions for the same amount of work.
<a id="mechanism-practice"></a>

## Step 4: Implement contiguous indexing and bounds protection

Complete the contiguous copy kernel so that each valid thread copies one element and out-of-bounds threads do not access the input or the output.

The exercise only fills in the CUDA expressions or statements marked in `build_cuda_source()`, keeping the rest of the template and the launch code. When a blank value is `None`, the test call stops at the corresponding TODO; once filled in, it compiles the actual source and checks the output, and does not scan comments to determine completion.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `build_cuda_source` → `copy_kernel` | Compute the global index from the block and thread | Adjacent threads correspond to adjacent elements | Elementwise comparison with the input |
| TODO 2 / `build_cuda_source` → `copy_kernel` | Protect the read and write bounds | Access data only when `index < size` | Lengths not divisible by the block size |

```python
import torch
from functools import lru_cache
from string import Template
from torch.utils.cpp_extension import load_inline

```


```python
def build_cuda_source():
    """Assemble the CUDA source; gaps are reported when the tests actually call it."""
    # ==========================================
    # TODO 1: Compute the global element index
    # Purpose: adjacent threads handle adjacent elements; the block start must not be omitted.
    # index_expression = r"""???"""
    # ==========================================
    index_expression = None
    if index_expression is None:
        raise NotImplementedError("TODO 1：请填写 index_expression")
    # ==========================================
    # TODO 2: Check whether the read and write are valid
    # Purpose: use index and size; the check protects both the reads and the write-back.
    # valid_expression = r"""???"""
    # ==========================================
    valid_expression = None
    if valid_expression is None:
        raise NotImplementedError("TODO 2：请填写 valid_expression")
    template = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

__global__ void copy_kernel(const float* input, float* output, int size) {
    int index = $index_expression;
    if ($valid_expression) {
        output[index] = input[index];
    }
}

torch::Tensor copy_cuda(torch::Tensor input) {
    c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty_like(input);
    constexpr int threads = 256;
    int blocks = (input.numel() + threads - 1) / threads;
    copy_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''
    return Template(template).substitute(
        index_expression=index_expression,
        valid_expression=valid_expression,
    )


@lru_cache(maxsize=1)
def compile_cuda_source(source):
    """Cache the extension by full source; TODO comments in the source are not checked."""
    return load_inline(
        name='tutorial_coalesced_copy_v2',
        cpp_sources='torch::Tensor copy_cuda(torch::Tensor input);',
        cuda_sources=source,
        functions=['copy_cuda'],
        with_cuda=True,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3'],
    )


def copy_cuda(x):
    """Copy a one-dimensional FP32 CUDA input contiguously."""
    if not x.is_cuda or x.ndim != 1 or x.dtype != torch.float32 or not x.is_contiguous() or x.numel() == 0:
        raise ValueError("本节要求连续、非空的一维 float32 CUDA 输入")
    extension = compile_cuda_source(build_cuda_source())
    return extension.copy_cuda(x)

```

## Correctness Tests


```python
def test_coalesced_copy():
    """Verify ordinary, evenly divisible, and tail inputs plus output attributes."""
    if not torch.cuda.is_available():
        print("SKIPPED: 本节 CUDA 数值核对需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    cases = (1, 255, 256, 257, 10003)
    for size in cases:
        x = torch.randn(size, device="cuda", dtype=torch.float32)
        actual = copy_cuda(x)
        expected = x
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=f"elements={size}")
        assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
    print({"status": "passed", "cases": len(cases), "device": torch.cuda.get_device_name(0)})
    return {"status": "passed", "cases": len(cases)}


test_coalesced_copy()

```

---
> First complete the exercise section, then run the tests and look at the reference implementation.

## Reference Code and Analysis

### Code


```python
def build_cuda_source():
    """Assemble the CUDA source; gaps are reported when the tests actually call it."""
    # ==========================================
    # TODO 1: Compute the global element index
    # Purpose: adjacent threads handle adjacent elements; the block start must not be omitted.
    # index_expression = r"""???"""
    # ==========================================
    index_expression = "blockIdx.x * blockDim.x + threadIdx.x"
    if index_expression is None:
        raise NotImplementedError("TODO 1：请填写 index_expression")
    # ==========================================
    # TODO 2: Check whether the read and write are valid
    # Purpose: use index and size; the check protects both the reads and the write-back.
    # valid_expression = r"""???"""
    # ==========================================
    valid_expression = "index < size"
    if valid_expression is None:
        raise NotImplementedError("TODO 2：请填写 valid_expression")
    template = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

__global__ void copy_kernel(const float* input, float* output, int size) {
    int index = $index_expression;
    if ($valid_expression) {
        output[index] = input[index];
    }
}

torch::Tensor copy_cuda(torch::Tensor input) {
    c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty_like(input);
    constexpr int threads = 256;
    int blocks = (input.numel() + threads - 1) / threads;
    copy_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''
    return Template(template).substitute(
        index_expression=index_expression,
        valid_expression=valid_expression,
    )


@lru_cache(maxsize=1)
def compile_cuda_source(source):
    """Cache the extension by full source; TODO comments in the source are not checked."""
    return load_inline(
        name='tutorial_coalesced_copy_v2',
        cpp_sources='torch::Tensor copy_cuda(torch::Tensor input);',
        cuda_sources=source,
        functions=['copy_cuda'],
        with_cuda=True,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3'],
    )


def copy_cuda(x):
    """Copy a one-dimensional FP32 CUDA input contiguously."""
    if not x.is_cuda or x.ndim != 1 or x.dtype != torch.float32 or not x.is_contiguous() or x.numel() == 0:
        raise ValueError("本节要求连续、非空的一维 float32 CUDA 输入")
    extension = compile_cuda_source(build_cuda_source())
    return extension.copy_cuda(x)

```

### Analysis

#### TODO 1: Determine a unique element coordinate

- The block start plus the thread-local offset gives each thread a global element position; adjacent threads thereby access consecutive scalar addresses instead of letting every block copy from the beginning of the input.
- Elementwise comparison of 10003 elements checks whether multiple blocks each cover their own range and can expose the mistake of using only `threadIdx.x`; the numerical result does not measure actual memory transactions.

#### TODO 2: Check the bounds before accessing

- The validity condition protects the read and the write-back at once; an invalid thread cannot read first and then decide whether to output.
- The 255/256/257-element cases cover the tail-block and whole-block boundaries, and the single-element case allows only one thread to access; these cases check the valid range and the output content, while read safety still requires reviewing where the condition is placed.

## Related Reading

Continue by checking how addresses form transactions, or move on to reusing the same batch of data within a block.

- [CUDA Best Practices: Coalesced Access to Global Memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory): the transaction model for contiguous, misaligned, and strided access.
- [06. CUDA Shared Memory Tiled GEMM](./06_CUDA_Shared_Memory_Optimization.md): how multiple outputs reuse the input.
