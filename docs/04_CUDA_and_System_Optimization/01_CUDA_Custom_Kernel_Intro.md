# 01. CUDA Custom Kernel Intro | CUDA 向量加法：线程索引与边界检查
**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `CUDA C++`, `thread indexing`, `bounds checking` | **Audience:** learners familiar with tensor operations who want to understand CUDA thread mapping

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/01_CUDA_Custom_Kernel_Intro.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

For a vector of length 1000 launched with 256 threads per block, 24 threads have no corresponding element. If the block number is ignored, different blocks will also repeatedly write the same segment at the beginning. Vector addition is therefore more than writing the addition expression: it also requires determining which thread computes each element and which threads should not access memory.

Following the input-to-output correspondence, first compute the global index, then analyze the tail block and the execution order on the device. Comparing the CUDA output with the PyTorch result for the same input checks the indices and bounds; memory-access efficiency instead requires separate address analysis and timing.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** Use the [operator optimization environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [vector addition exercise and tests](#mechanism-practice); requires an NVIDIA GPU and CUDA-enabled PyTorch.
- **Toolchain requirement:** A local CUDA Toolkit (`nvcc`) and a compatible C++ host compiler.

The first call compiles the extension; when the GPU is unavailable the numerical tests are skipped, and toolchain or compilation failures retain the error.

## Prerequisite Reading

First understand how grids, thread blocks, and threads are numbered, then map them onto one-dimensional elements.

- [Part 01 · 15 CUDA Execution Model](../01_Hardware_Math_and_Systems/15_CUDA_Execution_Model.md)
## Step 1: How threads map to output elements

A thread is an execution instance of a CUDA program, with its own index and local state. CUDA organizes threads into thread blocks (Block), and organizes these blocks into the grid (Grid) of one launch; a thread block is also called a CTA. Threads in the same block can cooperate through shared memory and intra-block synchronization. A Triton Program describes a logical division of work, not a CUDA thread, and the data block width is not directly equal to the number of threads. For a one-dimensional vector, each thread can be responsible for one output position. When the block number is $b$, each block has $T$ threads, and the thread number within the block is $t$, the global element index is $i=bT+t$.

For example, with 256 threads per block: block 0 handles positions 0–255, and block 1 starts at position 256. Thread 7 of block 1 corresponds to position 263, not position 7. Thread numbers in different blocks can be the same, but their global indices must differ so that each output has exactly one writer.

![Block start, intra-block offset, and vector tail](../public/04_CUDA_and_System_Optimization/cuda_vector_index_and_tail.svg)
## Step 2: How vector length matches the total thread count

When the vector length is $N$, launching $\lceil N/T\rceil$ blocks (rounded up) is required to cover all elements. A length of 1000 with a block size of 256 corresponds to four blocks and 1024 threads: indices 0–999 are valid, and 1000–1023 do not access memory. Launching one block too few misses the tail, while the extra threads must check their range before reading in and writing back.

The bounds check protects both input paths and the output. Guarding only the write-back can still read out of bounds first; letting every block handle the same local numbering produces duplicate writes. Consecutive valid threads differ by one in index, which shows that the logical addresses are contiguous, but the actual transactions and performance also depend on alignment, access width, and the device.
## Step 3: How submission order protects inputs and outputs

Preparing inputs, executing the addition, and consuming the output are dependent operations. A device execution stream (Stream) is an operation queue that organizes submission order; operations in the same stream execute in order, so the addition can read the inputs only after the preceding input preparation completes, and later consumers must read the result only after the addition writes it. If an extension ignores the stream the caller is using, it can bypass this order.

The device guard determines which GPU the operation happens on, and the current stream determines how it connects with PyTorch operations. Launch errors should be reported after the call; returning an output tensor does not require waiting for the whole device. Only when the host reads the result or measures completion time should it use a wait that covers the corresponding work. Thread indexing decides who writes, and execution dependencies decide when the result can be read; together they guarantee a correct output.
<a id="mechanism-practice"></a>

## Step 4: Implement and verify vector addition

Fill in the two named expressions in `build_cuda_source`, then call `vector_add_cuda`. The complete CUDA template, the current-device and current-stream launch, and the extension compilation cache are all provided; there is no need to modify this infrastructure. The exercise and the reference implementation use the same tests, and an unfilled variable reports the corresponding TODO when actually called.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `build_cuda_source` | Compute `index_expression` | Block start plus intra-block offset, exactly one writer per valid element | Multi-block inputs match the PyTorch result |
| TODO 2 / `build_cuda_source` | Compute `valid_expression` | Protect both reads and the output write-back at once | 1, 255, 256, 257, and 10000 elements plus output attributes |

```python
from functools import lru_cache
from string import Template
import torch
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

__global__ void vector_add_kernel(const float* x, const float* y, float* output, int64_t size) {
    int64_t index = $index_expression;
    if ($valid_expression) {
        output[index] = x[index] + y[index];
    }
}

torch::Tensor vector_add_cuda(torch::Tensor x, torch::Tensor y) {
    c10::cuda::CUDAGuard guard(x.device());
    auto output = torch::empty_like(x);
    constexpr int threads = 256;
    int blocks = (x.numel() + threads - 1) / threads;
    vector_add_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(), x.numel());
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
        name='tutorial_vector_add_v3',
        cpp_sources='torch::Tensor vector_add_cuda(torch::Tensor x, torch::Tensor y);',
        cuda_sources=source,
        functions=['vector_add_cuda'],
        with_cuda=True,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3'],
    )


def vector_add_cuda(x, y):
    """Add contiguous, non-empty one-dimensional FP32 CUDA tensors on the same device with the same shape."""
    if any(not value.is_cuda or value.ndim != 1 or value.dtype != torch.float32 or not value.is_contiguous() or value.numel() == 0 for value in (x, y)) or x.shape != y.shape or x.device != y.device:
        raise ValueError("输入须为同设备、同形状的连续非空一维 float32 CUDA 张量")
    extension = compile_cuda_source(build_cuda_source())
    return extension.vector_add_cuda(x, y)
```

## Tests

First check full-block, single-element, and tail-block inputs, then check the input constraints; additionally, prepare inputs, call the extension, and read the output in sequence on a non-default stream to verify the complete dependency chain.

```python
def test_cuda_vector_add():
    """Verify multi-block, tail-block, output attributes, input constraints, and calling-stream dependencies."""
    if not torch.cuda.is_available():
        print("SKIPPED: CUDA 向量加法需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    cases = (1, 255, 256, 257, 10000)
    for size in cases:
        x = torch.randn(size, device="cuda", dtype=torch.float32)
        y = torch.randn_like(x)
        actual = vector_add_cuda(x, y)
        torch.testing.assert_close(actual, x + y, atol=1e-6, rtol=1e-6)
        assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
        assert actual.data_ptr() not in (x.data_ptr(), y.data_ptr())

    reference = torch.ones(4, device="cuda")
    invalid_pairs = (
        (reference.cpu(), reference),
        (reference, reference[:3]),
        (reference.double(), reference.double()),
        (reference.reshape(2, 2), reference.reshape(2, 2)),
        (torch.ones(8, device="cuda")[::2], reference),
        (reference[:0], reference[:0]),
    )
    for x, y in invalid_pairs:
        try:
            vector_add_cuda(x, y)
        except ValueError:
            pass
        else:
            raise AssertionError("非法输入应在编译和启动前被拒绝")

    # Input preparation, the extension call, and consumption all sit on the caller's current stream; no device-level synchronization patches the dependencies.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.arange(10000, device="cuda", dtype=torch.float32)
        y = torch.full_like(x, 3)
        actual = vector_add_cuda(x, y)
        consumed = actual * 2
    stream.synchronize()
    torch.testing.assert_close(consumed, (x + y) * 2)
    print({"status": "passed", "numeric_cases": len(cases), "invalid_cases": len(invalid_pairs), "current_stream": "passed"})
    return {"status": "passed"}


test_cuda_vector_add()
```

---

🛑 **STOP HERE** 🛑

First complete the exercise section and run the tests, then look at the reference implementation.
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
    index_expression = "static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x"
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

__global__ void vector_add_kernel(const float* x, const float* y, float* output, int64_t size) {
    int64_t index = $index_expression;
    if ($valid_expression) {
        output[index] = x[index] + y[index];
    }
}

torch::Tensor vector_add_cuda(torch::Tensor x, torch::Tensor y) {
    c10::cuda::CUDAGuard guard(x.device());
    auto output = torch::empty_like(x);
    constexpr int threads = 256;
    int blocks = (x.numel() + threads - 1) / threads;
    vector_add_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(), x.numel());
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
        name='tutorial_vector_add_v3',
        cpp_sources='torch::Tensor vector_add_cuda(torch::Tensor x, torch::Tensor y);',
        cuda_sources=source,
        functions=['vector_add_cuda'],
        with_cuda=True,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3'],
    )


def vector_add_cuda(x, y):
    """Add contiguous, non-empty one-dimensional FP32 CUDA tensors on the same device with the same shape."""
    if any(not value.is_cuda or value.ndim != 1 or value.dtype != torch.float32 or not value.is_contiguous() or value.numel() == 0 for value in (x, y)) or x.shape != y.shape or x.device != y.device:
        raise ValueError("输入须为同设备、同形状的连续非空一维 float32 CUDA 张量")
    extension = compile_cuda_source(build_cuda_source())
    return extension.vector_add_cuda(x, y)
```


```python
# Reuse the same set of tests from the exercise section instead of writing a weaker answer test.
test_cuda_vector_add()
```

### Analysis

#### TODO 1: Combine the block start with the local offset into a global index

- Multiplying the block number by the number of threads per block gives the block start; add the thread number within the block. Cast to 64 bits before the multiplication so the intermediate index computation matches the length type.
- 10000 elements span several complete blocks; omitting the block start would make later blocks repeat the beginning, so elementwise comparison can therefore reveal the miscount.

#### TODO 2: Check the valid position before every access

- `index < size` covers both reads and the output write-back at once, so invalid threads in the tail block do not access data; guarding only the write-back could still read out of bounds first.
- The 255/256/257-element cases respectively check the boundary just below, exactly at, and beyond one block, and the single-element case further narrows the valid range. The non-default-stream test separately verifies the call dependencies of the launch skeleton, not performance evidence for this condition itself.


## Related Reading

Once the indices and bounds are correct, you can continue by analyzing the addresses of adjacent threads, or compare another way of expressing the tiling.

- [Part 04 · 02 Coalesced Memory Access](./02_CUDA_Global_Memory_Coalescing.md): how contiguous, misaligned, and strided addresses form different transaction ranges.
- [Part 03 · 01 Triton Vector Addition](../03_Triton_Kernels/01_Triton_Vector_Addition.md): compare explicit thread indexing with how Program/tile expresses a work range.