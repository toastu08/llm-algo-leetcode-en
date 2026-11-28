# 09. CUDA Async Copy Pipeline | CUDA 异步拷贝流水线
**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `CUDA C++`, `cuda::pipeline`, `Asynchronous copy` | **Audience:** learners who understand shared memory and asynchronous execution

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/09_CUDA_Async_Copy_Pipeline.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide
When the same thread processes several blocks of data in succession, it must first wait until the current block is readable, then compute the output; can it issue the copy of the next block before that wait? Two shared-memory buffers provide different locations for the current data and the next batch of data, but submitting a copy, waiting for completion, and overwriting again still have a strict order.

Tracing the data along the thread-exclusive buffer locations distinguishes the role of address rotation from that of phase completion. The numerical results check which batch of data was read; whether the wait is truly hidden still requires separately observing execution and elapsed time.

<a id="runtime-environment"></a>
## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [asynchronous copy problems and tests](#mechanism-practice); requires an NVIDIA GPU and CUDA PyTorch.
- **Toolchain condition:** a local CUDA Toolkit (`nvcc`) and a compatible C++ host compiler. The device-side `cuda::pipeline`/`cuda::memcpy_async` interfaces on this page require CUDA 11+; the hardware acceleration benefit also depends on the GPU architecture and alignment conditions.

## Prerequisite Reading
First understand the loading, consumption, and reuse of a shared-memory tile, then change the synchronous copy into an asynchronous copy with phase state.

- [06 Shared-Memory GEMM](./06_CUDA_Shared_Memory_Optimization.md)
## Step 1: After submitting a copy, when can you read it?

An asynchronous copy from global memory to shared memory (global→shared) is submitted first and completes later; the consumer must wait until the data is ready before reading it. `cuda::memcpy_async` works with the pipeline to record the submission batch and the completion progress. In the thread-level division of work, each thread moves and reads only its own location, maintains this progress itself, and the wait covers only the data submitted by this thread.

A thread-level pipeline and a block-level producer-consumer queue have different cooperation scopes. Two shared addresses only provide alternating storage locations and do not automatically form a block-level queue that manages two-slot capacity; if the code is changed so that multiple threads consume data moved by one another, the cross-thread completion and visibility relations must be re-established.

![Buffer rotation of a thread-level pipeline](../public/04_CUDA_and_System_Optimization/pipeline_thread_buffers.svg)

## Step 2: How do the two buffers rotate?

Each block processes at most 8 tiles, and each tile has 128 elements. Tile 0 is submitted first, and then the next tile is submitted before each round of consumption: the current data is placed in `tile % 2`, and the next batch is placed in the other buffer. Only after the computation finishes does the thread enter the next round that reuses the old address, so a later copy does not overwrite data it has not finished reading.

Each thread owns its buffer location exclusively, so address rotation together with the execution order of "read to the end first, then enter the next round" prevents overwriting. `consumer_release()` preserves the API order of the consumption phase; the two-slot capacity constraint is still guaranteed by the current rotation design, not established automatically by this thread-level call.

| Phase | Buffer 0 | Buffer 1 | Current thread's action |
| --- | --- | --- | --- |
| Fill | Submit tile 0 | Idle | Cannot read directly yet |
| First round | Wait for and consume tile 0 | Submit tile 1 | Issue the next batch first, then wait for the current batch |
| Middle round | Submit tile 2 | Wait for and consume tile 1 | Rotate the buffer addresses |
| Drain | Location of the last batch | No further batch submitted | Wait for and complete the final output |
## Step 3: How do you distinguish the tail block, the workload, and the overlap benefit?

When the input length is 1031, the first block processes the first 1024 elements, and the second block has only 7 valid elements left. The invalid tail positions are filled with zeros, each thread still submits and waits in the same rounds, and only legal coordinates are written in the end. Each block handles its own input range independently.

The two FP32 buffers occupy $2\times128\times4=1024$ bytes, that is, 1 KiB; each element is multiplied by only one constant, the computation is very short, and the cost of preparation and waiting may cancel out the overlap benefit. Calling an asynchronous API does not mean that copy-compute overlap has been measured, nor that TMA is used. Numerical results across tiles, blocks, and the tail block show whether the data path is correct; the generated instructions, the elapsed time, and the degree of overlap need to be checked separately.

![In-block coverage of eight tiles and a seven-element tail block](../public/04_CUDA_and_System_Optimization/09_pipeline_block_tile_coverage.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement submission, waiting, and consumption

Complete the submission of the initial tile and the next tile, as well as waiting for and consuming the current tile. Keep the given thread-level division of work, and use buffer rotation to guarantee the read/write order. Fill in the CUDA fragment at the variable hints in `build_cuda_source()`, keeping the given template and launcher; when a gap is `None`, the actual test stops at the corresponding TODO, and after filling it in the code is compiled and the output checked.


| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `build_cuda_source` → `pipeline_kernel` | Submit the initial tile | Asynchronously move valid elements and fill invalid positions with zeros; commit the batch | Comparison of the first-round output with PyTorch |
| TODO 2 / `build_cuda_source` → `pipeline_kernel` | Submit the next tile | Use the other buffer only when the next tile exists | Results for multiple tiles and the second block |
| TODO 3 / `build_cuda_source` → `pipeline_kernel` | Wait, consume, and end the phase | Completion notification precedes the read, and only valid output is written | Comparison across buffers, blocks, the tail block, and several scale factors |

```python
import torch
from functools import lru_cache
from string import Template
from torch.utils.cpp_extension import load_inline

import math
```


```python
def build_cuda_source():
    """Assemble the CUDA source; gaps are reported when the actual test calls it."""
    # ==========================================
    # TODO 1: Submit the initial tile
    # Purpose: use base, n, tid, pipe, and tile_buffer; fill invalid positions with zeros and commit the batch.
    # first_submit = r"""???"""
    # ==========================================
    first_submit = None
    if first_submit is None:
        raise NotImplementedError("TODO 1：请填写 first_submit")
    # ==========================================
    # TODO 2: Submit the next tile early
    # Purpose: first check whether the next tile exists, then write to the other buffer; preserve the submission order.
    # next_submit = r"""???"""
    # ==========================================
    next_submit = None
    if next_submit is None:
        raise NotImplementedError("TODO 2：请填写 next_submit")
    # ==========================================
    # TODO 3: Wait for and consume the current tile
    # Purpose: after the wait completes, read tile % 2, write only legal output, and then end the consumption phase.
    # consume_statements = r"""???"""
    # ==========================================
    consume_statements = None
    if consume_statements is None:
        raise NotImplementedError("TODO 3：请填写 consume_statements")
    template = r'''
#include <torch/extension.h>
#include <cuda/pipeline>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

constexpr int BLOCK = 128;
__global__ void pipeline_kernel(const float* input, float* output, int n, float scale) {
    __shared__ float tile_buffer[2][BLOCK];
    int tid = threadIdx.x;
    int base = blockIdx.x * BLOCK * 8 + tid;
    int remaining = n - blockIdx.x * BLOCK * 8;
    int tile_count = (remaining + BLOCK - 1) / BLOCK;
    if (tile_count > 8) tile_count = 8;
    cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();
    $first_submit

    for (int tile = 0; tile < tile_count; ++tile) {
        $next_submit
        $consume_statements
    }
}

torch::Tensor pipeline_cuda(torch::Tensor input, double scale) {
    c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty_like(input);
    int blocks = (input.numel() + BLOCK * 8 - 1) / (BLOCK * 8);
    pipeline_kernel<<<blocks, BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(input.data_ptr<float>(), output.data_ptr<float>(), input.numel(), static_cast<float>(scale));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''
    return Template(template).substitute(
        first_submit=first_submit,
        next_submit=next_submit,
        consume_statements=consume_statements,
    )


@lru_cache(maxsize=1)
def compile_cuda_source(source):
    """Cache the extension by the full source and do not check the TODO comments in the source."""
    return load_inline(
        name='tutorial_async_copy_v2',
        cpp_sources='torch::Tensor pipeline_cuda(torch::Tensor input, double scale);',
        cuda_sources=source,
        functions=['pipeline_cuda'],
        with_cuda=True,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3'],
    )


def pipeline_cuda(x, scale):
    """Move one-dimensional FP32 data with a thread-level pipeline and scale it."""
    if not x.is_cuda or x.ndim != 1 or x.dtype != torch.float32 or not x.is_contiguous() or x.numel() == 0:
        raise ValueError("本节要求连续、非空的一维 float32 CUDA 输入")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("缩放系数必须是可表示为有限 FP32 的实数")
    extension = compile_cuda_source(build_cuda_source())
    return extension.pipeline_cuda(x, float(scale))
```

## Correctness Tests


```python
def test_async_copy_pipeline():
    """Check buffer rotation, multiple blocks, the tail block, scale factors, input constraints, and the current stream."""
    if not torch.cuda.is_available():
        print("SKIPPED: 异步拷贝核对需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    sizes = (1, 127, 128, 129, 1024, 1031, 2048, 2051)
    numeric_cases = 0
    for size in sizes:
        for scale in (0, -0.5, 1.75):
            # Values differ by position; reading the first block repeatedly cannot pass as correct rotation.
            x = torch.randn(size, device="cuda", dtype=torch.float32)
            actual = pipeline_cuda(x, scale)
            torch.testing.assert_close(actual, x * scale, atol=0, rtol=0)
            assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
            numeric_cases += 1
    valid = torch.ones(16, device="cuda")
    invalid_inputs = (valid.cpu(), valid.double(), valid[::2], valid.reshape(4, 4), valid[:0])
    for x in invalid_inputs:
        try:
            pipeline_cuda(x, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("非法流水输入应被拒绝")
    invalid_scales = (True, "1", float("nan"), float("inf"), 1e40)
    for scale in invalid_scales:
        try:
            pipeline_cuda(valid, scale)
        except ValueError:
            pass
        else:
            raise AssertionError("非法缩放系数应被拒绝")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.arange(1031, device="cuda", dtype=torch.float32)
        consumed = pipeline_cuda(x, -0.5) + 1
    stream.synchronize()
    torch.testing.assert_close(consumed, x * -0.5 + 1, atol=0, rtol=0)
    print({"status": "passed", "numeric_cases": numeric_cases,
           "invalid_cases": len(invalid_inputs) + len(invalid_scales), "current_stream": "passed"})
    return {"status": "passed"}


test_async_copy_pipeline()
```

---
> Complete the problem section first, then run the tests and look at the reference implementation.

## Reference Code and Analysis

### Code


```python
def build_cuda_source():
    """Assemble the CUDA source; gaps are reported when the actual test calls it."""
    # ==========================================
    # TODO 1: Submit the initial tile
    # Purpose: use base, n, tid, pipe, and tile_buffer; fill invalid positions with zeros and commit the batch.
    # first_submit = r"""???"""
    # ==========================================
    first_submit = r"""
int first = base;
    pipe.producer_acquire();
    if (first < n) cuda::memcpy_async(&tile_buffer[0][tid], input + first, sizeof(float), pipe);
    else tile_buffer[0][tid] = 0.0f;
    pipe.producer_commit();
"""
    if first_submit is None:
        raise NotImplementedError("TODO 1：请填写 first_submit")
    # ==========================================
    # TODO 2: Submit the next tile early
    # Purpose: first check whether the next tile exists, then write to the other buffer; preserve the submission order.
    # next_submit = r"""???"""
    # ==========================================
    next_submit = r"""
int next_tile = tile + 1;
        int next_index = base + next_tile * BLOCK;
        if (next_tile < tile_count) {
            pipe.producer_acquire();
            if (next_index < n) cuda::memcpy_async(&tile_buffer[next_tile % 2][tid], input + next_index, sizeof(float), pipe);
            else tile_buffer[next_tile % 2][tid] = 0.0f;
            pipe.producer_commit();
        }
"""
    if next_submit is None:
        raise NotImplementedError("TODO 2：请填写 next_submit")
    # ==========================================
    # TODO 3: Wait for and consume the current tile
    # Purpose: after the wait completes, read tile % 2, write only legal output, and then end the consumption phase.
    # consume_statements = r"""???"""
    # ==========================================
    consume_statements = r"""
pipe.consumer_wait();
        int current = base + tile * BLOCK;
        if (current < n) output[current] = tile_buffer[tile % 2][tid] * scale;
        pipe.consumer_release();
"""
    if consume_statements is None:
        raise NotImplementedError("TODO 3：请填写 consume_statements")
    template = r'''
#include <torch/extension.h>
#include <cuda/pipeline>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

constexpr int BLOCK = 128;
__global__ void pipeline_kernel(const float* input, float* output, int n, float scale) {
    __shared__ float tile_buffer[2][BLOCK];
    int tid = threadIdx.x;
    int base = blockIdx.x * BLOCK * 8 + tid;
    int remaining = n - blockIdx.x * BLOCK * 8;
    int tile_count = (remaining + BLOCK - 1) / BLOCK;
    if (tile_count > 8) tile_count = 8;
    cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();
    $first_submit

    for (int tile = 0; tile < tile_count; ++tile) {
        $next_submit
        $consume_statements
    }
}

torch::Tensor pipeline_cuda(torch::Tensor input, double scale) {
    c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty_like(input);
    int blocks = (input.numel() + BLOCK * 8 - 1) / (BLOCK * 8);
    pipeline_kernel<<<blocks, BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(input.data_ptr<float>(), output.data_ptr<float>(), input.numel(), static_cast<float>(scale));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''
    return Template(template).substitute(
        first_submit=first_submit,
        next_submit=next_submit,
        consume_statements=consume_statements,
    )


@lru_cache(maxsize=1)
def compile_cuda_source(source):
    """Cache the extension by the full source and do not check the TODO comments in the source."""
    return load_inline(
        name='tutorial_async_copy_v2',
        cpp_sources='torch::Tensor pipeline_cuda(torch::Tensor input, double scale);',
        cuda_sources=source,
        functions=['pipeline_cuda'],
        with_cuda=True,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3'],
    )


def pipeline_cuda(x, scale):
    """Move one-dimensional FP32 data with a thread-level pipeline and scale it."""
    if not x.is_cuda or x.ndim != 1 or x.dtype != torch.float32 or not x.is_contiguous() or x.numel() == 0:
        raise ValueError("本节要求连续、非空的一维 float32 CUDA 输入")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("缩放系数必须是可表示为有限 FP32 的实数")
    extension = compile_cuda_source(build_cuda_source())
    return extension.pipeline_cuda(x, float(scale))
```

### Analysis

#### TODO 1: Submit the first batch of data up front

- Prepare buffer 0 before the consumption loop starts, and submit this thread's initial copy; fill invalid positions with zeros without issuing an out-of-bounds copy, while still preserving the phase submission order.
- The 1/127/128-element cases check a very short tail block, less than one block, and a complete tile. Checking the output element by element helps detect an unprepared first batch, but access safety still needs to be reviewed together with the boundary conditions before submission.

#### TODO 2: Issue the next batch early

- Submit only when the next tile exists, and use `next_tile % 2` to select the other buffer; when the old address is reused later, this thread has already finished consuming the old data.
- The 129-element case enters the second tile, and 1031 elements add the tail of the second block; random values at different positions can expose repeated reads of the first tile or a misaligned buffer rotation.

#### TODO 3: Wait until readable before using the data

- `consumer_wait()` first waits until the data submitted by this thread is readable, then takes the value from the current slot, scales it, writes it to a legal position, and finally ends the consumption phase; it is not a common barrier for consumers in other threads.
- Zero, negative, and non-integer factors check the computation, and a non-default stream separately checks the preparation and consumption dependencies. The numerical test does not measure the overlap ratio; changing to shared loading within a block still requires re-establishing cross-thread visibility.

## Related Reading

Continue by reviewing the scope and phase semantics of the pipeline, or compare a pipeline inside the kernel with a host-device pipeline.

- [CUDA Programming Guide: Pipelines](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html): the difference between thread-level and block-level pipelines.
- [08 Asynchronous Prefetch and Double Buffering](./08_Async_Data_Prefetch_and_Double_Buffering.md): the time model of fill, steady state, and drain.
