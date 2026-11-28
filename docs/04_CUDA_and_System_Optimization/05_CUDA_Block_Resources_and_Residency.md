# 05. CUDA Block Resources and Residency | CUDA 线程块资源与驻留权衡

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `CUDA`, `shared memory`, `residency upper bound` | **Audience:** learners who understand thread blocks and shared memory and are preparing to analyze kernel resource limits

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/05_CUDA_Block_Resources_and_Residency.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

When a GEMM sub-tile grows, input reuse increases, but it is not necessarily faster: the threads, registers, and shared memory each block needs at the same time may also increase, and the parallel tasks the device can accommodate change accordingly.

To separate these effects, you can first keep the computation and thread count fixed and change only the shared memory reserved per block, then compare the capacity upper bound, the CUDA query, and the elapsed time. This shows why “whether the request is legal,” “how many blocks can be resident at most,” and “how fast it actually is” are three different questions.

<a id="runtime-environment"></a>
## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [resource derivation and CUDA queries](#mechanism-practice). A CPU can first check the resource formulas; the full exercise also needs a GPU to read device and function resources.
- **Independent experiment (optional):** run [Step 5](#gpu-experiment); the environment and fixed workload are described in [5.1](#gpu-experiment-setup). Reading a record still requires the framework imports already present on this page.
- **Toolchain requirements:** an NVIDIA GPU, CUDA PyTorch, a local CUDA Toolkit (`nvcc`), and a compatible C++ compiler. This page uses the default shared-memory limits of the device and the function; opt-in means enabling a larger per-block allowance through an explicit setting, and this page keeps the default setting.

## Prerequisite Reading

First understand thread blocks, warps, and shared-memory capacity, then derive per-block resources; implementing a GEMM first is not required.

- [01. CUDA Kernel Introduction](./01_CUDA_Custom_Kernel_Intro.md): thread indexing, thread blocks, and boundaries.
- [Part 01 · 16: Warp, Block, and Shared Memory](../01_Hardware_Math_and_Systems/16_Warp_Block_SharedMemory_Basics.md): execution hierarchy and on-chip storage.
## Step 1: Why the same computation yields different residency counts

Before a streaming multiprocessor (SM) executes a thread block (Block), it must allocate resources such as thread/warp slots, registers, and shared memory to that block. These resources are usually held until the block finishes; blocks that have not yet obtained resources remain in the grid waiting to be scheduled, rather than all executing at the same time just because the grid is large enough. Increasing the per-block demand may let the same SM hold fewer blocks. In a one-thread-per-output FP32 GEMM, a 16×16 sub-tile needs 256 threads and 2 KiB of two-way input buffering, while 32×32 needs 1024 threads and 8 KiB; the division of computation and the register demand change as well, so the elapsed-time difference between the two cannot be attributed entirely to residency.

Take the case where each active thread computes $y_i=1.5x_i+0.25$, with the per-block thread count, code, and input held fixed. The dynamic shared memory additionally reserved at launch does not take part in the arithmetic; it only isolates the effect of “reserved capacity” on residency, so it adds no shared-data loading or synchronization work. The figure assumes that an SM has 64 KiB of shared memory and 2048 thread slots, which does not represent this machine's specifications; a real analysis must read the target device's capacities.

![How shared-memory reservation changes the number of resident blocks under a fixed computation](../public/04_CUDA_and_System_Optimization/block_resources_residency.svg)

## Step 2: How to compute several resource upper bounds together

A block has $T$ threads, a warp has $W$ thread slots, and $W_b=\lceil T/W\rceil$ warps are needed; the thread slots actually occupied are counted as $W_bW$. For example, 33 threads still need two 32-slot warps, and two underfilled blocks cannot be merged into three warps. For shared memory, the static bytes and the dynamic reservation for this launch are first added to obtain the per-block user demand $S_b$. Let the SM thread-slot capacity be $T_{\mathrm{SM}}$, the shared-memory capacity be $S_{\mathrm{SM}}$, and the maximum number of resident blocks be $B_{\max}$. First check that the single-block request satisfies the launch limits of the device and the compiled function, then take the minimum of the three capacity constraints; when $S_b=0$, ignore the shared-memory term, do not divide by zero, and do not treat it as a zero-block upper bound.

$$
B_{\mathrm{upper}}=
\min\left(
\left\lfloor\frac{T_{\mathrm{SM}}}{W_bW}\right\rfloor,
B_{\max},
\left\lfloor\frac{S_{\mathrm{SM}}}{S_b}\right\rfloor
\right).
$$

With the assumed 2048 thread slots, 64 KiB of shared memory, and at most 16 blocks, 256 threads per block gives a thread upper bound of 8 blocks; at 8 KiB per block, shared memory likewise allows 8 blocks, so the two are tied; at 16 KiB per block, only 4 blocks are allowed. This model does not account for register allocation granularity, driver-reserved shared space, and similar conditions, so it is only a simplified upper bound; when the real CUDA prediction is smaller, the gap should still be explained in terms of function resources.

![Thread slots, block count, and shared memory jointly limit the residency upper bound](../public/04_CUDA_and_System_Optimization/05_residency_constraint_intersection.svg)

## Step 3: How the predicted residency ratio relates to actual speed

The CUDA occupancy query returns a prediction of the number of resident blocks based on the target function, the block size, and the dynamic shared memory; the active-warp ratio derived from it is still a theoretical residency ratio, not a measurement of the average active warps at runtime. You can also read the function's register count, static shared memory, local memory size, and the device limits, but do not treat “register count times thread count” directly as an exact allocation amount, and do not assert that register spilling occurred based only on the local memory field.

More runnable warps may help hide waits, but after reaching sufficient parallelism, the kernel may also be limited by bandwidth, instruction throughput, or other factors. A fixed computation with repeated timing rounds can check this trade-off, rather than equating the highest residency ratio with the fastest speed. After changing devices, you must also re-check the supported paths and resources according to [GPU Architecture and Device Capabilities](../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.md); you cannot carry over another model's budget or infer the number of blocks per launch directly from the SM count.

| Result | How to check it | What it can answer |
| --- | --- | --- |
| Simplified residency upper bound | Integer constraints on threads/warps, block count, and user shared memory | Which term is tightest in the simplified model, and whether they are tied |
| CUDA residency prediction | Call the occupancy API on the same compiled kernel | How many blocks can be resident at most after accounting for the actual function resources |
| GPU elapsed time | Independent repeated CUDA event windows | Whether changes in reservation are accompanied by timing changes under a fixed workload |
| achieved occupancy | Requires runtime collection | Cannot be filled in as a measured value from the first two rows |
<a id="mechanism-practice"></a>

## Step 4: Compute resources, screen launch conditions, and derive the residency upper bound

Complete three CPU functions and use them for real CUDA queries. The fixed kernel, extension compilation, device reads, and timing skeleton are all provided. All memory amounts in the problems are in bytes; KiB numbers cannot be fed directly into the capacity formulas.

The GPU part fixes 256 threads per block and checks the results for several shared-memory reservations within the default limit. Over-limit requests should be rejected before launch; without a GPU, only the CPU derivation passing is recorded.


| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `block_resources` | Compute the warp count and the shared bytes per block | Round warps up; add static and dynamic shared memory | 33 threads, nonzero static/dynamic demand, and invalid input |
| TODO 2 / `launch_admissible` | Check the device and function per-block limits together | Threads, dynamic shared amount, and total shared amount are all legal | Exactly at the limit, function thread overflow, and total shared overflow |
| TODO 3 / `residency_upper_bound` | Combine the upper bounds and keep tied limits | Take the minimum; when there is no shared demand, leave that term unbounded; do not admit illegal requests | Scenarios where threads, block count, or shared memory dominate and where they tie, then compare with real CUDA queries |


```python
from datetime import datetime, timezone
import hashlib
from functools import lru_cache
import json
import math
from pathlib import Path
import statistics
import subprocess

import torch
from torch.utils.cpp_extension import CUDA_HOME, get_cxx_compiler, load_inline

from tools.project_runtime import resolve_project_root, save_json_record_once

```


```python
def block_resources(threads, static_bytes, dynamic_bytes, warp_size):
    """Compute the logical warp count and user shared-memory bytes of one block."""
    for name, value in (("threads", threads), ("warp_size", warp_size)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 必须是正整数")
    for name, value in (("static_bytes", static_bytes), ("dynamic_bytes", dynamic_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} 必须是非负整数")
    # ==========================================
    # TODO 1: Compute warp slots and shared bytes per block
    # Purpose: a partial warp still occupies one warp, and static and dynamic shared memory coexist.
    # warps = ???
    # shared_bytes = ???
    # ==========================================
    warps = None
    shared_bytes = None
    if warps is None or shared_bytes is None:
        raise NotImplementedError("TODO 1：请填写 warps 和 shared_bytes")
    return {
        "threads": threads, "warps": warps, "warp_size": warp_size,
        "thread_slots": warps * warp_size,
        "static_shared_bytes": static_bytes, "dynamic_shared_bytes": dynamic_bytes,
        "shared_bytes": shared_bytes,
    }


def launch_admissible(resources, info):
    """Screen a single-block request under the default shared-memory configuration of the current device and function."""
    # ==========================================
    # TODO 2: Check the device limit and the function limit together
    # Purpose: do not look only at the total SM capacity, and do not treat the function's dynamic capacity as the total capacity.
    # legal = ???  # Check threads, dynamic shared bytes, and the sum of static and dynamic shared bytes.
    # ==========================================
    legal = None
    if legal is None:
        raise NotImplementedError("TODO 2：请填写 legal")
    return legal


def residency_upper_bound(resources, info):
    """Return the residency upper bound using only warp/thread, block-count, and shared-memory constraints."""
    if not launch_admissible(resources, info):
        return {
            "admitted": False, "blocks_upper_bound": 0, "warps_upper_bound": 0,
            "occupancy_upper_bound": 0.0, "resource_bounds": {},
            "limiting_resources": ["launch_constraints"],
        }
    # ==========================================
    # TODO 3: Combine the upper bounds and keep tied limits
    # Purpose: take the minimum of the jointly feasible counts; when there is no shared-memory demand, that term imposes no limit.
    # bounds = {"thread_slots": ???, "block_slots": ???, "shared_memory": ???}
    # blocks = ???
    # limiting = ???  # Collect the names of all resources that reach the minimum.
    # ==========================================
    bounds = None
    blocks = None
    limiting = None
    if bounds is None or blocks is None or limiting is None:
        raise NotImplementedError("TODO 3：请填写 bounds、blocks 和 limiting")
    max_warps = info["max_threads_per_sm"] // resources["warp_size"]
    return {
        "admitted": True, "blocks_upper_bound": blocks,
        "warps_upper_bound": blocks * resources["warps"],
        "occupancy_upper_bound": blocks * resources["warps"] / max_warps,
        "resource_bounds": bounds, "limiting_resources": limiting,
    }


CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <map>
#include <string>
#include <cstdint>

constexpr int THREADS = 256;

// 计算、线程配置和编译产物固定；动态共享内存只在启动参数中预留，不参与计算。
__global__ __launch_bounds__(THREADS) void residency_scale_kernel(
        const float* input, float* output, int64_t n) {
    int64_t index = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
    if (index < n) output[index] = input[index] * 1.5f + 0.25f;
}

void check_input(const torch::Tensor& input) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.is_contiguous() && input.dim() == 1 && input.numel() > 0,
                "input must be a nonempty contiguous vector");
}

std::map<std::string, int64_t> residency_info(torch::Tensor input) {
    check_input(input);
    c10::cuda::CUDAGuard guard(input.device());
    cudaDeviceProp prop{};
    cudaFuncAttributes attr{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, input.get_device()));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, residency_scale_kernel));
    int runtime_version = 0;
    C10_CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
    return {
        {"warp_size", prop.warpSize},
        {"max_threads_per_sm", prop.maxThreadsPerMultiProcessor},
        {"max_blocks_per_sm", prop.maxBlocksPerMultiProcessor},
        {"device_max_threads_per_block", prop.maxThreadsPerBlock},
        {"shared_bytes_per_sm", static_cast<int64_t>(prop.sharedMemPerMultiprocessor)},
        {"device_shared_bytes_per_block", static_cast<int64_t>(prop.sharedMemPerBlock)},
        {"reserved_shared_bytes_per_block", static_cast<int64_t>(prop.reservedSharedMemPerBlock)},
        {"registers_per_sm", prop.regsPerMultiprocessor},
        {"function_max_threads_per_block", attr.maxThreadsPerBlock},
        {"function_static_shared_bytes", static_cast<int64_t>(attr.sharedSizeBytes)},
        {"function_max_dynamic_shared_bytes", attr.maxDynamicSharedSizeBytes},
        {"registers_per_thread", attr.numRegs},
        {"local_bytes_per_thread", static_cast<int64_t>(attr.localSizeBytes)},
        {"binary_version", attr.binaryVersion},
        {"runtime_version", runtime_version},
        {"threads", THREADS},
    };
}

int64_t residency_query(torch::Tensor input, int64_t dynamic_bytes) {
    check_input(input);
    c10::cuda::CUDAGuard guard(input.device());
    auto info = residency_info(input);
    TORCH_CHECK(dynamic_bytes >= 0 &&
                dynamic_bytes <= info.at("function_max_dynamic_shared_bytes") &&
                dynamic_bytes + info.at("function_static_shared_bytes") <=
                    info.at("device_shared_bytes_per_block"),
                "dynamic shared-memory request exceeds the default launch limit");
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, residency_scale_kernel, THREADS, static_cast<size_t>(dynamic_bytes)));
    return blocks;
}

torch::Tensor residency_run(torch::Tensor input, int64_t dynamic_bytes) {
    check_input(input);
    c10::cuda::CUDAGuard guard(input.device());
    // C++ 也检查请求，Python 题目判断错误不能导致非法启动。
    TORCH_CHECK(residency_query(input, dynamic_bytes) > 0, "no resident block predicted");
    auto output = torch::empty_like(input);
    const int blocks = static_cast<int>((input.numel() + THREADS - 1) / THREADS);
    residency_scale_kernel<<<blocks, THREADS, static_cast<size_t>(dynamic_bytes),
                             at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

double residency_measure(torch::Tensor input, int64_t dynamic_bytes,
                         int64_t iterations, int64_t warmup) {
    check_input(input);
    c10::cuda::CUDAGuard guard(input.device());
    TORCH_CHECK(iterations > 0 && warmup >= 0, "invalid measurement counts");
    TORCH_CHECK(residency_query(input, dynamic_bytes) > 0, "no resident block predicted");
    auto output = torch::empty_like(input);
    const int blocks = static_cast<int>((input.numel() + THREADS - 1) / THREADS);
    auto stream = at::cuda::getCurrentCUDAStream();
    for (int64_t i = 0; i < warmup; ++i) {
        residency_scale_kernel<<<blocks, THREADS, static_cast<size_t>(dynamic_bytes), stream>>>(
            input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    c10::cuda::CUDAEvent start(cudaEventDefault), end(cudaEventDefault);
    start.record(stream);
    for (int64_t i = 0; i < iterations; ++i) {
        residency_scale_kernel<<<blocks, THREADS, static_cast<size_t>(dynamic_bytes), stream>>>(
            input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    }
    end.record(stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    end.synchronize();
    return start.elapsed_time(end) / iterations;
}
'''
CPP_SOURCE = r'''
#include <map>
#include <string>
#include <cstdint>
std::map<std::string, int64_t> residency_info(torch::Tensor input);
int64_t residency_query(torch::Tensor input, int64_t dynamic_bytes);
torch::Tensor residency_run(torch::Tensor input, int64_t dynamic_bytes);
double residency_measure(torch::Tensor input, int64_t dynamic_bytes, int64_t iterations, int64_t warmup);
'''


@lru_cache(maxsize=1)
def load_residency_extension():
    """Compile the fixed kernel on this page lazily; does not change the shared-memory opt-in or register options."""
    return load_inline(
        name="cuda_block_residency_v1", cpp_sources=CPP_SOURCE,
        cuda_sources=CUDA_SOURCE,
        functions=["residency_info", "residency_query", "residency_run", "residency_measure"],
        with_cuda=True, extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
    )


def inspect_request(x, dynamic_bytes):
    """Apply the exercise's resource screening and upper bound to an actual input and occupancy query."""
    extension = load_residency_extension()
    info = extension.residency_info(x)
    resources = block_resources(
        info["threads"], info["function_static_shared_bytes"], dynamic_bytes, info["warp_size"]
    )
    model = residency_upper_bound(resources, info)
    if not model["admitted"]:
        raise ValueError("请求超过当前设备／函数的默认启动上限")
    api_blocks = extension.residency_query(x, dynamic_bytes)
    if not 0 < api_blocks <= model["blocks_upper_bound"]:
        raise AssertionError("CUDA 查询不在当前简化上界内，请复核模型和设备字段")
    max_warps = info["max_threads_per_sm"] // info["warp_size"]
    return {
        "dynamic_shared_bytes": dynamic_bytes,
        "resources": resources, "model": model,
        "cuda_blocks_per_sm": api_blocks,
        "cuda_theoretical_occupancy": api_blocks * resources["warps"] / max_warps,
    }


def reserved_scale(x, dynamic_bytes):
    """Compute 1.5*x+0.25 in the same kernel, changing only the dynamic shared-memory reservation."""
    record = inspect_request(x, dynamic_bytes)
    output = load_residency_extension().residency_run(x, dynamic_bytes)
    return output, record


def available_reservations(info):
    """Choose representative reservations within the default configuration; do not adjust the opt-in just to widen the experiment."""
    cap = min(
        info["function_max_dynamic_shared_bytes"],
        info["device_shared_bytes_per_block"] - info["function_static_shared_bytes"],
    )
    requests = [value for value in (0, 8192, 16384, 32768, 49152) if value <= cap]
    if len(requests) < 3:
        raise RuntimeError("默认动态共享内存范围不足三档，请先核对设备与函数限制")
    return requests


def runtime_versions():
    """Record the current driver, toolchain, and Python build; do not pass off supported versions as installed versions."""
    if CUDA_HOME is None:
        raise RuntimeError("找不到 CUDA_HOME，请先检查本机工具链")
    return {
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "nvcc": subprocess.check_output(
            [str(Path(CUDA_HOME) / "bin" / "nvcc"), "--version"], text=True
        ).strip(),
        "cxx": subprocess.check_output([get_cxx_compiler(), "--version"], text=True).splitlines()[0],
        "driver_versions": sorted(set(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines())),
    }

```

## Correctness and Resource Checks


```python
def synthetic_info():
    """Provide test capacities that do not depend on a device; all memory units are bytes."""
    return {
        "warp_size": 32, "max_threads_per_sm": 2048, "max_blocks_per_sm": 16,
        "device_max_threads_per_block": 1024, "function_max_threads_per_block": 256,
        "shared_bytes_per_sm": 65536, "device_shared_bytes_per_block": 49152,
        "function_static_shared_bytes": 0, "function_max_dynamic_shared_bytes": 49152,
    }


def test_residency():
    """Check resource rounding, legality, upper bounds, and real CUDA queries and outputs."""
    info = synthetic_info()
    r = block_resources(33, 4096, 8192, 32)
    assert r["warps"] == 2 and r["thread_slots"] == 64 and r["shared_bytes"] == 12288
    assert launch_admissible(r, info)
    zero = residency_upper_bound(block_resources(256, 0, 0, 32), info)
    assert zero["blocks_upper_bound"] == 8 and zero["resource_bounds"]["shared_memory"] is None
    assert zero["limiting_resources"] == ["thread_slots"]
    tied = residency_upper_bound(block_resources(256, 0, 8192, 32), info)
    assert tied["blocks_upper_bound"] == 8
    assert tied["limiting_resources"] == ["shared_memory", "thread_slots"]
    assert residency_upper_bound(block_resources(256, 0, 16384, 32), info)["blocks_upper_bound"] == 4
    assert residency_upper_bound(block_resources(256, 4096, 8192, 32), info)["blocks_upper_bound"] == 5
    assert residency_upper_bound(block_resources(32, 0, 0, 32), info)["limiting_resources"] == ["block_slots"]

    # Expose the error of omitting the warp round-up.
    many_blocks = dict(info, max_blocks_per_sm=64)
    partial = residency_upper_bound(block_resources(33, 0, 0, 32), many_blocks)
    assert partial["blocks_upper_bound"] == 32 and partial["occupancy_upper_bound"] == 1.0
    assert launch_admissible(block_resources(256, 0, 49152, 32), info)
    for resources in (
        block_resources(257, 0, 0, 32),        # Does not exceed the device thread limit but exceeds the function limit
        block_resources(256, 0, 49153, 32),   # Default dynamic/per-block shared memory exceeded
        block_resources(256, 4096, 49152, 32),# Dynamic amount legal, but total shared memory exceeded
    ):
        assert not launch_admissible(resources, info)
        rejected = residency_upper_bound(resources, info)
        assert not rejected["admitted"] and rejected["blocks_upper_bound"] == 0
    for args in ((0, 0, 0, 32), (256, -1, 0, 32), (256, 0, -1, 32), (256, 0, 0, 0)):
        try:
            block_resources(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"未拒绝非法资源 {args}")
    print("PASS: CPU 资源、启动条件、并列限制及 warp 取整核对通过。")
    if not torch.cuda.is_available():
        print("SKIPPED: GPU 资源查询和输出核对需要 NVIDIA GPU 与 CUDA 工具链。")
        return {"status": "skipped", "cpu_model": "passed"}

    torch.manual_seed(31)
    extension = load_residency_extension()
    probe = torch.randn(1025, device="cuda", dtype=torch.float32)
    actual_info = extension.residency_info(probe)
    requests = available_reservations(actual_info)
    rows = []
    for dynamic_bytes in requests:
        before = extension.residency_info(probe)
        for size in (1, 256, 257, 1025):
            x = torch.randn(size, device="cuda", dtype=torch.float32)
            actual, record = reserved_scale(x, dynamic_bytes)
            expected = x * 1.5 + 0.25
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
            assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
        assert extension.residency_info(probe) == before == actual_info
        rows.append(record)
    assert all(
        left["cuda_blocks_per_sm"] >= right["cuda_blocks_per_sm"]
        for left, right in zip(rows, rows[1:])
    )
    cap = min(
        actual_info["function_max_dynamic_shared_bytes"],
        actual_info["device_shared_bytes_per_block"] - actual_info["function_static_shared_bytes"],
    )
    try:
        reserved_scale(probe, cap + 1)
    except ValueError:
        pass
    else:
        raise AssertionError("超限请求应在实际启动前拒绝")
    report = {
        "status": "passed", "evidence_scope": "resource_bounds_and_cuda_query",
        "device": torch.cuda.get_device_name(0), "versions": runtime_versions(),
        "cuda_resource_info": actual_info, "cases_per_reservation": 4,
        "rows": rows, "achieved_occupancy": None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


test_residency()

```

---
> Complete the problem section and run the tests first, then look at the reference implementation.

## Reference Code and Analysis

### Code


```python
def block_resources(threads, static_bytes, dynamic_bytes, warp_size):
    """Compute the logical warp count and user shared-memory bytes of one block."""
    for name, value in (("threads", threads), ("warp_size", warp_size)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 必须是正整数")
    for name, value in (("static_bytes", static_bytes), ("dynamic_bytes", dynamic_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} 必须是非负整数")
    # ==========================================
    # TODO 1: Compute warp slots and shared bytes per block
    # Purpose: a partial warp still occupies one warp, and static and dynamic shared memory coexist.
    # warps = ???
    # shared_bytes = ???
    # ==========================================
    warps = (threads + warp_size - 1) // warp_size
    shared_bytes = static_bytes + dynamic_bytes
    if warps is None or shared_bytes is None:
        raise NotImplementedError("TODO 1：请填写 warps 和 shared_bytes")
    return {
        "threads": threads, "warps": warps, "warp_size": warp_size,
        "thread_slots": warps * warp_size,
        "static_shared_bytes": static_bytes, "dynamic_shared_bytes": dynamic_bytes,
        "shared_bytes": shared_bytes,
    }


def launch_admissible(resources, info):
    """Screen a single-block request under the default shared-memory configuration of the current device and function."""
    # ==========================================
    # TODO 2: Check the device limit and the function limit together
    # Purpose: do not look only at the total SM capacity, and do not treat the function's dynamic capacity as the total capacity.
    # legal = ???  # Check threads, dynamic shared bytes, and the sum of static and dynamic shared bytes.
    # ==========================================
    legal = (
        resources["threads"] <= info["device_max_threads_per_block"]
        and resources["threads"] <= info["function_max_threads_per_block"]
        and resources["dynamic_shared_bytes"] <= info["function_max_dynamic_shared_bytes"]
        and resources["shared_bytes"] <= info["device_shared_bytes_per_block"]
    )
    if legal is None:
        raise NotImplementedError("TODO 2：请填写 legal")
    return legal


def residency_upper_bound(resources, info):
    """Return the residency upper bound using only warp/thread, block-count, and shared-memory constraints."""
    if not launch_admissible(resources, info):
        return {
            "admitted": False, "blocks_upper_bound": 0, "warps_upper_bound": 0,
            "occupancy_upper_bound": 0.0, "resource_bounds": {},
            "limiting_resources": ["launch_constraints"],
        }
    # ==========================================
    # TODO 3: Combine the upper bounds and keep tied limits
    # Purpose: take the minimum of the jointly feasible counts; when there is no shared-memory demand, that term imposes no limit.
    # bounds = {"thread_slots": ???, "block_slots": ???, "shared_memory": ???}
    # blocks = ???
    # limiting = ???  # Collect the names of all resources that reach the minimum.
    # ==========================================
    bounds = {
        "thread_slots": info["max_threads_per_sm"] // resources["thread_slots"],
        "block_slots": info["max_blocks_per_sm"],
        "shared_memory": (
            info["shared_bytes_per_sm"] // resources["shared_bytes"]
            if resources["shared_bytes"] else None
        ),
    }
    blocks = min(value for value in bounds.values() if value is not None)
    limiting = sorted(name for name, value in bounds.items() if value is not None and value == blocks)
    if bounds is None or blocks is None or limiting is None:
        raise NotImplementedError("TODO 3：请填写 bounds、blocks 和 limiting")
    max_warps = info["max_threads_per_sm"] // resources["warp_size"]
    return {
        "admitted": True, "blocks_upper_bound": blocks,
        "warps_upper_bound": blocks * resources["warps"],
        "occupancy_upper_bound": blocks * resources["warps"] / max_warps,
        "resource_bounds": bounds, "limiting_resources": limiting,
    }


CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <map>
#include <string>
#include <cstdint>

constexpr int THREADS = 256;

// 计算、线程配置和编译产物固定；动态共享内存只在启动参数中预留，不参与计算。
__global__ __launch_bounds__(THREADS) void residency_scale_kernel(
        const float* input, float* output, int64_t n) {
    int64_t index = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
    if (index < n) output[index] = input[index] * 1.5f + 0.25f;
}

void check_input(const torch::Tensor& input) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.is_contiguous() && input.dim() == 1 && input.numel() > 0,
                "input must be a nonempty contiguous vector");
}

std::map<std::string, int64_t> residency_info(torch::Tensor input) {
    check_input(input);
    c10::cuda::CUDAGuard guard(input.device());
    cudaDeviceProp prop{};
    cudaFuncAttributes attr{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, input.get_device()));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, residency_scale_kernel));
    int runtime_version = 0;
    C10_CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
    return {
        {"warp_size", prop.warpSize},
        {"max_threads_per_sm", prop.maxThreadsPerMultiProcessor},
        {"max_blocks_per_sm", prop.maxBlocksPerMultiProcessor},
        {"device_max_threads_per_block", prop.maxThreadsPerBlock},
        {"shared_bytes_per_sm", static_cast<int64_t>(prop.sharedMemPerMultiprocessor)},
        {"device_shared_bytes_per_block", static_cast<int64_t>(prop.sharedMemPerBlock)},
        {"reserved_shared_bytes_per_block", static_cast<int64_t>(prop.reservedSharedMemPerBlock)},
        {"registers_per_sm", prop.regsPerMultiprocessor},
        {"function_max_threads_per_block", attr.maxThreadsPerBlock},
        {"function_static_shared_bytes", static_cast<int64_t>(attr.sharedSizeBytes)},
        {"function_max_dynamic_shared_bytes", attr.maxDynamicSharedSizeBytes},
        {"registers_per_thread", attr.numRegs},
        {"local_bytes_per_thread", static_cast<int64_t>(attr.localSizeBytes)},
        {"binary_version", attr.binaryVersion},
        {"runtime_version", runtime_version},
        {"threads", THREADS},
    };
}

int64_t residency_query(torch::Tensor input, int64_t dynamic_bytes) {
    check_input(input);
    c10::cuda::CUDAGuard guard(input.device());
    auto info = residency_info(input);
    TORCH_CHECK(dynamic_bytes >= 0 &&
                dynamic_bytes <= info.at("function_max_dynamic_shared_bytes") &&
                dynamic_bytes + info.at("function_static_shared_bytes") <=
                    info.at("device_shared_bytes_per_block"),
                "dynamic shared-memory request exceeds the default launch limit");
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, residency_scale_kernel, THREADS, static_cast<size_t>(dynamic_bytes)));
    return blocks;
}

torch::Tensor residency_run(torch::Tensor input, int64_t dynamic_bytes) {
    check_input(input);
    c10::cuda::CUDAGuard guard(input.device());
    // C++ 也检查请求，Python 题目判断错误不能导致非法启动。
    TORCH_CHECK(residency_query(input, dynamic_bytes) > 0, "no resident block predicted");
    auto output = torch::empty_like(input);
    const int blocks = static_cast<int>((input.numel() + THREADS - 1) / THREADS);
    residency_scale_kernel<<<blocks, THREADS, static_cast<size_t>(dynamic_bytes),
                             at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

double residency_measure(torch::Tensor input, int64_t dynamic_bytes,
                         int64_t iterations, int64_t warmup) {
    check_input(input);
    c10::cuda::CUDAGuard guard(input.device());
    TORCH_CHECK(iterations > 0 && warmup >= 0, "invalid measurement counts");
    TORCH_CHECK(residency_query(input, dynamic_bytes) > 0, "no resident block predicted");
    auto output = torch::empty_like(input);
    const int blocks = static_cast<int>((input.numel() + THREADS - 1) / THREADS);
    auto stream = at::cuda::getCurrentCUDAStream();
    for (int64_t i = 0; i < warmup; ++i) {
        residency_scale_kernel<<<blocks, THREADS, static_cast<size_t>(dynamic_bytes), stream>>>(
            input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    c10::cuda::CUDAEvent start(cudaEventDefault), end(cudaEventDefault);
    start.record(stream);
    for (int64_t i = 0; i < iterations; ++i) {
        residency_scale_kernel<<<blocks, THREADS, static_cast<size_t>(dynamic_bytes), stream>>>(
            input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    }
    end.record(stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    end.synchronize();
    return start.elapsed_time(end) / iterations;
}
'''
CPP_SOURCE = r'''
#include <map>
#include <string>
#include <cstdint>
std::map<std::string, int64_t> residency_info(torch::Tensor input);
int64_t residency_query(torch::Tensor input, int64_t dynamic_bytes);
torch::Tensor residency_run(torch::Tensor input, int64_t dynamic_bytes);
double residency_measure(torch::Tensor input, int64_t dynamic_bytes, int64_t iterations, int64_t warmup);
'''


@lru_cache(maxsize=1)
def load_residency_extension():
    """Compile the fixed kernel on this page lazily; does not change the shared-memory opt-in or register options."""
    return load_inline(
        name="cuda_block_residency_v1", cpp_sources=CPP_SOURCE,
        cuda_sources=CUDA_SOURCE,
        functions=["residency_info", "residency_query", "residency_run", "residency_measure"],
        with_cuda=True, extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
    )


def inspect_request(x, dynamic_bytes):
    """Apply the exercise's resource screening and upper bound to an actual input and occupancy query."""
    extension = load_residency_extension()
    info = extension.residency_info(x)
    resources = block_resources(
        info["threads"], info["function_static_shared_bytes"], dynamic_bytes, info["warp_size"]
    )
    model = residency_upper_bound(resources, info)
    if not model["admitted"]:
        raise ValueError("请求超过当前设备／函数的默认启动上限")
    api_blocks = extension.residency_query(x, dynamic_bytes)
    if not 0 < api_blocks <= model["blocks_upper_bound"]:
        raise AssertionError("CUDA 查询不在当前简化上界内，请复核模型和设备字段")
    max_warps = info["max_threads_per_sm"] // info["warp_size"]
    return {
        "dynamic_shared_bytes": dynamic_bytes,
        "resources": resources, "model": model,
        "cuda_blocks_per_sm": api_blocks,
        "cuda_theoretical_occupancy": api_blocks * resources["warps"] / max_warps,
    }


def reserved_scale(x, dynamic_bytes):
    """Compute 1.5*x+0.25 in the same kernel, changing only the dynamic shared-memory reservation."""
    record = inspect_request(x, dynamic_bytes)
    output = load_residency_extension().residency_run(x, dynamic_bytes)
    return output, record


def available_reservations(info):
    """Choose representative reservations within the default configuration; do not adjust the opt-in just to widen the experiment."""
    cap = min(
        info["function_max_dynamic_shared_bytes"],
        info["device_shared_bytes_per_block"] - info["function_static_shared_bytes"],
    )
    requests = [value for value in (0, 8192, 16384, 32768, 49152) if value <= cap]
    if len(requests) < 3:
        raise RuntimeError("默认动态共享内存范围不足三档，请先核对设备与函数限制")
    return requests


def runtime_versions():
    """Record the current driver, toolchain, and Python build; do not pass off supported versions as installed versions."""
    if CUDA_HOME is None:
        raise RuntimeError("找不到 CUDA_HOME，请先检查本机工具链")
    return {
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "nvcc": subprocess.check_output(
            [str(Path(CUDA_HOME) / "bin" / "nvcc"), "--version"], text=True
        ).strip(),
        "cxx": subprocess.check_output([get_cxx_compiler(), "--version"], text=True).splitlines()[0],
        "driver_versions": sorted(set(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines())),
    }

```

### Analysis

#### TODO 1: First determine the slots and bytes a block actually needs

- Round the warp count up and then convert it to thread slots; for the shared-memory demand, add the static and dynamic bytes. 33 threads occupy two warps, and 33 cannot be used directly as the slot demand in the residency formula.
- The 33-thread case requires 64 slots, and the 4096 + 8192 byte case requires 12288 bytes; a later test that raises the block limit can also expose residency overestimation caused by omitting the warp round-up.

#### TODO 2: Single-block legality precedes SM residency derivation

- A block is subject to both the device and the compiled-function limits; only when the thread count, the dynamic shared amount, and the total shared amount are all legal can the residency upper bound be computed. The total SM capacity cannot replace the per-block limits.
- The 257-thread case does not exceed the device's 1024 limit but exceeds the function's 256 limit; another case makes the dynamic amount legal while the total shared amount overflows, checking that the implementation does not test only one of them.

#### TODO 3: Intersect the upper bounds rather than adding them

- Thread slots, block count, and shared memory jointly constrain the number of resident blocks; take the minimum of the upper bounds and keep all tied limits; when there is no shared demand, use `None` to mean unbounded rather than zero blocks.
- The CPU cases let each of the three resources dominate, and construct a scenario where thread slots and shared memory both limit to 8 blocks. The GPU branch then compares with the CUDA query: the query value may be below the simplified model's upper bound, and the two are not required to be equal; neither is runtime activity or speed.


<a id="gpu-experiment"></a>

## Step 5: Compare shared-memory reservation, residency prediction, and elapsed time (optional)

The CPU derivation gives the resource capacity upper bound. Now fix the scale-and-bias computation and the thread count, increase only the shared-memory reservation per block, and observe at which level the CUDA residency prediction drops and how that change shows up in the elapsed time; this separates the simplified model, the device query, and the actual timing.

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

Use the [operator optimization Quickstart](../topic_discussion/operator_optimization/quickstart.md#triton-environment) to prepare the environment and the repository runtime; the device and toolchain requirements follow this page's Runtime Environment; existing records are in the [experiment asset table](../topic_discussion/operator_optimization/experiment_assets.md). Reading only checks JSON, but the whole page still requires importing the frameworks used in this section.

The scale-and-bias computation, 256 threads per block, and the input type are fixed; only the dynamic shared-memory reservation changes. The reservation levels are filtered by the actual device and the function's default limits; record the simplified upper bound and the CUDA residency prediction.

| Configuration or protocol | Default value and meaning | Modification rule |
| --- | --- | --- |
| Mode, label, and result | read; default; a record already exists at the repository root | When measuring, change to measure and use a unique label and a new file name |
| Workload | 1048576 FP32 elements, seed 31 | The element count may change; the thread count, computation, and reservation-level filtering rule are fixed |
| Repetition strategy | Warmup, window count, and six rounds in forward/reverse or AB/BA pairing | Counts are configured together below; the round count must be a positive even number |
| Comparison requirement | Numerical checks pass first, then interpret execution, resources, and elapsed time | Thresholds follow the provided implementation; slower samples are also retained |


```python
RUN_MODE = "read"  # Default read loads an existing record; change to measure to run the device experiment.
RUN_LABEL = "default"  # Default default; before measuring, replace with a unique alphanumeric label that may contain underscores or hyphens.
RESULT_PATH = "benchmarks/results/cuda_residency_rtx5070ti_20261110.json"  # Default existing record; when measuring, use a new file name, since overwriting is refused.
ELEMENTS = 1048576  # Default 2^20 FP32 elements; save a separate record after changing it.
ITERATIONS = 50  # Default 50 launches of the fixed kernel per device timing window.
WARMUP = 5  # Default 5 warmup launches per level per round, excluded from the timing window.
REPEATS = 6  # Default 6 rounds; use a positive even number to balance forward and reverse order across levels.

```

### 5.2 Execute and save the results

Complete the numerical checks first, then compare several reservation levels within the default shared-memory limits of the device and the function. By default it processes $2^{20}$ FP32 elements with 256 threads per block; measure the levels alternately as configured in 5.1, with CUDA events recording repeated launch windows and each round's samples retained.

Compilation, allocation, input preparation, and the occupancy query are all outside the timing window. The window contains no input transfer or different algorithm, and the dynamic reservation does not participate in the computation; the device may still have waits, so the window average is not instruction-level pure computation time. This comparison explains the local effect of resource reservation and does not mean that adding useless shared memory is an optimization.

measure mode checks the new label and output path before executing and saves exclusively only after completion; read mode skips device execution. Numerical, compilation, or timing exceptions remain failures, and existing results are never overwritten.


```python
def benchmark_residency(elements=1048576, iterations=50, warmup=5, repeats=6):
    """Measure shared-memory reservations in six alternating rounds under a fixed computation and thread configuration."""
    if not torch.cuda.is_available():
        print("SKIPPED: 驻留权衡计时需要 NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(31)
    x = torch.randn(elements, device="cuda", dtype=torch.float32)
    extension = load_residency_extension()
    info = extension.residency_info(x)
    requests = available_reservations(info)
    records = {}
    for dynamic_bytes in requests:
        actual, records[dynamic_bytes] = reserved_scale(x, dynamic_bytes)
        torch.testing.assert_close(actual, x * 1.5 + 0.25, atol=1e-6, rtol=1e-6)
    samples = {value: [] for value in requests}
    for repeat in range(repeats):
        order = requests if repeat % 2 == 0 else list(reversed(requests))
        for position, dynamic_bytes in enumerate(order):
            elapsed = extension.residency_measure(x, dynamic_bytes, iterations, warmup)
            assert math.isfinite(elapsed) and elapsed > 0
            samples[dynamic_bytes].append({
                "repeat": repeat + 1, "order_position": position + 1, "ms": elapsed,
            })
    rows = []
    for dynamic_bytes in requests:
        values = [item["ms"] for item in samples[dynamic_bytes]]
        paired_ratios = [base["ms"] / item["ms"] for base, item in zip(samples[0], samples[dynamic_bytes])]
        rows.append({
            "dynamic_shared_bytes": dynamic_bytes,
            "blocks_upper_bound": records[dynamic_bytes]["model"]["blocks_upper_bound"],
            "cuda_blocks_per_sm": records[dynamic_bytes]["cuda_blocks_per_sm"],
            "cuda_theoretical_occupancy": records[dynamic_bytes]["cuda_theoretical_occupancy"],
            "median_ms": statistics.median(values),
            "median_paired_speedup_vs_zero_reserved": statistics.median(paired_ratios),
            "samples": samples[dynamic_bytes],
        })
    report = {
        "schema_version": "cuda-residency-tradeoff/v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "kernel_source_sha256": hashlib.sha256(CUDA_SOURCE.encode("utf-8")).hexdigest(),
        "compile_options": ["-O3"],
        "status": "measured", "evidence_scope": "local_reserved_shared_memory_tradeoff",
        "device": torch.cuda.get_device_name(0), "versions": runtime_versions(),
        "elements": elements, "dtype": str(x.dtype), "threads": info["threads"],
        "iterations": iterations, "warmup": warmup, "repeats": repeats,
        "timing": "cuda_event_window_per_launch",
        "timed": "fixed kernel launches only; no input transfer, allocation, occupancy query or compilation",
        "cuda_resource_info": info, "rows": rows, "achieved_occupancy": None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report



```


```python
relative_result = Path(RESULT_PATH)
if relative_result.is_absolute() or ".." in relative_result.parts:
    raise ValueError("结果路径须为仓库内相对路径")
project_root = resolve_project_root()
if not (project_root / "03_Triton_Kernels").is_dir():
    raise RuntimeError("未定位到仓库，请按Quickstart注册仓库运行时")
result_path = (project_root / relative_result).resolve()
if not result_path.is_relative_to((project_root / "benchmarks/results").resolve()):
    raise ValueError("结果必须位于根目录benchmarks/results")
if RUN_MODE not in {"read", "measure"}:
    raise ValueError("RUN_MODE仅支持read或measure")
if RUN_MODE == "measure":
    if (RUN_LABEL == "default" or not RUN_LABEL
            or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in RUN_LABEL)):
        raise ValueError("测量前请填写唯一的字母数字标签")
    if result_path.exists():
        raise FileExistsError(f"已有结果不得覆盖，请更换RESULT_PATH：{result_path}")
    if type(REPEATS) is not int or REPEATS <= 0 or REPEATS % 2:
        raise ValueError("REPEATS须为正的偶数")
    if any(type(v) is not int or v <= 0 for v in (ELEMENTS, ITERATIONS, WARMUP)):
        raise ValueError("元素数、窗口启动数与预热次数须为正整数")
    measured = benchmark_residency(elements=ELEMENTS, iterations=ITERATIONS, warmup=WARMUP, repeats=REPEATS)
    if measured["status"] != "measured":
        raise RuntimeError("设备实验未完成，不保存成功记录")
    payload = dict(measured, run_label=RUN_LABEL, source_notebook="04_CUDA_and_System_Optimization/05_CUDA_Block_Resources_and_Residency.ipynb")
    save_json_record_once(result_path, payload)
    print(f"已保存：{result_path}")
else:
    print(f"读取已有记录，不执行设备实验：{result_path}")

```

### 5.3 Read and check the results

After running the imports and the 5.1 configuration, you can run the reading cell below directly without executing 5.2. It checks the samples, pairing order, and summary values according to the record's own protocol, then displays that record's comparison results.


```python
relative_result = Path(RESULT_PATH)
if relative_result.is_absolute() or ".." in relative_result.parts:
    raise ValueError("结果路径须为仓库内相对路径")
project_root = resolve_project_root()
if not (project_root / "03_Triton_Kernels").is_dir():
    raise RuntimeError("未定位到仓库，请按Quickstart注册仓库运行时")
result_path = (project_root / relative_result).resolve()
if not result_path.is_relative_to((project_root / "benchmarks/results").resolve()):
    raise ValueError("结果必须位于根目录benchmarks/results")
record = json.loads(result_path.read_text(encoding="utf-8"))
report = record.get("report", record)
assert report["status"] == "measured" and report["rows"]
assert type(report["repeats"]) is int and report["repeats"] > 0 and report["repeats"] % 2 == 0
assert report["schema_version"] == "cuda-residency-tradeoff/v1"
assert report["timing"] == "cuda_event_window_per_launch"
assert report["elements"] > 0 and report["iterations"] > 0
assert report["threads"] == 256 and report["dtype"] == "torch.float32"
requests = [r["dynamic_shared_bytes"] for r in report["rows"]]
assert requests[0] == 0 and requests == sorted(set(requests))
base = report["rows"][0]
for position, row in enumerate(report["rows"], 1):
    assert row["cuda_blocks_per_sm"] > 0 and row["blocks_upper_bound"] > 0
    assert 0 < row["cuda_theoretical_occupancy"] <= 1
    samples = row["samples"]
    assert len(samples) == report["repeats"]
    for index, sample in enumerate(samples, 1):
        assert sample["repeat"] == index
        assert sample["order_position"] == (position if index % 2 else len(requests) + 1 - position)
        assert math.isfinite(sample["ms"]) and sample["ms"] > 0
    assert math.isclose(row["median_ms"], statistics.median(s["ms"] for s in samples), rel_tol=1e-12)
    ratios = [a["ms"] / b["ms"] for a, b in zip(base["samples"], samples)]
    assert math.isclose(row["median_paired_speedup_vs_zero_reserved"], statistics.median(ratios), rel_tol=1e-12)
summary = [{"dynamic_shared_bytes": r["dynamic_shared_bytes"], "model_blocks": r["blocks_upper_bound"],
            "cuda_blocks": r["cuda_blocks_per_sm"], "median_ms": r["median_ms"]}
           for r in report["rows"]]

print(json.dumps({"status": "record_checked", "source": RESULT_PATH,
                  "device": report["device"], "repeats": report["repeats"], "rows": summary},
                 ensure_ascii=False, indent=2))

```

### 5.4 Interpret the results and applicable conditions

On 2026-11-10, the numerical checks and six timing rounds for five reservation levels were completed on an RTX 5070 Ti Laptop GPU with PyTorch 2.11.0+cu128 and CUDA Toolkit 12.8. The full environment, source digest, and per-round samples are in the [original record](../../benchmarks/results/cuda_residency_rtx5070ti_20261110.json); the times in the table below cover only this page's fixed vector kernel.

At the 16 KiB level, the simplified upper bound is 6 blocks and the CUDA query gives 5. The device reports an additional 1 KiB of driver reservation per block; after adding this to the shared-capacity calculation, the upper bound drops to 5, consistent with the query. This case shows that ignoring the reserved space overestimates capacity; it is not a verification of exact register allocation or of runtime achieved occupancy.

| Dynamic reservation (KiB/block) | Simplified upper bound (blocks/SM) | CUDA residency prediction (blocks/SM) | Median elapsed time (μs) |
| ---: | ---: | ---: | ---: |
| 0 | 6 | 6 | 6.175 |
| 8 | 6 | 6 | 6.175 |
| 16 | 6 | 5 | 8.182 |
| 32 | 3 | 3 | 10.272 |
| 48 | 2 | 2 | 14.368 |

## Related Reading

When putting the resource explanation back into actual tiled computation, first distinguish changes in data reuse from pure capacity reservation.

- [Part 04 · 06 Shared-Memory GEMM](./06_CUDA_Shared_Memory_Optimization.md): how the thread count, input buffering, and two synchronizations change with the tiling design.
- [CUDA Runtime: Occupancy](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html): query the number of resident blocks given the target function and device limits.