# 12. Memory Pool and VRAM Management | 内存池与显存管理

**Difficulty:** Advanced | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `CUDA allocator`, `VRAM usage`, `memory pool` | **Audience:** learners who understand tensor lifetimes and need to analyze VRAM usage

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/12_Memory_Pool_and_VRAM_Management.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The tensor has already been released, yet device monitoring shows no clear drop in VRAM — is this a memory leak, or has the allocator kept reusable space? Conversely, if the live tensors look small, why can a new allocation still fail?

Live tensors, allocator reservation, and total device usage count three different scopes. This section first distinguishes these numbers, then chooses an investigation direction based on whether an allocation failed and how much capacity remains, and uses subsequent sampling to determine how the working set and cache change.

<a id="runtime-environment"></a>

## Runtime Environment

- **Base practice:** Use the [base CPU environment](../guide.md#base-cpu) to run the [questions and tests](#mechanism-practice); only the Python standard library is required.
- **GPU behavior check (optional):** Use the [performance mechanism environment](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart) or a [compatible operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and proceed to the [lifecycle check](#gpu-allocator-check). This requires CUDA PyTorch and an NVIDIA GPU; no local nvcc is needed.

## Prerequisite Reading

First understand which states are alive at the same time during a training run, then distinguish the tensor working set from the allocator cache.

- [Part 02 · 43 Training Memory Ledger](../02_PyTorch_Algorithms/43_Unified_Training_Memory_Ledger.md)
## Step 1: What are live tensors, reserved space, and device usage respectively

The allocator manages requests for, retention of, and reuse of VRAM. Live tensor usage (allocated) describes the VRAM currently held by PyTorch tensors; the cache allocator's reservation (reserved) also includes space that is temporarily not used by live tensors. Device monitoring may additionally include the CUDA context, other libraries, or other processes. The three count different scopes, so you cannot simply subtract two of these numbers and conclude there is a memory leak.

For example, with 400 MB of tensor usage and 512 MB of allocator reservation, after releasing that tensor and waiting for asynchronous use to finish, live usage can return to zero while the reservation remains at 512 MB. The next request has a chance to reuse this cache and does not need to immediately request more from the device. The figure below uses constructed values and assumes that the entire free cache can be released; other device usage is not shown in the figure.

![Tensor release, cache retention, reuse, and clearing free cache](../public/04_CUDA_and_System_Optimization/memory_live_reserved_lifecycle.svg)
## Step 2: Why clearing the cache cannot release tensors still in use

A variable name, a tensor object, and the underlying storage are not the same concept. Assigning x to alias only makes two names reference the same tensor; it does not copy the VRAM. After deleting x, alias can still access it. A view is another kind of shared-storage relationship: it can have a different shape or stride rather than being an independent copy. Only when none of the related references still need this storage and device access has also completed can the storage be safely reused. Clearing the cache does not go past these conditions to release live data.

The data still alive at the same moment together forms the working set; the cache does not shrink the weights, activations, gradients, or optimizer states themselves. When the working set exceeds capacity, you need to change lifetimes, representations, or residency; reserved minus allocated is also not guaranteed to be contiguous space usable by any request, and it is affected by block size, the backend, and external allocations. Cross-stream access additionally requires both execution dependencies and storage-lifetime protection: deleting a name on the host does not mean the device has finished reading. The figure below follows the constructed values of the main figure and unfolds only the references from two names to the same tensor.

![The different effects of deleting the first name and deleting the last reference on the same tensor storage](../public/04_CUDA_and_System_Optimization/12_tensor_names_and_storage_lifetime.svg)

## Step 3: What investigation directions can one sample support

First unify the units and the sampling basis, then choose an investigation direction based on the failure signal and live usage. This page sets 90% of capacity as an adjustable screening threshold and uses the unrounded ratio for the judgment; when the threshold is reached, prioritize examining the tensors that are alive at the same time and the peak interval.

When an allocation fails, if there is free reservation, check the request size, free-block distribution, and external allocations; if reservation equals live usage, continue by checking other device usage and untracked allocations. If no failure has occurred yet, you can observe whether the cache is reused by subsequent requests and sample live usage continuously. A single sample is used to determine the next observation; growth, fragmentation, or working-set stability require more time points and request information.

| Sample condition | Constructed example: live / reserved / capacity (MB) | Priority check |
| --- | --- | --- |
| Live usage reaches the screening threshold | 900 / 950 / 1000, threshold 90% | Tensors alive at the same time and the peak interval |
| Allocation failed with free reservation | 400 / 800 / 1000 | Request block size, free-block distribution, and other device usage |
| Allocation failed with no free reservation | 400 / 400 / 1000 | External or untracked allocations, request size |
| No failure but cache retained | 400 / 800 / 1000 | Whether subsequent requests reuse the cache as expected |
| No failure and no other signal | 400 / 400 / 1000 | Continue sampling live usage and request changes |

<a id="mechanism-practice"></a>

## Step 4: Choose the priority investigation direction from an observation sample

Complete the three local quantities in `classify_memory_sample`. The input expresses live usage, reserved usage, and total device capacity in the same MB unit, satisfying $0\le A\le R\le C$ with $C>0$; the input checks and return branches are given. The default threshold is 0.9 and can be adjusted explicitly; the output is an investigation suggestion, not a fault diagnosis.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Determine the live working set<br>`classify_memory_sample` | Determine whether the live working set reaches the threshold | Compare capacity with the unrounded threshold, inclusive of equality | Both sides of the threshold, exact equality, custom threshold |
| TODO 2: Distinguish inactive reservation<br>`classify_memory_sample` | Compute the inactive reservation inside the allocator | Reserved minus live, not device free memory as a substitute | Equal, nonzero difference, uniformly scaled units |
| TODO 3: Choose a failure investigation direction<br>`classify_memory_sample` | Distinguish investigation directions when allocation fails | Must not return normal even when the difference is zero | Failure with and without cache, working-set priority |


```python
import math
```


```python
def classify_memory_sample(allocated_mb, reserved_mb, capacity_mb, allocation_failed=False, near_capacity_ratio=0.9):
    """Choose an investigation direction from samples on the same basis; do not diagnose a fault from one sample.

    Failure direction identifiers: check_fragmentation_or_external_allocations checks block layout and external allocations;
    check_external_or_untracked_allocations checks external or untracked allocations.
    """
    values = (allocated_mb, reserved_mb, capacity_mb, near_capacity_ratio)
    try:
        invalid_values = any(isinstance(value, bool) or not isinstance(value, (int, float))
                             or not math.isfinite(value) for value in values)
    except OverflowError:
        invalid_values = True
    if invalid_values:
        raise ValueError("观测值与阈值须为可表示的有限实数")
    if not 0 <= allocated_mb <= reserved_mb <= capacity_mb or capacity_mb <= 0:
        raise ValueError("需要 0 <= allocated <= reserved <= capacity，且容量为正")
    if not isinstance(allocation_failed, bool) or not 0 < near_capacity_ratio <= 1:
        raise ValueError("失败标志须为布尔值，阈值位于 (0, 1]")
    # TODO 1: Determine whether live usage reaches the capacity screening threshold.
    # Hint: near_capacity uses allocated_mb, capacity_mb, and near_capacity_ratio.
    near_capacity = None
    if near_capacity is None:
        raise NotImplementedError("请完成 TODO 1：near_capacity")
    # TODO 2: Compute the inactive reservation.
    # Hint: cached_gap_mb belongs to the current allocator scope; do not substitute capacity_mb - allocated_mb.
    cached_gap_mb = None
    if cached_gap_mb is None:
        raise NotImplementedError("请完成 TODO 2：cached_gap_mb")
    if near_capacity:
        return "working_set_near_capacity"
    if allocation_failed:
        # TODO 3: Handle failures with free reservation and without free reservation separately.
        # failure_hint = ???
        # Available quantity: cached_gap_mb; choose the block-layout/external-allocation or external/untracked-allocation investigation direction.
        # See the function docstring for the return identifiers; do not classify an allocation failure as normal cache retention.
        failure_hint = None
        if failure_hint is None:
            raise NotImplementedError("请完成 TODO 3：failure_hint")
        return failure_hint
    return "cached_blocks_retained" if cached_gap_mb > 0 else "no_specific_signal"

```

## Tests

```python
def test_memory_sample_classification():
    """Check threshold boundaries, failure priority, cache scope, unit scaling, and invalid samples."""
    cases = (
        ((950, 980, 1000), "working_set_near_capacity"),
        ((900, 900, 1000), "working_set_near_capacity"),
        ((899.999, 899.999, 1000), "no_specific_signal"),
        ((400, 800, 1000), "cached_blocks_retained"),
        ((400, 800, 1000, True), "check_fragmentation_or_external_allocations"),
        ((400, 400, 1000, True), "check_external_or_untracked_allocations"),
        ((400, 400, 1000), "no_specific_signal"),
        ((0, 0, 1000), "no_specific_signal"),
        ((950, 980, 1000, True), "working_set_near_capacity"),
        ((900, 900, 1000, False, 0.95), "no_specific_signal"),
    )
    for args, expected in cases:
        assert classify_memory_sample(*args) == expected, args
    for scale in (0.5, 2, 1024):
        assert classify_memory_sample(400 * scale, 800 * scale, 1000 * scale) == "cached_blocks_retained"
        assert classify_memory_sample(400 * scale, 400 * scale, 1000 * scale, True) == "check_external_or_untracked_allocations"
    invalid = ((-1, 10, 100), (11, 10, 100), (1, 101, 100), (0, 0, 0),
               (float("nan"), 10, 100), (1, float("inf"), 100),
               (True, 10, 100), ("1", 10, 100), (1, 10, 100, "yes"),
               (1, 10, 100, False, 0), (1, 10, 100, False, 1.1),
               (1, 10, 100, False, float("nan")),
               (10**400, 10**400, 10**400), (1, 10, 100, False, 10**400))
    for args in invalid:
        try:
            classify_memory_sample(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法样本应被拒绝：{args}")


test_memory_sample_classification()
print("PASS: CPU 显存样本筛查、失败分支、阈值与单位不变量通过。")

```

---

🛑 **STOP HERE** 🛑

First complete the question section, then look at the reference implementation.
## Reference Code and Analysis

### Code

```python
def classify_memory_sample(allocated_mb, reserved_mb, capacity_mb, allocation_failed=False, near_capacity_ratio=0.9):
    """Choose an investigation direction from samples on the same basis; do not diagnose a fault from one sample.

    Failure direction identifiers: check_fragmentation_or_external_allocations checks block layout and external allocations;
    check_external_or_untracked_allocations checks external or untracked allocations.
    """
    values = (allocated_mb, reserved_mb, capacity_mb, near_capacity_ratio)
    try:
        invalid_values = any(isinstance(value, bool) or not isinstance(value, (int, float))
                             or not math.isfinite(value) for value in values)
    except OverflowError:
        invalid_values = True
    if invalid_values:
        raise ValueError("观测值与阈值须为可表示的有限实数")
    if not 0 <= allocated_mb <= reserved_mb <= capacity_mb or capacity_mb <= 0:
        raise ValueError("需要 0 <= allocated <= reserved <= capacity，且容量为正")
    if not isinstance(allocation_failed, bool) or not 0 < near_capacity_ratio <= 1:
        raise ValueError("失败标志须为布尔值，阈值位于 (0, 1]")
    # TODO 1: Determine whether live usage reaches the capacity screening threshold.
    # Hint: near_capacity uses allocated_mb, capacity_mb, and near_capacity_ratio.
    near_capacity = allocated_mb >= near_capacity_ratio * capacity_mb
    if near_capacity is None:
        raise NotImplementedError("请完成 TODO 1：near_capacity")
    # TODO 2: Compute the inactive reservation.
    # Hint: cached_gap_mb belongs to the current allocator scope; do not substitute capacity_mb - allocated_mb.
    cached_gap_mb = reserved_mb - allocated_mb
    if cached_gap_mb is None:
        raise NotImplementedError("请完成 TODO 2：cached_gap_mb")
    if near_capacity:
        return "working_set_near_capacity"
    if allocation_failed:
        # TODO 3: Handle failures with free reservation and without free reservation separately.
        # failure_hint = ???
        # Available quantity: cached_gap_mb; choose the block-layout/external-allocation or external/untracked-allocation investigation direction.
        # See the function docstring for the return identifiers; do not classify an allocation failure as normal cache retention.
        failure_hint = "check_fragmentation_or_external_allocations" if cached_gap_mb > 0 else "check_external_or_untracked_allocations"
        if failure_hint is None:
            raise NotImplementedError("请完成 TODO 3：failure_hint")
        return failure_hint
    return "cached_blocks_retained" if cached_gap_mb > 0 else "no_specific_signal"

```

### Analysis

#### TODO 1: Compare live usage with an explicit threshold

- When live usage reaches capacity times the threshold, prioritize checking the working set under this exercise's rule; the comparison is inclusive of equality and uses the threshold supplied by the caller.
- The 900/1000 sample and a sample slightly below it should take different branches; after changing the threshold to 95%, 900/1000 no longer triggers this suggestion. The ratio is a screening rule, not a measured OOM boundary.

#### TODO 2: The difference belongs only to the internal allocator scope

- Reserved minus live gives the inactive reservation inside the allocator; capacity minus live also includes space not managed by the current allocator, so it cannot replace this difference.
- A sample with 400 live, 800 reserved, and 1000 capacity should be identified as retaining cache; the equal sample and the uniformly scaled units then check that the difference and interpretation do not depend on a fixed byte threshold. The presence of a cache does not guarantee that any request will succeed.

#### TODO 3: An allocation failure cannot be ignored because the difference is zero

- When an allocation fails and there is inactive reservation, turn to the block-layout and external-allocation check; when the difference is zero, you still need to investigate external or untracked allocations and the request size, and cannot return normal.
- The two types of failure cases check the above branches respectively; an input with high live usage that also fails allocation still prioritizes checking the working set, verifying the established order. These results arrange an investigation direction; they are not a fragmentation or leak diagnosis.


<a id="gpu-allocator-check"></a>

## GPU behavior check (optional)

The CPU rules can choose an investigation direction from one sample, but they cannot observe how real references and caches change. Below, using the same small tensor, we successively allocate, retain an alias, delete the first name, clear the cache while it is still alive, delete the last reference, and allocate again, recording the tensor usage and allocator reservation at each step.

The check runs in a separate Python subprocess so that notebook output history does not retain tensors. All observations are stored as byte counts and converted to MiB for display; it checks lifetime relationships, does not measure allocation performance, does not deliberately trigger OOM, and does not require different allocators to produce the same reservation curve. [See the PyTorch documentation for the metric definitions](https://docs.pytorch.org/docs/2.11/notes/cuda.html#memory-management).

### Configuration

By default, read reads a registered record and does not import GPU dependencies; plan only shows the plan, and measure executes and exclusively saves a new record. Save the notebook before measuring, and use a unique label and a new path containing that label. Allocate at most one tensor for this page per round; stop when VRAM headroom is insufficient, and do not enlarge the allocation or modify the allocator configuration.


```python
RUN_MODE = "read"  # Read the registered record by default; plan only shows the plan, measure observes the GPU in a separate process.
RUN_LABEL = "rtx5070ti_allocator_lifecycle_20261111_v1"  # A record already exists by default; change to a unique label before measure.
RESULT_PATH = f"benchmarks/results/allocator_lifecycle_{RUN_LABEL}.json"  # Repository-relative path; does not overwrite old records.
PAYLOAD_MIB = 64  # 64 MiB tensor per round, valid range 1–128; not used to approach device capacity.
REPEATS = 3  # Repeat the independent lifecycle for 3 rounds, valid range 3–10; retain all stages in full.

```

### Observation and Saving

After warm-up in each round, read the baseline, then record seven stages. While an alias still exists, clearing the free cache should not make the live tensor disappear; after deleting the last reference, this page's tensor usage should return to the baseline. The content of the reallocation is checked separately; reserved and peak values are recorded only as the actual backend reports them, and the same address or an unchanged reservation is not used as a pass condition.


```python
def observe_allocator_lifecycle(payload_mib, repeats):
    """Observe this page's tensor references and allocator state in a separate process; return only CPU scalars."""
    import gc
    import platform
    import subprocess
    import torch

    if type(payload_mib) is not int or not 1 <= payload_mib <= 128:
        raise ValueError("payload_mib须为1至128的整数")
    if type(repeats) is not int or not 3 <= repeats <= 10:
        raise ValueError("repeats须为3至10的整数")
    if not torch.cuda.is_available():
        return {"status": "skipped", "reason": "CUDA不可用"}
    device = torch.device("cuda:0")
    payload_bytes = payload_mib * 1024**2
    tensor = held = warmup = None
    rounds = []
    backend = torch.cuda.memory.get_allocator_backend()
    try:
        warmup = torch.empty(1, dtype=torch.uint8, device=device)
        warmup.fill_(1)
        assert warmup.item() == 1
        warmup = None
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        if free_bytes < 4 * payload_bytes + 64 * 1024**2:
            return {"status": "skipped", "reason": "显存余量不足安全预算",
                    "free_bytes": free_bytes, "payload_bytes": payload_bytes}
        for repeat in range(1, repeats + 1):
            samples = []
            checks = {}

            def sample(stage):
                torch.cuda.synchronize(device)
                samples.append({
                    "stage": stage,
                    "allocated_bytes": int(torch.cuda.memory_allocated(device)),
                    "reserved_bytes": int(torch.cuda.memory_reserved(device)),
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                })

            torch.cuda.reset_peak_memory_stats(device)
            sample("baseline")
            baseline = samples[-1]["allocated_bytes"]
            tensor = torch.empty(payload_bytes, dtype=torch.uint8, device=device)
            tensor.fill_(37)
            sample("allocated")
            held = tensor
            tensor = None
            gc.collect()
            sample("alias_retained")
            torch.cuda.empty_cache()
            checks["live_data_preserved"] = held[0].item() == 37 and held[-1].item() == 37
            sample("cache_cleared_while_live")
            held = None
            gc.collect()
            sample("last_reference_released")
            tensor = torch.empty(payload_bytes, dtype=torch.uint8, device=device)
            tensor.fill_(73)
            checks["reallocated_data_correct"] = tensor[0].item() == 73 and tensor[-1].item() == 73
            sample("reallocated")
            tensor = None
            gc.collect()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            sample("finished")
            by_stage = {row["stage"]: row for row in samples}
            checks["payload_accounted"] = all(
                by_stage[stage]["allocated_bytes"] == baseline + payload_bytes
                for stage in ("allocated", "alias_retained", "cache_cleared_while_live", "reallocated"))
            checks["last_reference_released"] = by_stage["last_reference_released"]["allocated_bytes"] == baseline
            checks["finished_at_baseline"] = by_stage["finished"]["allocated_bytes"] == baseline
            if not all(checks.values()):
                raise AssertionError({"repeat": repeat, "checks": checks, "samples": samples})
            rounds.append({"repeat": repeat, "checks": checks, "samples": samples})
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, timeout=10).strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            driver = None
        return {
            "status": "measured", "evidence_scope": "local_allocator_lifecycle",
            "config": {"payload_mib": payload_mib, "payload_bytes": payload_bytes, "repeats": repeats},
            "runtime": {"torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                        "allocator_backend": backend, "device": torch.cuda.get_device_name(device),
                        "device_index": 0, "driver_version": driver, "platform": platform.platform(),
                        "device_total_bytes": int(total_bytes)},
            "rounds": rounds,
        }
    finally:
        tensor = held = warmup = None
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

```


```python
def allocator_result_path(relative_path):
    """Restrict the result to benchmarks/results under the repository root; do not create directories."""
    from pathlib import Path
    from tools.project_runtime import resolve_project_root

    root = resolve_project_root()
    supplied = Path(relative_path)
    result = (root / supplied).resolve()
    if supplied.is_absolute() or not result.is_relative_to((root / "benchmarks/results").resolve()):
        raise ValueError("结果须使用根benchmarks/results内的仓库相对路径")
    if result.suffix != ".json":
        raise ValueError("结果文件须为.json")
    return root, result


def validate_allocator_record(record):
    """Independently recompute the lifecycle relationships; do not require a fixed reserved curve or identical pointers."""
    expected_stages = ["baseline", "allocated", "alias_retained",
                       "cache_cleared_while_live", "last_reference_released",
                       "reallocated", "finished"]
    if record.get("schema_version") != "cuda-allocator-lifecycle/v1" or record.get("status") != "measured":
        raise ValueError("需要已测的生命周期记录")
    if (record.get("evidence_scope") != "local_allocator_lifecycle"
            or record.get("isolation") != "fresh_python_subprocess"):
        raise ValueError("记录的证据范围或进程隔离不匹配")
    config = record["config"]
    size, count, payload = config["payload_mib"], config["repeats"], config["payload_bytes"]
    if type(size) is not int or not 1 <= size <= 128 or payload != size * 1024**2:
        raise ValueError("数据量或单位不匹配")
    if type(count) is not int or not 3 <= count <= 10 or len(record["rounds"]) != count:
        raise ValueError("轮次不完整")
    if not isinstance(record.get("run_label"), str) or not record["run_label"]:
        raise ValueError("缺少运行标签")
    if (not isinstance(record.get("source_sha256"), str) or len(record["source_sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in record["source_sha256"])):
        raise ValueError("缺少源实现身份")
    if not record["runtime"].get("allocator_backend"):
        raise ValueError("缺少分配器后端")
    for repeat, row in enumerate(record["rounds"], 1):
        if row["repeat"] != repeat or [sample["stage"] for sample in row["samples"]] != expected_stages:
            raise ValueError("阶段或轮次次序错误")
        for sample in row["samples"]:
            for field in ("allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes"):
                if type(sample[field]) is not int or sample[field] < 0:
                    raise ValueError("内存字段须为非负整数字节数")
        if record["runtime"]["allocator_backend"] == "native":
            for sample in row["samples"]:
                if (sample["reserved_bytes"] < sample["allocated_bytes"]
                        or sample["peak_allocated_bytes"] < sample["allocated_bytes"]
                        or sample["peak_reserved_bytes"] < sample["reserved_bytes"]):
                    raise ValueError("native后端的占用／预留／峰值关系不一致")
        samples = {sample["stage"]: sample for sample in row["samples"]}
        base = samples["baseline"]["allocated_bytes"]
        if any(samples[stage]["allocated_bytes"] != base + payload
               for stage in ("allocated", "alias_retained", "cache_cleared_while_live", "reallocated")):
            raise ValueError("存活引用阶段的张量占用不匹配")
        if any(samples[stage]["allocated_bytes"] != base
               for stage in ("last_reference_released", "finished")):
            raise ValueError("最后引用或收尾仍有本页张量残留")
        required_checks = {"live_data_preserved", "reallocated_data_correct", "payload_accounted",
                           "last_reference_released", "finished_at_baseline"}
        if set(row["checks"]) != required_checks or any(value is not True for value in row["checks"].values()):
            raise ValueError("数据或生命周期检查未通过")
    return record


def run_allocator_observation(mode, label, relative_path, payload_mib, repeats):
    """Read the plan, measure in a subprocess, or read a record; GPU dependencies do not enter the CPU exercise."""
    import hashlib
    import json
    import re
    import subprocess
    import sys
    from datetime import datetime, timezone
    from tools.project_runtime import save_json_record_once

    if mode not in {"plan", "measure", "read"}:
        raise ValueError("mode须为plan、measure或read")
    if type(payload_mib) is not int or not 1 <= payload_mib <= 128:
        raise ValueError("payload_mib须为1至128的整数")
    if type(repeats) is not int or not 3 <= repeats <= 10:
        raise ValueError("repeats须为3至10的整数")
    root, result_path = allocator_result_path(relative_path)
    if mode == "plan":
        return {"status": "plan", "payload_mib": payload_mib, "repeats": repeats,
                "result_path": str(result_path), "gpu_executed": False}
    if mode == "read":
        return validate_allocator_record(json.loads(result_path.read_text(encoding="utf-8")))
    if (not isinstance(label, str) or label == "replace_with_unique_label"
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", label) is None):
        raise ValueError("测量前设置唯一、合法的运行标签")
    if label not in result_path.stem:
        raise ValueError("结果文件名须包含本次标签")
    if result_path.exists():
        raise FileExistsError("结果已存在，测量前换标签和路径")
    notebook_path = root / "04_CUDA_and_System_Optimization/12_Memory_Pool_and_VRAM_Management.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell.get("id") == "allocator-lifecycle-functions"]
    if len(cells) != 1:
        raise ValueError("未找到唯一的GPU观察定义，请先保存Notebook")
    worker_source = "".join(cells[0]["source"])
    # Load only the saved observation function definitions; do not execute the page configuration, CPU exercise, or recursive launcher.
    command = worker_source + "\nimport json\nprint(json.dumps(observe_allocator_lifecycle(" + str(payload_mib) + ", " + str(repeats) + ")))\n"
    completed = subprocess.run([sys.executable, "-c", command], cwd=root,
                               capture_output=True, text=True, timeout=120, check=False)
    if completed.returncode:
        raise RuntimeError("GPU观察子进程失败：\n" + completed.stderr + completed.stdout)
    record = json.loads(completed.stdout)
    if record["status"] == "skipped":
        return record
    record.update({"schema_version": "cuda-allocator-lifecycle/v1", "run_label": label,
                   "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                   "source_sha256": hashlib.sha256(worker_source.encode()).hexdigest(),
                   "isolation": "fresh_python_subprocess"})
    validate_allocator_record(record)
    save_json_record_once(result_path, record)
    return record


def display_allocator_record(record):
    """Display only stage scalars and retain all rounds; do not count an unrun check as a device pass."""
    if record["status"] == "plan":
        print(record)
        return
    print({"status": record["status"], "scope": record.get("evidence_scope"),
           "reason": record.get("reason"), "config": record.get("config")})
    if record["status"] == "skipped":
        print("SKIPPED: 本次未形成GPU生命周期证据")
    elif record["status"] == "measured":
        print(record["runtime"])
        print("轮次 | 阶段 | allocated MiB | reserved MiB | peak allocated MiB")
        for row in record["rounds"]:
            for sample in row["samples"]:
                print(row["repeat"], sample["stage"],
                      round(sample["allocated_bytes"] / 1024**2, 3),
                      round(sample["reserved_bytes"] / 1024**2, 3),
                      round(sample["peak_allocated_bytes"] / 1024**2, 3), sep=" | ")

```


```python
print({"run_mode": RUN_MODE})
allocator_record = run_allocator_observation(
    RUN_MODE, RUN_LABEL, RESULT_PATH, PAYLOAD_MIB, REPEATS)
display_allocator_record(allocator_record)

```

### Reading and Interpretation

When a record already exists, set read and the corresponding path, then run the configuration, function definitions, and read entry point; the GPU is not started. First check each round's stages, data size, backend, and lifecycle checks, then compare allocated with reserved; the peak records this page's window, not the total usage of all processes on the device.

If allocated drops after the alias is retained, first check whether the same tensor is actually retained; if usage remains after the last reference is deleted, check for unreleased references and synchronization conditions. A retained reservation only shows that the allocator still manages that space; it is not enough to diagnose fragmentation or a leak, or to prove that the next request will definitely be faster.


All three local rounds pass the data and lifecycle checks. The complete [record](../../benchmarks/results/allocator_lifecycle_rtx5070ti_allocator_lifecycle_20261111_v1.json) uses an RTX 5070 Ti Laptop GPU, PyTorch 2.11.0+cu128, and the native allocator, allocating 64 MiB per round; the stage values in the table below are identical across the three rounds. It supports this explanation of reference and cache changes, but does not mean every backend retains the same reservation, and it did not measure the speed of repeated allocation.

| Stage | Tensor usage (MiB) | Allocator reservation (MiB) | Relationship observable this time |
| --- | --- | --- | --- |
| Baseline | 0 | 0 | Same-process baseline after initialization and warm-up |
| Allocate and fill | 64 | 64 | This page's tensor enters live usage |
| Delete the first name; alias remains | 64 | 64 | Deleting one name is not releasing the last reference |
| Clear the free cache while alive | 64 | 64 | The live tensor and its contents remain valid |
| Delete the last reference | 0 | 64 | Live usage returns to zero; the cache is still retained by the allocator |
| Allocate a tensor of the same size again | 64 | 64 | The new contents pass the check; the reservation did not increase |
| Release and clear for cleanup | 0 | 0 | This page's tensor and releasable free cache have been reclaimed |

## Related Reading

Read the VRAM samples together with the allocator definitions and cross-stream lifetime usage.

- [Part 04 · 10 Streams and Transfers](./10_PyTorch_CUDA_Streams_and_Transfer.md): How cross-stream use constrains buffer reuse.
- [PyTorch 2.11: Memory Management](https://docs.pytorch.org/docs/2.11/notes/cuda.html#memory-management): Check live usage, reservation, and the scope releasable by empty_cache.
