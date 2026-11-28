# 10. PyTorch CUDA Streams and Transfer | CUDA Stream 与锁页内存传输

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `CUDA Stream`, `Pinned Memory`, `Asynchronous transfer` | **Audience:** learners who understand tensor operations and asynchronous execution

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/10_PyTorch_CUDA_Streams_and_Transfer.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

When CPU batches are transferred to the GPU one after another, the next batch's transfer may run at the same time as the current batch's computation, or it may incorrectly overwrite data that is still in use. Taking three matrix batches A, B, and C as an example, track the writes, reads, and rotation of two device buffers, implement the correct dependencies with two kinds of completion events, and then check batch by batch against the serial reference results.

<a id="runtime-environment"></a>

## Runtime Environment

Requires an NVIDIA GPU and CUDA PyTorch; use [PERF-CUDA-MECHANISM](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart), or an existing [llm_algo_cnb_gpu](../topic_discussion/operator_optimization/quickstart.md#triton-environment) that has passed the checks. The exercise calls the PyTorch Runtime and does not require a local `nvcc`; the tests check multi-batch output and input constraints, and performance overlap must be confirmed separately with a timeline or paired measurement.

## Prerequisite Reading

First look at the execution order and dependencies of streams, then check when host data copies can run in parallel with computation.

- [Part 01 · 17 Streams and Asynchronous Execution](../01_Hardware_Math_and_Systems/17_CUDA_Stream_and_Asynchrony.md)

## Step 1: How do pinned batches pass through device buffers?

A stream organizes the submission order of device operations, and an event marks progress so that another stream can wait for the data to become ready. Let A, B, and C be same-shaped matrices on the CPU, each transferred to the GPU and then multiplied by the same weight. Two device slots receive data alternately: A writes slot 0, B writes slot 1, and C uses slot 0 again; computation can read only after the copy completes, and a slot can be rewritten only after the previous computation has finished reading it. Events guarantee these two kinds of ordering, and whether concurrency actually happens also depends on device capabilities and resource contention.

Pinned memory provides a stable source-memory condition for asynchronous host-to-device transfers, and it occupies host memory that cannot be swapped out. Ordinary pageable memory may first be staged into a pinned buffer and then moved; source data after an asynchronous submission must also be kept until the copy completes before it can be safely modified or freed. Only when these conditions are met do transfers and computations for different slots have a chance to interleave.

![Pinned input, double buffering, and the transfer-completion and read-completion dependencies](../public/04_CUDA_and_System_Optimization/cuda_stream_double_buffer_dependencies.svg)

## Step 2: What do transfer completion and read completion each constrain?

The transfer stream copies A, B, and C in order, and the compute stream performs matrix multiplies in order. Submissions on the same stream are ordered, while two streams need event connections: after A's copy finishes, transfer completion is recorded, and the compute stream waits for this event before it can read slot 0; after A's matrix multiply finishes, compute completion is recorded, and the transfer stream waits for it before C can overwrite slot 0. Keeping only the first kind of wait may let an old batch read overwritten data; keeping only the second kind of wait may let the computation read a batch that has not finished copying.

Events are maintained per slot. When B uses slot 1, it does not need to wait for A to release slot 0 in order to write slot 1; when C returns to slot 0, what it waits for is the end of the read corresponding to A. The initial weight and the two buffers are still prepared by the caller, and both the transfer and compute working streams should first wait for the caller's existing tasks, then advance using the batch events.

## Step 3: How does double buffering avoid overwriting too early?

When `index % 2` selects the slot, batches 0 and 1 use the two slots for the first time, and batch 2 starts reusing them. Before C writes slot 0, it first waits for A's compute-completion event, ensuring that the old input in the slot has been fully read. Each batch's matrix multiply produces an independent output; after these outputs are collected, even if the input slot is overwritten by the next batch, the results of the earlier batches remain valid.

The pinned source data, the device input slots, and the outputs each have a lifetime: the source data is kept until the transfer ends, the input slot is kept until the computation finishes reading it, and the output is kept until the caller has finished using it. The allocation and use of the two streams must also be made known to the memory allocator, and before the function returns it waits for the compute stream to finish so that the returned results can be used directly for comparison. Whether the device supports concurrent transfers, and whether transfer and computation contend for resources, determine whether the interleaving described above can shorten the elapsed time.

![Protected intervals of the pinned source, the device input slots, and the independent outputs](../public/04_CUDA_and_System_Optimization/10_stream_buffer_lifetimes.svg)

## Step 4: Complete the three data dependencies of double buffering

The input consists of same-shaped, same-type pinned CPU batches, a two-dimensional device weight of the same type, and two different streams on the same device; the output keeps the original batch order. Buffer allocation, event creation, the slot loop, output collection, and return synchronization are already provided; complete the three wait or copy actions below.

The correctness test uses single-batch, two-batch, and multi-batch data to cover the first use and repeated reuse of slots, and checks empty input, weight/batch/stream constraints, and the caller's preparation dependency; it does not measure throughput or the overlap ratio.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `overlap_transfer_and_compute` | Wait for the previous read to finish before rewriting a slot | Wait for the current slot's compute-completion event only on reuse | Different batch counts covering the rotation and re-overwrite of slots 0 and 1 |
| TODO 2 · `overlap_transfer_and_compute` | Asynchronously copy the current pinned batch into the slot | Use the transfer stream and record transfer completion after the copy | Per-batch values and output order match the serial reference |
| TODO 3 · `overlap_transfer_and_compute` | Wait for this slot's transfer to complete before computing | Wait for the current slot's event and do not rely on a whole-device synchronization | Output attributes and values for different shapes, and preparation by a non-default caller |

```python
import torch

```


```python
def overlap_transfer_and_compute(cpu_batches, weight, transfer_stream, compute_stream):
    """Transfer pinned batches with two device slots and return the matrix multiply results in the original order.

    Args:
        cpu_batches: a list of same-shaped, same-type pinned CPU tensors.
        weight: a two-dimensional weight on CUDA whose inner dimension matches the batch matrices.
        transfer_stream: the CUDA stream that submits the asynchronous copies.
        compute_stream: the other CUDA stream that submits the matrix multiplies.

    Returns:
        the list of outputs whose computation has completed; an empty list when the input list is empty.
    """
    if not cpu_batches:
        return []
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda or weight.ndim != 2 or min(weight.shape) <= 0 or not weight.is_floating_point():
        raise ValueError("权重须为非空二维浮点 CUDA 张量")
    if not isinstance(transfer_stream, torch.cuda.Stream) or not isinstance(compute_stream, torch.cuda.Stream):
        raise ValueError("传输与计算须使用 CUDA Stream")
    if transfer_stream.device != weight.device or compute_stream.device != weight.device:
        raise ValueError("两条 Stream 与权重须位于同一设备")
    if transfer_stream.cuda_stream == compute_stream.cuda_stream:
        raise ValueError("传输与计算必须使用不同 CUDA Stream")
    if any(not isinstance(batch, torch.Tensor) or batch.device.type != "cpu" or not batch.is_pinned() for batch in cpu_batches):
        raise ValueError("所有批次须为锁页 CPU 张量")
    if any(batch.ndim != 2 or min(batch.shape) <= 0 or batch.shape[1] != weight.shape[0] or batch.dtype != weight.dtype for batch in cpu_batches):
        raise ValueError("批次须为非空二维矩阵，内维与权重匹配且类型一致")
    if any(batch.shape != cpu_batches[0].shape for batch in cpu_batches):
        raise ValueError("所有批次形状须相同")

    device = weight.device
    buffers = [torch.empty_like(cpu_batches[0], device=device) for _ in range(2)]
    for buffer in buffers:
        buffer.record_stream(transfer_stream)
        buffer.record_stream(compute_stream)

    # The two working streams first wait for the weight and device buffers prepared by the caller.
    caller_stream = torch.cuda.current_stream(device)
    transfer_stream.wait_stream(caller_stream)
    compute_stream.wait_stream(caller_stream)

    transfer_done = [torch.cuda.Event() for _ in buffers]
    compute_done = [torch.cuda.Event() for _ in buffers]
    outputs = []

    for index, cpu_batch in enumerate(cpu_batches):
        slot = index % 2
        if index >= 2:
            # ==========================================
            # TODO 1: Protect the old data in a reused slot
            # Purpose: wait for the previous matrix multiply on this slot to finish reading before the next copy starts.
            # Note: reuse happens only when index >= 2; the event should correspond to the current slot.
            # Hint: reuse_event uses the compute-completion event of the current slot.
            # ==========================================
            reuse_event = None
            if reuse_event is None:
                raise NotImplementedError("请完成 TODO 1：reuse_event")
            transfer_stream.wait_event(reuse_event)
        with torch.cuda.stream(transfer_stream):
            # ==========================================
            # TODO 2: Submit the asynchronous copy of the current batch
            # Purpose: write cpu_batch into buffers[slot] in the transfer stream.
            # Note: the source tensor is already pinned; the completion event is recorded after the copy.
            # Hint: copy_source uses this round's CPU input, not the first batch or another slot.
            # ==========================================
            copy_source = None
            if copy_source is None:
                raise NotImplementedError("请完成 TODO 2：copy_source")
            buffers[slot].copy_(copy_source, non_blocking=True)
            transfer_done[slot].record(transfer_stream)

        # ==========================================
        # TODO 3: Wait for this batch's data to become ready
        # Purpose: make the compute stream wait for the copy of the current slot to finish, then perform the matrix multiply.
        # Hint: ready_event uses the transfer-completion event of the current slot.
        # ==========================================
        ready_event = None
        if ready_event is None:
            raise NotImplementedError("请完成 TODO 3：ready_event")
        compute_stream.wait_event(ready_event)
        with torch.cuda.stream(compute_stream):
            outputs.append(buffers[slot] @ weight)
            compute_done[slot].record(compute_stream)

    compute_stream.synchronize()
    return outputs
```

## Correctness Tests


```python
def test_streamed_transfer_matches_reference():
    """Check multi-batch rotation, order, the input contract, and the preparation dependency of a non-default caller."""
    if not torch.cuda.is_available():
        print("SKIPPED: Stream 依赖核对需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(17)
    device = torch.device("cuda", torch.cuda.current_device())
    transfer = torch.cuda.Stream(device=device)
    compute = torch.cuda.Stream(device=device)
    checked_batches = 0
    for count, rows, inner, cols in ((1, 1, 3, 2), (2, 7, 5, 3), (5, 64, 32, 16), (7, 17, 9, 4)):
        batches = [torch.randn(rows, inner, pin_memory=True) for _ in range(count)]
        before = [batch.clone() for batch in batches]
        weight = torch.randn(inner, cols, device=device)
        actual = overlap_transfer_and_compute(batches, weight, transfer, compute)
        expected = [batch.to(device) @ weight for batch in batches]
        assert len(actual) == count
        assert len({output.data_ptr() for output in actual}) == count
        for index, (got, want) in enumerate(zip(actual, expected)):
            assert got.shape == want.shape and got.dtype == want.dtype and got.device == want.device
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5, msg=f"batch={index}")
            torch.testing.assert_close(batches[index], before[index], atol=0, rtol=0)
        checked_batches += count
    assert overlap_transfer_and_compute([], weight, transfer, compute) == []

    valid = [torch.ones(4, 9, pin_memory=True)]
    w = torch.ones(9, 3, device=device)
    invalid = (
        (valid, w.cpu(), transfer, compute),
        (valid, w.flatten(), transfer, compute),
        (valid, w.double(), transfer, compute),
        (valid, w, transfer, transfer),
        (valid, w, None, compute),
        ([torch.ones(4, 9)], w, transfer, compute),
        ([torch.ones(4, 8, pin_memory=True)], w, transfer, compute),
        ([torch.ones(0, 9, pin_memory=True)], w, transfer, compute),
        ([torch.ones(4, 9, dtype=torch.float64, pin_memory=True)], w, transfer, compute),
        (valid + [torch.ones(5, 9, pin_memory=True)], w, transfer, compute),
    )
    for args in invalid:
        try:
            overlap_transfer_and_compute(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("非法批次、权重或 Stream 应在提交前被拒绝")

    # The caller prepares the weight in a non-default stream, and the two working streams must wait for this preparation.
    caller = torch.cuda.Stream(device=device)
    batches = [torch.full((17, 9), float(i + 1), pin_memory=True) for i in range(5)]
    with torch.cuda.stream(caller):
        w = torch.empty(9, 3, device=device)
        w.fill_(2)
        actual = overlap_transfer_and_compute(batches, w, transfer, compute)
    for index, output in enumerate(actual):
        torch.testing.assert_close(output, torch.full_like(output, 18 * (index + 1)), atol=0, rtol=0)
    print({"status": "passed", "random_batches": checked_batches, "invalid_cases": len(invalid), "caller_stream": "passed"})
    return {"status": "passed"}


test_streamed_transfer_matches_reference()
```

---

🛑 **STOP HERE** 🛑

Complete the problem section first, then look at the reference implementation.

## Reference Code and Analysis

### Code


```python
def overlap_transfer_and_compute(cpu_batches, weight, transfer_stream, compute_stream):
    """Transfer pinned batches with two device slots and return the matrix multiply results in the original order.

    Args:
        cpu_batches: a list of same-shaped, same-type pinned CPU tensors.
        weight: a two-dimensional weight on CUDA whose inner dimension matches the batch matrices.
        transfer_stream: the CUDA stream that submits the asynchronous copies.
        compute_stream: the other CUDA stream that submits the matrix multiplies.

    Returns:
        the list of outputs whose computation has completed; an empty list when the input list is empty.
    """
    if not cpu_batches:
        return []
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda or weight.ndim != 2 or min(weight.shape) <= 0 or not weight.is_floating_point():
        raise ValueError("权重须为非空二维浮点 CUDA 张量")
    if not isinstance(transfer_stream, torch.cuda.Stream) or not isinstance(compute_stream, torch.cuda.Stream):
        raise ValueError("传输与计算须使用 CUDA Stream")
    if transfer_stream.device != weight.device or compute_stream.device != weight.device:
        raise ValueError("两条 Stream 与权重须位于同一设备")
    if transfer_stream.cuda_stream == compute_stream.cuda_stream:
        raise ValueError("传输与计算必须使用不同 CUDA Stream")
    if any(not isinstance(batch, torch.Tensor) or batch.device.type != "cpu" or not batch.is_pinned() for batch in cpu_batches):
        raise ValueError("所有批次须为锁页 CPU 张量")
    if any(batch.ndim != 2 or min(batch.shape) <= 0 or batch.shape[1] != weight.shape[0] or batch.dtype != weight.dtype for batch in cpu_batches):
        raise ValueError("批次须为非空二维矩阵，内维与权重匹配且类型一致")
    if any(batch.shape != cpu_batches[0].shape for batch in cpu_batches):
        raise ValueError("所有批次形状须相同")

    device = weight.device
    buffers = [torch.empty_like(cpu_batches[0], device=device) for _ in range(2)]
    for buffer in buffers:
        buffer.record_stream(transfer_stream)
        buffer.record_stream(compute_stream)

    # The two working streams first wait for the weight and device buffers prepared by the caller.
    caller_stream = torch.cuda.current_stream(device)
    transfer_stream.wait_stream(caller_stream)
    compute_stream.wait_stream(caller_stream)

    transfer_done = [torch.cuda.Event() for _ in buffers]
    compute_done = [torch.cuda.Event() for _ in buffers]
    outputs = []

    for index, cpu_batch in enumerate(cpu_batches):
        slot = index % 2
        if index >= 2:
            # ==========================================
            # TODO 1: Protect the old data in a reused slot
            # Purpose: wait for the previous matrix multiply on this slot to finish reading before the next copy starts.
            # Note: reuse happens only when index >= 2; the event should correspond to the current slot.
            # Hint: reuse_event uses the compute-completion event of the current slot.
            # ==========================================
            reuse_event = compute_done[slot]
            if reuse_event is None:
                raise NotImplementedError("请完成 TODO 1：reuse_event")
            transfer_stream.wait_event(reuse_event)
        with torch.cuda.stream(transfer_stream):
            # ==========================================
            # TODO 2: Submit the asynchronous copy of the current batch
            # Purpose: write cpu_batch into buffers[slot] in the transfer stream.
            # Note: the source tensor is already pinned; the completion event is recorded after the copy.
            # Hint: copy_source uses this round's CPU input, not the first batch or another slot.
            # ==========================================
            copy_source = cpu_batch
            if copy_source is None:
                raise NotImplementedError("请完成 TODO 2：copy_source")
            buffers[slot].copy_(copy_source, non_blocking=True)
            transfer_done[slot].record(transfer_stream)

        # ==========================================
        # TODO 3: Wait for this batch's data to become ready
        # Purpose: make the compute stream wait for the copy of the current slot to finish, then perform the matrix multiply.
        # Hint: ready_event uses the transfer-completion event of the current slot.
        # ==========================================
        ready_event = transfer_done[slot]
        if ready_event is None:
            raise NotImplementedError("请完成 TODO 3：ready_event")
        compute_stream.wait_event(ready_event)
        with torch.cuda.stream(compute_stream):
            outputs.append(buffers[slot] @ weight)
            compute_done[slot].record(compute_stream)

    compute_stream.synchronize()
    return outputs
```

### Analysis

#### TODO 1: Wait for the read to finish before rewriting

- When a slot is reused, the transfer stream waits for the compute-completion event of the previous use of that slot. While A is still reading slot 0, C cannot overwrite it; on first use there is no such old-read dependency.
- The 1- and 2-batch cases cover the first use, and the 5- and 7-batch cases cover multiple rounds of reuse; each batch's output is compared item by item in the original order to check that old data has not been replaced by later batches.

#### TODO 2: Asynchronously copy the current pinned batch

- `copy_source` takes this round's CPU input and writes it into the current slot in the transfer stream; the skeleton records the event for the same slot after the copy so that it represents this batch's data becoming ready.
- Each batch's values are compared with the serial reference, and an input-unchanged check confirms that the copy did not modify the source; separate upfront checks reject inputs that are not pinned or whose type or shape does not match, ensuring that the copy action receives data that meets the contract.

#### TODO 3: Wait for the transfer to complete before computing

- The compute stream waits for the current slot's transfer event before reading the buffer; at the end of the function it waits for the computation to finish and then returns independent outputs, avoiding handing data that is not yet ready to the caller.
- Multiple shapes, per-batch values, and output-storage checks verify the returned results; the non-default-caller case separately checks the weight preparation dependency. These cases verify dependencies and outputs; the overlap ratio requires observing the actual execution timeline separately.

## Related Reading

First verify the framework's cross-stream semantics, then use a time model to analyze the fill and drain of the pipeline.

- [Asynchronous Prefetch and Double Buffering](./08_Async_Data_Prefetch_and_Double_Buffering.md): analyze fill, steady state, and drain with a time model.
- [PyTorch 2.11: CUDA stream semantics](https://docs.pytorch.org/docs/2.11/notes/cuda.html#cuda-streams): check the difference between cross-stream waiting and the allocator's storage lifetime.