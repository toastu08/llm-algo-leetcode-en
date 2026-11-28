# 06 Transfer, Submission and Memory Lifetime

## Learning Questions

A batch of data is moved from the host to the GPU and then takes part in matrix computation. The device may be waiting for input, the kernel may be repeatedly fetching data, and gaps caused by untimely host submission may appear between many small tasks. These time costs occur in different places.

Assume the current kernel computation is already fixed, and continue tracing along the transfer of the next batch of input, the device buffers of the current batch, and the small tasks that run repeatedly: can the transfer be moved earlier? Can the submission schedule be reused? When can the previous batch's memory be handed to the next batch? These questions require considering execution dependencies and data lifetime at the same time.

![Dependencies and completion conditions required to separately examine batched transfer, repeated submission, and buffer reuse](../../docs/public/topic_discussion/operator_optimization/operator_execution_path.svg)

<a id="下一批搬运与当前批计算的重叠"></a>

## Overlap Between Next-Batch Transfer and Current-Batch Computation

Consider three mutually independent batches of input, A, B, and C, and assume that each batch requires 4 ms for host-to-device transfer and 6 ms for computation. In a fully serial schedule, each batch is first transferred and then computed, so the three batches total $3\times(4+6)=30$ ms. These times are used only to illustrate the scheduling relationship.

If the device supports concurrent transfer and computation, the host source memory satisfies the conditions for asynchronous transfer, and resource contention and submission overhead are ignored for now, A is transferred during 0–4 ms and computed during 4–10 ms; B can be transferred during 4–8 ms and computed during 10–16 ms; C is then transferred during 10–14 ms and computed during 16–22 ms. The three computations remain serial, but the transfers of B and C are covered by the computation of the preceding batch. For $n$ batches of equal length, if each batch's transfer is $h$ and its computation is $g$, the ideal two-stage pipeline time above is:

$$
T_{\mathrm{pipe}}=h+g+(n-1)\max(h,g).
$$

Substituting $n=3,h=4,g=6$ gives 22 ms; the first batch's transfer and the last batch's computation must still be counted, so it is not enough to count only the overlapping window in the middle.

A Stream is a queue that submits device work in order, and dependencies between different streams must be expressed separately; an Event can mark the completion of work at a position in a stream. To realize the order above, the current batch's computation waits for the current batch's transfer to complete, while the next batch's transfer does not need to wait for the previous batch's computation. If the transfer stream records a completion event and the compute stream waits on the corresponding event, the former dependency can be expressed; if every batch waits for the entire device, the latter overlap opportunity is also eliminated.

Host input usually also needs pinned memory, that is, host memory that will not be swapped out by the operating system during transfer, to support asynchronous transfer on the path in use. Pinned memory and multiple streams provide the conditions required for concurrency; if device capability or bandwidth contention limits concurrency, there may still be no time benefit.

Input buffers must also be rotated. Before A finishes computing, B cannot overwrite the device memory that A is reading; two sets of device buffers let A and B use separate buffers, and after A finishes, its buffer is handed to C. Host source data must also be retained until the corresponding transfer completes. The actual timeline may deviate from the ideal values above because of bandwidth contention, device capability, or synchronization, but dependencies and buffer lifetime must always be correct.

The figure below compares the serial and ideal pipeline schedules on the same time scale; blue is transfer, orange is computation, and the arrows connect the current batch's transfer with the current batch's computation. [Part 04 · 10 Streams and Transfer](../../04_CUDA_and_System_Optimization/10_PyTorch_CUDA_Streams_and_Transfer.ipynb) checks outputs and dependencies, and [Part 04 · 08 Double-Buffering Estimate](../../04_CUDA_and_System_Optimization/08_Async_Data_Prefetch_and_Double_Buffering.ipynb) explains the timing relationship; the values in the figure are not an actual overlap measurement.

![Three batches serial at 30 ms and a double-buffered ideal pipeline at 22 ms, on a shared time scale](../../docs/public/topic_discussion/operator_optimization/operator_transfer_pipeline_timeline.svg)

## How to Shorten Submission Gaps Between Small Tasks

If the same set of small computations runs repeatedly, the host may spend considerable time submitting them one by one while the device executes each task very briefly. CUDA Graph records operations that satisfy the capture conditions and later reduces repeated submission cost through replay.

Graph compilation can rewrite the activation and the multiplication into a single compute kernel; Graph replay reuses the submission schedule of a set of operations. The two can be combined, and a specific compilation path may also use replay, so when comparing fusion effects, keep the Graph strategy consistent, and when comparing submission cost, keep the computation implementation consistent.

Replay must still let the computation read this round's data. A common approach is to keep the captured input buffer addresses stable, update their contents before each execution, and handle the dependency between the update and the replay; the shape and address requirements follow the capture method used. The matrix computation and memory access inside the kernel still exist, so when long computation dominates, the benefit of reduced submission may be small. [Part 04 · 11 CUDA Graph and JIT Compilation](../../04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.ipynb) first uses a serial estimate to screen candidates, then checks replay after updating the input, recording capture preparation and steady state as separate pairing.

## Why Does Memory Not Drop Immediately After a Buffer Is No Longer Used

While asynchronous computation has not finished, a buffer cannot be overwritten early even if it has already left the current code section on the host. The allocator is responsible for requesting and reusing device memory for tensors; after computation completes and tensor references are released, it may still retain free blocks for reuse by later calls, so active tensor usage and allocator reservation must be observed separately. Clearing the free cache cannot release tensors that are still in use, and it cannot replace correct data dependencies.

For example, when active tensor usage is 4 GiB and allocator reservation is 6 GiB, the difference does not mean that 2 GiB can be allocated directly to a new tensor of any size; the layout of free blocks, the request size, and other allocation sources also matter. [Part 04 · 12 Memory Management](../../04_CUDA_and_System_Optimization/12_Memory_Pool_and_VRAM_Management.ipynb) first screens with CPU rules, then observes active/reserved amounts in a separate process during allocation, retaining an alias, releasing the last reference, and clearing the free cache. This explains which data is still resident; to judge whether reusing a buffer reduces allocation overhead, the call time under the same workload must be measured separately, and it cannot be inferred from a drop in reservation.

## When Data Must Be Exchanged Across Processes or Devices

If matrix multiplication is split across participants along the summation dimension, each participant computes only a partial sum, and the corresponding positions must be added to obtain the complete output. AllReduce can combine these partial sums and deliver the result to each participant; AllGather, by contrast, retains and gathers each participant's data without performing this summation. If the next step uses the complete output, it must wait for the combination to finish; only another batch of computation unrelated to it has a chance to execute earlier.

These are the semantics of inter-process collective operations; a specific transfer may use different algorithms and hardware paths. [Part 04 · 13 Communication Primitives](../../04_CUDA_and_System_Optimization/13_Distributed_Communication_Primitives.ipynb) uses the Gloo backend to exchange CPU tensors between local processes and checks the collective semantics. Gloo is a communication implementation, not a device type; correct output for CPU tensors also says nothing about the timing behavior of multi-GPU communication.

Once the communication volume is fixed, it is still necessary to judge how much communication remains after computation. Assume computation is 10 ms and communication is 6 ms, the two can legitimately overlap for 4 ms, and there is no extra contention or gap; then the total time is 12 ms, and 2 ms of communication is still exposed outside computation. This is a constructed example of time intervals; an estimate obtained by dividing communication volume by bandwidth, or correct output from a CPU collective operation, cannot replace a multi-GPU timeline. [Part 04 · 14 Ring Communication Volume](../../04_CUDA_and_System_Optimization/14_Ring_AllReduce_Deep_Dive.ipynb) derives the send volume of each participant, and [Part 04 · 15 Communication Overlap](../../04_CUDA_and_System_Optimization/15_Communication_Computation_Overlap_Advanced_Scheduling.ipynb) checks the critical-path relationships above; real GPU communication then leads into the [Communication and Parallelism topic](../communication_parallelism/intro.md).

When comparing transfer overlap, graph replay, or buffer reuse, the timing covers the work each of them changes; see [Measurement and Performance Attribution](./05_measurement_profiling_and_autotuning.md) for how synchronization and steady-state timing are arranged.
