# 05 Measurement, Profiling and Autotuning

## Learning Questions

After switching matrix multiplication to a larger tile, the first run is instead slower, while the following runs are faster. This phenomenon may combine the compile time of the new configuration and the computational speedup; comparing only the total time of two calls conflates different causes.

Below, the same set of matrices is used to compare two candidates: A uses a $16\times16$ output tile, and B uses a $32\times32$ output tile. First look at what extra data B keeps, then separate the first-time preparation from subsequent execution. Autotuning measures candidate configurations on the given input and selects the faster one; the execution trace then helps explain why this choice is effective.

![Comparison of first-time compilation and configuration search against steady-state execution after a cache hit on the same input](../../docs/public/topic_discussion/operator_optimization/operator_autotune_evidence.svg)

## What a Larger Tile Saves in Reads and What It Adds

In matrix multiplication, one output tile can reuse the loaded input sub-blocks. Switching from A to B increases the outputs a program is responsible for from 256 to 1024, and logically quadruples the accumulation results that must be kept at the same time; the actual register allocation also depends on the thread mapping and compilation. Registers hold a thread's local values, and when capacity is insufficient, some values are spilled to local memory, which is called register spilling. B may reduce the data that adjacent programs read repeatedly, and may also increase reads and writes due to spill accesses, offsetting the reuse benefit.

If repeated reads decrease and elapsed time drops under the same measurement setup, improved data reuse can be one of the reasons for the speedup; if elapsed time rises along with more register spill accesses, register pressure must be considered. The logical read volume derived from the source code is not equal to the actual device traffic; tile size or a single timing alone cannot distinguish these causes.

In the figure below, each cell represents 4×4 outputs, and the two tiles are compared on the same cell scale. The bars indicate only the number of logical partial sums; actual register allocation and spilling require compilation resources and execution observation.

![A larger output tile increases the reuse range and also raises the logical partial sums from 256 to 1024](../../docs/public/topic_discussion/operator_optimization/operator_tile_resource_tradeoff.svg)

<a id="每块资源怎样限制同时驻留的任务"></a>

## How Per-Block Resources Limit Concurrently Resident Tasks

The SM (streaming multiprocessor) is the hardware unit on a GPU that executes thread blocks and provides on-chip resources; one NVIDIA warp contains 32 threads. Multiple warps can reside on the same SM, and when some warps are waiting for data, the scheduler has an opportunity to execute other ready warps. How many thread blocks can be accommodated at the same time must jointly satisfy limits on threads, warps, registers, and shared memory.

If A's per-block shared memory requirement allows two blocks to fit at the same time, while B's requirement doubles, this single factor may lower B's residency upper bound to one block; register or thread limits may give an even lower bound. Therefore, even if B reduces repeated loads, it may reduce the warps available to switch to during waits, and in the end the elapsed time with both effects combined must still be compared.

[Part 04 · 05 Resources and Residency](../../04_CUDA_and_System_Optimization/05_CUDA_Block_Resources_and_Residency.ipynb) fixes the computation and thread configuration and changes only the dynamic shared memory reservation, using a simplified upper bound, CUDA queries, and paired timings to check capacity and time respectively. Both the upper bound and the query are residency predictions; the actual average active ratio must be observed separately. If the prediction decreases while elapsed time stays the same, it may mean that the original degree of parallelism was already sufficient; this does not invalidate the capacity constraint, nor can a speedup be inferred from the query value alone.

<a id="函数相同-实际执行的代码是否相同"></a>

## Same Function, Same Actually Executed Code?

First confirm that the candidate output matches the reference. When a tail block is wrong, check the address strides, valid positions, and write-back mask; when a reduction or looped computation is wrong, continue by checking the valid count, accumulator reset, and cross-block state. [Part 03 · 17 Memory Debugging](../../03_Triton_Kernels/17_Triton_Memory_Model_and_Debug.ipynb) provides exercises for locating such errors. The elapsed time corresponding to an incorrect output cannot be used as a basis for adopting that implementation.

GEMM means matrix multiplication. The same GEMM function can generate different code when it uses the tile sizes of A and B; the number of warps and compile-time constants also affect the generated result. The code generated for these conditions and the related metadata are called a specialized artifact. Only by mapping the input conditions, compilation configuration, and artifact to each other, and then verifying the object actually launched, can you know which version the current elapsed time belongs to; the same Python function name does not answer this question.

[Part 03 · 18 Compilation Artifacts and Actual Execution](../../03_Triton_Kernels/18_Triton_Compilation_Artifacts_and_Execution.ipynb) verifies the kernel identity in the specialized artifact and the CUDA launch records. If the concern is whether an entire PyTorch component was captured and where the graph breaks, you must also look at that component's own compilation and execution records.

Conversely, the same binary can also distribute tasks with different grids. The grid specifies how many Triton program instances (Programs) are arranged along each dimension for one launch; each instance can own one output tile or loop over multiple output tiles. To study the cost of a limited number of Programs looping over multiple tiles, fix the code and compilation resources and change only the grid; record each tile's actual access count and ownership to check coverage. Turn off such recording during timing, and make the comparison use the same measurement method. The difference obtained this way is closer to the effect of task assignment, but it is still not enough to prove on its own that cache hits or scheduling overhead are the cause.

## What the First Call and Subsequent Calls Each Measure

If B has not yet been compiled, the first call may first generate its code; when autotuning is enabled, it may also run configurations such as A and B separately and then choose the faster one. When subsequent inputs hit the existing compilation and tuning caches, the selected configuration is usually executed directly. Therefore, the first call being slower than subsequent ones does not by itself show that the entire difference is compile time: configuration search, initialization, and cache state may also be involved.

| Timing scope | Work included | Target suitable for comparison |
|:---|:---|:---|
| First call | Compilation, search, initialization, and execution triggered by the current call | Startup cost or one-off tasks |
| Repeated calls after preparation | The measured call after compilation, search, and warm-up are complete; note the timer and synchronization boundaries | Steady-state cost of the current configuration within the given call scope |
| Complete component | Calls, layout conversion, computation, and necessary synchronization | Total elapsed time after integration |

GPU operations are usually submitted asynchronously. If a host clock stops timing immediately after submission, the device may not have finished the computation. Host wall-clock time combined with boundary synchronization records the time from call to completion; device events record the time within a selected device window, and the submission, allocation, and waiting included in the two differ. For multi-stream tasks, the end event or synchronization must also cover all measured work. Adding synchronization at every internal stage changes the original overlap relationships.

<a id="准备成本需要多少次调用摊销"></a>

## How Many Calls Are Needed to Amortize the Preparation Cost

Suppose the candidate spends an extra one-time preparation time $\Delta C>0$ compared with the baseline, after which each baseline call takes $T_b$ and each candidate call takes $T_c$. Both paths perform the same work $n$ times; the condition for the candidate to at least break even is $n(T_b-T_c)\ge\Delta C$. When $T_b>T_c$, the minimum number of calls is:

$$
n_{\mathrm{break}}=\left\lceil\frac{\Delta C}{T_b-T_c}\right\rceil.
$$

Suppose choosing B requires 100 ms of extra preparation over A, and after preparation each call drops from 0.5 ms to 0.3 ms; then exactly 500 calls are needed to just offset the preparation cost. This is a constructed example that assumes the same preparation result is reused throughout; when input changes cause recompilation or recapture, the cost must be counted again. If B is not faster in steady state, increasing the number of calls cannot amortize a positive added preparation cost under this model.

<a id="换后端后-候选排序为什么会改变"></a>

## Why Candidate Ordering Changes After Switching Backends

A compilation backend converts the computation into an implementation on the target device. Different backends may choose different libraries, data layouts, and kernel organizations, and the conversion, submission, and computation costs required by the same candidate change accordingly. When comparing, first verify the actual execution path, then count the candidate's added work in the complete call; a configuration selected on the original backend can serve as a candidate on the new backend, rather than being directly carried over as the optimal solution.

A set of constructed values illustrates this: on backend X, A's computation is 0.4 ms with 0.1 ms of layout conversion, and B's are 0.3 ms and 0.3 ms respectively, so the complete calls are 0.5 ms and 0.6 ms, and A is faster. If backend Y's layout arrangement makes A require 0.3 ms of conversion while B requires only 0.1 ms, with the remaining computation time unchanged, the two become 0.7 ms and 0.4 ms, and the ordering reverses. This is a cost example assuming the two paths are serial and other overheads are the same; before actual adoption, also verify the target device, precision, shape coverage, preparation cost, and multi-round results.

<a id="一次最快值为什么不足以选配置"></a>

## Why a Single Fastest Value Is Not Enough to Choose a Configuration

Two configurations run one after another and may encounter different device loads, frequencies, or cache states. Measuring alternately and keeping samples from multiple rounds shows whether the difference recurs. When the baseline and candidate elapsed times in round $i$ are $b_i,c_i>0$ respectively, first compute $s_i=b_i/c_i$, then take the median of the paired speedup ratios; if instead the medians of the two sets of elapsed times are taken separately and then divided, the statistical method should be stated separately. When the fast/slow ordering changes from round to round, explain the fluctuation first, rather than choosing a configuration based on a single minimum value.

Profiling is suitable for examining memory access, waiting, and resource usage, but collection itself may also affect timing. Perform timing and trace collection separately, then connect the observations under the same input and configuration. When there is only a call name and no memory-access or resource observation, the execution object can be confirmed, but the elapsed-time difference still cannot be attributed directly to cache hits or register spilling.

## Configuration Reuse and Shape Bucketing

Larger matrices may suit B's reuse pattern better, while small matrices may suit A better because of tail-block padding and too few output tiles. Therefore, autotuning selecting B first shows its performance on the current input and candidate set; this choice cannot be directly generalized to all matrices.

Per-shape tuning can adapt to more inputs, but it also increases compilation, search, and cache costs. Shape bucketing, by contrast, lets a group of similar inputs reuse a configuration, but the shapes at both ends of the bucket must still be checked. When choosing, combine the frequency and startup cost of each type of input, and keep their elapsed times separately, so that an average does not hide a regression on one type of input.

[Part 03 · 09 Autotuning and Benchmarking](../../03_Triton_Kernels/09_Triton_Autotune_and_Profiling.ipynb) records the selected configuration and the alternating paired timings at three vector lengths; that window is measured after the correctness call and warm-up, and does not include the full first-time compilation and search cost. When task assignment needs to be compared, use [Part 03 · 06 Persistent GEMM](../../03_Triton_Kernels/06_Triton_Persistent_GEMM_and_Tile_Scheduling.ipynb) to fix the computation and change the Program budget, and do not infer faster directly from fewer Programs.

After the selected configuration is put back into the component, layout conversion and adjacent computation are also counted in the total time; for the specific comparison, see [Component Integration and Retesting](./07_integration_benchmarking_and_adoption.md).
