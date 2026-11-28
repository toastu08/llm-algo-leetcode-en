# 01 Optimization Targets and Baselines

## Learning Questions

For the same computation of `x + y`, why is a hand-written Triton implementation not necessarily faster than PyTorch? A GPU kernel is a compute program submitted to the device for parallel execution; switching to a different kernel implementation does not mean fewer data are read, nor does it mean the cost of submitting it is lower.

Starting from vector addition, first let the two implementations process the same input, check the output and the partial block at the end of the vector, and then compare the time. This gradually separates whether the computation is correct, whether the measurement is comparable, and where the speed difference actually comes from.

## Starting from the Output and Timing of Vector Addition

[Part 03 · 01 Vector Addition](../../03_Triton_Kernels/01_Triton_Vector_Addition.ipynb) first checks the tail block with inputs of length 1023, 1024, 1025, and so on, then compares PyTorch and Triton calls through an independent microbenchmark. The inputs for the optional timing are already prepared on the GPU; the comparison includes output allocation and the kernel call, but not host-to-device input transfer; the preparation cost of the first compilation also cannot be read separately from these two timing fields.

The current microbenchmark first calls the candidate and checks the output, then uses `triton.testing.do_bench` to warm up and repeatedly measure both paths. The task here is to read the timing scope clearly and compare the same work, not to search for block sizes or thread configurations first; the current result is also not the complete Python host wall-clock time. Preparation cost and more systematic multi-round pairing are expanded separately in later comparisons.

Numerical checking uses a predetermined tolerance, that is, the allowed absolute or relative error range; it is determined by the computation and precision requirements, and does not assume that all implementations are bitwise identical. After obtaining the two timings, calculate the ratio over the same scope. If the candidate is slower, you can continue to look for causes in task submission, memory access, output allocation, and measurement fluctuation, rather than first assuming that a hand-written kernel should be faster.

## Comparing the Activation Kernel or the Complete Activation and Multiplication

Addition has only one step; now consider the two-step computation $z=\operatorname{SiLU}(x)\odot y$. Here $x,y$ are inputs of the same shape, and $\odot$ denotes elementwise multiplication; SiLU is an elementwise activation, and the output for a single value $t$ is $t/(1+e^{-t})$. Activating first and then multiplying produces an activation intermediate tensor; fusion has the opportunity to use the intermediate value directly after it is computed.

Measuring the activation kernel alone gives the time of the activation computation; measuring the complete activation and multiplication also includes the cost of reading and writing the intermediate tensor plus two calls. Even with the same input, the two cannot be compared directly. Any additional transpose or copy required by the new implementation is likewise part of the complete call.

The reference implementation that expands the formula is convenient for checking intermediate values and errors; the performance baseline, on the other hand, states whether per-operator calls are actually used or the compiled computation is used. The numerical reference and the performance baseline may differ, but both before and after fusion, the complete $z$ must be obtained from the same $x,y$ and satisfy a common output tolerance. When the input length or data type changes, both implementations also handle the new input together.

![Kernel body, complete call, and component timing scope of the same fused implementation](../../docs/public/topic_discussion/operator_optimization/operator_comparison_scope.svg)

<a id="加速比与耗时降幅怎样计算"></a>

## How Speedup and Latency Reduction Are Calculated

Suppose that within the same timing scope, the baseline latency is $T_b$ and the candidate latency is $T_c$, and both are positive. The speedup is $S=T_b/T_c$; the relative latency reduction is $d=1-T_c/T_b$. For example, if the same call drops from 10 ms to 8 ms, the speedup is $1.25$ and the latency decreases by $20\%$; $1.25-1$ cannot be directly called the latency reduction.

First state whether these times are single observations, means, or medians, and then explain the ratio. If the baseline and candidate are run alternately in each round, you can also first calculate the ratio for each round and then aggregate the paired results; this statistic differs from taking the median of each group separately and then dividing them.

## How Computation, Transfer, and Submission Each Form Overhead

The intermediate tensor between the elementwise activation and the multiplication adds one write-back and one read; fusion can try to eliminate this part of the transfer. The situation in matrix multiplication is different: if the loaded input sub-tiles participate in more multiply-adds, data reuse can be improved. With small inputs, this computation may finish quickly, and host submission and task launch instead account for a larger proportion.

Execution traces can help distinguish these cases: does the time mainly fall inside the kernel, or in the gaps between calls? In the former case, continue analyzing computation and memory access; in the latter, look at task submission. Bandwidth, compute throughput, and launch count are used to explain the time, and the final comparison is still the total time within the same scope.

<a id="为什么局部变快可能只带来很小的整体改善"></a>

## Why a Local Speedup May Bring Only a Small Overall Improvement

Suppose an operator accounts for a proportion $f$ of the original total time, and after replacement the speed of that operator is $s$ times the original. Assuming the time of the remaining stages is unchanged and there are no new layout conversions, synchronizations, or changes in overlap, the overall speedup is:

$$
S=\frac{1}{(1-f)+f/s}.
$$

For example, suppose the original total time is 100 time units, of which this operator accounts for 10; after the operator becomes twice as fast, it uses only 5, and the total time still requires 95. Here $f=0.1$ and $s=2$, and the overall speedup is about $1.053$. This is an example calculated under the above assumptions; if the replacement also adds copies or changes execution overlap, these times must also be included.

## Choosing the First Change from the Baseline

Returning to the activation and multiplication example, the most direct change is to try to reduce intermediate tensor reads and writes and one task submission. If compilation has already achieved these two points, then analyze the memory access of the generated kernel afterward; if the time mainly falls in the gaps between many short tasks, then consider graph replay. The next step uses [Graph Compilation and Fusion](./02_graph_compilation_and_fusion.md) to observe how this computation is merged.
