# Operator Optimization Formula Reference and Symbol Conventions

This page collects formulas commonly used in time comparison, tiled addressing, attention state, and resource constraints. First confirm the comparison object, units, and conditions of validity, then follow the entries to read the derivations; constructed examples in the formulas do not represent GPU measurements. For conceptual distinctions, see the [Glossary](./glossary.md); for formal results, see the [Experiment Asset Registry](./experiment_assets.md). Each section defines its symbols within that section.

<a id="时间比较与准备成本"></a>

## Time Comparison and Preparation Cost

$T_b,T_c>0$ are the baseline and candidate times for the same workload scope; the statistical method must be consistent. $b_i,c_i$ are the two paired times in round $i$, and $k$ is the number of valid pairs. Time may be in seconds or milliseconds, but the two cannot be mixed within one formula.

| Object | Canonical expression | Conditions and explanation | Derivation entry |
|:---|:---|:---|:---|
| Speedup | $S=T_b/T_c$ | Greater than 1 means the candidate is faster; state whether single-run, mean, or median is compared | [01 Speedup and Reduction](./01_optimization_targets_and_baselines.md#加速比与耗时降幅怎样计算) |
| Relative time reduction | $d=1-T_c/T_b$ | When 10 ms drops to 8 ms, $S=1.25$ and $d=20\%$ | [01 Speedup and Reduction](./01_optimization_targets_and_baselines.md#加速比与耗时降幅怎样计算) |
| Paired speedup | $s_i=b_i/c_i$, $\widehat s=\operatorname{median}_{i=1,\ldots,k}s_i$ | Compute per round first, then aggregate; report separately from the ratio of the two groups' median times | [05 Multi-round Pairing](./05_measurement_profiling_and_autotuning.md#一次最快值为什么不足以选配置) |
| Reuse count for at least break-even | $n_{\mathrm{break}}=\left\lceil\Delta C/(T_b-T_c)\right\rceil$ | $\Delta C>0$ is the added one-time preparation cost, and $T_b>T_c$; equality only means break-even, and this formula does not apply when steady state is not faster | [05 Preparation Cost](./05_measurement_profiling_and_autotuning.md#准备成本需要多少次调用摊销) |

The amortization model compares "preparation cost + $n$ identical calls"; recompilation, recapture, or layout adaptation added on each call must be counted at its actual frequency and cannot be treated as a cost paid only once forever.

## Addresses, Logical Memory Access, and Task Assignment

Address offsets are in units of elements; multiply by the element byte size when converting to bytes. The GEMM output is $M\times N$, and the output block size is $B_M\times B_N$; $T$ is the total number of output tiles, and $P$ is the number of actually launched Programs.

| Object | Canonical expression | Conditions and explanation | Derivation entry |
|:---|:---|:---|:---|
| 2D view address | $\operatorname{offset}(i,j)=i s_0+j s_1$ | $s_0,s_1$ are strides relative to the view's first element; the logical row width cannot replace an arbitrary view stride | [03 Coordinates and Addresses](./03_kernel_semantics_and_memory.md#逻辑坐标怎样变成实际地址) |
| Total output blocks | $T=\lceil M/B_M\rceil\lceil N/B_N\rceil$ | $M,N,B_M,B_N$ are positive integers; M/N tail blocks still need valid-range masks | [Part 03 · 05 GEMM](../../03_Triton_Kernels/05_Triton_GEMM_Tutorial.ipynb) |
| Loop task numbering | $t_{p,q}=p+qP<T$ | $0\le p<P$, $q\ge0$; step by the actual grid, and a valid tile's remainder ownership is unique | [03 Output Block Assignment](./03_kernel_semantics_and_memory.md#输出块怎样分给多个程序) |
| Flat index to 2D block | $r=\lfloor t/N_{\mathrm{tile}}\rfloor$, $c=t\bmod N_{\mathrm{tile}}$ | $N_{\mathrm{tile}}=\lceil N/B_N\rceil$; the divisor is the number of tile columns, not the number of matrix-element columns | [Part 03 · 06 Persistent GEMM](../../03_Triton_Kernels/06_Triton_Persistent_GEMM_and_Tile_Scheduling.ipynb) |
| Logical reads/writes for post-activation multiply | separate $5Eb$, fused $3Eb$ | $E$ elements, each $b$ bytes; the intermediate has only the current consumer, has a consistent type, and omits a separate write-back. Not measured HBM traffic | [02 Intermediate Tensor Reads/Writes](./02_graph_compilation_and_fusion.md#两次调用之间-中间张量经历了什么) |

Loop partitioning can still be completed by a single kernel launch; the number of Programs is neither the number of CPU launches nor the number of SMs. The accumulator is reinitialized for each new output tile, and partial sums are retained across K sub-blocks of the same tile.

## Attention Block State and Head Mapping

For one query, $s_j$ is a score with scaling and masking implications, and $v_j$ is the corresponding value vector. The old state consists of the row maximum $m$, the exponential sum $\ell$, and the unnormalized weighted accumulation vector $a$. The merge in the table below assumes that the current block has at least one valid key, and the sum iterates only over valid positions; fully empty rows and initially all-empty blocks must be handled separately and cannot directly compute $-\infty-(-\infty)$.

| Object | Canonical expression | Conditions and explanation | Derivation entry |
|:---|:---|:---|:---|
| Update maximum and scaling | $m'=\max(m,\max_j s_j)$, $\alpha=e^{m-m'}$ | The old state and the current block use the same subtract-maximum reference | [04 Cross-block State](./04_attention_and_inference_data_paths.md#跨块保留的最大值、指数和与输出累积量) |
| Update exponential sum | $\ell'=\alpha\ell+\sum_j e^{s_j-m'}$ | The old exponential sum and the new contribution accumulate together | [04 Cross-block State](./04_attention_and_inference_data_paths.md#跨块保留的最大值、指数和与输出累积量) |
| Update weighted accumulation | $a'=\alpha a+\sum_j e^{s_j-m'}v_j$ | Do not scale only the denominator and omit the numerator | [04 Cross-block State](./04_attention_and_inference_data_paths.md#跨块保留的最大值、指数和与输出累积量) |
| Form output | $o=a'/\ell'$ | $\ell'>0$, corresponding to the entire valid-key set | [04 Cross-block State](./04_attention_and_inference_data_paths.md#跨块保留的最大值、指数和与输出累积量) |
| GQA head mapping | $G=H_q/H_{kv}$, $h_{kv}=\lfloor h_q/G\rfloor$ | $H_q$ is the number of Query heads and $H_{kv}$ is the number of KV heads, with the former an integer multiple of the latter; the model head structure is fixed, $0\le h_q<H_q$ | [04 Heads and Valid Lengths](./04_attention_and_inference_data_paths.md#头共享和有效长度怎样约束-kv-读取) |
| Paged position | $p=\lfloor t/L\rfloor$, $u=t\bmod L$ | $t$ is the zero-based logical token position and $L>0$ is the page length; the physical page still requires a block-table lookup | [04 Paging and Quantization](./04_attention_and_inference_data_paths.md#分页与量化分别改变什么) |

Quantized caches are counted by actual storage: $B_q=B_{\mathrm{values}}+B_{\mathrm{metadata}}+B_{\mathrm{padding}}$. The three terms are the bytes occupied by quantized values, scales/zero points used, and extra layout padding; when comparing with floating-point storage of the same logical K/V, do not report only the bit-width ratio of the values.

## Resource Upper Bounds and Transfer Overlap

Resource formulas describe the capacity constraints of a given configuration, and time formulas describe an ideal schedule. Both require checking their assumptions before comparing with device queries or execution measurements.

| Object | Canonical expression | Conditions and explanation | Derivation entry |
|:---|:---|:---|:---|
| Shared memory constraint | $B_S=\lfloor S_{\mathrm{SM}}/S_{\mathrm{block}}\rfloor$ | Byte units are consistent; the actual allocation per block is greater than zero and already accounts for static, dynamic, reserved, and allocation granularity. When zero, this term imposes no limit | [05 Block Resources](./05_measurement_profiling_and_autotuning.md#每块资源怎样限制同时驻留的任务) |
| Multi-resource residency upper bound | $B_{\mathrm{model}}=\min(B_T,B_W,B_S,B_H,\ldots)$ | The terms are limits from threads, warps, shared memory, hardware block count, and so on; without exact register allocation this is only a modeled upper bound | [Part 04 · 05 Resources and Residency](../../04_CUDA_and_System_Optimization/05_CUDA_Block_Resources_and_Residency.ipynb) |
| Predicted occupancy conversion | $O_{\mathrm{pred}}=B_{\mathrm{pred}}\lceil t/W\rceil/W_{\mathrm{SM,max}}$ | $B_{\mathrm{pred}}$ is the predicted blocks/SM for a valid configuration, $t$ is threads/block, $W$ is the warp width, and $W_{\mathrm{SM,max}}$ is the device's per-SM warp limit; this is not a measured active rate | [05 Block Resources](./05_measurement_profiling_and_autotuning.md#每块资源怎样限制同时驻留的任务) |
| Serial transfer and computation | $T_{\mathrm{serial}}=n(h+g)$ | $n\ge1$ independent equal-length batches, each transferring $h$ and computing $g$, using the same time unit | [06 Transfer Overlap](./06_cuda_execution_and_runtime_constraints.md#下一批搬运与当前批计算的重叠) |
| Two-stage ideal pipeline | $T_{\mathrm{pipe}}=h+g+(n-1)\max(h,g)$ | Transfer and computation are each serial and can overlap with each other; buffers are sufficient and dependencies hold, ignoring contention and extra submission cost | [06 Transfer Overlap](./06_cuda_execution_and_runtime_constraints.md#下一批搬运与当前批计算的重叠) |

## Estimating Overall Gain from a Local Improvement

$f$ is the share of the target operator in the original total time $T_0>0$, and $s>0$ is that operator's speedup. The following assumes that the time of the other stages is unchanged, the original stages can be added within this scope, and there are no new overlap changes.

| Object | Canonical expression | Conditions and explanation | Derivation entry |
|:---|:---|:---|:---|
| Overall speedup with no added cost | $S=1/[(1-f)+f/s]$ | $0\le f\le1$; for example, when $f=0.1,s=2$, the overall speedup is about $1.053$ times | [01 Local and Overall](./01_optimization_targets_and_baselines.md#为什么局部变快可能只带来很小的整体改善) |
| With net added adaptation cost | $T_{\mathrm{new}}=T_0[(1-f)+f/s]+\Delta T$ | $\Delta T$ is the net added conversion, invocation, or synchronization time in the same scope that is not already counted in the operator candidate time, to avoid double counting | [07 Layout Copy](./07_integration_benchmarking_and_adoption.md#布局复制带来的额外耗时) |

Theoretical estimates are used to judge order of magnitude; adoption decisions still use actual re-measurement of complete calls, components, and independent workloads. For further calculations of bandwidth upper bounds, time intervals, and regression intervals, see the [Performance Analysis Formula Reference](../performance_analysis/formula_reference.md).
