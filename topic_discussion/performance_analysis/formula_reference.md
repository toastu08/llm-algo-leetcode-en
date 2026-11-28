# Performance Analysis Formula Reference and Symbol Conventions

This page collects the measurement, time, residency, resource reference, and regression formulas used repeatedly in performance analysis. First check the measurement scope, units, and conditions of validity, then follow the entries in the tables to read the mechanism explanations; the specific collection procedures and derivations remain in the body text and mechanism exercises. For term meanings, see the [Glossary](./glossary.md); for formal results and raw artifacts, see the [experiment asset table](./experiment_assets.md).

## Shared Symbols and Units

Times within one formula must come from comparable clocks and measurement scopes. Hardware theoretical upper bounds, empirical references, and actual observations are recorded separately; the baseline and candidate differ only in the pre-declared experimental variables.

| Symbol | Meaning | Unit or range |
|:---|:---|:---|
| $T$ | Total elapsed time within the stated measurement scope | Seconds; divide by 1000 when converting from milliseconds |
| $N$ | Amount of work completed within the measurement window | Samples, requests, or tokens; one must be specified |
| $T_b,T_c$ | Baseline and candidate times for the same scope | Use the same time unit and statistical method |
| $I_i=[s_i,e_i)$ | Half-open interval of event $i$ on the shared timeline | $e_i\ge s_i$ |
| $d_i$ | Duration of event $i$ | $d_i=e_i-s_i$ |
| $b_i,a_i,f_i$ | Byte count, allocation instant, and release instant of storage $i$ | byte; $a_i\le f_i$ |
| $A(t),R(t)$ | Allocator active allocation and reserved amounts at the same instant | byte; correspond to `allocated` and `reserved` |
| $F,B$ | Floating-point operation count of the selected compute scope and bytes read/written at the specified storage level | FLOP, byte; $B>0$ |
| $P_{\max},W_{\max}$ | Theoretical throughput and bandwidth upper bounds matching the precision, compute path, and storage level | FLOP/s, byte/s |
| $P_{\mathrm{ref}},W_{\mathrm{ref}}$ | Reference throughput and reference bandwidth measured by the specified microbenchmark | FLOP/s, byte/s; not a strict upper bound |
| $n$ | Number of valid paired samples | Positive integer; does not include failed pairs |
| $\delta,\epsilon$ | Maximum allowed relative latency degradation, required minimum relative latency reduction | $\delta\ge0$, $0<\epsilon<1$ |

## Measurement Windows, Throughput, and Latency

The work amount and time window of throughput must be defined together; when comparing latency, speedup and latency reduction use different denominators. Request-level metrics must further distinguish the first token, the last token, and the request completion instant.

| Object | Canonical expression | Conditions and explanation | Mechanism entry |
|:---|:---|:---|:---|
| Window throughput | $Q=N/T$, $T>0$ | The unit is the specified work unit per second; whether queueing is counted and the number of failed and incomplete items are recorded separately | [03 Time Window Summary](./03_time_breakdown_and_trace_reading.md#同一时间窗口怎样汇总) |
| Speedup | $S=T_b/T_c$, $T_b,T_c>0$ | $S>1$ means the candidate is faster; state whether the comparison is fixed to the mean, median, or a paired statistic | [03 Time Window Summary](./03_time_breakdown_and_trace_reading.md#同一时间窗口怎样汇总) |
| Relative latency reduction | $d=1-T_c/T_b$ | $d>0$ means latency decreased; $S-1$ and $d$ are not the same ratio | [06 Paired Comparison](./06_benchmark_design_and_regression_validation.md) |
| Time to first token | $\mathrm{TTFT}=t_1-t_0$ | $t_0$ is the start of request timing and $t_1$ is the arrival instant of the first output token; state whether network, queueing, and input processing are included | [03 Scenario and Stages](./03_time_breakdown_and_trace_reading.md#建立可比较的时间基线) |
| Mean per-output-token interval | $\mathrm{TPOT}=(t_C-t_1)/(C-1)$, $C\ge2$ | $C$ is the number of output tokens and $t_C$ is the arrival instant of the last output token; streaming chunks do not necessarily correspond one-to-one with tokens, and the expression is undefined when $C<2$ | [03 Scenario and Stages](./03_time_breakdown_and_trace_reading.md#建立可比较的时间基线) |
| End-to-end latency | $T_{\mathrm{e2e}}=t_{\mathrm{end}}-t_0$ | $t_{\mathrm{end}}$ is the agreed request completion instant, which may be later than the arrival of the last token; reported separately from time to first token | [01 Measurement Questions](./01_why_profiling_matters.md) |

## Time Overlap and the Critical Path

The sum of event durations double-counts overlapping intervals; the union of intervals describes only the activity coverage time. Completion time also depends on dependencies, resource ordering, and whether waits are fully recorded.

| Object | Canonical expression | Conditions and explanation | Mechanism entry |
|:---|:---|:---|:---|
| Activity coverage time | $T_{\mathrm{busy}}=\operatorname{len}(\bigcup_i I_i)\le\sum_i d_i$ | `len` denotes the total length of the interval union; gaps between activities are not counted, and nested host and device events are analyzed by layer | [03 Overlapping Intervals](./03_time_breakdown_and_trace_reading.md#同一时间窗口怎样汇总) |
| Dependency time lower bound | $T_{\mathrm{dep}}=\max_{p\in\mathcal P}\sum_{i\in p}d_i$, $T_{\mathrm{obs}}\ge T_{\mathrm{dep}}$ | $\mathcal P$ is the set of dependency paths from start to end and $p$ is one such path; the event graph is acyclic, and time and scope are consistent | [Part 02 · PERF-TRACE](../../02_PyTorch_Algorithms/PERF-TRACE_Trace_Dependencies_and_Critical_Path.ipynb) |
| Completion time reconstruction | $T_{\mathrm{obs}}=T_{\mathrm{dep}}$ | Holds only when all required launch, wait, and resource-serialization constraints are expressed and the durations are accurate; missing dependencies do not justify claiming a successful reconstruction | [03 Dependencies and Observation](./03_time_breakdown_and_trace_reading.md#同一时间窗口怎样汇总) |

## Object Residency and VRAM Peaks

First determine the creation and release intervals of independent storage, then compute the total at the same instant. Views of shared storage are counted only once; the tensor ledger, allocator statistics, and whole-device usage belong to different measurement scopes.

| Object | Canonical expression | Conditions and explanation | Mechanism entry |
|:---|:---|:---|:---|
| Resident amount | $M(t)=\sum_i b_i\mathbf1(a_i\le t<f_i)$ | $\mathbf1$ is the indicator function; storage size is fixed within each interval, and allocation and release events use a consistent order | [04 Residency Intervals](./04_memory_timeline_and_residency.md#用驻留区间解释峰值) |
| Residency peak | $M_{\mathrm{peak}}=\max_t M(t)$ | The peak may persist for a period; it is not the sum of each object's independent peak at different instants | [Part 02 · PERF-MEMORY-TIMELINE](../../02_PyTorch_Algorithms/PERF-MEMORY-TIMELINE_Memory_Residency_and_Peak_Overlap.ipynb) |
| Same-instant reserved difference | $D(t)=R(t)-A(t)$ | Denotes space held by the allocator but not used by active allocations; it is neither equal to the fragmentation amount nor to $\max_tR(t)-\max_tA(t)$ | [04 Allocator Observation](./04_memory_timeline_and_residency.md#先定位峰值与生命周期) |

## Arithmetic Intensity and Resource Reference

First select the operator, precision, and storage level, then compare computation and transfer. The theoretical Roofline is an idealized upper-bound model; the reference value measured by a microbenchmark is used to locate the gap and cannot serve as an unsurpassable hardware limit.

| Object | Canonical expression | Conditions and explanation | Mechanism entry |
|:---|:---|:---|:---|
| Arithmetic intensity | $I=F/B$ | Unit FLOP/byte; the minimum transfer estimate and the actually measured traffic are labeled separately | [05 Arithmetic Intensity](./05_bottleneck_attribution.md#用算术强度比较计算与带宽约束) |
| Ideal throughput upper bound | $P\le\min(P_{\max},I W_{\max})$ | $P$ is the actual compute throughput of the selected scope, in FLOP/s; all terms match the same compute path and storage level | [Part 02 · PERF-ROOFLINE](../../02_PyTorch_Algorithms/PERF-ROOFLINE_Arithmetic_Intensity_and_Resource_Ceiling.ipynb) |
| Ideal time lower bound | $T\ge\max(F/P_{\max},B/W_{\max})$ | Launch, synchronization, queueing, and non-overlappable phases make the actual time longer; a local lower bound does not directly explain an end-to-end bottleneck | [05 Arithmetic Intensity](./05_bottleneck_attribution.md#用算术强度比较计算与带宽约束) |
| Theoretical machine balance point | $I^*=P_{\max}/W_{\max}$ | Unit FLOP/byte; in the idealized model, separates compute-side and bandwidth-side constraints | [Performance Analysis Glossary](./glossary.md) |
| Relative empirical reference | $P_{\mathrm{obs}}=F/T_{\mathrm{kernel}}$, $\rho=P_{\mathrm{obs}}/P_{\mathrm{ref}}$ | $T_{\mathrm{kernel}}>0$ is the device timing for the matched scope; different shapes and paths can make $\rho>1$, which is not registered as hardware efficiency above 100% | [05 Empirical Reference](./05_bottleneck_attribution.md#用算术强度比较计算与带宽约束) |

## Overlap of Communication and Independent Computation

When communication is already ready, starts at the same time as independent computation, and both must complete before the next consumption point, you can estimate how much longer that consumption point waited. Complex dependencies, launch latency, and resource contention still need to be checked against the actual timeline.

| Object | Canonical expression | Conditions and explanation | Mechanism entry |
|:---|:---|:---|:---|
| Simplified exposed wait | $T_{\mathrm{wait}}=\max(0,T_{\mathrm{comm}}-T_{\mathrm{ind}})$ | $T_{\mathrm{comm}}$ is the communication time and $T_{\mathrm{ind}}$ is the independent computation window; all three use consistent units. The formula does not automatically apply to every communication schedule | [05 Communication Overlap](./05_bottleneck_attribution.md#通信何时延长完成时间) |

<a id="配对回归、收益与失败分母"></a>

## Paired Regression, Benefit, and Failure Denominator

For latency-type metrics, smaller is better. For each pair, first compute the candidate-to-baseline ratio, then estimate the interval over complete sample pairs; failed pairs do not enter the normal latency samples, but failed runs must remain in their respective failure-rate denominators.

| Object | Canonical expression | Conditions and explanation | Mechanism entry |
|:---|:---|:---|:---|
| Paired ratio | $r_i=c_i/b_i$, $\widehat r=\operatorname{median}_{i=1,\ldots,n}(r_i)$ | $b_i,c_i>0$ are the baseline and candidate times of pair $i$; the median paired ratio and the ratio of the two group medians are reported separately | [06 Paired Ratios](./06_benchmark_design_and_regression_validation.md#配对比值怎样变成回归判断) |
| Interval estimate | $[L_r,U_r]$ is the confidence interval of $\widehat r$ | Record the sample count, confidence level, and resampling method; when samples are correlated, use a matching block scheme, and do not treat the interval as the range of a single observation | [Part 02 · PERF-REGRESSION](../../02_PyTorch_Algorithms/PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.ipynb) |
| Latency regression passes | $U_r\le1+\delta$ | Premised on passing the quality, failure-rate, and minimum-pair-count checks; passing the regression check may still be slightly slower than the baseline | [06 Regression Thresholds](./06_benchmark_design_and_regression_validation.md#配对比值怎样变成回归判断) |
| Clear latency degradation | $L_r>1+\delta$ | Latency degradation exceeds the pre-allowed range | [06 Regression Thresholds](./06_benchmark_design_and_regression_validation.md#配对比值怎样变成回归判断) |
| Regression conclusion pending | $L_r\le1+\delta<U_r$ | The interval crosses the threshold; add paired samples or control noise | [06 Regression Thresholds](./06_benchmark_design_and_regression_validation.md#配对比值怎样变成回归判断) |
| Minimum latency benefit achieved | $U_r\le1-\epsilon$ | Supports the required improvement under the fixed workload and confidence method; other goals such as VRAM savings set their own benefit and time-cost thresholds | [06 Benefit versus Regression](./06_benchmark_design_and_regression_validation.md#结果如何进入下一步) |
| Failure rate | $p_{\mathrm{fail}}=K_{\mathrm{fail}}/K_{\mathrm{all}}$, $K_{\mathrm{all}}>0$ | $K_{\mathrm{all}}$ is the total number of formal runs counted under the pre-defined rules and $K_{\mathrm{fail}}$ is the number of failures; baseline and candidate are counted separately, and OOM, timeout, or quality failures are not deleted | [06 Pairing and Failure Records](./06_benchmark_design_and_regression_validation.md#为什么要配对、记录顺序和失败) |

## Where to Look for Other Formulas

Loss, communication algorithms, quantization error, and cost models each have their own mechanism explanations. After completing measurement and regression judgment, choose an entry point according to the actual problem.

| Object needing explanation | Continue reading |
|:---|:---|
| Gradients, effective updates, training state, and recomputation traffic | [Backpropagation and Training Mechanism Formula Index](../backpropagation_training_mechanism/formula_reference.md) |
| Collective communication, state sharding, and scaling efficiency | [Communication and Parallelism](../communication_parallelism/intro.md) |
| Quantization scaling, calibration error, and low-bit execution | [Quantization and Compression](../quantization_compression/intro.md) |
| Candidate resource trade-offs, combined benefit, and cost judgment | [Performance Optimization](../performance_optimization/intro.md) |
