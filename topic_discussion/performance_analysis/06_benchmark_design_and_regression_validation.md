# 06 Benchmark Design and Regression Validation

When a candidate change or a version comparison already exists, use paired measurements of the same workload to check the difference, while preserving quality, variance, and failure states. This section separately judges "whether the allowed degradation range is exceeded" and "whether the target gain is achieved".

## Making the Baseline and Candidate Comparable

First declare the mechanism that the candidate is meant to change, then fix the other conditions. When precision or the execution backend is the object of study, record the configuration and the actual execution path on both sides separately, and use the same task and quality requirements. In the figure, the baseline and candidate on the same row form one sample pair, and the order alternates from round to round; the equal-width boxes indicate only the run order, not the elapsed time. The actual results preserve both the gain and the cost.

| Field | Comparison requirement | Reason for recording |
|:---|:---|:---|
| Workload | Model, input, batch size, concurrency, and output length are identical | Rule out input differences |
| Environment | Hardware and non-experimental variables are identical; if precision or backend is intentionally changed, register it separately | Distinguish the intended mechanism change from environment drift |
| Measurement process | Warmup, number of repetitions, and statistics method are identical | Reduce the influence of cold start and noise |
| Target metric | Latency, throughput, peak memory, or scaling efficiency | Verify the original hypothesis |
| Guardrail metric | Quality, OOM, P99, cost, or failure rate | Detect costs that were shifted elsewhere |

![Benchmark validation and regression checks](../../docs/public/topic_discussion/performance_analysis/benchmark_validation_board.svg)

<a id="为什么要配对、记录顺序和失败"></a>

## Why Pair, and Why Record Order and Failures

Background load on the same machine can make two runs slower or faster together. Running the baseline and candidate alternately in adjacent order and then pairing them by the same position can reduce the influence of this kind of common fluctuation on the conclusion. Pairing does not eliminate noise, so the sample count, distribution, or interval must still be reported.

| Design choice | Error it controls | What happens if it is omitted |
|:---|:---|:---|
| Running baseline/candidate alternately | Drift of temperature, cache, and background load over time | A set of results that happened to run first may be mistaken for a gain |
| Using the same input and workload configuration for each pair | Differences in input length, batch size, or concurrency | The latency change cannot be attributed to the candidate itself |
| Keeping failed runs and their reasons | Counting only successful samples overestimates the gain | OOM, timeout, or quality failures are removed from the denominator |
| Checking quality and tail latency together | Averages may hide degradation | A faster average time hides worse output or a worse P99 |

<a id="配对比值怎样变成回归判断"></a>

## How the Paired Ratio Becomes a Regression Judgment

For a metric such as latency, where smaller is better, first compute the ratio of the candidate to the baseline for each valid sample pair, then aggregate the paired ratios. Let $b_i>0$ and $c_i>0$ be the elapsed time of the baseline and the candidate in the $i$-th pair, and $n$ be the number of valid pairs:

$$
r_i=\frac{c_i}{b_i},\qquad \widehat r=\operatorname{median}_{i=1,\ldots,n}(r_i).
$$

$r_i<1$ means the candidate in that pair is faster; $\widehat r$ is the median of the paired ratios and is not equal to the ratio of the two group medians. Resampling whole sample pairs can estimate the confidence interval $[L_r,U_r]$ of $\widehat r$; record the confidence level, the resampling method, and the number of valid pairs. If the samples are serially correlated, use a method that matches the data structure, such as block resampling.

The regression check and the gain validation use different thresholds. Let $\delta\ge0$ be the maximum relative latency degradation allowed in advance and $\epsilon>0$ be the required minimum relative latency reduction, both dimensionless ratios. The table below assumes that quality, failure rate, and the minimum number of pairs have already passed their checks; failed samples remain in the total run count and the failure rate and are not disguised as normal latency samples.

| Check objective | Decision condition | Conclusion that can be drawn |
|:---|:---|:---|
| Does not exceed the regression threshold | $U_r\le1+\delta$ | Passes this latency regression check, but may still be slightly slower than the baseline |
| Clearly exceeds the regression threshold | $L_r>1+\delta$ | The latency degradation exceeds the allowed range |
| Regression conclusion pending | $L_r\le1+\delta<U_r$ | The current interval crosses the threshold; more paired samples or noise control are needed |
| Proves that the minimum gain is achieved | $U_r\le1-\epsilon$ | Supports the required latency improvement under the current workload |

<a id="结果如何进入下一步"></a>

## How the Result Enters the Next Step

Passing the regression check means that the candidate has not crossed the threshold that was set; entering the optimization-combination re-measurement additionally requires support for the target gain and confirmation that quality, capacity, failure rate, and tail latency all meet the requirements. For example, when a latency degradation of 5% is allowed, a candidate that is consistently 2% slower can pass the latency regression check but cannot be registered as a speedup. If the goal is to save memory, check the memory gain and the preset latency cost instead of requiring every metric to improve at the same time.

[Part 02 · PERF-REGRESSION Paired Benchmark and Regression Thresholds](../../02_PyTorch_Algorithms/PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.ipynb) provides practice in paired ratios, failure statistics, intervals, and threshold decisions. Attach this run's workload, quality results, and judgment to the [diagnostic record](./07_diagnosis_and_action_decision.md), then decide whether to re-measure, proceed to optimization, or roll back.
