# 01 Fix the Measurement Object and the Question

When training steps slow down, time to first token (TTFT) rises, or multi-GPU scaling degrades, first point out the stage that slowed down, the affected metrics, and the run conditions, then trace the cause.

## Check the Run First, Then Fix the Question

First check whether the input shapes, values, and outputs meet the requirements. Record OOM, timeouts, or incorrect output separately in the failure statistics; they cannot be treated as latency samples that completed normally. For valid runs, record the conditions in the table below, and propose a cause that the next measurement can check, for example “the device is waiting for input transfer to finish”.

| What to record | Example | Purpose |
|:---|:---|:---|
| Phenomenon and stage | Time per output token (TPOT) rises in the decode stage | Limit where the problem occurs |
| Target metric | `TPOT`, `step_time_ms`, peak memory | Clarify the comparison direction and units |
| Workload | Model, input length, batch, concurrency, and sampling parameters | Make the result reproducible |
| Possible cause | Input transfer lengthened the critical path | Specify the events to observe, and how to verify this explanation |
| Quality gate | Allowed range of output error, task score, and failure rate | Performance comparison also checks whether the result is usable |

![From performance phenomenon to measurable question](../../docs/public/topic_discussion/performance_analysis/profiling_evidence_overview.svg)

## How to Check a Cause with a Comparison

Hotspots, peaks, and utilization provide positions to check. To judge a cause, you also need to change one related factor under fixed conditions, and observe whether the expected event and the target metric change along with it. For example, when checking input waiting, you can compare the transfer timing, device idle intervals, and training step latency under the same batch. This kind of discriminating comparison is used to check a cause; an optimization plan separately needs its benefit and quality verified.

| Existing observation | What it can indicate | Next step |
|:---|:---|:---|
| A single timing or screenshot | There is a phenomenon worth checking | Fix the workload and establish a baseline |
| The execution trace is consistent with the stage change | Some stage may be lengthening the critical path | Check input, shapes, synchronization, or state changes |
| After changing one factor, the event and target metric change as expected | The current result supports that this factor limits performance | Repeat the comparison, and check other possible explanations and output quality |

## What Each Kind of Analysis Result Answers

Metrics describe the size of a change, execution traces record ordering and waiting, and profiling locates the objects that consume time; combine these records to propose a cause, then check it with a comparison. When a candidate or version change already exists, use the performance regression check to judge whether the regression exceeds the allowed range.

| Analysis result | Mainly answers | Typical contents |
|:---|:---|:---|
| Metric | How large a change occurred? | Latency, throughput, peak memory, failure rate, and scaling efficiency |
| Execution trace | When did events happen, and who is waiting for whom? | CPU / GPU timeline, CUDA streams, synchronization, communication, and I/O |
| Profiling | Which objects concentrate time and resources? | Operators, compute kernels, call stacks, memory objects, and residency |
| Bottleneck attribution | Which kind of computation, resource, or wait is currently limiting the target metric? | Computation, bandwidth, capacity, communication, I/O, queueing, and discriminating experiments |
| Performance regression check | Does a candidate or version change exceed the allowed regression range? | Paired distributions of the baseline and candidate, thresholds, quality, and failures |

## Moving to a Reproducible Baseline

Run validity can be checked with [Part 00 · 19 Anomaly Localization](../../00_Prerequisites/19_Debugging_and_Anomaly_Localization.ipynb), then use [Part 00 · 20 Performance Evidence and Experiment Design](../../00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.ipynb) to fix the metrics and result fields. [Part 01 · 13 Profiling and Bottleneck Analysis](../../01_Hardware_Math_and_Systems/13_Profiling_and_Bottleneck_Analysis.ipynb) provides the foundation for resource attribution; then move to the [reproducible baseline](./02_reproducible_baseline.md) to save the run conditions.

Related reading: [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html).
