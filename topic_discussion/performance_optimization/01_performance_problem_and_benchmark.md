# 01 Define the Optimization Goal and Comparison Conditions

## Section Guide

When training slows down, memory runs short, or serving tail latency rises, first select from the measurement records the metric to improve, then specify which conditions the baseline and the candidate keep identical. For example, reducing memory use may allow a slightly slower step, but training throughput and quality still need to meet requirements set in advance.

This section turns an existing diagnosis into a comparable experiment: record the change, the target, the guardrail metrics, and the stopping conditions, and distinguish actual gains, workload changes, and invalid runs.

## What Information to Extract from the Diagnosis Record

A diagnosis record should be able to point out the constrained stage, the objects involved, and the measurements that support the judgment. When there is only a hotspot name or a utilization screenshot, first add measurements that can distinguish causes, then choose the change.

| Information | What to record | How it is used in the candidate experiment |
|:---|:---|:---|
| Phenomenon and scope | Which input, device, and run stage show slowness or insufficient capacity | Select a baseline that can reproduce the problem |
| Possible cause | Timeline, object residency, resource reference, or dependencies | Indicate the work or wait the change should reduce |
| Explanations already checked | Comparison results, counterexamples, and phenomena still unexplained | Avoid re-testing causes that have been ruled out |
| Target and guardrail metrics | Primary target, correctness, quality, failure rate, and resource budget | Determine adoption and stopping conditions in advance |
| Changes to compare | Configuration differences, expected gain, and added cost | Test one hypothesis with a clear effect at a time |

## Which Measurement to Add First When Evidence Is Insufficient

Start with a lightweight method that can distinguish causes; when dependencies or a specific compute path need to be confirmed, collect an execution trace or compute-kernel metrics. For tools and sampling methods, see [Performance Analysis](../performance_analysis/intro.md).

| Current question | Preferred method | Result to bring back |
|:---|:---|:---|
| Which stage is slow | Fix the input, time the stages, and keep repeated samples | The anomalous stage, total time, and fluctuation range |
| Whether waiting extends the completion time | Collect events and dependencies with PyTorch Profiler or Nsight Systems | Predecessor events, exposed wait, and the critical path |
| Which objects form the peak | Memory statistics, memory snapshots, and records of object creation and release | Peak moment, coexisting objects, and object sizes |
| Whether the target compute kernel takes effect | Backend logs, the Profiler operator table; use Nsight Compute when necessary | The actual kernel, input shapes, local time, and fallback path |
| Why serving tail latency rises | Record arrival, queueing, first-token, and subsequent-output times separately | Request length distribution, TTFT, TPOT, P99, and failure rate |

## How the Primary Target and Guardrails Work Together

For the same round of comparison, determine one primary target first, and treat the other metrics that may degrade as check conditions. Token throughput is counted by effective work; after adding padding or changing the generation length, the throughput number cannot be used directly as a gain for the same amount of work.

| Primary target | What it reflects | What to check at the same time |
|:---|:---|:---|
| Reduce training step time | Completion time of the forward pass, backward pass, and update within a fixed training step | Effective batch, effective token throughput, training quality |
| Increase training throughput (Token/s) | Number of effective tokens processed per second | Data and supervision rules, effective batch, memory, and quality |
| Reduce peak memory | Objects resident at the same time within the measurement interval and allocation overhead | Step time, throughput, quality; distinguish the allocated amount from the amount the allocator retains |
| Reduce TTFT | Time from request arrival to the first output token | Queueing, prefill, cache state, and subsequent generation speed |
| Reduce TPOT | Average generation time per output token after the first token | The specific statistical definition, generation length, batch, and scheduling; the mean cannot describe all interval fluctuations |
| Reduce P99 latency | The 99th percentile of the latency distribution | Request size and distribution, failures and rejections, throughput, and the serving time limit |
| Reduce exposed communication or I/O | Communication or transfer waits that actually lengthen the critical path | End-to-end time, concurrency contention, buffers, and correctness |

## How to Keep the Baseline and Candidate Comparable

Fix the conditions unrelated to the current hypothesis and list the intended change separately. For example, when testing BF16, the data type is the controlled variable; when testing asynchronous copy, keep the data type, input, and model the same. Register scaling experiments after changing the batch or concurrency separately, and explain them apart from the direct gain under a fixed workload.

[Performance Analysis · Reproducible Baseline](../performance_analysis/02_reproducible_baseline.md) and [Part 00 · 20 Performance Evidence and Experiment Design](../../00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.ipynb) provide recording and pairing methods; the table below is used to check whether the candidate is still comparable with the original baseline.

| Condition | What to fix or record explicitly | How to handle a change |
|:---|:---|:---|
| Model and input | Model and data versions, sample set, length distribution, output limit, effective batch, and concurrency | List explicitly when used as an intended variable; re-establish a control for other changes |
| Runtime environment | Hardware, software, backend, data type, parallel configuration, and cache state | Check whether the difference is expected; do not assume it is the same condition by default |
| Measurement method | Warmup, repetition count, in-round order, synchronization points, timing interval, and memory statistics | Keep consistent; separate cold start from steady state |
| Raw records | Per-run samples, pairing relationships, failures and rejections, quality results | Save the baseline and candidate separately; do not fill missing results with zero |
| Decision threshold | Primary target, quality, resource budget, allowed regression, and stopping conditions | Determine before seeing the results; the candidate must not be relaxed on the fly |

![Compare candidates after fixing the input and measurement conditions](../../docs/public/topic_discussion/performance_optimization/performance_comparison_contract.svg)

## Which Results Mean You Should Stop or Re-compare

Failed runs still count toward the failure or capacity analysis, but are not used as successful latency samples. Input changes, measurement confounding, and candidate failure should also be recorded separately, so that a uniform discard does not leave only the fastest group.

| Observation | Impact on the current comparison | Handling |
|:---|:---|:---|
| Input length, batch, or concurrency changed unexpectedly | The workload differs, so the result cannot be attributed to the original change | Restore the fixed input, or build a separate scaling control |
| The first run is mixed with steady state | Loading, compilation, or cache overhead is mixed with continuous execution | Record by run stage separately |
| The candidate silently falls back | The actual execution is not the target strategy | Save the path and warnings; judge the target strategy's gain after fixing it |
| Only an aggregate value or a single run | Fluctuation and pairing relationships cannot be re-checked | Keep the current records and collect per-run samples |
| Correctness or quality exceeds the limit | The performance result does not meet the adoption conditions | Disable the candidate and keep the failure record |
| OOM or requests rejected | This configuration cannot complete the target workload | Record the failure stage, capacity, and configuration; do not compute a speedup for that failure point |
