# 07 End-to-End Benchmark and Decision

## Learning Questions

A candidate with caching enabled returns the first token faster but may occupy more resident memory; a candidate with a higher concurrency limit has higher throughput but may also make a few requests wait longer. A comparison needs to answer the trade-offs in the target workload, not to find the largest speedup.

First declare what the candidate changes, then share the requests, quality, and measurement protocol. Comparing a single cache switch and comparing a whole configuration can share the measurement method, but the causes the two can explain are different.

## Single-Mechanism Attribution and Combined Comparison

A single-mechanism prefix cache experiment can keep the model, the concurrency limit, and the request stream unchanged and switch only caching; a combined comparison can change caching and the concurrency limit at the same time and answer whether the whole configuration is applicable. The latter cannot credit the entire throughput change to caching.

When quantization, the backend, or precision itself is the candidate variable, record the actual values on both sides and share the model semantics, task quality, and request protocol. Fix the remaining conditions, rather than forcing the variable under comparison to be fixed. A paired comparison runs the same request or the same request set under the baseline and the candidate respectively and keeps the results in correspondence; it does not require both sides to run at the same time, nor the execution batches on both sides to be exactly the same. The figure below organizes the comparison according to this meaning.

![Request protocol, paired measurement, and adoption judgment](../../docs/public/topic_discussion/inference_optimization/benchmark_decision_zh.svg)

## Separating Startup, Cache State, and Steady State

The first call may include loading, compilation, kernel selection, and cache preparation. A steady-state comparison of a long-running service can be measured after preparation, but a one-off task still needs to report the startup cost. Warm-up must not quietly pre-establish, on the candidate's behalf, a prefix cache whose establishment should be counted in the cost.

A cache experiment should distinguish cold requests from warm reuse requests: record state establishment, reuse scope, and request order separately. A scheduling experiment, by contrast, keeps the arrival protocol and request events and compares the same request set, rather than comparing only the number of active requests at the same instant.

Alternating measurements over multiple rounds can reduce the influence of order and device state; the summary keeps the samples, failures, and timeouts of each round. When samples are insufficient, a tail percentile is only a description of the current small sample and is not enough to represent production tail latency.

## Why the Same Set of Results Leads to Different Choices

Suppose that in a set of constructed results, a candidate raises throughput from 100 tokens per second to 130 but raises first-token P95 from 200 ms to 350 ms. If an interactive service requires first-token P95 to be no more than 300 ms, it does not meet the gate; if an offline task allows waiting and quality and cost pass, the whole candidate may still be usable. The numbers here only illustrate the decision method.

Quality, failure, and resource budgets first form the acceptable range, and then plans that pass the gates are ranked. A shorter but wrong or truncated answer does not count as effective output. Length buckets group requests for statistics according to the input length or target output budget agreed in advance, for example computing latency separately for short, medium, and long inputs; both sides keep the same grouping, so that averages do not hide long-request degradation, and a candidate that terminates early is not reclassified into a shorter group.

| Object of comparison | Evidence retained | Use in the decision |
| --- | --- | --- |
| Input and candidate identity | Model, requests, arrival, sampling, configuration differences, and versions | Confirm the comparison scope and attribution boundary |
| Request results | TTFT, TPOT, total time, actual length, stopping, and failures | Judge waiting and effective output |
| Resources and path | Memory, execution backend, kernels, cache or communication events | Explain the resource cost and the actual hit |
| Multiple rounds and bucketing | Raw samples, rounds, length buckets, and the statistical basis | Observe variation, tails, and the applicable scope |
| Quality and cost | Independent task quality, resource time, retries, and effective output | Judge whether the benefit covers the cost |

## From Dedicated Comparison to Integrated Re-Test

A local mechanism experiment fixes one main change, a dedicated serving experiment verifies the real request path, and an integrated project independently fixes the serving workload and configuration combination and measures again. Existing results can provide candidate sources but cannot replace timing and quality checks under a new workload.

A single-card candidate can complete the adoption decision directly. Only when the target capacity, throughput, or reliability is still not met should replicas or model-internal parallelism be compared; after entering [Distributed Inference](./08_distributed_inference_and_parallelism.md), additionally record the device count, communication, the slowest participant, and the recovery cost.

An adoption decision needs to distinguish “not yet proven to meet the requirements” from “confirmed to violate a gate”. For example, when performance improves but independent quality has not yet been evaluated, the candidate can only be kept as a candidate pending verification; after an output-equivalence check fails, the comparison requirements declared in advance must still determine whether to reject it directly or to localize the difference first and then re-test. Missing quality evidence and confirmed quality failure cannot be conflated into the same cause, and neither can be adopted directly.

When reading an existing report, interpret `accept`, `tune`, and `reject` according to that report's comparison protocol, and look at the results of each check at the same time; `tune` by itself does not prove that the numerical, execution, or quality checks have passed. When the comparison conditions do not hold, fix the measurement first; an invalid comparison cannot be used to rank candidates by performance.

| Adoption decision | Basis for the decision | Next action |
| --- | --- | --- |
| Adopt | The quality, performance, failure, and resource gates all pass under the current workload | Keep the configuration, the sources, and a recoverable baseline |
| Tune or add evidence | Not yet sufficient to support adoption; the numerical, execution, or quality difference needs to be localized, the evaluation needs to be supplemented, or performance and variation need to be improved | Note item by item which checks passed, failed, or were not evaluated; keep the baseline and make a new decision after fixing or adding evidence |
| Reject | A valid comparison has confirmed a violation of a hard gate declared in advance, such as output correctness that must be met or a resource budget | Keep the failure reason and the original baseline; after the candidate is fixed, re-test with a new label |
