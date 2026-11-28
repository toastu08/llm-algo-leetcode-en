# Profiling Walkthrough

Start from a reproducible training slowdown or a rise in request latency, and track the same set of inputs, run conditions, and measurement scope: first confirm that the run is valid, then collect the baseline, timeline, and residency records, use discriminating comparisons to narrow down the cause, and finally decide whether to re-measure, try a candidate, or roll back.

`Clarify the phenomenon and requirements → Fix the comparison conditions → Locate time and residency → Check resource constraints → Paired re-measurement → Record the diagnosis and action`

## First Write "Slower" as a Testable Question

A slower request needs to state the input length, the concurrency, and the backend, as well as whether TTFT, TPOT, or end-to-end latency is being observed; a slower training step needs to state whether the timing includes data loading, synchronization, and parameter updates. First rule out incorrect output or numerical anomalies, and write down the quality and failure-rate requirements, then use the [measurement question page](./01_why_profiling_matters.md) to organize the hypotheses to be verified.

![How a performance phenomenon becomes a testable question](../../docs/public/topic_discussion/performance_analysis/profiling_evidence_overview.svg)

## Fixing the Baseline Shared by Later Observations

The time of the same piece of code is affected by warmup, input shapes, caches, and system load. The [reproducible baseline](./02_reproducible_baseline.md) saves the run conditions, the per-iteration samples, and the failure reasons. When precision or backend is a study variable, register it explicitly and align the remaining conditions; whether initialization, compilation, and warmup are counted also needs to be stated in advance.

![Fix the comparison conditions, save the baseline, and use it for later analysis](../../docs/public/topic_discussion/performance_analysis/reproducible_baseline_contract.svg)

## Following the Timeline to Find Who Is Waiting for Whom

Computation, kernel launches, input transfers, and host preparation may happen at the same time. [Timeline and critical path](./03_time_breakdown_and_trace_reading.md) first distinguishes the sum of event durations, the activity coverage time, and the end-to-end completion time, then checks by dependency which wait actually extends the completion time.

![Time, input transfers, and the critical path](../../docs/public/topic_discussion/performance_analysis/time_breakdown_trace.svg)

## Putting the Memory Peak Back into the Object Residency Interval

A peak on the timeline needs to be explained by the objects still resident at the same moment. [Memory residency](./04_memory_timeline_and_residency.md) checks active allocations, allocator reservations, temporary workspaces, and long-lived state separately, and compares the theoretical ledger with the measured values for the corresponding scope; the difference between two independent maxima cannot substitute for the allocator reservation difference at the same instant.

![Memory timeline and object residency](../../docs/public/topic_discussion/performance_analysis/memory_timeline_diagnosis.svg)

## Checking the Cause with Resource References and Discriminating Experiments

Event hotspots and memory peaks give the observation locations; [bottleneck attribution](./05_bottleneck_attribution.md) then combines the compute volume, the transferred bytes, and empirical references to choose an explanation that the next comparison can overturn. Multi-GPU waits also require confirming that communication is ready, which computations it can overlap with, and whether the next consumption point really waits for the communication to finish.

![Communication waits and compute overlap](../../docs/public/topic_discussion/performance_analysis/communication_overlap_map.svg)

## Using Paired Samples to Distinguish Regression from Gain

[Paired regression](./06_benchmark_design_and_regression_validation.md) preserves the target metric, quality, tail latency, and failed runs at the same time. Not exceeding the allowed degradation range and achieving the minimum improvement are two separate judgments; when something is locally faster but the end-to-end time is not shortened, continue checking the unchanged critical path or the new main constraint. Formulas and denominators can be found in the [formula index](./formula_reference.md).

![Paired benchmark, regression thresholds, and quality guardrails](../../docs/public/topic_discussion/performance_analysis/benchmark_validation_board.svg)

## Turning the Diagnosis into the Next Concrete Action

When the evidence is insufficient, add the missing fields; when the attribution is clear, select one candidate; after a local comparison passes, proceed to combined re-measurement; when quality or resource conditions fail, record the reason and roll back. The [diagnostic record](./07_diagnosis_and_action_decision.md) and the [judgment handbook](./casebook.md) help write down the applicable inputs, the evidence locations, the unexplained phenomena, and the conditions for the next re-measurement.

![The decision path from diagnosis to action](../../docs/public/topic_discussion/performance_analysis/action_decision_board.svg)
