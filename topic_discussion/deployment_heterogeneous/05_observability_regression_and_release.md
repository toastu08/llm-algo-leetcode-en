# 05 Observability, Regression, and Release

A single benchmark can show how a candidate performs in one environment, but it cannot show that the result still holds after a version upgrade, model replacement, hardware migration, or traffic change. Deployment delivery must bring environment, path, quality, and failure signals into observability together.

![Deployment gate from candidate identity to post-release regression](../../docs/public/topic_discussion/deployment_heterogeneous/release_gate_flow.svg)

## How five evidence layers correspond to the same run
| Evidence layer | What to record | What it answers |
|:---|:---|:---|
| Environment | hardware, driver, runtime, backend version | whether the result is reproducible and whether version drift occurred |
| Request | workload, input length, concurrency, modality, sampling rules | whether the comparison uses the same load |
| Path | artifact, dtype, cache, routing, and key configuration | whether the expected candidate actually ran |
| Metric | TTFT, TPOT, throughput, P95/P99, memory, transfer | whether the SLO is met and where the bottleneck is |
| Quality and failure | task score, regression samples, OOM, fallback, error category | whether the performance gain comes at the cost of quality or reliability |

## How one result becomes release evidence

| Stage | Check to perform | Enter only after passing |
|:---|:---|:---|
| Preparation | manifest complete; model, template, backend, and hardware can be located | load gate |
| Load gate | minimal request succeeds; error information is recoverable; key configuration is echoed | quality gate |
| Quality gate | fixed samples, failure samples, and thresholds all pass | small workload validation |
| workload validation | baseline / candidate use the same request configuration; record repetitions and variance | stable benchmark or canary |
| Post-release regression | rerun the minimal set on a new version, model, hardware, or traffic change | `accept` stays valid or is downgraded to `tune` |

## How the minimal regression set determines the failure action

The minimal regression set does not need to cover all production traffic, but it must include the inputs most easily changed by the candidate: short requests, long requests, target-modality samples, samples that easily trigger stop rules, and one known failure sample. Each sample should be associated with a `workload_id`, a quality assertion, and the expected failure/success state.

For serving-side results, it is recommended to count "request failure", "quality failure", "capacity failure", "performance regression", and "configuration/path unclear" separately. This distinguishes problems that need an artifact fix, problems that need a workload adjustment, and problems that need a change to the backend or topology.

![How failure type determines blocking, re-measurement, degradation, or rollback](../../docs/public/topic_discussion/deployment_heterogeneous/failure_release_actions.svg)

## How to explain adoption, tuning, and rejection before release

Before release, first run the loadability and quality gates, then a small-scale workload validation, and only then expand to a stable benchmark. When a failure occurs, keep the original error, the candidate identity, and the reproduction conditions; this makes `reject` and `tune` reviewable engineering conclusions as well.

## From paired regression to release validation

Next, proceed to [06 Heterogeneous Selection and Cost Decision](./06_heterogeneous_selection_and_cost_decision.md) to turn the observed evidence into conditional option selection.
