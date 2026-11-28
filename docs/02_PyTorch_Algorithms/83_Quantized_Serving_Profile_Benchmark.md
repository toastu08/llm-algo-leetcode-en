# 83. Quantized Serving Profile Benchmark | 量化服务 Profile 基准

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `quantization compression`, `deployment` | **Audience:** readers who understand inference metrics and quantization basics

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

A quantized candidate that has passed deployment validation under a fixed workload still has to face different request pressures. Interactive requests care more about first-token latency, mixed traffic needs to balance generation latency and throughput, and offline tasks allow higher concurrency in exchange for total throughput.

This section fixes the quantized deployment asset accepted in 67 and runs three kinds of Profile (a combination of request pressure and service goal) on the same backend: latency-first, balanced, and throughput-first. SLO is an acceptable upper or lower bound on a metric; TTFT is the time from submission to the first token, and TPOT is the average time per subsequent token in the generation stage. A passing scenario produces a stable reference for 72 to re-measure together with other candidates.

**Keywords:** `serving Profile`, `SLO`, `TTFT`, `TPOT`, `throughput`, `tail latency`

## Runtime Environment

- **CPU exercise:** [BASE-CPU](../topic_discussion/inference_optimization/quickstart.md), which validates lineage, service goals, and candidate selection.
- **Real experiment:** [INF-VLLM-011-CU128](../topic_discussion/inference_optimization/quickstart.md), which requires an NVIDIA GPU and a prepared quantized artifact; see Quickstart for creation and check commands.
- **Result entry:** Step 5 runs as `prepare → measure → close`; prepare and close only check on-disk evidence and do not start the backend.

## Prerequisite Reading

- [67. Quantized Inference and Deployment](./67_Quantized_Inference_and_Deployment.md): Provides the only required stable reference for quantized deployment in this section.
- [36. Request Selection, Admission, and Fairness](./36_Decode_Scheduling.md): Optional reading when you need to explain queueing, concurrency, and tail latency.

## Step 1: Carry forward the accepted deployment lineage

The serving pressure comparison starts from a quantized candidate that has already passed paired deployment validation. The upstream record must prove the artifact source, the low-precision execution path, and the current environment at the same time, so that later differences can be attributed to request pressure and service configuration.

| Fixed object | Upstream evidence | Role |
|:---|:---|:---|
| Artifact lineage | Artifact identity, model version, admission reference, and hash | Ensure the three service configurations use the same candidate |
| Execution path | Quantization format, execution backend, fallback status, and log evidence | Prevent different loading paths from entering the comparison |
| Environment identity | GPU, CUDA, PyTorch, and execution backend versions | Explain whether performance changes come from the environment |
| Benchmark entry | Request set version, model, and tokenizer | Generate the three service pressure configurations |

![Evidence chain from quantized artifact to serving Profile](../public/02_PyTorch_Algorithms/83_serving_profile_flow.svg)

## Step 2: Express different service goals with three kinds of Profile

The three kinds of Profile change the request count, concurrency, and generation length, not the model capability or the quantized artifact. Each Profile declares its primary metric and its direction, avoiding placing low-latency and high-throughput configurations in the same ranking.

| Profile | Request pressure | Primary metric | Constraint metrics |
|:---|:---|:---|:---|
| Latency-first | Low concurrency, short generation | TTFT P95, lower is better | TTFT upper limit, failure rate |
| Balanced | Medium concurrency and generation length | TPOT P95, lower is better | TPOT upper limit, throughput lower limit, failure rate |
| Throughput-first | Higher concurrency and longer generation | Output token throughput, higher is better | Throughput lower limit, failure rate |

![Service goals determine the comparison metrics](../public/02_PyTorch_Algorithms/83_serving_profile_metrics.svg)

## Step 3: Check the SLO within a Profile and select a configuration

Within each service configuration, the request set, concurrency, generation cap, and repeat count stay consistent. A candidate first passes the failure status, artifact lineage, and request-load comparability checks, then is filtered by the upper or lower limits of each service goal, and is finally selected according to the primary metric.

| Judgment order | Condition that must be met | Status when not met |
|:---|:---|:---|
| Comparability | Same artifact, Profile, and workload | Exclude the record and keep the reason |
| Completeness | All three pressures are complete, and the primary metric and all SLO metrics are finite and valid | `pending`: judge after the evidence is complete |
| SLO | `max` metrics do not exceed the upper limit, `min` metrics do not fall below the lower limit | The current Profile is unacceptable |
| Evidence level | From repeated measurement on a real backend | CPU or configuration records cannot `accept` |

## Step 4: Implement deployment lineage, Profile contracts, and SLO selection

The problem area splits the service decision into three actions: confirm that the 67 handoff asset is complete, check whether the Profile clearly states the metric direction, and then screen candidates that meet the SLO from real records of the same Profile.

| Task and purpose | Given conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Combine the deployment lineage gate | The extracted acceptance status, artifact identity, and 82 lineage | The three conditions use a conjunction to form the overall status | Valid record and a counterexample with missing lineage |
| TODO 2: Check the Profile contract | workload, primary metric, and directional SLO | All three kinds of Profile can be interpreted independently | Counterexamples with an invalid direction and a missing field |
| TODO 3: Rank among eligible candidates | Records that have completed comparability and SLO filtering | First select by the primary metric direction; on a tie, prefer the candidate with more headroom | Counterexamples for latency, throughput, and a primary-metric tie |


```python
from typing import Any, Dict, List

from tools.quantization_project_runtime import _finite_number, _positive_int, _text

```


```python
SUPPORTED_PROFILES = {"latency", "balanced", "throughput"}
SUPPORTED_DIRECTIONS = {"max", "min"}


def validate_deployment_lineage(deployment: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether the 67 deployment record can serve as the sole upstream asset for the serving Profile."""
    artifact = deployment.get("artifact", {})
    lineage = deployment.get("lineage", {})
    # Given implementation: extract the 67 acceptance status, artifact identity, and 82 lineage facts.
    accepted = (
        deployment.get("stage") == "quantized_deployment"
        and deployment.get("decision", {}).get("decision") == "accept"
    )
    artifact_ready = bool(artifact.get("artifact_id") and artifact.get("path"))
    gate_lineage_ready = bool(
        lineage.get("artifact_gate_reference") and lineage.get("artifact_gate_sha256")
    )
    # TODO 1 (deployment lineage): combine three admission conditions that cannot substitute for each other.
    # lineage_ready = ???  # The acceptance status, artifact identity, and 82 lineage must all hold at the same time.
    if "lineage_ready" not in locals():
        raise NotImplementedError("TODO 1：请完成部署血缘合取规则")
    issues = []
    if not accepted:
        issues.append("deployment_not_accepted")
    if not artifact_ready:
        issues.append("artifact_identity_or_path_missing")
    if not gate_lineage_ready:
        issues.append("artifact_gate_lineage_missing")
    return {"ready": lineage_ready, "issues": issues}


def _positive_workload(workload: Dict[str, Any]) -> bool:
    """Given implementation: check whether the request count, concurrency, generation cap, and repeat count are positive."""
    return all(
        _positive_int(workload.get(key))
        for key in ("num_prompts", "concurrency", "max_tokens", "repeats")
    )


def _valid_slo_rules(slo: Dict[str, Any]) -> bool:
    """Given implementation: check whether each SLO declares a valid direction and numeric threshold."""
    return all(
        isinstance(rule, dict) and rule.get("direction") in SUPPORTED_DIRECTIONS
        and _finite_number(rule.get("limit")) and rule["limit"] >= 0
        for rule in slo.values()
    )


def validate_serving_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether the workload, primary metric, and directional SLO form a complete Profile."""
    workload = profile.get("workload", {})
    slo = profile.get("slo", {})
    # TODO 2 (Profile contract): combine the workload, SLO, and primary-metric constraints.
    # workload_ready = ???  # The workload ID exists, and all four size parameters are positive.
    # slo_ready = ???  # The SLO is non-empty, and every rule passes the direction and threshold checks.
    # primary_ready = ???  # The primary metric must appear in the SLO of the current Profile.
    if not all(name in locals() for name in ("workload_ready", "slo_ready", "primary_ready")):
        raise NotImplementedError("TODO 2：请完成三个 Profile 契约判断")
    issues = []
    if profile.get("name") not in SUPPORTED_PROFILES:
        issues.append("unsupported_profile")
    if not workload_ready:
        issues.append("invalid_workload")
    if not slo_ready:
        issues.append("invalid_slo")
    if not primary_ready:
        issues.append("primary_metric_missing_from_slo")
    return {"ready": not issues, "issues": issues}


def _meets_slo(metrics: Dict[str, Any], slo: Dict[str, Any]) -> bool:
    """Check the SLO according to the max/min direction declared for each metric."""
    for metric, rule in slo.items():
        value = metrics.get(metric)
        if not _finite_number(value) or value < 0:
            return False
        if rule["direction"] == "max" and value > rule["limit"]:
            return False
        if rule["direction"] == "min" and value < rule["limit"]:
            return False
    return True


def _slo_headroom(metrics: Dict[str, Any], slo: Dict[str, Any]) -> float:
    """Given implementation: compute the sum of normalized headroom of an eligible record against each SLO."""
    headroom = 0.0
    for metric, rule in slo.items():
        value, limit = metrics[metric], rule["limit"]
        scale = max(abs(float(limit)), 1.0)
        headroom += ((limit - value) if rule["direction"] == "max" else (value - limit)) / scale
    return headroom


def choose_primary_record(
    records: List[Dict[str, Any]], primary_metric: str, direction: str, slo: Dict[str, Any]
) -> Dict[str, Any] | None:
    """Select a candidate by the primary metric direction; filtering and SLO checks have already been done by the caller."""
    if not records:
        return None
    best = records[0]
    for candidate in records[1:]:
        candidate_value = candidate["metrics"][primary_metric]
        best_value = best["metrics"][primary_metric]
        # TODO 3 (candidate ranking): compare the primary metric first; when the primary metric ties, compare the overall SLO headroom.
        # candidate_is_better = ???
        if "candidate_is_better" not in locals():
            raise NotImplementedError("TODO 3：请完成方向化比较规则")
        if candidate_is_better:
            best = candidate
    return best


def select_serving_candidate(
    records: List[Dict[str, Any]], profile: Dict[str, Any], *, expected_artifact_id: str | None = None
) -> Dict[str, Any]:
    """Within the same Profile, filter incomparable records, check the SLO, and select the candidate with the best primary metric."""
    if not validate_serving_profile(profile)["ready"]:
        raise ValueError("Profile 契约不完整")
    expected_artifact = expected_artifact_id or next((record.get("artifact_id") for record in records if record.get("artifact_id")), None)
    comparable = [
        record for record in records
        if record.get("status") == "ok"
        and record.get("artifact_id") == expected_artifact
        and record.get("profile_name") == profile["name"]
        and record.get("workload_id") == profile["workload"]["id"]
        and record.get("evidence_level") == "real_project_benchmark"
    ]
    feasible = [
        record for record in comparable
        if _meets_slo(record.get("metrics", {}), profile["slo"])
    ]
    primary_metric = profile["primary_metric"]
    direction = profile["slo"][primary_metric]["direction"]
    selected = choose_primary_record(feasible, primary_metric, direction, profile["slo"])
    excluded = [record.get("name", "unnamed") for record in records if record not in feasible]
    return {
        "decision": "accept" if selected else "tune",
        "selected": selected,
        "comparable_count": len(comparable),
        "feasible_count": len(feasible),
        "excluded": excluded,
    }

```


```python
def _deployment_record():
    """Build a deployment record that has passed 67 and carries 82 lineage."""
    return {
        "stage": "quantized_deployment",
        "artifact": {"artifact_id": "qwen-awq-r1", "path": "/tmp/qwen-awq-r1"},
        "lineage": {"artifact_gate_reference": "82_ref.json", "artifact_gate_sha256": "abc123"},
        "decision": {"decision": "accept"},
    }


def _latency_profile():
    """Build an interactive Profile that uses an upper-limit latency SLO."""
    return {
        "name": "latency",
        "workload": {"id": "fixed-chat", "num_prompts": 8, "concurrency": 1, "max_tokens": 64, "repeats": 3},
        "primary_metric": "ttft_p95_ms",
        "slo": {
            "ttft_p95_ms": {"direction": "max", "limit": 500.0},
            "failure_rate": {"direction": "max", "limit": 0.0},
        },
    }


def test_deployment_lineage():
    """Verify that neither the 67 acceptance status nor the 82 lineage can be missing."""
    deployment = _deployment_record()
    assert validate_deployment_lineage(deployment)["ready"]
    assert not validate_deployment_lineage({**deployment, "lineage": {}})["ready"]


def test_serving_profile_contract():
    """Verify that the workload, primary metric, and SLO direction form a complete contract."""
    profile = _latency_profile()
    assert validate_serving_profile(profile)["ready"]
    bad = {**profile, "slo": {"ttft_p95_ms": {"direction": "smaller", "limit": 500.0}}}
    assert not validate_serving_profile(bad)["ready"]
    for value in (True, 0, -1, 1.5):
        invalid = {**profile, 'workload': {**profile['workload'], 'repeats': value}}
        assert not validate_serving_profile(invalid)['ready']


def test_profile_candidate_selection():
    """Verify that upper-limit latency and lower-limit throughput use opposite selection directions."""
    latency = _latency_profile()
    records = [
        {"name": "c1", "status": "ok", "artifact_id": "qwen-awq-r1", "profile_name": "latency", "workload_id": "fixed-chat", "evidence_level": "real_project_benchmark", "metrics": {"ttft_p95_ms": 420.0, "failure_rate": 0.0}},
        {"name": "c2", "status": "ok", "artifact_id": "qwen-awq-r1", "profile_name": "latency", "workload_id": "fixed-chat", "evidence_level": "real_project_benchmark", "metrics": {"ttft_p95_ms": 360.0, "failure_rate": 0.0}},
        {"name": "failed", "status": "failed", "artifact_id": "qwen-awq-r1", "profile_name": "latency", "workload_id": "fixed-chat", "evidence_level": "real_project_benchmark", "metrics": {}},
    ]
    contaminated = [{**records[0], "name": "wrong-artifact", "artifact_id": "other"}, *records]
    selected = select_serving_candidate(contaminated, latency, expected_artifact_id="qwen-awq-r1")
    assert selected["decision"] == "accept" and selected["selected"]["name"] == "c2"
    for value in (float('nan'), float('inf'), True, -1.0):
        invalid = {**records[0], 'metrics': {'ttft_p95_ms': value, 'failure_rate': 0.0}}
        assert select_serving_candidate([invalid], latency)['decision'] != 'accept'

    throughput = {
        **latency, "name": "throughput", "primary_metric": "throughput_tps",
        "slo": {"throughput_tps": {"direction": "min", "limit": 70.0}},
    }
    throughput_records = [
        {**record, "profile_name": "throughput", "metrics": {"throughput_tps": value}}
        for record, value in zip(records[:2], (80.0, 95.0))
    ]
    assert select_serving_candidate(
        throughput_records, throughput, expected_artifact_id="qwen-awq-r1"
    )["selected"]["name"] == "c2"

    tie_slo = {
        "tpot_p95_ms": {"direction": "max", "limit": 80.0},
        "throughput_tps": {"direction": "min", "limit": 20.0},
    }
    tied = [
        {"name": "narrow", "metrics": {"tpot_p95_ms": 60.0, "throughput_tps": 22.0}},
        {"name": "roomy", "metrics": {"tpot_p95_ms": 60.0, "throughput_tps": 30.0}},
    ]
    assert choose_primary_record(tied, "tpot_p95_ms", "max", tie_slo)["name"] == "roomy"


def run_serving_profile_tests():
    """Run the lineage, Profile contract, and candidate selection tests in project order."""
    test_deployment_lineage()
    test_serving_profile_contract()
    test_profile_candidate_selection()
    print("✅ 部署血缘、Profile 契约和方向化 SLO 选择均已验证。")


run_serving_profile_tests()

```

---

## Reference Code and Analysis


```python
SUPPORTED_PROFILES = {"latency", "balanced", "throughput"}
SUPPORTED_DIRECTIONS = {"max", "min"}


def validate_deployment_lineage(deployment: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether the 67 deployment record can serve as the sole upstream asset for the serving Profile."""
    artifact = deployment.get("artifact", {})
    lineage = deployment.get("lineage", {})
    # Given implementation: extract the 67 acceptance status, artifact identity, and 82 lineage facts.
    accepted = (
        deployment.get("stage") == "quantized_deployment"
        and deployment.get("decision", {}).get("decision") == "accept"
    )
    artifact_ready = bool(artifact.get("artifact_id") and artifact.get("path"))
    gate_lineage_ready = bool(
        lineage.get("artifact_gate_reference") and lineage.get("artifact_gate_sha256")
    )
    # TODO 1 (deployment lineage): combine three admission conditions that cannot substitute for each other.
    lineage_ready = accepted and artifact_ready and gate_lineage_ready
    issues = []
    if not accepted:
        issues.append("deployment_not_accepted")
    if not artifact_ready:
        issues.append("artifact_identity_or_path_missing")
    if not gate_lineage_ready:
        issues.append("artifact_gate_lineage_missing")
    return {"ready": lineage_ready, "issues": issues}


def _positive_workload(workload: Dict[str, Any]) -> bool:
    """Given implementation: check whether the request count, concurrency, generation cap, and repeat count are positive."""
    return all(
        _positive_int(workload.get(key))
        for key in ("num_prompts", "concurrency", "max_tokens", "repeats")
    )


def _valid_slo_rules(slo: Dict[str, Any]) -> bool:
    """Given implementation: check whether each SLO declares a valid direction and numeric threshold."""
    return all(
        isinstance(rule, dict) and rule.get("direction") in SUPPORTED_DIRECTIONS
        and _finite_number(rule.get("limit")) and rule["limit"] >= 0
        for rule in slo.values()
    )


def validate_serving_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether the workload, primary metric, and directional SLO form a complete Profile."""
    workload = profile.get("workload", {})
    slo = profile.get("slo", {})
    # TODO 2 (Profile contract): combine the workload, SLO, and primary-metric constraints.
    workload_ready = bool(workload.get("id")) and _positive_workload(workload)
    slo_ready = bool(slo) and _valid_slo_rules(slo)
    primary_ready = profile.get("primary_metric") in slo
    issues = []
    if profile.get("name") not in SUPPORTED_PROFILES:
        issues.append("unsupported_profile")
    if not workload_ready:
        issues.append("invalid_workload")
    if not slo_ready:
        issues.append("invalid_slo")
    if not primary_ready:
        issues.append("primary_metric_missing_from_slo")
    return {"ready": not issues, "issues": issues}


def _meets_slo(metrics: Dict[str, Any], slo: Dict[str, Any]) -> bool:
    """Check the SLO according to the max/min direction declared for each metric."""
    for metric, rule in slo.items():
        value = metrics.get(metric)
        if not _finite_number(value) or value < 0:
            return False
        if rule["direction"] == "max" and value > rule["limit"]:
            return False
        if rule["direction"] == "min" and value < rule["limit"]:
            return False
    return True


def _slo_headroom(metrics: Dict[str, Any], slo: Dict[str, Any]) -> float:
    """Given implementation: compute the sum of normalized headroom of an eligible record against each SLO."""
    headroom = 0.0
    for metric, rule in slo.items():
        value, limit = metrics[metric], rule["limit"]
        scale = max(abs(float(limit)), 1.0)
        headroom += ((limit - value) if rule["direction"] == "max" else (value - limit)) / scale
    return headroom


def choose_primary_record(
    records: List[Dict[str, Any]], primary_metric: str, direction: str, slo: Dict[str, Any]
) -> Dict[str, Any] | None:
    """TODO 3: Select among candidates that already meet the SLO by the primary metric direction."""
    if not records:
        return None
    best = records[0]
    for candidate in records[1:]:
        candidate_value = candidate["metrics"][primary_metric]
        best_value = best["metrics"][primary_metric]
        primary_is_better = candidate_value < best_value if direction == "max" else candidate_value > best_value
        primary_is_tied = candidate_value == best_value
        candidate_is_better = primary_is_better or (
            primary_is_tied
            and _slo_headroom(candidate["metrics"], slo) > _slo_headroom(best["metrics"], slo)
        )
        if candidate_is_better:
            best = candidate
    return best


def select_serving_candidate(
    records: List[Dict[str, Any]], profile: Dict[str, Any], *, expected_artifact_id: str | None = None
) -> Dict[str, Any]:
    """Within the same Profile, filter incomparable records, check the SLO, and select the candidate with the best primary metric."""
    if not validate_serving_profile(profile)["ready"]:
        raise ValueError("Profile 契约不完整")
    expected_artifact = expected_artifact_id or next((record.get("artifact_id") for record in records if record.get("artifact_id")), None)
    comparable = [
        record for record in records
        if record.get("status") == "ok"
        and record.get("artifact_id") == expected_artifact
        and record.get("profile_name") == profile["name"]
        and record.get("workload_id") == profile["workload"]["id"]
        and record.get("evidence_level") == "real_project_benchmark"
    ]
    feasible = [
        record for record in comparable
        if _meets_slo(record.get("metrics", {}), profile["slo"])
    ]
    primary_metric = profile["primary_metric"]
    direction = profile["slo"][primary_metric]["direction"]
    selected = choose_primary_record(feasible, primary_metric, direction, profile["slo"])
    excluded = [record.get("name", "unnamed") for record in records if record not in feasible]
    return {
        "decision": "accept" if selected else "tune",
        "selected": selected,
        "comparable_count": len(comparable),
        "feasible_count": len(feasible),
        "excluded": excluded,
    }

```

### Analysis

First confirm that the input deployment is traceable, then check the service goal, and finally select an eligible configuration under the same pressure.

#### TODO 1: Check the 67 deployment lineage

- The skeleton has separately checked the 67 acceptance status, the artifact identity, and the 82 reference; the TODO uses a conjunction to form the deployment lineage gate.
- `test_deployment_lineage` verifies that Profile comparison cannot start after the embedded lineage is deleted.

#### TODO 2: Check the Profile contract

- The workload quantities must be positive; each SLO explicitly declares `max` or `min`, and the primary metric must also appear in the SLO.
- `test_serving_profile_contract` uses a non-standard direction name to verify that the contract does not pass silently.

#### TODO 3: Rank among eligible candidates

- The skeleton excludes failed records, artifact-inconsistent records, or non-real-backend records, and completes SLO filtering; the TODO first compares by the primary metric direction, and on a tie compares the overall SLO headroom.
- `test_profile_candidate_selection` separately verifies that latency takes the smaller value, throughput takes the larger value, and a primary-metric tie prefers the candidate with more constraint headroom.

## Step 5: Measure quantized serving pressure

| Path | Object validated | Output |
|---|---|---|
| CPU | Deployment lineage, directional SLOs, and configuration selection | Decision rules and boundary tests |
| GPU / real backend | Latency, balanced, and throughput request pressures under the same quantized artifact | Raw request results, backend logs, and run identity |
| Registration and handoff | Re-read sources, hashes, fixed calls, and completeness | Per-scenario compliance ranges, summary report, and receipt |

All three scenarios must be completed; each is judged within its own load and SLO. When at least one kind meets the target, accept applies only to the scenarios that meet the target; it does not mean all three meet it, and it does not compare metric rankings across different scenarios.

### 5.1 Configuration for this run

Use **INF-VLLM-011-CU128**; see the [inference optimization Quickstart](../topic_discussion/inference_optimization/quickstart.md) for environment creation and checks. The default is prepare; the model, requests, and thresholds are loaded from the fixed contract in 5.2.


```python
RUN_LABEL = 'replace_with_unique_label'  # Unique label for this run; existing results are not overwritten.
RUN_STAGE = 'prepare'  # prepare / measure / close; by default only a read-only preflight.
UPSTREAM_RUN_LABEL = 'replace_with_upstream_label'  # Unique label of the accepted 67 deployment result.

```

### 5.2 Environment and unique upstream preflight

Read the source from the 67 deployment reference and verify the SHA256, acceptance status, embedded candidate manifest, actual artifact files, and fixed request set. Only the first measure checks the GPU environment; prepare, close, and reads of existing measurements do not initialize the GPU.


```python
import importlib
import json

from tools.project_runtime import resolve_project_root
import tools.quantized_deployment_runtime as deployment_runtime

deployment_runtime = importlib.reload(deployment_runtime)
plan = deployment_runtime.project_plan(resolve_project_root(), '83', RUN_LABEL, UPSTREAM_RUN_LABEL, RUN_STAGE)
prepared = deployment_runtime.preflight_project(plan)
print({'ready': prepared['ready'], 'issues': prepared['issues'],
       'profile': plan['contract']['environment_profile'], 'inputs': prepared.get('snapshot')})

```

### 5.3 Verify the pressure matrix and fixed conditions

The three scenarios share the artifact, backend, hardware, and request source; each scenario specifies the request count, concurrency, output cap, repeat count, primary metric, and SLO. For repeated experiments, the p95 uses the mean of the per-round p95 values and cannot be interpreted as the p95 after merging all requests.


```python
print({'fixed_contract': plan['contract'],
       'artifact': prepared.get('artifact'),
       'quality_source': '67_deployment_evidence'})

```

### 5.4 Execute for real and save raw evidence

measure executes the fixed matrix and saves the source identity, raw request results, complete logs, and failures item by item. A complete member can be reused after an interruption; when the backend output already exists but the member record is incomplete, preserve the site and use a new label to avoid overwriting. This step does not generate a stable reference.


```python
if RUN_STAGE == 'measure':
    if not prepared['ready']:
        raise RuntimeError('预检未通过：' + '; '.join(prepared['issues']))
    measured = deployment_runtime.measure_project(plan)
    print({'status': measured['status'], 'decision': measured['decision']})
else:
    print({'status': 'skipped', 'stage': RUN_STAGE})

```

### 5.5 Read-only verification of saved evidence

Relocate the records of this label, check the source, fixed contract, member count, identity, actual request count, and file hashes item by item, and then recompute the decision. Existing reports, handoffs, and receipts must match the raw evidence; reading does not start the backend or backfill results.


```python
if prepared['ready']:
    checked = deployment_runtime.read_project(plan)
else:
    checked = {'status': 'blocked', 'decision': {'decision': 'pending'}, 'issues': prepared['issues']}
print({'status': checked['status'], 'decision': checked['decision'],
       'profiles': checked.get('report', {}).get('profile_decisions'),
       'issues': checked.get('issues', [])})

```

### 5.6 Form the decision, register, and hand off

close only consumes saved evidence and generates a report and SHA256 receipt; it reuses them when the content is consistent, fills in missing assets when interrupted, and stops on a conflict. Judge whether each scenario meets the target only after all three pressures are complete, and do not let a single successful kind hide missing measurements.

| Verified evidence | Decision | Next action |
|---|---|---|
| Measurement incomplete, failed, or key metrics missing | pending | Complete the evidence; use a new label for a failed re-measurement |
| Backend, hardware, or precision identity changes between scenarios | reject | Keep the report and fix the comparison conditions |
| All three are complete, but none meets its own SLO | tune | Adjust and re-measure with a new label |
| All three are complete, and at least one meets its own SLO | accept | Register only the serving scenarios that actually meet the target |

**Current registration result:** There are no real GPU results yet for the new protocol on this page; CPU tests in a temporary directory are not counted as measured registration. See the [experiment assets table](../topic_discussion/quantization_compression/experiment_assets.md) for progress.


```python
if RUN_STAGE == 'close':
    closed = deployment_runtime.close_project(plan) if prepared['ready'] else checked
    print(closed)
else:
    print({'status': 'skipped', 'stage': RUN_STAGE})

```

## Related Reading

- [vLLM Benchmarking](https://docs.vllm.ai/en/latest/contributing/benchmarks.html): Check request concurrency, repeated measurement, and service metrics.
- [SGLang Benchmark](https://docs.sglang.ai/developer_guide/bench_serving.html): Use when you need to add a backend comparison on the same basis.
