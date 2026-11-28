# 86. DPO Online Benchmark | 在线后训练生命周期与恢复

**Difficulty:** Hard | **Environment:** CPU + real artifact | **Tags:** `policy version`, `recovery`, `rollback`, `handoff status` | **Audience:** post-training delivery learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/86_DPO_Online_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

This section receives the DPO candidate from 84 or the GRPO/RLVR candidate from 85, checks whether the candidate comes from the current SFT baseline, whether the feedback or trajectories are still valid, and whether each stage can recover after a failure, and hands the candidates that pass the lifecycle check to Part 05 for independent evaluation.

**Keywords:** `policy version`, `evidence freshness`, `recovery`, `rollback`, `handoff status`

---
## Prerequisite Reading

- [Part 02 · 51 Online DPO and Feedback Windows](./51_Online_DPO.md)
- [Part 02 · PT-RL-SYSTEM Rollout, Training, and Reward System](./PT-RL-SYSTEM_Rollout_Training_and_Reward_System.md)
- [Part 02 · PT-ROLLOUT-LIFECYCLE Trajectory Lifecycle and Policy Freshness](./PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.md)
- [Part 02 · 84 DPO Preference Optimization Project](./84_DPO_Preference_Project.md)
- [Part 02 · 85 GRPO Groupwise Reward Optimization Project](./85_GRPO_Groupwise_Alignment_Project.md)

---
## Step 1: Send parallel candidates into the lifecycle handoff flow

DPO and GRPO/RLVR are parallel candidates derived from the same SFT baseline, not consecutive training stages. The project reads the candidate manifest already formed by each branch, verifies the candidate lineage, evidence freshness, artifact integrity, and rollback baseline, and chooses the latest trustworthy recovery point on failure. The output is a `ready_for_evaluation`, `tune`, or `reject` handoff status; this section does not compare metrics across tasks or form a final adoption conclusion.

| Stage | Input | Key action | Output or failure handling |
|:---|:---|:---|:---|
| Branch status | DPO or GRPO/RLVR candidate manifest | Verify the upstream status, candidate artifacts, and branch conclusion | `reject` excludes; `tune` retains tuning; `accept` enters the lifecycle check |
| Identity verification | Current SFT baseline, evaluation version, and candidate lineage | Compare the source policy, evaluation, and artifact identities | Output a freshness report; `reject` on identity mismatch |
| Artifact check | Candidate adapter and SFT rollback baseline | Recompute hashes and verify the on-disk artifacts | `reject` on artifact or rollback mismatch |
| Recovery and handoff | Failure stage and saved state | Choose the latest trustworthy recovery point and aggregate the check results | Output the recovery action and handoff status |

![Lifecycle handoff flow of post-training candidates](../public/02_PyTorch_Algorithms/86_post_training_adoption_flow.svg)

## Step 2: Use evidence identity to judge whether a candidate is still valid

Candidate evidence is identified jointly by at least the source baseline version, candidate policy version, data or feedback version, evaluation version, and artifact hash. When the currently active baseline, evaluation set, or validation rules change, old results may be kept as historical records but cannot be handed directly to the current independent evaluation. Online candidates must also check the trajectory window and source policy version; offline candidates must confirm that the preference evidence still corresponds to the current baseline.

| Identity that changed | Impact on DPO evidence | Impact on GRPO / RLVR evidence |
|:---|:---|:---|
| Current SFT baseline | Relative reference and candidate lineage mismatch | Trajectory source and candidate lineage mismatch |
| Preference data or problem set | Isolation and quality gates must be rechecked | Trajectories must be re-sampled and validated |
| Reference model or verifier | The reference for the relative margin changes | The reward meaning and intra-group advantage change |
| Evaluation version | The original quality conclusion cannot be carried over directly | The original new-trajectory conclusion cannot be carried over directly |
| Artifact hash | Cannot prove that the reviewed object is still the original candidate | Cannot prove that the reviewed object is still the original candidate |

## Step 3: Recover from the latest trustworthy state and form the handoff status

The recovery action is determined jointly by the stage where the failure occurred and what trustworthy state was saved beforehand. After recovery, the candidate lineage, freshness, artifacts, and rollback conditions must still be rechecked. Output `reject` when the upstream has already rejected, the evidence is invalid, the artifact is damaged, or rollback is unavailable; output `tune` when the upstream still needs tuning; output `ready_for_evaluation` when all lifecycle conditions pass, and Part 05 then checks quality, safety, robustness, and cost.

| Event or check | Latest trustworthy state that can be reused | Action and candidate status |
|:---|:---|:---|
| Sampling failure | Prompt queue | Retry from the queue; rebuild the queue if missing |
| Reward failure | Saved trajectories | Recompute the reward; re-sample if missing |
| Update failure | Pre-update checkpoint | Restore the checkpoint; roll back to the baseline if missing |
| Artifact validation failure | Verified baseline | Roll back and block release |
| Lineage, artifact, or rollback failure | No acceptable substitute evidence | `reject` |
| Upstream candidate still needs tuning | Candidate and existing evidence still reusable | `tune` |
| All lifecycle conditions pass | Verified candidate and rollback baseline | `ready_for_evaluation` |

![Post-training failure stages and recovery points](../public/02_PyTorch_Algorithms/86_recovery_state_flow.svg)

## Step 4: Implement freshness, recovery, and handoff judgments

| Task and purpose | Given conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Check candidate lineage and branch evidence validity | Candidate type, source policy, evaluation identity, and branch evidence | DPO keeps the preference-evidence identity; GRPO/RLVR also meets the trajectory-window and verifier conditions | Baseline advance, online window expiry, missing evaluation or branch identity |
| TODO 2: Choose a recovery point by failure stage | Failure stage and existing trustworthy state | State which state to reuse and choose the minimal retry or fallback action | Sampling, reward, update, and artifact validation failures |
| TODO 3: Propagate the upstream status and form the handoff judgment | Upstream status, freshness, artifacts, and rollback | Reject on an upstream rejection or hard lifecycle failure; tune when the upstream is tuning; otherwise enter independent evaluation | Upstream three states, invalid evidence, artifact mismatch, and missing rollback |

```python
from typing import Any, Dict
```


```python
# ==========================================
# TODO 1: Check candidate policy lineage and evidence freshness
# ==========================================
def check_candidate_freshness(candidate: Dict[str, Any], active_policy_version: str, maximum_window_age: int) -> Dict[str, Any]:
    """Check candidate evidence by the offline preference or online trajectory branch."""
    candidate_kind = candidate.get("candidate_kind")
    common_checks = {
        "candidate_kind": candidate.get("candidate_kind") in {"dpo", "grpo", "rlvr"},
        "source_policy": candidate.get("source_policy_version") == active_policy_version,
        "candidate_identity": bool(candidate.get("policy_version")),
        "evaluation_identity": bool(candidate.get("evaluation_version")),
    }
    # branch_evidence_fresh = ???  # DPO must have a preference-evidence identity; online candidates also need a verifier identity and an unexpired window.
    # fresh = ???  # The common lineage and branch evidence must both be valid at the same time.
    raise NotImplementedError("TODO 1：请判断分支证据与共同血缘是否新鲜")
    checks = {**common_checks, "branch_evidence": branch_evidence_fresh}
    return {"fresh": fresh, "failed_checks": [name for name, passed in checks.items() if not passed]}


# ==========================================
# TODO 2: Choose the latest trustworthy recovery point according to the failure stage
# ==========================================
def choose_recovery_action(failure: Dict[str, Any]) -> Dict[str, str]:
    """Choose a recovery action according to the failure stage and saved evidence."""
    stage = failure["stage"]
    available = failure["available"]
    recovery_candidates_by_stage = {
        "sampling": ["prompt_queue"],
        "reward": ["trajectories", "prompt_queue"],
        "update": ["pre_update_checkpoint", "verified_baseline"],
        "artifact_validation": ["verified_baseline"],
    }
    action_by_stage_and_state = {
        ("sampling", "prompt_queue"): "retry_sampling_from_prompt_queue",
        ("reward", "trajectories"): "resume_reward_from_saved_trajectories",
        ("reward", "prompt_queue"): "restart_sampling_from_prompt_queue",
        ("update", "pre_update_checkpoint"): "restore_pre_update_checkpoint",
        ("update", "verified_baseline"): "rollback_to_verified_baseline",
        ("artifact_validation", "verified_baseline"): "rollback_to_verified_baseline",
    }
    fallback_action_by_stage = {
        "sampling": "rebuild_prompt_queue",
        "reward": "restart_sampling",
        "update": "block_update",
        "artifact_validation": "block_release",
    }
    if stage not in recovery_candidates_by_stage:
        raise ValueError(f"未知失败阶段：{stage}")
    # recovery_state = ???  # Choose the first currently available trustworthy state in candidate order; None if none is available.
    # action = ???  # When a trustworthy state exists, perform the corresponding minimal recovery action; otherwise perform the stage fallback action.
    raise NotImplementedError("TODO 2：请搜索最晚可信恢复点并选择对应动作")
    return {"stage": stage, "recovery_state": recovery_state, "reused_state": recovery_state is not None, "action": action}


# ==========================================
# TODO 3: Form the lifecycle handoff status
# ==========================================
def decide_lifecycle_handoff(upstream_decision: str, freshness: Dict[str, Any], evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Propagate the upstream status and check the artifact and rollback conditions."""
    hard_checks = {
        "freshness": freshness["fresh"],
        "rollback": evidence["rollback_ready"],
        "artifact": evidence["artifact_verified"],
    }

    hard_failures = [name for name, passed in hard_checks.items() if not passed]
    if upstream_decision not in {"accept", "tune", "reject"}:
        hard_failures.append("upstream_state")
    elif upstream_decision == "reject":
        hard_failures.append("upstream_reject")
    # handoff_status = ???  # Reject on a hard failure; otherwise propagate tuning or enter independent evaluation.
    raise NotImplementedError("TODO 3：请形成生命周期交接状态")
    return {
        "handoff_status": handoff_status,
        "upstream_decision": upstream_decision,
        "hard_failures": hard_failures,
    }
```


```python
def test_candidate_freshness():
    """TODO 1: Verify candidate lineage and the evidence window."""
    candidate = {"candidate_kind": "dpo", "decision": "accept", "source_policy_version": "sft-v1", "policy_version": "dpo-v1", "evaluation_version": "pref-eval-v1", "preference_evidence_version": "pref-train-v1", "window_age": 99}
    freshness = check_candidate_freshness(candidate, "sft-v1", 2)
    assert freshness["fresh"]
    assert check_candidate_freshness({**candidate, "decision": "tune"}, "sft-v1", 2)["fresh"]
    assert not check_candidate_freshness({**candidate, "source_policy_version": "sft-v0"}, "sft-v1", 2)["fresh"]
    assert not check_candidate_freshness({**candidate, "preference_evidence_version": ""}, "sft-v1", 2)["fresh"]
    online = {**candidate, "candidate_kind": "grpo", "verifier_version": "math-v1", "window_age": 2}
    assert check_candidate_freshness(online, "sft-v1", 2)["fresh"]
    assert not check_candidate_freshness({**online, "window_age": 3}, "sft-v1", 2)["fresh"]
    assert not check_candidate_freshness({**online, "verifier_version": ""}, "sft-v1", 2)["fresh"]
    assert not check_candidate_freshness({**candidate, "candidate_kind": "unknown"}, "sft-v1", 2)["fresh"]
    assert not check_candidate_freshness({**candidate, "evaluation_version": ""}, "sft-v1", 2)["fresh"]


def test_recovery_actions():
    """TODO 2: Verify the recovery and fallback actions of each failure stage."""
    assert choose_recovery_action({"stage": "sampling", "available": {"prompt_queue": True}})["action"] == "retry_sampling_from_prompt_queue"
    reward_recovery = choose_recovery_action({"stage": "reward", "available": {"trajectories": True}})
    assert reward_recovery["action"] == "resume_reward_from_saved_trajectories"
    assert reward_recovery["recovery_state"] == "trajectories" and reward_recovery["reused_state"]
    assert choose_recovery_action({"stage": "update", "available": {"pre_update_checkpoint": True}})["action"] == "restore_pre_update_checkpoint"
    assert choose_recovery_action({"stage": "artifact_validation", "available": {"verified_baseline": True}})["action"] == "rollback_to_verified_baseline"
    reward_fallback = choose_recovery_action({"stage": "reward", "available": {"trajectories": False, "prompt_queue": True}})
    assert reward_fallback["recovery_state"] == "prompt_queue"
    assert reward_fallback["action"] == "restart_sampling_from_prompt_queue"
    assert choose_recovery_action({"stage": "reward", "available": {}})["action"] == "restart_sampling"
    assert choose_recovery_action({"stage": "update", "available": {}})["action"] == "block_update"
    assert choose_recovery_action({"stage": "update", "available": {"verified_baseline": True}})["action"] == "rollback_to_verified_baseline"


def test_lifecycle_handoff():
    """TODO 3: Verify the three outcomes: reject, tune, and entry into independent evaluation."""
    freshness = {"fresh": True}
    evidence = {"rollback_ready": True, "artifact_verified": True}
    assert decide_lifecycle_handoff("accept", freshness, evidence)["handoff_status"] == "ready_for_evaluation"
    assert decide_lifecycle_handoff("tune", freshness, evidence)["handoff_status"] == "tune"
    rejected = decide_lifecycle_handoff("reject", freshness, evidence)
    assert rejected["handoff_status"] == "reject" and "upstream_reject" in rejected["hard_failures"]
    assert decide_lifecycle_handoff("accept", {"fresh": False}, evidence)["handoff_status"] == "reject"
    assert decide_lifecycle_handoff("accept", freshness, {**evidence, "rollback_ready": False})["handoff_status"] == "reject"


test_candidate_freshness()
test_recovery_actions()
test_lifecycle_handoff()
print("所有测试通过！")
```

🛑 **STOP HERE** 🛑
## Reference Code and Analysis

### Code

```python
# TODO 1: Check candidate policy lineage and evidence freshness
def check_candidate_freshness(candidate: Dict[str, Any], active_policy_version: str, maximum_window_age: int) -> Dict[str, Any]:
    """Check candidate evidence by the offline preference or online trajectory branch."""
    candidate_kind = candidate.get("candidate_kind")
    common_checks = {
        "candidate_kind": candidate.get("candidate_kind") in {"dpo", "grpo", "rlvr"},
        "source_policy": candidate.get("source_policy_version") == active_policy_version,
        "candidate_identity": bool(candidate.get("policy_version")),
        "evaluation_identity": bool(candidate.get("evaluation_version")),
    }
    if candidate_kind == "dpo":
        branch_evidence_fresh = bool(candidate.get("preference_evidence_version"))
    else:
        branch_evidence_fresh = bool(candidate.get("verifier_version")) and 0 <= candidate.get("window_age", -1) <= maximum_window_age
    checks = {**common_checks, "branch_evidence": branch_evidence_fresh}
    fresh = all(checks.values())
    return {"fresh": fresh, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 2: Choose the latest trustworthy recovery point according to the failure stage
def choose_recovery_action(failure: Dict[str, Any]) -> Dict[str, str]:
    """Choose the minimal recovery scope according to the failure stage and existing trustworthy state."""
    stage = failure["stage"]
    available = failure["available"]
    recovery_candidates_by_stage = {
        "sampling": ["prompt_queue"],
        "reward": ["trajectories", "prompt_queue"],
        "update": ["pre_update_checkpoint", "verified_baseline"],
        "artifact_validation": ["verified_baseline"],
    }
    action_by_stage_and_state = {
        ("sampling", "prompt_queue"): "retry_sampling_from_prompt_queue",
        ("reward", "trajectories"): "resume_reward_from_saved_trajectories",
        ("reward", "prompt_queue"): "restart_sampling_from_prompt_queue",
        ("update", "pre_update_checkpoint"): "restore_pre_update_checkpoint",
        ("update", "verified_baseline"): "rollback_to_verified_baseline",
        ("artifact_validation", "verified_baseline"): "rollback_to_verified_baseline",
    }
    fallback_action_by_stage = {
        "sampling": "rebuild_prompt_queue",
        "reward": "restart_sampling",
        "update": "block_update",
        "artifact_validation": "block_release",
    }
    if stage not in recovery_candidates_by_stage:
        raise ValueError(f"未知失败阶段：{stage}")
    recovery_state = next((state for state in recovery_candidates_by_stage[stage] if available.get(state)), None)
    action = action_by_stage_and_state[(stage, recovery_state)] if recovery_state is not None else fallback_action_by_stage[stage]
    return {"stage": stage, "recovery_state": recovery_state, "reused_state": recovery_state is not None, "action": action}


# TODO 3: Form the lifecycle handoff status
def decide_lifecycle_handoff(upstream_decision: str, freshness: Dict[str, Any], evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Propagate the upstream status and form the three-state handoff according to the hard lifecycle conditions."""
    hard_checks = {
        "freshness": freshness["fresh"],
        "rollback": evidence["rollback_ready"],
        "artifact": evidence["artifact_verified"],
    }
    hard_failures = [name for name, passed in hard_checks.items() if not passed]
    if upstream_decision not in {"accept", "tune", "reject"}:
        hard_failures.append("upstream_state")
    elif upstream_decision == "reject":
        hard_failures.append("upstream_reject")
    handoff_status = "reject" if hard_failures else "tune" if upstream_decision == "tune" else "ready_for_evaluation"
    return {
        "handoff_status": handoff_status,
        "upstream_decision": upstream_decision,
        "hard_failures": hard_failures,
    }
```

### Analysis

#### TODO 1: Check candidate freshness

- **Basis for judgment**: All candidates must come from the current baseline and declare an independent evaluation identity; DPO must also keep the preference-evidence version, while GRPO/RLVR must check the verifier identity and trajectory window. The upstream adoption status is not part of freshness.
- **Implementation action**: First check the common lineage, then check the preference evidence or online trajectory evidence according to the candidate branch.
- **Test evidence**: The tests distinguish a missing DPO preference evidence from an expired window and a missing verifier for online candidates.

#### TODO 2: Choose a recovery action

- **Basis for judgment**: Recovery should reuse the latest trustworthy evidence; when the reward fails and the trajectories are trustworthy, reuse the trajectories; when the update fails, prefer the checkpoint or the baseline. The action choice does not equal a recovered optimizer and consumption ledger, and this function alone cannot prove that no double consumption occurs.
- **Implementation action**: List the trustworthy state candidates from nearest to farthest by failure stage and choose the first available state; only when no state can be reused does the stage fallback run.
- **Test evidence**: The tests cover three recovery scopes: reusable trajectories, missing trajectories with a still-usable prompt queue, and no trustworthy state.

#### TODO 3: Form the handoff status

- **Basis for judgment**: An upstream `reject`, invalid evidence, a rollback failure, or a damaged artifact blocks the candidate; an upstream `tune` keeps the tuning status; other candidates only gain eligibility to enter independent evaluation.
- **Implementation action**: First propagate the upstream three states, then check the lineage, artifact, and rollback hard conditions, and output `reject`, `tune`, or `ready_for_evaluation`.
- **Test evidence**: The tests cover upstream rejection, upstream tuning, invalid evidence, missing rollback, and the path into independent evaluation.
## Step 5: Real artifact lifecycle and failure recovery drill

This experiment reads the JSON evidence from 62, 84, and 85, recomputes the directory hashes of the baseline and candidate adapters, and validates the lineage, freshness, recovery, and rollback contract before the candidate enters independent evaluation. This stage consumes existing training artifacts, so a CPU is sufficient.

| Comparison layer | Input | Main evidence | Output and evidence boundary |
|:---|:---|:---|:---|
| CPU state machine | Manually constructed candidates, failure stages, and available states | Freshness, recovery action, handoff status | Confirms only the lifecycle logic, not that a real artifact can be recovered |
| Real artifact audit | SFT baseline and DPO/GRPO candidate manifests, on-disk artifacts | Lineage, hashes, and rollback path | Outputs the handoff manifest; quality, safety, robustness, and cost are re-measured by Part 05 |

### 5.1 Environment, input assets, and fixed conditions

This page does not start a new training process; it uses a CPU environment that can import the repository runtime to read the saved manifests and adapter directories of 62, 84, and 85. The fixed inputs are the SFT rollback baseline, the DPO candidate, and the GRPO / RLVR candidate; changing the candidate set or the freshness window requires a new result label.

```python
from pathlib import Path
import json

from tools.project_runtime import resolve_project_root

RUN_MODE = "dry_run"  # Default is dry_run: only check the configuration; change to real_artifact to audit real artifacts.
RUN_LABEL = "replace_with_unique_label"  # Historical v6 is referenced only in the result registration.
if RUN_MODE not in {"dry_run", "real_artifact"}:
    raise ValueError("运行模式必须为dry_run或real_artifact")
if RUN_MODE == "real_artifact" and RUN_LABEL == "replace_with_unique_label":
    raise ValueError("真实产物审核前请设置唯一RUN_LABEL")
SEMANTIC_ID = "PT-POST-TRAINING-LIFECYCLE"
SCHEMA_VERSION = "post-training-lifecycle/v1"

PROJECT_ROOT = resolve_project_root()
SFT_MANIFEST = PROJECT_ROOT / "benchmarks/results/62_sft_delivery/sft_delivery_manifest_sft_delivery_v2_1.json"
CANDIDATE_MANIFESTS = [
    PROJECT_ROOT / "benchmarks/results/84_dpo_preference/dpo_manifest_dpo_offline_len1024_v5.json",
    PROJECT_ROOT / "benchmarks/results/85_grpo_alignment/grpo_manifest_grpo_rlvr_len384_v7.json",
]
MAXIMUM_WINDOW_AGE = 2
ACTIVE_WINDOW_INDEX = 1  # Current handoff window; 85 v7 was generated in window 1, and the age is the current window minus the evidence window.
RESULTS_DIR = PROJECT_ROOT / "benchmarks/results/86_post_training_lifecycle"
EVIDENCE_PATH = RESULTS_DIR / f"lifecycle_evidence_{RUN_LABEL}.json"
HANDOFF_PATH = RESULTS_DIR / f"lifecycle_handoff_{RUN_LABEL}.json"
print({"run_mode": RUN_MODE, "candidate_manifests": [str(path) for path in CANDIDATE_MANIFESTS]})
```

### 5.2 Preflight the baseline and candidate manifests

`real_artifact` mode requires at least one real candidate manifest; a parallel branch that has not been generated yet is recorded as incomplete and does not participate in the lifecycle handoff.

```python
from tools.post_training_project_runtime import hash_directory, save_json_record
from tools.project_runtime import require_input_file

if RUN_MODE == "real_artifact" and (EVIDENCE_PATH.exists() or HANDOFF_PATH.exists()):
    raise FileExistsError("结果已存在，请修改 RUN_LABEL")
if RUN_MODE == "real_artifact":
    sft_path = require_input_file(SFT_MANIFEST, "62 节 SFT manifest")
    sft_manifest = json.loads(sft_path.read_text(encoding="utf-8"))
    available_candidates = [path for path in CANDIDATE_MANIFESTS if path.exists()]
    if not available_candidates:
        raise FileNotFoundError("84/85 尚无候选 manifest")
    print({"baseline": str(sft_path), "available_candidates": [str(path) for path in available_candidates]})
else:
    print({"run_mode": RUN_MODE, "next_action": "完成 84 或 85 后改为 real_artifact"})
```

### 5.3 Fix the freshness window and failure scenarios

The failure drill covers four stages: sampling, reward, update, and artifact validation; each scenario changes only the failure stage and the available evidence.

```python
def check_candidate_freshness_for_run(candidate, active_policy_version, maximum_window_age):
    semantic_id = candidate.get("semantic_id")
    common_checks = {
        "candidate_kind": semantic_id in {"PT-DPO-OFFLINE", "PT-GRPO-GROUPWISE"},
        "source_policy": candidate.get("source_policy_version") == active_policy_version,
        "candidate_identity": bool(candidate.get("policy_version")),
        "evaluation_identity": bool(candidate.get("evaluation_version")),
    }
    if semantic_id == "PT-DPO-OFFLINE":
        branch_evidence_fresh = bool(candidate.get("source_evidence"))
    else:
        verifier_version = candidate.get("trajectory_identity", {}).get("verifier_version")
        branch_evidence_fresh = bool(verifier_version) and 0 <= candidate.get("window_age", -1) <= maximum_window_age
    checks = {**common_checks, "branch_evidence": branch_evidence_fresh}
    return {"fresh": all(checks.values()), "failed_checks": [name for name, passed in checks.items() if not passed]}

def choose_recovery_action_for_run(failure):
    """Recover only from a trustworthy state that is actually available; block the update when there is no checkpoint or baseline."""
    stage, available = failure["stage"], failure["available"]
    candidates = {
        "sampling": [("prompt_queue", "retry_sampling_from_prompt_queue")],
        "reward": [("trajectories", "resume_reward_from_saved_trajectories"),
                   ("prompt_queue", "restart_sampling_from_prompt_queue")],
        "update": [("pre_update_checkpoint", "restore_pre_update_checkpoint"),
                   ("verified_baseline", "rollback_to_verified_baseline")],
        "artifact_validation": [("verified_baseline", "rollback_to_verified_baseline")],
    }
    fallback = {"sampling": "rebuild_prompt_queue", "reward": "restart_sampling",
                "update": "block_update", "artifact_validation": "block_release"}
    if stage not in candidates:
        raise ValueError(f"未知失败阶段：{stage}")
    state, action = next(((state, action) for state, action in candidates[stage]
                          if available.get(state) is True), (None, fallback[stage]))
    return {"stage": stage, "required_state": state,
            "reused_state": state is not None, "action": action}

def decide_lifecycle_handoff_for_run(upstream_decision, freshness, evidence):
    hard_checks = {
        "freshness": freshness["fresh"],
        "rollback": evidence["rollback_ready"],
        "artifact": evidence["artifact_verified"],
    }
    hard_failures = [name for name, passed in hard_checks.items() if not passed]
    if upstream_decision not in {"accept", "tune", "reject"}:
        hard_failures.append("upstream_state")
    elif upstream_decision == "reject":
        hard_failures.append("upstream_reject")
    handoff_status = "reject" if hard_failures else "tune" if upstream_decision == "tune" else "ready_for_evaluation"
    return {"handoff_status": handoff_status, "upstream_decision": upstream_decision, "hard_failures": hard_failures}

FAILURE_SCENARIOS = [
    {"stage": "sampling", "available": {"prompt_queue": True}},
    {"stage": "reward", "available": {"trajectories": True}},
    {"stage": "update", "available": {"pre_update_checkpoint": True}},
    {"stage": "artifact_validation", "available": {"verified_baseline": True}},
]
print([choose_recovery_action_for_run(scenario) for scenario in FAILURE_SCENARIOS])
```

### 5.4 Run the real candidate manifest audit and recovery drill

The real audit recomputes the candidate and rollback artifact hashes and verifies that the candidate still comes from the current SFT baseline. It does not compare the quality or resource metrics of DPO, GRPO, and SFT; these branches use different training workloads, and the unified comparison is left to the frozen evaluation in Part 05.

```python
if RUN_MODE == "real_artifact":
    active_policy_version = sft_manifest["artifacts"]["adapter"]["sha256"]
    candidate_records = []
    for path in available_candidates:
        candidate = json.loads(path.read_text(encoding="utf-8"))
        candidate["window_age"] = ACTIVE_WINDOW_INDEX - candidate.get("evidence_window_index", -1)
        freshness = check_candidate_freshness_for_run(candidate, active_policy_version, MAXIMUM_WINDOW_AGE)
        candidate_adapter = candidate.get("artifacts", {}).get("adapter", {})
        candidate_artifact_path = Path(candidate_adapter.get("path", ""))
        expected_candidate_hash = candidate_adapter.get("sha256")
        actual_candidate_hash = hash_directory(candidate_artifact_path) if candidate_artifact_path.is_dir() else None
        baseline_adapter = sft_manifest["artifacts"]["adapter"]
        baseline_artifact_path = Path(baseline_adapter["path"])
        expected_baseline_hash = baseline_adapter.get("sha256")
        actual_baseline_hash = hash_directory(baseline_artifact_path) if baseline_artifact_path.is_dir() else None
        evidence = {
            "rollback_ready": bool(expected_baseline_hash) and actual_baseline_hash == expected_baseline_hash,
            "artifact_verified": bool(expected_candidate_hash) and actual_candidate_hash == expected_candidate_hash,
            "artifact_check": {"expected": expected_candidate_hash, "actual": actual_candidate_hash},
            "rollback_check": {"expected": expected_baseline_hash, "actual": actual_baseline_hash},
        }
        upstream_decision = candidate.get("decision")
        handoff = decide_lifecycle_handoff_for_run(upstream_decision, freshness, evidence)
        candidate_records.append({"path": str(path), "semantic_id": candidate["semantic_id"], "upstream_decision": upstream_decision, "freshness": freshness, "artifact": candidate_adapter, "evidence": evidence, **handoff})
    recovery = [choose_recovery_action_for_run(scenario) for scenario in FAILURE_SCENARIOS]
    record = {
        "schema_version": SCHEMA_VERSION, "semantic_id": SEMANTIC_ID,
        "run_mode": RUN_MODE, "run_label": RUN_LABEL,
        "active_policy_version": active_policy_version,
        "candidate_records": candidate_records, "recovery_scenarios": recovery,
        "missing_candidate_manifests": [str(path) for path in CANDIDATE_MANIFESTS if not path.exists()],
    }
    save_json_record(EVIDENCE_PATH, record)
    print({"evidence_path": str(EVIDENCE_PATH), "candidate_count": len(candidate_records)})
```

### 5.5 Read lifecycle evidence independently

This section only lists candidates that can enter independent evaluation and does not force a ranking between DPO preference accuracy and GRPO `pass@group`. When multiple candidates pass, all are handed to Part 05 and re-measured under the same task and decoding protocol.

```python
if EVIDENCE_PATH.exists():
    record = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    ready = [item for item in record["candidate_records"] if item["handoff_status"] == "ready_for_evaluation"]
    print({"ready_for_evaluation": [item["semantic_id"] for item in ready], "candidate_status": {item["semantic_id"]: item["handoff_status"] for item in record["candidate_records"]}})
```

### 5.6 Save the lifecycle handoff manifest

The handoff manifest references the candidate manifests and the verified baseline and saves only the identity, artifact, recovery, and rollback evidence required by Part 05.

| Candidate or recovery item | Measured evidence | Result | Follow-up action |
|:---|:---|:---|:---|
| DPO candidate | 84 v5 is `accept`; lineage, artifact hash, and rollback baseline pass | `ready_for_evaluation` | Hand to Part 05 frozen evaluation |
| GRPO / RLVR candidate | 85 v7 is `accept`; verifier, window, artifact hash, and rollback baseline pass | `ready_for_evaluation` | Hand to Part 05 frozen evaluation |
| Failure recovery | Sampling, reward, update, and artifact validation can all reuse a trustworthy state | Pass | Keep the four recovery records |
| Part 05 handoff | Both candidates pass the lifecycle check | `ready` | Compare under the unified task, decoding protocol, and cost basis |

`post_training_lifecycle_v6` hands off DPO v5 from 84 and GRPO / RLVR v7 from 85. Both candidates come from the current SFT baseline, and the branch evidence, adapter hashes, and SFT rollback baseline all pass the check; the GRPO / RLVR evidence window matches the current window. The handoff manifest status is `ready`, meaning that both candidates can enter the unified frozen evaluation in Part 05, not that the algorithms have been compared for superiority or that final adoption has been completed. Quality, safety, robustness, and cost are still decided by Part 05.

**Current registration result**

| Field | Registration content |
| --- | --- |
| Project and label | Section 86 post-training lifecycle handoff; `post_training_lifecycle_v6` |
| Run conditions | Current SFT baseline; 84 DPO v5 and 85 GRPO / RLVR v7 as parallel candidates |
| Raw evidence | The lifecycle evidence references the two candidate branches, the recovery drill, and the rollback baseline |
| Formal evidence | [Lifecycle evidence](../../benchmarks/results/86_post_training_lifecycle/lifecycle_evidence_post_training_lifecycle_v6.json) |
| Manifest and handoff | [Lifecycle handoff](../../benchmarks/results/86_post_training_lifecycle/lifecycle_handoff_post_training_lifecycle_v6.json) |
| Conclusion | `ready`: allowed to enter the Part 05 frozen evaluation; the final adoption comparison of DPO and GRPO / RLVR has not been completed |

```python
if RUN_MODE == "real_artifact":
    record = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    ready = [item for item in record["candidate_records"] if item["handoff_status"] == "ready_for_evaluation"]
    handoff_record = {
        "schema_version": SCHEMA_VERSION, "semantic_id": SEMANTIC_ID,
        "run_label": RUN_LABEL,
        "handoff_status": "ready" if ready else "no_ready_candidate",
        "baseline_manifest": str(SFT_MANIFEST),
        "candidate_records": record["candidate_records"],
        "source_evidence": str(EVIDENCE_PATH),
        "recovery_scenarios": record["recovery_scenarios"],
    }
    save_json_record(HANDOFF_PATH, handoff_record)
    print({"handoff_path": str(HANDOFF_PATH), "handoff_status": handoff_record["handoff_status"], "ready_count": len(ready)})
```

## Related Reading

- [Part 02 · PT-RL-SYSTEM Rollout, Training, and Reward System](./PT-RL-SYSTEM_Rollout_Training_and_Reward_System.md)
- [Part 02 · PT-ROLLOUT-LIFECYCLE Trajectory Lifecycle and Policy Freshness](./PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.md)
- [Part 02 · 51 Online DPO and Feedback Windows](./51_Online_DPO.md)