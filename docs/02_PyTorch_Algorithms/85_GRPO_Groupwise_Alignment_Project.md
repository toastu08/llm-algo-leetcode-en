# 85. GRPO Groupwise Alignment Project | GRPO 组内奖励优化项目

**Difficulty:** Hard | **Environment:** CPU + single GPU | **Tags:** `RLVR`, `GRPO`, `real trajectory sampling` | **Audience:** project decision-making practitioners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/85_GRPO_Groupwise_Alignment_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

This section reads the SFT baseline of section 62 in parallel with section 84. The model generates a group of responses to the same verifiable question, and a rule-based verifier produces rewards; only when the rewards differ within the group does a valid advantage form and an update occur. The project compares the mean reward and the within-group at-least-one pass rate before and after the update, and also records the valid group ratio, trajectory sampling and update time, and the adapter artifact.

**Keywords:** `RLVR`, `GRPO`, `trajectory sampling`, `within-group advantage`, `effective update throughput`

---
## Prerequisite Reading

- [Part 02 · 18 GRPO, RLVR, and Within-Group Advantage](./18_GRPO_Loss_Tutorial.md)
- [Part 02 · PT-REWARD-SIGNAL Reward, Value, and Advantage](./PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.md)
- [Part 02 · PT-ROLLOUT-LIFECYCLE Rollout Lifecycle and Policy Freshness](./PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.md)
- [Part 02 · 62 SFT Training Delivery Project](./62_Instruction_Fine_Tuning_Project.md)

---
## Step 1: Complete an online reward optimization delivery from verifiable questions

The project starts from a delivered SFT baseline, a verifiable question set, and a fixed verifier. The candidate policy first generates a group of real responses for each training question, the verifier returns rewards, and only trajectories whose rewards differ within the group enter the update. After the update, the candidate must regenerate a batch of responses on isolated questions; training trajectories only show that an update happened and cannot also serve as independent quality evidence. The final delivery includes the adapter, the policy and verifier identities, the training trajectory summary, and the new-trajectory evaluation.

| Stage | Input | Key action | Output or failure handling |
|:---|:---|:---|:---|
| Input admission | SFT baseline, training/evaluation questions, and verifier | Verify question isolation and the baseline and verifier identities | Fix the input identity after passing; on failure, `reject` |
| Training sampling | Fixed policy version and group size | Generate trajectory groups carrying question, policy, and verifier identities | Output complete trajectory groups; on identity or completeness failure, `reject` |
| Reward and update | Real trajectories and verifier rewards | Identify groups with distinguishable rewards and execute parameter updates | Output the valid groups and update records; with no valid update, `reject` |
| Independent re-evaluation | Pre-update policy, candidate, and isolated questions | Regenerate and compare in pairs under fixed random conditions | Output the new-trajectory quality; below threshold, `tune` |
| Artifact delivery | Candidate, resource record, and re-evaluation results | Verify the adapter, hash, rollback source, and resources | Output the GRPO/RLVR candidate manifest; on a missing artifact, `reject` |

![GRPO real trajectory lifecycle](../public/02_PyTorch_Algorithms/85_grpo_trajectory_flow.svg)

## Step 2: Convert sampling cost into effective update volume

Not every completed trajectory can produce an update. Only complete groups with a complete question identity, from the current policy, passing verification, and with within-group distinguishable rewards count as valid groups; the number of effective trajectories equals the number of valid groups multiplied by the fixed group size. The number of effective trajectories divided by the total time of sampling, verification, and updating then gives the effective trajectory throughput on the complete basis. The historical v7 helper timed only generation and parameter updates, missing rule verification and old/reference policy scoring, so its local timing values cannot serve as passing evidence for full-flow throughput. The new measurement v2 changes to timing the complete training loop and must be re-measured with a new label; the historical throughput numbers cannot be reused. This quantity links the expensive generation cost with the training signal that actually enters the update, and is more suitable than raw generation throughput for judging whether the project is worth continuing.

| Project quantity | Calculation or recording method | Misjudgment to prevent |
|:---|:---|:---|
| Total trajectories | Number of questions multiplied by the fixed group size | Represents only the generation and verification cost already paid |
| Valid group ratio | Number of complete groups with distinguishable rewards divided by all groups | Zero-variance groups must not be counted in update coverage |
| Effective trajectories | Number of valid groups multiplied by the group size | Must not be replaced by the total number of trajectories |
| Effective trajectory throughput | Effective trajectories divided by the total time of sampling, verification, and updating | Must not count only the generation stage time |
| Max-length hit ratio | Number of responses reaching the generation limit divided by the total number of responses | A high ratio indicates that rewards may be based on truncated responses |
| Update constraint record | Mean response log-probability proxy ratio, squared penalty on the difference from the reference score, and actual update count | A reward increase cannot prove that the update magnitude is safe |

## Step 3: Verify policy changes with independent new trajectories

Training trajectories participated in both advantage computation and parameter updates and cannot continue to serve as independent quality evidence. The candidate model must resample under fixed evaluation questions and random conditions and compare the mean reward, the within-group at-least-once pass rate, and the length distribution in pairs with the pre-update policy. Resource evidence is recorded separately for the sampling, verification, and update stages, to avoid mistaking higher generation throughput for lower training cost.

| Evidence layer | Question to answer | Status after failure |
|:---|:---|:---|
| Trajectory contract | Whether the question, policy, verifier, and trajectory identities are consistent | `reject` |
| Valid update | Whether a valid group exists and parameter updates actually completed | `reject` |
| Independent new trajectories | Whether the mean reward and within-group pass rate improve | `tune` |
| Length and resources | Whether truncation, GPU memory, and per-stage time pass | `tune` |
| Adapter artifact | Whether the path, hash, and source policy version are complete | `reject` |
| All evidence | The above checks all hold at the same time | `accept` |

![Independent evaluation and delivery of the GRPO candidate](../public/02_PyTorch_Algorithms/85_grpo_delivery_gate.svg)

## Step 4: Implement trajectory admission, candidate gates, and the delivery decision

The exercise skeleton already provides field reading, named atomic checks, and failure-reason assembly; you will complete the admission conjunction, candidate eligibility or valid update statistics, and the status selection for reject, tune, and deliver. The tests use manual CPU evidence to check the boundaries and do not produce real quality conclusions.

| Task and purpose | Known conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Check the actual trajectory contract | Question, trajectory, policy, and verifier identities for each group | Real generation records are same-source, complete, and not duplicated | Old policy mixed in, empty question, duplicate trajectories, and incomplete group |
| TODO 2: Form the update and quality gates from valid groups | Group size, valid groups, stage time, update count, rewards, truncation, and resources | Compute effective trajectory throughput from non-zero-variance groups, then check quality and resources | All-zero rewards, falsely high throughput, excessive truncation, and GPU memory overrun |
| TODO 3: Distinguish reject, tune, and deliver | Trajectory, candidate, and adapter evidence | Reject when the trajectory or artifact fails, tune when the candidate is below standard | Missing adapter, invalid trajectory, and insufficient quality |

```python
from typing import Any, Dict, List
```


```python
# TODO 1: Check the identity and completeness of the trajectory groups
def check_rollout_contract(groups: List[Dict[str, Any]], expected_policy_version: str, expected_verifier_version: str, expected_group_size: int) -> Dict[str, Any]:
    """Check the task identity, version, group size, and uniqueness of the actual trajectories."""
    trace_ids = [trace_id for group in groups for trace_id in group["trace_ids"]]
    checks = {
        "prompt_identity": all(bool(group.get("prompt_id")) for group in groups),
        "policy_version": all(group["source_policy_version"] == expected_policy_version for group in groups),
        "verifier_version": all(group["verifier_version"] == expected_verifier_version for group in groups),
        "group_size": all(len(group["trace_ids"]) == expected_group_size for group in groups),
        "unique_traces": len(trace_ids) == len(set(trace_ids)),
    }
    # admitted = ???  # Non-empty trajectory groups must satisfy the identity, version, completeness, and uniqueness checks at the same time
    raise NotImplementedError("TODO 1：请完成当前机制判据或公式")
    return {"admitted": admitted, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 2: Check the GRPO candidate quality, valid update, and resource gates
def evaluate_grpo_candidate(evidence: Dict[str, Any], gates: Dict[str, float]) -> Dict[str, Any]:
    """Check the valid update, new-trajectory quality, truncation, and resource evidence."""
    rollout = evidence["rollout"]
    update = evidence["update"]
    elapsed_seconds = rollout["rollout_seconds"] + update["update_seconds"]
    reward_groups = rollout["reward_groups"]
    group_size = rollout["group_size"]
    complete_groups = [rewards for rewards in reward_groups if len(rewards) == group_size]
    valid_groups = [rewards for rewards in complete_groups if max(rewards) > min(rewards)]
    # valid_group_ratio = ???  # Ratio of valid complete groups to all groups; empty input counts as zero
    # effective_trajectory_count = ???  # Only trajectories in valid complete groups count toward the update volume
    # effective_trajectories_per_second = ???  # Effective update volume divided by the given timing; non-positive elapsed time counts as zero
    raise NotImplementedError("TODO 2：请完成当前机制判据或公式")
    checks = {
        "execution": evidence["status"] == "ok",
        "effective_groups": valid_group_ratio >= gates["minimum_valid_group_ratio"],
        "effective_throughput": effective_trajectories_per_second >= gates["minimum_effective_trajectories_per_second"],
        "updates": update["update_count"] >= gates["minimum_update_count"],
        "reward": evidence["comparison"]["reward_mean_gain"] >= gates["minimum_reward_gain"],
        "pass_at_group": evidence["comparison"]["pass_at_group_gain"] >= gates["minimum_pass_at_group_gain"],
        "truncation": rollout["max_length_hit_ratio"] <= gates["maximum_max_length_hit_ratio"],
        "memory": evidence["resources"]["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"],
    }
    eligible = all(checks.values())
    return {"eligible": eligible, "execution_ok": checks["execution"], "valid_group_ratio": valid_group_ratio, "effective_trajectory_count": effective_trajectory_count, "effective_trajectories_per_second": effective_trajectories_per_second, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 3: Form the GRPO project delivery decision
def decide_grpo_delivery(rollout: Dict[str, Any], candidate: Dict[str, Any], artifact: Dict[str, Any]) -> Dict[str, Any]:
    """Distinguish trajectory or artifact failure, candidate needing tuning, and deliverable."""
    checks = {
        "rollout": rollout["admitted"],
        "candidate": candidate["eligible"],
        "artifact": bool(artifact.get("path")) and bool(artifact.get("sha256")),
    }
    # decision = ???  # Reject when data/trajectory, execution, or artifact fails; the rest that fall short are tuned, and all passing is delivered
    raise NotImplementedError("TODO 3：请完成当前机制判据或公式")
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}
```


```python
def _grpo_candidate_fixture():
    """Construct the evidence and gates shared by the candidate checks."""
    gates = {
        "minimum_valid_group_ratio": 0.25,
        "minimum_update_count": 1,
        "minimum_effective_trajectories_per_second": 1.0,
        "minimum_reward_gain": 0.0,
        "minimum_pass_at_group_gain": 0.0,
        "maximum_peak_allocated_bytes": 10_000,
        "maximum_max_length_hit_ratio": 0.10,
    }
    evidence = {
        "status": "ok",
        "rollout": {"group_size": 4, "reward_groups": [[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]], "rollout_seconds": 4.0, "max_length_hit_ratio": 0.05},
        "update": {"update_count": 2, "update_seconds": 2.0},
        "comparison": {"reward_mean_gain": 0.1, "pass_at_group_gain": 0.1},
        "resources": {"peak_allocated_bytes": 8_000},
    }
    return evidence, gates


def test_rollout_contract():
    """TODO 1: Verify trajectory identity, source version, group size, and uniqueness."""
    groups = [
        {"prompt_id": "math-1", "source_policy_version": "p1", "verifier_version": "v1", "trace_ids": ["a1", "a2", "a3", "a4"]},
        {"prompt_id": "math-2", "source_policy_version": "p1", "verifier_version": "v1", "trace_ids": ["b1", "b2", "b3", "b4"]},
    ]
    rollout = check_rollout_contract(groups, "p1", "v1", 4)
    assert rollout["admitted"]
    assert not check_rollout_contract([], "p1", "v1", 4)["admitted"]
    assert not check_rollout_contract([{**groups[0], "prompt_id": ""}], "p1", "v1", 4)["admitted"]
    assert not check_rollout_contract([{**groups[0], "trace_ids": ["a1"]}], "p1", "v1", 4)["admitted"]
    assert not check_rollout_contract([{**groups[0], "source_policy_version": "p0"}], "p1", "v1", 4)["admitted"]
    assert not check_rollout_contract([{**groups[0], "verifier_version": "v0"}], "p1", "v1", 4)["admitted"]
    duplicate = [groups[0], {**groups[1], "trace_ids": ["a1", "b2", "b3", "b4"]}]
    assert check_rollout_contract(duplicate, "p1", "v1", 4)["failed_checks"] == ["unique_traces"]


def test_grpo_candidate_gates():
    """TODO 2: Verify the valid update, truncation, and resource gates."""
    evidence, gates = _grpo_candidate_fixture()
    candidate = evaluate_grpo_candidate(evidence, gates)
    assert candidate["eligible"]
    no_effective_update = {**evidence, "status": "no_effective_update", "rollout": {**evidence["rollout"], "reward_groups": [[0.0] * 4 for _ in range(4)]}, "update": {**evidence["update"], "update_count": 0}}
    assert not evaluate_grpo_candidate(no_effective_update, gates)["eligible"]
    incomplete_groups = {**evidence, "rollout": {**evidence["rollout"], "reward_groups": [[0.0, 1.0], [1.0, 1.0]]}}
    assert evaluate_grpo_candidate(incomplete_groups, gates)["valid_group_ratio"] == 0.0
    assert not evaluate_grpo_candidate({**evidence, "rollout": {**evidence["rollout"], "max_length_hit_ratio": 0.50}}, gates)["eligible"]
    assert not evaluate_grpo_candidate({**evidence, "resources": {"peak_allocated_bytes": 20_000}}, gates)["eligible"]


def test_grpo_delivery_decision():
    """TODO 3: Verify the three outcomes of reject, tune, and deliver."""
    evidence, gates = _grpo_candidate_fixture()
    rollout = {"admitted": True}
    candidate = evaluate_grpo_candidate(evidence, gates)
    assert decide_grpo_delivery(rollout, candidate, {"path": "adapter", "sha256": "abc"})["decision"] == "accept"
    assert decide_grpo_delivery(rollout, candidate, {})["decision"] == "reject"
    assert decide_grpo_delivery(rollout, {"eligible": False}, {"path": "adapter", "sha256": "abc"})["decision"] == "tune"


def test_grpo_execution_failure_rejected():
    """An execution failure cannot be classified as a candidate that only needs parameter tuning."""
    evidence, gates = _grpo_candidate_fixture()
    candidate = evaluate_grpo_candidate({**evidence, "status": "failed"}, gates)
    assert decide_grpo_delivery({"admitted": True}, candidate, {"path": "adapter", "sha256": "abc"})["decision"] == "reject"


test_rollout_contract()
test_grpo_candidate_gates()
test_grpo_delivery_decision()
print("所有测试通过！")
test_grpo_execution_failure_rejected()

```

🛑 **STOP HERE** 🛑
## Reference Code and Analysis

### Code

```python
# TODO 1: Check the identity and completeness of the trajectory groups
def check_rollout_contract(groups: List[Dict[str, Any]], expected_policy_version: str, expected_verifier_version: str, expected_group_size: int) -> Dict[str, Any]:
    """Check the task identity, version, group size, and uniqueness of the actual trajectories."""
    trace_ids = [trace_id for group in groups for trace_id in group["trace_ids"]]
    checks = {
        "prompt_identity": all(bool(group.get("prompt_id")) for group in groups),
        "policy_version": all(group["source_policy_version"] == expected_policy_version for group in groups),
        "verifier_version": all(group["verifier_version"] == expected_verifier_version for group in groups),
        "group_size": all(len(group["trace_ids"]) == expected_group_size for group in groups),
        "unique_traces": len(trace_ids) == len(set(trace_ids)),
    }
    admitted = bool(groups) and all(checks.values())
    return {"admitted": admitted, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 2: Check the GRPO candidate quality, valid update, and resource gates
def evaluate_grpo_candidate(evidence: Dict[str, Any], gates: Dict[str, float]) -> Dict[str, Any]:
    """Check the valid update, new-trajectory quality, truncation, and resource evidence."""
    rollout = evidence["rollout"]
    update = evidence["update"]
    elapsed_seconds = rollout["rollout_seconds"] + update["update_seconds"]
    reward_groups = rollout["reward_groups"]
    group_size = rollout["group_size"]
    complete_groups = [rewards for rewards in reward_groups if len(rewards) == group_size]
    valid_groups = [rewards for rewards in complete_groups if max(rewards) > min(rewards)]
    valid_group_ratio = len(valid_groups) / len(reward_groups) if reward_groups else 0.0
    effective_trajectory_count = len(valid_groups) * group_size
    effective_trajectories_per_second = effective_trajectory_count / elapsed_seconds if elapsed_seconds > 0 else 0.0
    checks = {
        "execution": evidence["status"] == "ok",
        "effective_groups": valid_group_ratio >= gates["minimum_valid_group_ratio"],
        "effective_throughput": effective_trajectories_per_second >= gates["minimum_effective_trajectories_per_second"],
        "updates": update["update_count"] >= gates["minimum_update_count"],
        "reward": evidence["comparison"]["reward_mean_gain"] >= gates["minimum_reward_gain"],
        "pass_at_group": evidence["comparison"]["pass_at_group_gain"] >= gates["minimum_pass_at_group_gain"],
        "truncation": rollout["max_length_hit_ratio"] <= gates["maximum_max_length_hit_ratio"],
        "memory": evidence["resources"]["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"],
    }
    eligible = all(checks.values())
    return {"eligible": eligible, "execution_ok": checks["execution"], "valid_group_ratio": valid_group_ratio, "effective_trajectory_count": effective_trajectory_count, "effective_trajectories_per_second": effective_trajectories_per_second, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 3: Form the GRPO project delivery decision
def decide_grpo_delivery(rollout: Dict[str, Any], candidate: Dict[str, Any], artifact: Dict[str, Any]) -> Dict[str, Any]:
    """Distinguish trajectory or artifact failure, candidate needing tuning, and deliverable."""
    checks = {
        "rollout": rollout["admitted"],
        "candidate": candidate["eligible"],
        "artifact": bool(artifact.get("path")) and bool(artifact.get("sha256")),
    }
    if not checks["rollout"] or not checks["artifact"] or not candidate.get("execution_ok", True):
        decision = "reject"
    elif not checks["candidate"]:
        decision = "tune"
    else:
        decision = "accept"
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}
```

### Analysis

#### TODO 1: Check the trajectory sampling contract

- **Rationale**: A within-group advantage can only compare real trajectories that have a clear question identity, the same policy, the same verifier, and a complete group; duplicate trajectories would count the weight twice.
- **Implementation**: Read the named checks already provided by the skeleton from question identity, policy version, verifier version, group size, and trajectory uniqueness, then form the admission result.
- **Test evidence**: The tests cover a legal group, an old policy, an old verifier, and duplicate trajectories.

#### TODO 2: Check candidate gates

- **Rationale**: Raw generation throughput does not represent effective updates; zero-variance groups must be excluded from valid groups and effective trajectory throughput.
- **Implementation**: The skeleton first filters out complete groups with non-zero variance; the TODO uses these groups to compute the valid group ratio, the effective trajectory count, and the throughput under the given elapsed time, and the skeleton provides the subsequent named checks and failure-reason assembly. The new measurement basis of the real helper and the historical gap are still distinguished as described in Step 5.
- **Test evidence**: The tests cover zero-variance groups, incomplete groups, length over the limit, and GPU memory overrun; completing generation without a relative reward signal cannot pass.

#### TODO 3: Form the delivery decision

- **Rationale**: The trajectory contract, candidate gains, and a traceable adapter are independent hard gates.
- **Implementation**: `reject` when the trajectory, execution, or artifact fails, `tune` when the candidate gate does not pass, and `accept` when all three are complete.
- **Test evidence**: The tests cover the two paths of a missing artifact and a candidate that still needs tuning.
## Step 5: Real trajectory sampling, GRPO updates, and new-trajectory re-evaluation

The CPU exercise area verifies trajectory identity, valid groups, and the candidate decision; the real experiment executes candidate generation, verifier rewards, a limited number of GRPO updates, and independent new-trajectory re-evaluation.

| Comparison layer | Input | Main evidence | Output and evidence boundary |
|:---|:---|:---|:---|
| CPU lifecycle | Manually constructed trajectory groups and candidate summaries | Policy version fields equal, valid groups, and adoption status; behavior distribution freshness is not verified | Confirms only the trajectory and decision logic, not real quality |
| Real GRPO / RLVR | Fixed SFT policy, question set, verifier, and generation budget | Actual trajectory identity, reward variance, updates, re-evaluation, truncation, and resources | Outputs the candidate manifest; does not extrapolate to other tasks |

### 5.1 Environment, input assets, and fixed conditions

Prepare the `PT-RL-CUDA` environment according to the [post-training optimization Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-rl-cuda-quickstart). The 12 GB single GPU keeps Qwen2.5-0.5B, 8 trajectories per group, 24 training questions, and 12 independent evaluation questions unchanged; v7 only raises the generation limit from 256 to 384 tokens and uses a new trajectory window. v6 had a peak allocated GPU memory of about 6.49 GiB and a peak reserved GPU memory of about 10.10 GiB, so this round needs to re-record the actual peak and the hit-limit ratio.

```python
from pathlib import Path
import json

from tools.project_runtime import resolve_project_root

RUN_MODE = "dry_run"  # Only checks the configuration by default; change to real_gpu to execute new real trajectories and updates.
RUN_LABEL = "replace_with_unique_label"  # Use a unique label for a new run; the historical v7 results are registered in 5.6.
if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("运行模式必须为dry_run或real_gpu")
if RUN_MODE == "real_gpu" and RUN_LABEL == "replace_with_unique_label":
    raise ValueError("真实运行前请设置唯一RUN_LABEL")
PROFILE_ID = "PT-RL-CUDA"
SEMANTIC_ID = "PT-GRPO-GROUPWISE"
SCHEMA_VERSION = "model-evaluation/v1"

PROJECT_ROOT = resolve_project_root()
SFT_MANIFEST = PROJECT_ROOT / "benchmarks/results/62_sft_delivery/sft_delivery_manifest_sft_delivery_v2_1.json"
DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"
DATASET_REVISION = "main"
TRAIN_PROMPTS = 24  # Expand the update window to prevent a single valid group from dominating the conclusion.
EVALUATION_PROMPTS = 12  # Reduce the pass@group jumps caused by a small evaluation set.
GROUP_SIZE = 8  # The group=4 of v1 produced only 1/6 valid update groups.
MAX_PROMPT_LENGTH = 192
MAX_NEW_TOKENS = 384  # The baseline hit-limit ratio of v6 was 51.04%; this round only expands the generation budget.
CLIP_EPSILON = 0.2
KL_COEFFICIENT = 0.02
LEARNING_RATE = 1e-5
DTYPE = "bfloat16"
SEED = 42
EVIDENCE_WINDOW_INDEX = 1  # Newly generated trajectory window; does not reuse the online sampling evidence of v6.
GATES = {
    "minimum_valid_group_ratio": 0.20,
    "minimum_update_count": 1,
    "minimum_effective_trajectories_per_second": 1.0,
    "minimum_reward_gain": 0.0,
    "minimum_pass_at_group_gain": 0.0,
    "maximum_max_length_hit_ratio": 0.50,
    "maximum_peak_allocated_bytes": 10 * 1024**3,
}

RESULTS_DIR = PROJECT_ROOT / "benchmarks/results/85_grpo_alignment"
EVIDENCE_PATH = RESULTS_DIR / f"grpo_evidence_{RUN_LABEL}.json"
MANIFEST_PATH = RESULTS_DIR / f"grpo_manifest_{RUN_LABEL}.json"
ARTIFACT_DIR = RESULTS_DIR / f"adapter_{RUN_LABEL}"
print({"run_mode": RUN_MODE, "group_size": GROUP_SIZE, "evidence_path": str(EVIDENCE_PATH)})
```

### 5.2 Preflight the SFT baseline, environment, and output paths

```python
import torch
from tools.project_runtime import environment_preflight, require_input_file
from tools.post_training_project_runtime import run_grpo_delivery, save_json_record, stable_text_hash

preflight = environment_preflight(
    torch, required_packages=("transformers", "peft", "datasets", "huggingface_hub"),
    require_gpu=RUN_MODE == "real_gpu", output_path=EVIDENCE_PATH,
    environment_profile=PROFILE_ID,
)
if not preflight["ready"]:
    raise RuntimeError(preflight["reasons"])
sft_path = require_input_file(SFT_MANIFEST, "62 节 SFT manifest")
sft_manifest = json.loads(sft_path.read_text(encoding="utf-8"))
if sft_manifest["decision"] != "accept":
    raise RuntimeError("SFT baseline 未通过交付")
for path in (EVIDENCE_PATH, MANIFEST_PATH, ARTIFACT_DIR):
    if RUN_MODE == "real_gpu" and path.exists():
        raise FileExistsError(f"输出已存在，请修改 RUN_LABEL：{path}")
print({"preflight": preflight["status"], "sft_policy_version": sft_manifest["artifacts"]["adapter"]["sha256"]})
```

### 5.3 Fixed question set, policy version, and verifier

Training and evaluation come from different data splits of GSM8K; the rule-based verifier extracts the last number in the response and compares it with the number after `####` in the reference answer.

```python
def check_rollout_contract_for_run(groups, expected_policy_version, expected_verifier_version, expected_group_size):
    """Verify the identity, version, and group size of the actual generated trajectories."""
    trace_ids = [trace_id for group in groups for trace_id in group["trace_ids"]]
    checks = {
        "policy_version": all(group["source_policy_version"] == expected_policy_version for group in groups),
        "verifier_version": all(group["verifier_version"] == expected_verifier_version for group in groups),
        "group_size": all(len(group["trace_ids"]) == expected_group_size for group in groups),
        "prompt_identity": all(bool(group.get("prompt_id")) for group in groups),
        "unique_traces": len(trace_ids) == len(set(trace_ids)),
    }
    return {"admitted": bool(groups) and all(checks.values()), "failed_checks": [name for name, passed in checks.items() if not passed]}

if RUN_MODE == "real_gpu":
    from datasets import load_dataset
    from huggingface_hub import HfApi

    dataset_commit = HfApi().dataset_info(DATASET_ID, revision=DATASET_REVISION).sha
    train_tasks = [dict(row) for row in load_dataset(DATASET_ID, DATASET_CONFIG, split=f"train[:{TRAIN_PROMPTS}]", revision=dataset_commit)]
    evaluation_tasks = [dict(row) for row in load_dataset(DATASET_ID, DATASET_CONFIG, split=f"test[:{EVALUATION_PROMPTS}]", revision=dataset_commit)]
    policy_version = sft_manifest["artifacts"]["adapter"]["sha256"]
    verifier_version = "gsm8k-final-number-v1"
    train_prompt_ids = [stable_text_hash((row["question"],)) for row in train_tasks]
    evaluation_prompt_ids = [stable_text_hash((row["question"],)) for row in evaluation_tasks]
    if set(train_prompt_ids) & set(evaluation_prompt_ids):
        raise RuntimeError("训练题与独立评测题发生 prompt 身份重合")
    print({"dataset_commit": dataset_commit, "train_prompts": len(train_prompt_ids), "evaluation_prompts": len(evaluation_prompt_ids), "prompt_overlap": 0})
```

### 5.4 Execute real trajectory sampling, verifier rewards, and limited updates

New results must use a unique new label; `measurement_version`, `objective_kind`, and `timing_scope` mark the new measurement basis, the response-level proxy objective, and the timing scope respectively, and historical JSON stays unchanged.

Zero-variance groups are saved as cost evidence but do not enter the advantage update; after the update, evaluation questions are used to regenerate, without reusing training trajectories. Actual trajectories should carry the task input ID, trajectory ID, the policy version at generation time, and the verifier version. The historical v7 helper still wrote the initial SFT version after per-group updates and did not save response tokens or old-policy probabilities, so historical summaries cannot verify the actual behavior policy of each group. The new measurement v2 separately records the initial adapter version, the update steps completed at sampling time, and the in-run behavior version, with the trajectory ID incorporating that step; the behavior version is not a saved checkpoint hash and still cannot replay the complete behavior distribution. v5 had 12/24 training groups produce non-zero variance, but 73.96% and 72.92% of responses in the baseline and candidate respectively hit the 128-token limit; this round only expands the generation budget to test whether the flat quality is caused by truncation.

```python
if RUN_MODE == "real_gpu":
    from transformers import AutoTokenizer

    model_id = sft_manifest["model"]["id"]
    model_commit = sft_manifest["model"]["resolved_commit"]
    sft_adapter = sft_manifest["artifacts"]["adapter"]["path"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_commit)
    run_evidence = run_grpo_delivery(
        model_id=model_id, revision=model_commit, sft_adapter_path=sft_adapter,
        tokenizer=tokenizer, train_tasks=train_tasks, evaluation_tasks=evaluation_tasks,
        group_size=GROUP_SIZE, max_prompt_length=MAX_PROMPT_LENGTH,
        max_new_tokens=MAX_NEW_TOKENS, clip_epsilon=CLIP_EPSILON,
        kl_coefficient=KL_COEFFICIENT, learning_rate=LEARNING_RATE,
        seed=SEED, dtype_name=DTYPE, artifact_directory=ARTIFACT_DIR,
        source_policy_version=policy_version, verifier_version=verifier_version,
    )
    rollout_contract = check_rollout_contract_for_run(
        run_evidence["rollout"]["trajectory_records"], policy_version, verifier_version, GROUP_SIZE
    )
    if not rollout_contract["admitted"]:
        raise RuntimeError(f"实际轨迹契约失败：{rollout_contract['failed_checks']}")
    record = {
        "schema_version": SCHEMA_VERSION, "semantic_id": SEMANTIC_ID,
        "environment_profile": PROFILE_ID, "run_mode": RUN_MODE, "run_label": RUN_LABEL,
        "sft_manifest": str(SFT_MANIFEST), "policy_version": policy_version,
        "dataset": {"id": DATASET_ID, "config": DATASET_CONFIG, "resolved_commit": dataset_commit},
        "verifier_version": verifier_version, "rollout_contract": rollout_contract,
        "workload": {"train_prompts": TRAIN_PROMPTS, "evaluation_prompts": EVALUATION_PROMPTS, "group_size": GROUP_SIZE, "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED},
        "gates": GATES, "evidence": run_evidence,
    }
    save_json_record(EVIDENCE_PATH, record)
    print({"evidence_path": str(EVIDENCE_PATH), "status": run_evidence["status"], "comparison": run_evidence["comparison"]})
else:
    print({"run_mode": RUN_MODE, "next_action": "确认问题集和门槛后改为 real_gpu"})
```

### 5.5 Read the results independently and judge the candidate

```python
def decide_grpo_candidate_for_run(evidence, gates, rollout_contract):
    """Form a three-level decision from the hard trajectory contract and the candidate quality, truncation, and resource gates."""
    checks = {
        "rollout": rollout_contract["admitted"],
        "execution": evidence["status"] == "ok",
        "effective_groups": evidence["rollout"]["valid_group_ratio"] >= gates["minimum_valid_group_ratio"],
        "updates": evidence["update"]["update_count"] >= gates["minimum_update_count"],
        "effective_throughput": evidence["update"]["effective_trajectories_per_second"] >= gates["minimum_effective_trajectories_per_second"],
        "reward": evidence["comparison"]["reward_mean_gain"] >= gates["minimum_reward_gain"],
        "pass_at_group": evidence["comparison"]["pass_at_group_gain"] >= gates["minimum_pass_at_group_gain"],
        "length_budget": max(evidence["baseline"]["max_length_hit_ratio"], evidence["candidate"]["max_length_hit_ratio"]) <= gates["maximum_max_length_hit_ratio"],
        "memory": evidence["resources"]["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"],
        "artifact": bool(evidence.get("artifact", {}).get("path")) and bool(evidence.get("artifact", {}).get("sha256")),
    }
    if not checks["rollout"] or not checks["execution"] or not checks["artifact"]:
        decision = "reject"
    elif not all(checks.values()):
        decision = "tune"
    else:
        decision = "accept"
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}

if EVIDENCE_PATH.exists():
    record = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    decision = decide_grpo_candidate_for_run(record["evidence"], record["gates"], record["rollout_contract"])
    print({"decision": decision, "baseline": record["evidence"]["baseline"], "candidate": record["evidence"]["candidate"], "rollout": {key: value for key, value in record["evidence"]["rollout"].items() if key != "trajectory_records"}, "update": record["evidence"]["update"]})
```

### 5.6 Form the GRPO / RLVR candidate manifest

This candidate manifest is handed to 86 in parallel with the DPO candidate manifest of 84; if there is no valid group, keep the failure evidence and output `reject`, and completing generation must not be equated with completing a policy update.

| Decision item | Measured evidence | Result | Next action |
|:---|:---|:---|:---|
| Valid update | 18 of 24 groups produce a valid advantage, completing 18 updates | Pass | Keep the trajectory identities and update records |
| Independent re-evaluation | Mean reward 0.2708 → 0.3229; `pass@group` 0.5833 → 0.6667 | Pass | Keep the independent new-trajectory results |
| Length budget | The hit-limit ratios of the pre-update policy and the candidate are 11.46% / 18.75% | Pass | Fix the 384-token limit |
| Project decision | The trajectory, resources, independent re-evaluation, and adapter evidence are complete | `accept` | Hand to 86 for lifecycle handoff |

`grpo_rlvr_len384_v7` keeps the question set, group size, policy, and verifier unchanged, raises only the generation limit to 384, and uses a new trajectory window. The mean reward rises from 0.2708 to 0.3229, and `pass@group` rises from 0.5833 to 0.6667; 18 of 24 groups form a valid advantage and complete updates. The hit-limit ratios of the baseline and candidate are 11.46% and 18.75% respectively, peak allocated GPU memory is about 7.00 GiB and peak reserved GPU memory is about 9.50 GiB, and the historical report returns `accept` after checking the then-current local timing and version fields; this status does not prove that full-flow throughput or the per-sampling policy identity has been verified. This result applies only to the current question set, group size, policy version, and 384-token budget.

**Current registration result**

| Field | Registered content |
| --- | --- |
| Project and label | Section 85 GRPO / RLVR; `grpo_rlvr_len384_v7` |
| Run conditions | Current SFT baseline; fixed question set, group size, policy, and verifier; generation limit 384 |
| Raw evidence | [GRPO evidence](../../benchmarks/results/85_grpo_alignment/grpo_evidence_grpo_rlvr_len384_v7.json) |
| Official evidence | The GRPO evidence stores trajectories, rewards, valid updates, resources, and independent re-evaluation metrics |
| Manifest and handoff | [Candidate manifest](../../benchmarks/results/85_grpo_alignment/grpo_manifest_grpo_rlvr_len384_v7.json); the local adapter is recorded by the manifest |
| Conclusion | `accept`: the candidate is handed to section 86 to verify the lifecycle and does not mean the final algorithm adoption is complete |

```python
if RUN_MODE == "real_gpu":
    record = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    decision = decide_grpo_candidate_for_run(record["evidence"], record["gates"], record["rollout_contract"])
    trajectory_records = record["evidence"]["rollout"]["trajectory_records"]
    trace_ids = [trace_id for group in trajectory_records for trace_id in group["trace_ids"]]
    manifest = {
        "schema_version": SCHEMA_VERSION, "semantic_id": SEMANTIC_ID,
        "run_label": RUN_LABEL, "decision": decision["decision"],
        "decision_details": decision,
        "source_evidence": str(EVIDENCE_PATH), "sft_manifest": str(SFT_MANIFEST),
        "evidence_window_index": EVIDENCE_WINDOW_INDEX,
        "source_policy_version": sft_manifest["artifacts"]["adapter"]["sha256"],
        "evaluation_version": record["dataset"]["resolved_commit"],
        "policy_version": record["evidence"]["artifact"]["sha256"],
        "quality": {"baseline": record["evidence"]["baseline"], "candidate": record["evidence"]["candidate"], "comparison": record["evidence"]["comparison"]},
        "rollout": {key: value for key, value in record["evidence"]["rollout"].items() if key != "trajectory_records"},
        "rollout_contract": record["rollout_contract"],
        "trajectory_identity": {"group_count": len(trajectory_records), "trace_count": len(trace_ids), "trace_ids_hash": stable_text_hash(trace_ids), "verifier_version": record["verifier_version"]},
        "resources": record["evidence"]["resources"],
        "artifacts": {"adapter": record["evidence"]["artifact"]},
        "next_consumer": "PT-POST-TRAINING-LIFECYCLE",
    }
    save_json_record(MANIFEST_PATH, manifest)
    print({"manifest_path": str(MANIFEST_PATH), "decision": decision["decision"]})
```

## Related Reading

- [DeepSeekMath: GRPO](https://arxiv.org/abs/2402.03300)
- [TRL GRPO Trainer documentation](https://huggingface.co/docs/trl/grpo_trainer)
- [OpenAI GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k)
- [Part 02 · 86 Online Post-Training Lifecycle and Recovery](./86_DPO_Online_Benchmark.md)