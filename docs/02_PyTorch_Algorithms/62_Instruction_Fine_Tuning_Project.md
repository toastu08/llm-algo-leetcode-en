# 62. Instruction Fine Tuning Project | SFT 训练交付项目

**Difficulty:** Hard | **Environment:** CPU + single-GPU | **Tags:** `supervised fine-tuning`, `checkpoint resumption`, `adapter delivery` | **Audience:** learners who have completed data and config selection

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/62_Instruction_Fine_Tuning_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

This section takes the LoRA selection manifest from section 63 as its only direct upstream, reads the data admission snapshot from section 64 through its lineage reference, and completes one resumable training run under a fixed config. Training delivery includes the checkpoint, the final adapter, the tokenizer, the reload evaluation, and an immutable artifact manifest, and serves as the baseline for DPO or GRPO.

**Keywords:** `SFT`, `checkpoint recovery`, `adapter`, `artifact manifest`

---
## Prerequisite Reading

**Introduction:** First complete data admission and update-plan selection, then proceed to training delivery under a fixed config.

- [Part 02 · 15 End-to-End Fine-Tuning Experiment](./15_End_to_End_Fine_Tuning_Experiment.md)
- [Part 02 · 64 SFT Data Quality Project](./64_SFT_Data_Quality_Project.md)
- [Part 02 · 63 LoRA Variant Selection Project](./63_LoRA_Variants_Benchmark.md)
- Optional low-resource comparison (not an input to this page): [Part 02 · 65 QLoRA Low-Resource Selection Project](./65_QLoRA_Selection_Project.md)

---
### Step 1: Move from the selected plan to deliverable training artifacts

The data snapshot that passed admission and the selected LoRA config together form the training input. Once the model version, data identity, update config, and training budget are fixed, run SFT training that is resumable, reloadable, and independently evaluable, and save the adapter, tokenizer, checkpoints, update-dynamics summary, evaluation results, and artifact manifest.

| Stage | Input | Key question | Output |
|:---|:---|:---|:---|
| Startup check | Data admission and plan-selection results | Whether upstream evidence is complete and mutually consistent | Fixed training identity |
| Training and saving | Fixed config and target step count | Whether gradients, parameter delta, and finite values are explainable; whether the state needed to continue training was saved before interruption | Stage checkpoint and update summary |
| Resume and completion | Checkpoint and remaining training budget | Whether training continues from the correct step and reaches the target step count | Final candidate |
| Reload and delivery | Saved artifacts and independent evaluation set | Whether a new model instance can reproduce the quality (currently without exiting the process) | SFT baseline artifact manifest |

![Delivery decision chain for instruction fine-tuning](../public/02_PyTorch_Algorithms/62_instruction_finetuning_flow.svg)

### Step 2: Treat resumed training as a continuation of the same run

A checkpoint can be resumed only when the training identity, trainable state, scheduler and RNG state, and progress continuity all hold at the same time. This project saves the adapter, optimizer, scheduler, RNG, and training progress; before resuming it checks the model, data, and update config, and after resuming it checks whether the first new step immediately follows the saved step. When the identity changes, start a new run; when state is missing or the step sequence is broken, repair the checkpoint, to prevent recording two different experiments as the same run.

| Resume condition | Evidence used | Pass condition | Failure action |
|:---|:---|:---|:---|
| Training identity | Model version, data hash, and update-config hash | All three match the current run | Start a new run and do not reuse the old optimizer state |
| Trainable state | Adapter, optimizer, scheduler, and RNG state | All four states exist and are readable | Repair or regenerate the checkpoint |
| Saved progress | Saved step count and target step count | The saved step lies between the start and the target step | Reject the invalid checkpoint |
| Resume continuity | Saved step and the first new step after resuming | The first new step immediately follows the saved step | Stop resuming and check the progress record |
| Budget completion | Final step count and the originally planned target step count | The same training budget is reached after resuming | Continue training and do not enter delivery |

### Step 3: Let independent reload decide whether the artifact can be delivered

A loss decrease inside the training process only proves that the parameters were updated. Before delivery, also confirm that the update process stayed finite and that the gradient norm and parameter delta were saved with the results; these quantities can only explain the training process and do not replace an independent quality evaluation or a judgment on general-capability retention. After training ends, reload the base model and adapter in a new model instance, and compare the results before and after saving on the same independent evaluation set. The delivery gates use a conjunction: any gate failure enters `reject` and records the failed item; only when all pass does it enter `accept`, after which the SFT baseline artifact manifest is frozen.

| Delivery gate | Checking evidence | Pass condition | Handling after failure |
|:---|:---|:---|:---|
| Execution status | Training run status | The run ends normally with no unhandled failure | `reject`, fix the execution failure and rerun |
| Resume position | Saved step and resume starting point | The resume starting point equals the saved step and subsequent updates are continuous | `reject`, check the progress and resume entry |
| Training budget | Final step count and target step count | The fixed update budget is completed | `reject`, continue training to the target step count |
| Update process | Finite values, gradient norm, and parameter-delta summary | All updates are finite and the summary is complete | `reject`, first locate the numerical or update anomaly |
| Independent quality | Independent evaluation loss before and after the update | Degradation does not exceed the preset upper bound | `reject`, adjust the data, config, or training budget |
| Reload consistency | Absolute difference between the pre-save result and the new-instance reload result | The deviation does not exceed the serialization tolerance | `reject`, check saving, loading, and numerical precision |
| Artifact integrity | Adapter, tokenizer, checkpoint, and directory hashes | The required artifacts exist and have a stable identity | `reject`, fill in the missing artifacts and re-verify |

![Resume and reload checks for SFT delivery](../public/02_PyTorch_Algorithms/62_instruction_cpu_todo_flow.svg)

### Step 4: Implement selection-manifest checks, continuous resumption, and delivery judgment

The CPU exercise checks the update-plan manifest, the checkpoint summary, and the independent evaluation results in order. Learners need to judge whether the repeat records belong to the same candidate with no duplicate random seeds, check whether the training identity and resume step are continuous, and produce an accept decision after all delivery gates pass. The tests cover candidate mixing, duplicate seeds, data drift, missing state, resume misalignment, quality degradation, and reload deviation.

| Task and purpose | Known conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Verify whether the selection result can serve as training input | Unique config, paired repeats, and adapter information | Repeats belong to the same candidate and random seeds do not repeat | Status failure, candidate mixing, insufficient repeats, and missing fields |
| TODO 2: Verify that resumption really continues the original run | Training identity, state files, saved step, and first resumed step | Identity matches, state is complete, and steps are continuous | Data drift, missing optimizer, and restarting from scratch |
| TODO 3: Judge whether the reloaded artifact can be delivered | Initial/final quality, target step count, reload, and hashes | Budget completed and quality not degraded, with consistent reload results | Insufficient steps, quality degradation, reload deviation, and missing artifacts |

```python
from typing import Any, Dict, List
import math

def finite_number(value, *, minimum=0.0):
    """Reject booleans, non-numbers, NaN, Inf, and inputs below the legal lower bound."""
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum
def valid_selected_config(config):
    """Candidate identity is more than a name; check the values and module set of the trainable config."""
    return (isinstance(config, dict) and isinstance(config.get('name'), str)
            and bool(config['name'].strip())
            and type(config.get('rank')) is int and config['rank'] > 0
            and type(config.get('alpha')) is int and config['alpha'] > 0
            and finite_number(config.get('dropout')) and config['dropout'] < 1
            and isinstance(config.get('target_modules'), list) and bool(config['target_modules'])
            and all(isinstance(x, str) and x.strip() for x in config['target_modules'])
            and len(set(config['target_modules'])) == len(config['target_modules']))
```


```python
# ==========================================
# TODO 1: Validate the upstream selection manifest
# ==========================================
def validate_selection_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether the accepted unique config, repeat evidence, and artifact are complete."""
    required_config = {"name", "rank", "alpha", "dropout", "target_modules"}
    selected_config = manifest.get("selected_config", {})
    repeat_results = manifest.get("repeat_results", [])
    selected_name = selected_config.get("name")
    repeat_seeds = [item.get("seed") for item in repeat_results]
    checks = {
        "accepted": manifest.get("decision") == "accept",
        "config_complete": required_config.issubset(selected_config) and valid_selected_config(selected_config),
        "repeat_complete": len(repeat_results) >= 2 and all(item.get("status") == "ok" for item in repeat_results),
        "same_candidate": False,
        "independent_seeds": False,
        "artifact_present": bool(manifest.get("artifact", {}).get("adapter_path")),
    }

    # Same name with config drift must also fail (simplified inputs may omit config).
    # checks["same_candidate"] = ???  # Every repeat must belong to the candidate specified by selected_config.
    # checks["independent_seeds"] = ???  # Random seeds must exist and must not repeat.
    # failed_checks, consumable = ???  # Keep the failure reasons; training can start only when there are no failed items.
    raise NotImplementedError("TODO 1：请验证候选身份、复测独立性与训练输入条件")
    return {"consumable": consumable, "failed_checks": failed_checks}


# ==========================================
# TODO 2: Check the checkpoint resume conditions
# ==========================================
def check_resume_contract(checkpoint: Dict[str, Any], expected: Dict[str, Any]) -> Dict[str, Any]:
    """Check the training identity, state files, and resume step."""
    identity_keys = ("model_commit", "data_hash", "config_hash")
    state_complete = all(checkpoint.get(key) is True for key in ("adapter_present", "optimizer_state_present", "scheduler_state_present", "rng_state_present"))
    progress_valid = (type(checkpoint.get("global_step")) is int and type(expected.get("total_steps")) is int
                      and 0 < checkpoint["global_step"] < expected["total_steps"])
    identity_matches = False
    continuation_valid = False

    # identity_matches = ???  # The model, data, and config identities must all match the current run.
    # continuation_valid = ???  # The first step after resuming must immediately follow the checkpoint's saved step.
    # resumable = ???  # Identity, state, progress, and step continuity must all hold at the same time.
    raise NotImplementedError("TODO 2：请验证检查点身份与连续恢复关系")
    return {"resumable": resumable, "identity_matches": identity_matches, "state_complete": state_complete, "progress_valid": progress_valid, "continuation_valid": continuation_valid}


# ==========================================
# TODO 3: Decide whether the SFT artifact can be delivered
# ==========================================
def decide_sft_delivery(evidence: Dict[str, Any], gates: Dict[str, float]) -> Dict[str, Any]:
    """Form the delivery decision from resumption, independent evaluation, reload consistency, and artifact hashes."""
    checks = {
        "execution": evidence.get("status") == "ok",
        "resume": type(evidence.get("checkpoint", {}).get("saved_step")) is int and 0 < evidence["checkpoint"]["saved_step"] < evidence["target_step"] and evidence["checkpoint"]["saved_step"] == evidence["checkpoint"].get("resumed_from_step"),
        "completed_budget": type(evidence["final_step"]) is int and type(evidence["target_step"]) is int and evidence["target_step"] > 0 and evidence["final_step"] == evidence["target_step"],
        "finite_metrics": all(finite_number(evidence.get(key)) for key in ("initial_eval_loss", "final_eval_loss", "reload_loss_abs_diff")) and all(finite_number(gates.get(key)) for key in ("maximum_eval_loss_regression", "maximum_reload_loss_abs_diff")),
        "quality": evidence["final_eval_loss"] <= evidence["initial_eval_loss"] + gates["maximum_eval_loss_regression"],
        "reload": evidence["reload_loss_abs_diff"] <= gates["maximum_reload_loss_abs_diff"],
        "update_dynamics": evidence.get("update_dynamics", {}).get("finite_all") is True,
        "artifact": bool(evidence.get("artifact", {}).get("sha256")),
    }

    # No delivery is possible if any hard gate fails; return the failed fields for the next repair round.
    # decision = ???  # Any failed delivery gate should reject.
    raise NotImplementedError("TODO 3：请形成 SFT 交付决策")
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}
```


```python
def test_selection_manifest_contract():
    """Verify that independent repeats of the same candidate and artifact information are both indispensable."""
    selection = {
        "decision": "accept",
        "selected_config": {"name": "rank8", "rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
        "repeat_results": [{"name": "rank8", "seed": 42, "status": "ok"}, {"name": "rank8", "seed": 43, "status": "ok"}],
        "artifact": {"adapter_path": "adapter"},
    }
    assert validate_selection_manifest(selection)["consumable"]
    assert not validate_selection_manifest({**selection, "repeat_results": [{"name": "rank8", "seed": 42, "status": "ok"}]})["consumable"]
    mixed = {**selection, "repeat_results": [{"name": "rank8", "seed": 42, "status": "ok"}, {"name": "rank16", "seed": 43, "status": "ok"}]}
    assert validate_selection_manifest(mixed)["failed_checks"] == ["same_candidate"]
    duplicated_seed = {**selection, "repeat_results": [{"name": "rank8", "seed": 42, "status": "ok"}, {"name": "rank8", "seed": 42, "status": "ok"}]}
    assert validate_selection_manifest(duplicated_seed)["failed_checks"] == ["independent_seeds"]


def test_resume_contract():
    """Verify the resume identity, state files, and training-step continuity."""
    expected = {"model_commit": "m1", "data_hash": "d1", "config_hash": "c1", "total_steps": 20, "first_resumed_step": 11}
    checkpoint = {**expected, "adapter_present": True, "optimizer_state_present": True, "scheduler_state_present": True, "rng_state_present": True, "global_step": 10}
    assert check_resume_contract(checkpoint, expected)["resumable"]
    assert not check_resume_contract({**checkpoint, "data_hash": "d2"}, expected)["resumable"]
    assert not check_resume_contract({**checkpoint, "scheduler_state_present": False}, expected)["resumable"]
    assert not check_resume_contract(checkpoint, {**expected, "first_resumed_step": 12})["continuation_valid"]


def test_sft_delivery_decision():
    """Verify that the budget, quality, reload, and artifact gates use a conjunction."""
    gates = {"maximum_eval_loss_regression": 0.0, "maximum_reload_loss_abs_diff": 1e-4}
    evidence = {
        "status": "ok", "initial_eval_loss": 1.9, "final_eval_loss": 1.8, "final_step": 20, "target_step": 20, "reload_loss_abs_diff": 1e-6,
        "checkpoint": {"saved_step": 10, "resumed_from_step": 10},
        "update_dynamics": {"finite_all": True},
        "artifact": {"sha256": "abc"},
    }
    assert decide_sft_delivery(evidence, gates)["decision"] == "accept"
    assert decide_sft_delivery({**evidence, "reload_loss_abs_diff": 0.01}, gates)["decision"] == "reject"
    assert decide_sft_delivery({**evidence, "artifact": {}}, gates)["decision"] == "reject"


test_selection_manifest_contract()
test_resume_contract()
test_sft_delivery_decision()
print("所有测试通过！")
def test_sft_fail_closed_boundaries():
    expected = {'total_steps': 20, 'first_resumed_step': 11}
    checkpoint = {'global_step': 10, **{key: True for key in ('adapter_present', 'optimizer_state_present', 'scheduler_state_present', 'rng_state_present')}}
    assert not check_resume_contract(checkpoint, expected)['resumable']
    e = {'status': 'ok', 'initial_eval_loss': 1.9, 'final_eval_loss': 1.8, 'final_step': 20, 'target_step': 20, 'reload_loss_abs_diff': 0.0, 'checkpoint': {'saved_step': 10, 'resumed_from_step': 10}, 'update_dynamics': {'finite_all': True}, 'artifact': {'sha256': 'abc'}}
    gates = {'maximum_eval_loss_regression': 0.0, 'maximum_reload_loss_abs_diff': 1e-4}
    for change in ({'checkpoint': {}}, {'reload_loss_abs_diff': -1}, {'final_eval_loss': float('nan')}, {'initial_eval_loss': float('inf')}, {'target_step': True}):
        assert decide_sft_delivery({**e, **change}, gates)['decision'] == 'reject'
    for key in gates:
        assert decide_sft_delivery(e, {**gates, key: float('inf')})['decision'] == 'reject'
    cfg = {'name': 'r8', 'rank': 8, 'alpha': 16, 'dropout': 0., 'target_modules': ['q_proj']}
    m = {'decision': 'accept', 'selected_config': cfg, 'repeat_results': [{'name': 'r8', 'seed': 1, 'status': 'ok'}, {'name': 'r8', 'seed': 2, 'status': 'ok'}], 'artifact': {'adapter_path': 'a'}}
    assert validate_selection_manifest(m)['consumable']
    for repeats in ([m['repeat_results'][0]] * 2, [{**x, 'config': {**cfg, 'rank': 16}} for x in m['repeat_results']]):
        assert not validate_selection_manifest({**m, 'repeat_results': repeats})['consumable']

test_sft_fail_closed_boundaries()

def _load_visible_run_gate():
    """Compile only the page's pure functions; do not execute the GPU, export, or result-registration cells."""
    import ast
    import json
    from pathlib import Path
    filename = '62_Instruction_Fine_Tuning_Project.ipynb'
    choices = [Path('02_PyTorch_Algorithms') / filename, Path(filename)]
    path = next(path for path in choices if path.is_file())
    cells = json.loads(path.read_text(encoding='utf-8'))['cells']
    tree = ast.parse(''.join(next(cell['source'] for cell in cells if cell['id'] == '2ababa5c')))
    functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)], type_ignores=[])
    scope = dict(globals())
    scope.update(SEEDS=(17, 29, 43), QUALITY_TOLERANCE=.1, MAX_STEP_TIME_REGRESSION_RATIO=.15, MIN_MEMORY_SAVING_RATIO=.1)
    exec(compile(functions, 'visible_run_gate', 'exec'), scope)
    return scope['decide_sft_delivery_for_run']

def test_visible_sft_run_gate():
    gate = _load_visible_run_gate()
    e = {'measurement_version': 'sft-delivery-recovery/v4', 'status': 'ok', 'initial_eval_loss': 1.9, 'final_eval_loss': 1.8, 'reload_loss_abs_diff': 0., 'checkpoint': {'saved_step': 12, 'resumed_from_step': 12, 'completed_step': 24, 'training_update_count': 24, 'optimizer_state_present': True, 'scheduler_state_present': True, 'rng_state_present': True, 'identity_verified': True, 'files_sha256_verified': True, 'sample_cursor_verified': True}, 'update_dynamics': {'finite_all': True}, 'artifact': {'sha256': 'abc'}}
    limits = {'maximum_eval_loss': 2., 'maximum_eval_loss_regression': 0., 'maximum_reload_loss_abs_diff': 1e-4}
    assert gate(e, limits, 24)['decision'] == 'accept'
    assert gate(e, limits, 30)['decision'] == 'reject'
    for value in (float('nan'), float('inf'), -1):
        assert gate({**e, 'reload_loss_abs_diff': value}, limits, 24)['decision'] == 'reject'
    for key in ('scheduler_state_present', 'rng_state_present', 'identity_verified', 'files_sha256_verified', 'sample_cursor_verified'):
        assert gate({**e, 'checkpoint': {**e['checkpoint'], key: False}}, limits, 24)['decision'] == 'reject'

test_visible_sft_run_gate()
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you are running in Colab and are stuck without ideas, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
# TODO 1: Validate the upstream selection manifest
def validate_selection_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether the accepted unique config, repeat evidence, and artifact are complete."""
    required_config = {"name", "rank", "alpha", "dropout", "target_modules"}
    selected_config = manifest.get("selected_config", {})
    repeat_results = manifest.get("repeat_results", [])
    selected_name = selected_config.get("name")
    repeat_seeds = [item.get("seed") for item in repeat_results]
    checks = {
        "accepted": manifest.get("decision") == "accept",
        "config_complete": required_config.issubset(selected_config) and valid_selected_config(selected_config),
        "repeat_complete": len(repeat_results) >= 2 and all(item.get("status") == "ok" for item in repeat_results),
        "same_candidate": False,
        "independent_seeds": False,
        "artifact_present": bool(manifest.get("artifact", {}).get("adapter_path")),
    }
    checks["same_candidate"] = bool(selected_name) and all(item.get("name") == selected_name and ("config" not in item or item["config"] == selected_config) for item in repeat_results)
    checks["independent_seeds"] = all(type(seed) is int and seed >= 0 for seed in repeat_seeds) and len(repeat_seeds) == len(set(repeat_seeds))
    failed_checks = [name for name, passed in checks.items() if not passed]
    consumable = not failed_checks
    return {"consumable": consumable, "failed_checks": failed_checks}


# TODO 2: Check the checkpoint resume conditions
def check_resume_contract(checkpoint: Dict[str, Any], expected: Dict[str, Any]) -> Dict[str, Any]:
    """Check the training identity, state files, and resume step."""
    identity_keys = ("model_commit", "data_hash", "config_hash")
    state_complete = all(checkpoint.get(key) is True for key in ("adapter_present", "optimizer_state_present", "scheduler_state_present", "rng_state_present"))
    progress_valid = (type(checkpoint.get("global_step")) is int and type(expected.get("total_steps")) is int
                      and 0 < checkpoint["global_step"] < expected["total_steps"])
    identity_matches = all(isinstance(expected.get(key), str) and bool(expected[key].strip()) and checkpoint.get(key) == expected[key] for key in identity_keys)
    continuation_valid = progress_valid and type(expected.get("first_resumed_step")) is int and expected["first_resumed_step"] == checkpoint["global_step"] + 1
    resumable = identity_matches and state_complete and progress_valid and continuation_valid
    return {"resumable": resumable, "identity_matches": identity_matches, "state_complete": state_complete, "progress_valid": progress_valid, "continuation_valid": continuation_valid}


# TODO 3: Decide whether the SFT artifact can be delivered
def decide_sft_delivery(evidence: Dict[str, Any], gates: Dict[str, float]) -> Dict[str, Any]:
    """Form the delivery decision from resumption, independent evaluation, reload consistency, and artifact hashes."""
    checks = {
        "execution": evidence.get("status") == "ok",
        "resume": type(evidence.get("checkpoint", {}).get("saved_step")) is int and 0 < evidence["checkpoint"]["saved_step"] < evidence["target_step"] and evidence["checkpoint"]["saved_step"] == evidence["checkpoint"].get("resumed_from_step"),
        "completed_budget": type(evidence["final_step"]) is int and type(evidence["target_step"]) is int and evidence["target_step"] > 0 and evidence["final_step"] == evidence["target_step"],
        "finite_metrics": all(finite_number(evidence.get(key)) for key in ("initial_eval_loss", "final_eval_loss", "reload_loss_abs_diff")) and all(finite_number(gates.get(key)) for key in ("maximum_eval_loss_regression", "maximum_reload_loss_abs_diff")),
        "quality": evidence["final_eval_loss"] <= evidence["initial_eval_loss"] + gates["maximum_eval_loss_regression"],
        "reload": evidence["reload_loss_abs_diff"] <= gates["maximum_reload_loss_abs_diff"],
        "update_dynamics": evidence.get("update_dynamics", {}).get("finite_all") is True,
        "artifact": bool(evidence.get("artifact", {}).get("sha256")),
    }
    decision = "accept" if all(checks.values()) else "reject"
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}
```

### Analysis

#### TODO 1: Validate the upstream selection

- **Basis for judgment**: Formal training accepts only one config that has passed selection; repeat records must belong to the same candidate and come from different random seeds.
- **Implementation action**: Verify the ownership of each repeat against the candidate identity, check whether random seeds repeat, then aggregate whether training can start and the specific failed items.
- **Test evidence**: The tests cover insufficient repeats, candidate mixing, and duplicate random seeds, avoiding entering training based only on the `accept` status.

#### TODO 2: Check the resume contract

- **Basis for judgment**: When the model, data, or config changes, the old optimizer state no longer belongs to the current run; the first resumed step must also immediately follow the saved step.
- **Implementation action**: Check the identity, state files, saved progress, and whether the first resumed step is continuous, separately.
- **Test evidence**: Data hash drift, a missing scheduler state, and a misaligned first resumed step all block resumption; the added boundary cases also check a missing identity.

#### TODO 3: Judge delivery

- **Basis for judgment**: Successful execution, completed training budget, no quality degradation, consistent resume position, reload error within tolerance, and an artifact with a hash are all indispensable.
- **Implementation action**: Keep each hard gate and failed field, without using a composite score.
- **Test evidence**: The tests cover normal delivery, reload deviation, and missing artifacts.
## Step 5: Real SFT training delivery

The CPU problem area verifies the selection, resume, and delivery conditions; the GPU experiment reads the LoRA selection manifest from section 63 and executes the full training sequence: "train to the midpoint → save the resume state → rebuild the model, optimizer, and scheduler → continue training → save and reload the adapter."

| Comparison layer | Input | Main evidence | Output and evidence boundary |
|:---|:---|:---|:---|
| CPU delivery state machine | Manually constructed selection, checkpoint, and evaluation summaries | Selection consistency, resume continuity, adoption status | Confirms only the delivery logic; does not prove that real training completed |
| Real SFT delivery | Accepted data and LoRA selection manifest | Interruption recovery, update dynamics, relative evaluation, reload consistency, and artifact hashes | Outputs the SFT baseline manifest; does not prove preference, safety, or general-capability retention |
### 5.1 Run intent and configuration

Prepare the `PT-SFT-CUDA` environment according to the [post-training optimization Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart). The fixed experiment uses Qwen2.5-0.5B, length 256, and LoRA; the historical run allocated about 1.77 GiB at peak. First use `prepare` to check the inputs, then run `measure` with a unique label; after collection completes, switch to `close`, re-read the record, and register it. Neither the preparation nor the registration stage needs to load the model or occupy a GPU.


```python
RUN_LABEL = "replace_with_unique_label"  # Set a unique label before measuring or registering.
RUN_STAGE = "prepare"  # prepare: read-only preparation; measure: GPU training; close: read and register.

```

### 5.2 Preflight the environment and selection manifest

Load the [fixed delivery contract](../../benchmarks/contracts/sft_delivery_v4.json) from the registry, and check the SHA256 of the section-63 selection manifest and its scan and the section-64 data manifest. The current contract fixes the historical v2 selection config, and delivery training restarts from the base model; the new recovery measurement version is v4. Historical absolute references are located according to the repository-relative paths in the contract. Only the measurement stage checks the GPU and training dependencies.


```python
import hashlib
import importlib
import json
import re
from pathlib import Path
from tools.project_runtime import bootstrap_project_root
import tools.post_training_project_runtime as project_runtime

project_runtime = importlib.reload(project_runtime)
PROJECT_ROOT = bootstrap_project_root()
if RUN_STAGE not in {"prepare", "measure", "close"}:
    raise ValueError("阶段必须为prepare、measure或close")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", RUN_LABEL):
    raise ValueError("运行标签只允许字母、数字、下划线和连字符")
if RUN_STAGE != "prepare" and RUN_LABEL == "replace_with_unique_label":
    raise ValueError("测量或登记前请设置唯一标签")
registry = json.loads((PROJECT_ROOT / "benchmarks/project_registry/part02.json").read_text(encoding="utf-8"))
entry = next(item for item in registry["projects"] if item["semantic_id"] == "PT-SFT-DELIVERY")
CONTRACT = json.loads((PROJECT_ROOT / entry["default_experiment_contract"]).read_text(encoding="utf-8"))
selection_manifest, selection_scan, data_manifest = project_runtime.read_sft_delivery_inputs(PROJECT_ROOT, CONTRACT)
RESULTS_DIR = PROJECT_ROOT / "benchmarks/results/62_sft_delivery"
EVIDENCE_PATH = RESULTS_DIR / f"sft_delivery_evidence_{RUN_LABEL}.json"
REPORT_PATH = RESULTS_DIR / f"sft_delivery_report_{RUN_LABEL}.json"
MANIFEST_PATH = RESULTS_DIR / f"sft_delivery_manifest_{RUN_LABEL}.json"
RECEIPT_PATH = RESULTS_DIR / f"sft_delivery_registration_{RUN_LABEL}.json"
CHECKPOINT_DIR = RESULTS_DIR / f"checkpoint_{RUN_LABEL}"
ARTIFACT_DIR = RESULTS_DIR / f"adapter_{RUN_LABEL}"
if RUN_STAGE == "measure":
    if any(path.exists() for path in (EVIDENCE_PATH, REPORT_PATH, MANIFEST_PATH, RECEIPT_PATH, CHECKPOINT_DIR, ARTIFACT_DIR)):
        raise FileExistsError("同名记录或训练目录已存在；完成采集后使用close，重新训练需新标签")
    import torch
    from tools.project_runtime import environment_preflight
    preflight = environment_preflight(
        torch, required_packages=("transformers", "peft", "datasets", "huggingface_hub"),
        require_gpu=True, environment_profile=CONTRACT["environment_profile"],
    )
    if not preflight["ready"]:
        raise RuntimeError(preflight["reasons"])
if RUN_STAGE == "close" and not EVIDENCE_PATH.is_file():
    raise FileNotFoundError(f"缺少原始训练记录：{EVIDENCE_PATH}")
print({"stage": RUN_STAGE, "profile": CONTRACT["environment_profile"],
       "selection_label": selection_manifest["run_label"], "evidence_path": str(EVIDENCE_PATH)})

```

### 5.3 Fixed resume and delivery gates

Training samples records one by one in list order; the effective batch is a single-GPU micro-batch of 1 with accumulation of 1. The checkpoint records the model commit, the sample-order digest after actual tokenization, the LoRA config, and the position of the next sample, and verifies file hashes before rebuild. The resume scope is rebuilding the model, optimizer, and scheduler in the same process; the saved state includes the Torch CPU/single-GPU CUDA RNG and the constant learning-rate scheduler.

Evaluation first computes the average token loss over each sample's answer portion (including the retained EOS, excluding the prompt and padding), then averages the samples with equal weight. The gradient norm covers all gradients; the parameter-delta probe uses the first 4096 elements of the first trainable tensor; the finiteness check covers all trainable parameters after each update.

| Check | Fixed condition | Failure result |
|:---|:---|:---|
| Checkpoint identity | Model, data order, config, and next-sample position match | Resumption forbidden |
| Resumable state | Adapter, optimizer, scheduler, RNG, and progress files are complete and hashes match | Resumption forbidden |
| Training progress | Continue from the checkpoint to the full budget with a complete total update count | `reject` |
| Update process | Loss, gradient norm, parameter delta, and post-update parameters are finite | `reject` |
| Independent evaluation | Meets the absolute loss gate and does not degrade relative to the initial evaluation | `reject` |
| Reload consistency | The loss difference before and after saving does not exceed the tolerance | `reject` |
| Local artifacts | Checkpoint, adapter, and directory hashes match | `reject` |


```python
MODEL_ID = CONTRACT["model"]["id"]
MODEL_COMMIT = CONTRACT["model"]["resolved_commit"]
WORKLOAD = CONTRACT["workload"]
GATES = CONTRACT["gates"]
CONTRACT_SHA256 = hashlib.sha256(project_runtime.json_record_bytes(CONTRACT)).hexdigest()
if not 0 < WORKLOAD["checkpoint_step"] < WORKLOAD["total_steps"]:
    raise ValueError("检查点必须位于完整训练预算中间")
print({"model": CONTRACT["model"], "selected_config": selection_manifest["selected_config"],
       "workload": WORKLOAD, "gates": GATES, "recovery_scope": CONTRACT["recovery_scope"]})

```

### 5.4 Run resumable training and save the raw record

`measure` loads the fixed data split, first confirms that the actual sample members match the audit snapshot, then completes training, saving, rebuild, continued training, and reload evaluation. After the raw record is saved, move to the read stage; the report and baseline manifest are generated by `close`. If training is interrupted before a complete raw record is formed, preserve the scene, and use a new label for re-measurement.


```python
if RUN_STAGE == "measure":
    from datasets import load_dataset
    from transformers import AutoTokenizer

    selection_manifest, selection_scan, data_manifest = project_runtime.read_sft_delivery_inputs(PROJECT_ROOT, CONTRACT)
    model_commit = MODEL_COMMIT
    dataset_info = data_manifest["dataset"]
    source_count = data_manifest["workload"]["sample_count"]
    dataset = load_dataset(dataset_info["id"], split=f"train[:{source_count}]", revision=dataset_info["resolved_commit"])
    snapshot = data_manifest["snapshot"]
    train_records = [dict(dataset[index]) for index in snapshot["train_record_indices"][:WORKLOAD["train_examples"]]]
    evaluation_records = [dict(dataset[index]) for index in snapshot["evaluation_record_indices"][:WORKLOAD["evaluation_examples"]]]
    if len(train_records) != WORKLOAD["train_examples"] or len(evaluation_records) != WORKLOAD["evaluation_examples"]:
        raise RuntimeError("64 节准入快照不足以满足固定训练/评测工作负载")
    for split, records in (("train", train_records), ("evaluation", evaluation_records)):
        sample_ids = [project_runtime.stable_text_hash((row["instruction"], row.get("input", ""), row["output"])) for row in records]
        if sample_ids != snapshot[f"{split}_sample_ids"][:len(records)]:
            raise RuntimeError(f"{split} 实际样本与数据审计快照不一致")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_commit)
    run_evidence = project_runtime.run_lora_delivery(
        model_id=MODEL_ID, revision=model_commit, tokenizer=tokenizer,
        train_records=train_records, evaluation_records=evaluation_records,
        lora_config=selection_manifest["selected_config"], max_length=WORKLOAD["max_length"],
        total_steps=WORKLOAD["total_steps"], checkpoint_step=WORKLOAD["checkpoint_step"],
        learning_rate=WORKLOAD["learning_rate"], seed=WORKLOAD["seed"], dtype_name=WORKLOAD["dtype"],
        checkpoint_directory=CHECKPOINT_DIR, artifact_directory=ARTIFACT_DIR,
    )
    record = {
        **{key: CONTRACT[key] for key in ("schema_version", "semantic_id", "measurement_version",
            "environment_profile", "evaluation_reduction", "sequence_protocol", "model", "workload", "gates")},
        "run_mode": "real_gpu", "run_label": RUN_LABEL, "contract_sha256": CONTRACT_SHA256,
        "selection_manifest": CONTRACT["selection_manifest"],
        "selection_manifest_sha256": CONTRACT["selection_manifest_sha256"],
        "data": {"manifest": CONTRACT["upstream_manifest"], "sample_ids_hash": data_manifest["audit"]["sample_ids_hash"]},
        "selected_config": selection_manifest["selected_config"], "evidence": run_evidence,
    }
    project_runtime.publish_json_record(EVIDENCE_PATH, record)
    print({"evidence_path": str(EVIDENCE_PATH), "artifact": run_evidence["artifact"]})
else:
    print({"stage": RUN_STAGE, "training": "skipped"})

```

### 5.5 Read the results and check resume, quality, and reload

Re-read the raw record from disk, check the label, contract digest, model, workload, upstream sources, and local checkpoint and adapter files, then compute the delivery decision according to the following rules. The read process does not train and does not rewrite the raw record.


```python
def decide_sft_delivery_for_run(evidence, gates, target_steps):
    """Form the delivery decision from resumption, evaluation, reload, and artifact hashes."""
    from math import isfinite
    def finite_metric(value):
        """Reject bool, non-finite and negative metrics."""
        return type(value) in (int, float) and isfinite(value) and value >= 0
    checkpoint = evidence.get('checkpoint', {})
    checks = {
        "finite_metrics": all(finite_metric(evidence.get(key)) for key in ("initial_eval_loss", "final_eval_loss", "reload_loss_abs_diff")) and all(finite_metric(gates.get(key)) for key in ("maximum_eval_loss", "maximum_eval_loss_regression", "maximum_reload_loss_abs_diff")),
        "recovery_protocol": evidence.get("measurement_version") == "sft-delivery-recovery/v4",
        "recovery_checks": all(checkpoint.get(key) is True for key in ("identity_verified", "files_sha256_verified", "sample_cursor_verified")),
        "target_budget": type(target_steps) is int and target_steps > 0 and type(checkpoint.get('completed_step')) is int and checkpoint['completed_step'] == target_steps,
        "valid_resume_step": type(checkpoint.get('saved_step')) is int and type(target_steps) is int and 0 < checkpoint['saved_step'] < target_steps,

        "execution": evidence.get("status") == "ok",
        "resume": evidence.get("checkpoint", {}).get("saved_step") == evidence.get("checkpoint", {}).get("resumed_from_step"),
        "completed_budget": type(checkpoint.get("completed_step")) is int and type(checkpoint.get("resumed_from_step")) is int and checkpoint["completed_step"] > checkpoint["resumed_from_step"] and evidence.get("checkpoint", {}).get("training_update_count") == evidence.get("checkpoint", {}).get("completed_step"),
        "recovery_state": all(evidence.get("checkpoint", {}).get(key) is True for key in ("optimizer_state_present", "scheduler_state_present", "rng_state_present")),
        "quality_absolute": evidence["final_eval_loss"] <= gates["maximum_eval_loss"],
        "quality_relative": evidence["final_eval_loss"] - evidence["initial_eval_loss"] <= gates["maximum_eval_loss_regression"],
        "reload": evidence["reload_loss_abs_diff"] <= gates["maximum_reload_loss_abs_diff"],
        "update_dynamics": evidence.get("update_dynamics", {}).get("finite_all") is True,
        "artifact": bool(evidence.get("artifact", {}).get("sha256")),
    }
    decision = "accept" if all(checks.values()) else "reject"
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}

if RUN_STAGE in {"measure", "close"}:
    record, decision = project_runtime.read_sft_delivery(PROJECT_ROOT, EVIDENCE_PATH, CONTRACT, RUN_LABEL, decide_sft_delivery_for_run)
    print({"decision": decision, "final_eval_loss": record["evidence"]["final_eval_loss"],
           "reload_loss_abs_diff": record["evidence"]["reload_loss_abs_diff"],
           "recovery_scope": record["evidence"]["checkpoint"]["recovery_scope"]})
else:
    print({"stage": RUN_STAGE, "evidence_read": "skipped"})

```

### 5.6 Form the SFT baseline artifact manifest

`close` re-checks the record from 5.5 and generates the report and a registration receipt containing the source files, checkpoint, and adapter hashes; only when all gates pass does it generate the baseline manifest loaded by sections 84/85. The same label with identical content can be registered repeatedly, and a missing report or manifest can be filled in; when different content already exists, it stops.

| Decision item | Measured evidence | Result | Follow-up action |
|:---|:---|:---|:---|
| Resume continuity | Adapter, optimizer, scheduler, RNG state, and training steps are continuous | The new run reads the 5.5 results | Reject delivery if any is missing |
| Update process | `finite_all`, gradient norm, parameter delta, and learning-rate summary | The new run reads the 5.5 results | If non-finite, locate the cause first and do not generate the baseline |
| Quality and reload | Independent evaluation change and reload difference | The new run reads the 5.5 results | Must pass before freezing the SFT baseline |
| Project decision | All hard gates | The new run reads the 5.5 results | Hand over to 84 / 85 only after `accept` |

`sft_delivery_v2_1` keeps the resume, quality, and reload results of the old delivery chain. The new v4 record verifies the checkpoint files, model commit, sample order after actual tokenization, training config, and next-sample position before rebuild, and checks whether all trainable parameters after each update are finite; historical records lack these fields, so they are interpreted under the historical protocol. The current resume still rebuilds the model, optimizer, and scheduler in the same process, and v4 still awaits verification by a real GPU run.

**Current registration result**

| Field | Registered content |
| --- | --- |
| Project and label | Section 62 SFT delivery; `sft_delivery_v2_1` |
| Run conditions | Qwen2.5-0.5B (Base, per the evidence model.id); interrupted-resume training and independent reload check |
| Raw evidence | Training, resume, and evaluation records are stored in the formal evidence |
| Formal evidence | [SFT evidence](../../benchmarks/results/62_sft_delivery/sft_delivery_evidence_sft_delivery_v2_1.json) |
| Manifest and handoff | [Delivery manifest](../../benchmarks/results/62_sft_delivery/sft_delivery_manifest_sft_delivery_v2_1.json); the local adapter and checkpoint are recorded by the manifest |
| Conclusion | Reusable under the old contract; the current contract still needs a new label to re-measure the scheduler, RNG, and update dynamics |


```python
if RUN_STAGE == "close":
    registration = project_runtime.close_sft_delivery(
        PROJECT_ROOT, EVIDENCE_PATH, REPORT_PATH, MANIFEST_PATH, RECEIPT_PATH,
        CONTRACT, RUN_LABEL, decide_sft_delivery_for_run,
    )
    print(registration)
else:
    print({"stage": RUN_STAGE, "registration": "skipped"})

```

## Related Reading

- [Transformers PEFT integration documentation](https://huggingface.co/docs/transformers/peft)
- [Hugging Face PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)
- [Part 02 · 84 DPO Preference Project](./84_DPO_Preference_Project.md)
- [Part 02 · 85 GRPO Online Reward Optimization Project](./85_GRPO_Groupwise_Alignment_Project.md)