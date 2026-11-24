# 63. LoRA Variants Benchmark | LoRA 变体选型项目

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `supervised fine-tuning`, `LoRA`, `candidate selection` | **Audience:** readers who understand LoRA and need to compare fine-tuning configurations

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/63_LoRA_Variants_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Increasing the LoRA rank adds trainable parameters, but does not guarantee better answers under the current data and training steps. If scaling or target modules are adjusted at the same time, even a lower evaluation loss makes it hard to tell which change had an effect; a very small loss difference may also change with the random seed.

This section compares rank configurations under the same model, data, and update budget. It first checks the quality and resources of each run, then compares loss differences using shared random seeds. If the difference falls within a pre-specified allowed band, the configuration with lower memory and step time is preferred. The data comes from a fixed manifest that has already passed checks, and the selected configuration and adapter are reused by later training projects.

**Keywords:** `LoRA`, `rank and scaling`, `shared random seed`, `paired loss difference`, `resource comparison`

---

<a id="runtime-environment"></a>

## Runtime Environment

- **CPU exercise:** use [BASE-CPU](../guide.md#base-cpu) to run Step 4, the tests, and the reference code.
- **Real candidate comparison:** use the single-GPU environment of [PT-SFT-CUDA](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart); see Step 5 for the model, data, and training budget. The CPU exercise does not load the model or occupy a GPU.

## Prerequisite Reading

First understand the low-rank branch, scaling, and parameter count, then confirm that the data used for comparison has been deduplicated and kept separate from the evaluation task.

- [Part 02 · 14 Low-Rank Adaptation Tutorial](./14_LoRA_Tutorial.md): review the low-rank branch, scaling, and zero initialization.
- [Part 02 · 31 LoRA Variant Scaling and Budget](./31_LoRA_Variants_Theory.md): distinguish comparisons at the same rank from those under the same parameter cap.
- [Part 02 · 64 SFT Data Quality Project](./64_SFT_Data_Quality_Project.md): read the samples that passed checks and the fixed split.

## Step 1: Fix the training conditions and compare different rank configurations

This project fixes the model version, data split, training steps, learning rate, target modules, and random-seed set, and changes only the LoRA rank configuration field. The rank controls the width of the low-rank branch; the standard LoRA increment is also multiplied by the scaling factor $s=\alpha/r$. For example, with $\alpha=16$ fixed, ranks 4, 8, and 16 correspond to factors 4, 2, and 1. This comparison therefore includes both the change in parameter count and the derived scaling change, and answers "which rank configuration suits this training run" rather than measuring the effect of capacity in isolation.

Each configuration is retrained from the same base and yields an independent evaluation loss, memory, and step time; resources are compared only after checks pass. The training budget here is the same sample order, one sample per step, and the same number of updates, so it cannot be used to infer the ranking after longer training.

| Comparison object | Condition in this run | Why it must be recorded |
| --- | --- | --- |
| Rank and scaling | Ranks 4/8/16, scaling hyperparameter fixed at 16 | The actual factor changes with rank and cannot be explained as a parameter increase alone |
| Model and data | Same base commit, training/evaluation members, tokenization, and maximum length | Rules out changes in the input or starting point |
| Training budget | Same learning rate, sample order, and number of updates | Compares results under the same short training budget |
| Adaptation scope | Same target modules and dropout rate | Avoids changing the update location and regularization at the same time |
| Repeated runs | The same set of random seeds for each candidate | Matches two runs by the same seed to compare loss differences |

![LoRA rank configurations and common experiment conditions](../public/02_PyTorch_Algorithms/63_lora_variant_experiment_flow.svg)

## Step 2: How to compare evaluation loss, memory, and throughput

This project's evaluation first averages the loss over each sample's valid supervised tokens, then averages over all evaluation samples. Let the total loss of sample $i$ be $S_i$, its number of valid targets be $N_i>0$, and the total number of samples be $M$; then $L_{\mathrm{example}}=\frac1M\sum_i S_i/N_i$. This gives every sample the same weight, unlike the all-token average $\sum_i S_i/\sum_i N_i$ in sections 13/15. For example, if two responses have 2 and 6 targets and average losses of 1 and 3, this project's metric is 2 while the all-token average is 2.5. Candidates must be compared with the same computation method and the same batch of evaluation samples.

Loss and memory are upper bounds while throughput is a lower bound, and every item must pass. Supervised-token throughput is computed over the training-update timing window and includes the forward pass, backward pass, and optimizer update; it excludes model loading, evaluation, and adapter saving. Peak allocated memory covers training and the evaluation after training, so it is not a "pure training peak". These metrics are checked for every repeat, and a passing candidate summary does not justify skipping the raw runs.

| Check object | Pass condition | When it fails |
| --- | --- | --- |
| Fixed conditions | The declared common conditions are identical with no undeclared configuration changes | Fix the comparison conditions and rerun |
| Run status | All required runs succeed and metrics are finite and non-negative | Keep the failure record, repair or re-measure |
| Independent evaluation loss | Every repeat is within the upper bound | Exclude the candidate |
| Peak allocated memory | Every repeat is within the budget | Exclude the candidate |
| Supervised-token throughput | Every repeat is at or above the lower bound | Exclude the candidate |
| Metric margin | Record separately how much room remains to each gate | Adjust the configuration by failure cause; do not combine into a weighted total score |

## Step 3: Compare loss differences by shared seed, then choose the low-cost configuration

Pairing matches two runs under the same random seed. Each candidate needs the same seed set, seeds must not repeat, and the run count must reach the lower bound; fill in a missing run first. Then check the difference between the maximum and minimum loss of the same candidate, so that highly volatile results are not used to compare small differences.

First find the candidate with the lowest median repeated loss as the reference, then subtract seed by seed and take the median of the differences. Candidates whose absolute value does not exceed the preset allowed deviation enter the resource comparison; "quality equivalence" here means meeting this numeric rule, not a statistical test or identical quality on all tasks. Among these candidates, compare the median peak memory of the repeated runs, then the median step time, and finally use the name to break ordering differences when the values are exactly the same.

| Judgment | Result used | Next action |
| --- | --- | --- |
| Seeds missing, duplicated, or a run failed | A complete pairing cannot be formed | `tune`: re-measure or repair, do not select yet |
| A single run misses quality or resource gates | The candidate summary and per-run metrics | Exclude the candidate; if all are excluded, `reject` |
| Repeated-loss volatility is too high | Maximum loss minus minimum loss exceeds the upper bound | `tune`: first check the cause of the volatility |
| Paired loss difference is within the allowed range | The absolute median per-seed loss difference is within the threshold | Enter the memory and step-time comparison |
| Configuration selected | After all checks pass, choose the lower-cost one | `accept`: recommend the configuration for the current workload; a real handoff still requires checking the adapter files |

![Paired loss differences and resource selection](../public/02_PyTorch_Algorithms/63_lora_cpu_todo_flow.svg)

## Step 4: Implement candidate checks and paired selection

The problem provides the baseline configuration, candidate summaries, and per-seed quality/resource records. The skeleton provides input validation, changed fields, per-run gates, pairing organization, loss differences, and sorting; you will complete the comparability condition, the gate combination, and the paired loss-difference judgment. The tests cover undeclared configuration changes, invalid values, a summary that passes while a repeated run fails, and a counterexample where "the median of per-seed differences" differs from "the difference of the two medians".

| Task and purpose | Known conditions | Completion criterion | Test verification |
| --- | --- | --- | --- |
| TODO 1: Check whether candidates are truly comparable | Fixed-field changes, candidate-field changes, and undeclared changes | Fixed fields unchanged, exactly one declared field changed, and no other changes | Step-count change, multiple-field change, an unlisted length change, and zero change |
| TODO 2: Check quality and resources item by item | Check results for runs, loss, memory, and throughput | Continue only when all pass | Better quality cannot offset exceeded memory; the threshold equality case and invalid values are checked separately |
| TODO 3: Judge whether the paired loss difference falls within the allowed range | The median per-seed loss difference and the allowed deviation | Judge by absolute deviation, including equality | A paired-median counterexample, values inside and outside the threshold, and input-order changes |


```python
import math
import statistics
from typing import Any, Dict, List

```


```python
def _validate_lora_gates(gates: Dict[str, float]) -> None:
    """Check the direction and finite values of the gates and the minimum number of paired repeats."""
    for key in (
        "maximum_eval_loss", "maximum_peak_allocated_bytes",
        "minimum_tokens_per_second", "maximum_repeat_eval_loss_spread",
        "quality_equivalence_band",
    ):
        value = gates[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key}必须为非负有限数")
    if type(gates["minimum_repeat_count"]) is not int or gates["minimum_repeat_count"] < 2:
        raise ValueError("minimum_repeat_count必须为至少2的整数")


def _validate_lora_measurement(candidate: Dict[str, Any]) -> None:
    """Check the name, run status, and quality and resource values before gate comparison."""
    if not isinstance(candidate["name"], str) or not candidate["name"].strip():
        raise ValueError("候选名称不能为空")
    if not isinstance(candidate["status"], str) or not candidate["status"].strip():
        raise ValueError("运行状态不能为空")
    for key in ("final_eval_loss", "peak_allocated_bytes",
                "supervised_tokens_per_second", "median_step_time_ms"):
        value = candidate[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key}必须为非负有限数")
    if candidate["median_step_time_ms"] == 0:
        raise ValueError("完成一步训练的时间必须大于0")


def check_candidate_comparability(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    fixed_fields: List[str],
    allowed_variant_fields: List[str],
) -> Dict[str, Any]:
    """List changes in fixed conditions, candidate configuration, and undeclared fields."""
    for fields in (fixed_fields, allowed_variant_fields):
        if (not isinstance(fields, list) or not fields
                or any(not isinstance(field, str) or not field for field in fields)
                or len(fields) != len(set(fields))):
            raise ValueError("字段列表必须非空、无重复且使用字段名")
    if set(fixed_fields) & set(allowed_variant_fields):
        raise ValueError("固定字段与候选字段不能重叠")
    tracked = set(fixed_fields) | set(allowed_variant_fields)
    if not tracked <= baseline.keys() or not tracked <= candidate.keys():
        raise ValueError("基线或候选缺少需要比较的字段")
    fixed_mismatches = [field for field in fixed_fields if baseline[field] != candidate[field]]
    changed_variant_fields = [
        field for field in allowed_variant_fields if baseline[field] != candidate[field]
    ]
    missing = object()
    untracked_changes = [
        field for field in sorted((baseline.keys() | candidate.keys()) - tracked - {"name"})
        if baseline.get(field, missing) != candidate.get(field, missing)
    ]
    # TODO 1: Check whether the candidates are truly comparable
    # comparable = ???  # bool; fixed conditions unchanged, exactly one candidate field changed, and no undeclared changes.
    raise NotImplementedError("TODO 1：检查候选是否真正可比")
    return {
        "comparable": comparable,
        "fixed_mismatches": fixed_mismatches,
        "changed_variant_fields": changed_variant_fields,
        "untracked_changes": untracked_changes,
    }


def evaluate_lora_candidate(candidate: Dict[str, Any], gates: Dict[str, float]) -> Dict[str, Any]:
    """Compare loss and the memory upper bound and the throughput lower bound item by item, keeping failures and margins."""
    _validate_lora_gates(gates)
    _validate_lora_measurement(candidate)
    checks = {
        "execution": candidate["status"] == "ok",
        "quality": candidate["final_eval_loss"] <= gates["maximum_eval_loss"],
        "memory": candidate["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"],
        "throughput": candidate["supervised_tokens_per_second"] >= gates["minimum_tokens_per_second"],
    }
    margins = {
        "quality": gates["maximum_eval_loss"] - candidate["final_eval_loss"],
        "memory": gates["maximum_peak_allocated_bytes"] - candidate["peak_allocated_bytes"],
        "throughput": candidate["supervised_tokens_per_second"] - gates["minimum_tokens_per_second"],
    }
    # TODO 2: Check quality and resources item by item
    # eligible = ???  # bool; whether the execution, loss, memory, and throughput checks pass at the same time.
    raise NotImplementedError("TODO 2：逐项检查质量与资源")
    return {
        "name": candidate["name"], "eligible": eligible,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "margins": margins,
    }


def select_lora_candidate(
    candidates: List[Dict[str, Any]],
    repeat_results: List[Dict[str, Any]],
    gates: Dict[str, float],
) -> Dict[str, Any]:
    """Check per-seed losses and resources, then compare loss differences and repeat volatility."""
    _validate_lora_gates(gates)
    if not candidates:
        raise ValueError("候选列表不能为空")
    evaluations = [evaluate_lora_candidate(candidate, gates) for candidate in candidates]
    names = [candidate["name"] for candidate in candidates]
    if len(names) != len(set(names)):
        raise ValueError("候选名称不能重复")
    if any(record["name"] not in names for record in repeat_results):
        raise ValueError("重复运行包含未声明的候选")
    if any(type(record["seed"]) is not int or record["seed"] < 0 for record in repeat_results):
        raise ValueError("随机种子必须为非负整数")
    eligible_names = {item["name"] for item in evaluations if item["eligible"]}
    eligible = [candidate for candidate in candidates if candidate["name"] in eligible_names]
    if not eligible:
        return {"decision": "reject", "selected": None, "evaluations": evaluations,
                "failed_checks": ["no_eligible_candidate"]}

    relevant_repeats = [item for item in repeat_results if item["name"] in eligible_names]
    if any(item["status"] != "ok" for item in relevant_repeats):
        return {"decision": "tune", "selected": None, "evaluations": evaluations,
                "failed_checks": ["repeat_execution_failure"]}
    records_by_candidate = {}
    for candidate in eligible:
        records = [item for item in relevant_repeats if item["name"] == candidate["name"]]
        seeds = [item["seed"] for item in records]
        if len(seeds) != len(set(seeds)):
            return {"decision": "tune", "selected": None, "evaluations": evaluations,
                    "failed_checks": ["duplicate_repeat_seed"]}
        if len(seeds) < gates["minimum_repeat_count"]:
            return {"decision": "tune", "selected": None, "evaluations": evaluations,
                    "failed_checks": ["paired_repeat_incomplete"]}
        records_by_candidate[candidate["name"]] = records

    seed_sets = [{record["seed"] for record in records} for records in records_by_candidate.values()]
    if any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
        return {"decision": "tune", "selected": None, "evaluations": evaluations,
                "failed_checks": ["paired_repeat_incomplete"]}
    shared_seeds = sorted(seed_sets[0])
    summaries = []
    losses_by_candidate = {}
    for candidate in eligible:
        records = records_by_candidate[candidate["name"]]
        repeated_checks = [evaluate_lora_candidate(record, gates) for record in records]
        failed = sorted({name for check in repeated_checks for name in check["failed_checks"]})
        if failed:
            evaluation = next(item for item in evaluations if item["name"] == candidate["name"])
            evaluation["eligible"] = False
            evaluation["failed_checks"].extend(f"repeat_{name}" for name in failed)
            continue
        losses_by_candidate[candidate["name"]] = {item["seed"]: item["final_eval_loss"] for item in records}
        losses = list(losses_by_candidate[candidate["name"]].values())
        summaries.append({
            **candidate,
            "repeat_median_loss": statistics.median(losses),
            "repeat_spread": max(losses) - min(losses),
            "peak_allocated_bytes": statistics.median(item["peak_allocated_bytes"] for item in records),
            "median_step_time_ms": statistics.median(item["median_step_time_ms"] for item in records),
        })
    if not summaries:
        return {"decision": "reject", "selected": None, "evaluations": evaluations,
                "failed_checks": ["no_eligible_candidate"]}
    if any(item["repeat_spread"] > gates["maximum_repeat_eval_loss_spread"] for item in summaries):
        return {"decision": "tune", "selected": None, "evaluations": evaluations,
                "failed_checks": ["repeat_instability"]}

    best = min(summaries, key=lambda item: (item["repeat_median_loss"], item["name"]))
    best_losses = losses_by_candidate[best["name"]]
    equivalent = []
    for item in summaries:
        deltas = [losses_by_candidate[item["name"]][seed] - best_losses[seed] for seed in shared_seeds]
        item["paired_delta_median"] = statistics.median(deltas)
        # TODO 3: Judge whether the paired loss difference falls within the allowed range
        # quality_equivalent = ???  # bool; whether the median per-seed loss difference lies within the allowed deviation, with equality included.
        raise NotImplementedError("TODO 3：判断配对损失差是否落入允许范围")
        if quality_equivalent:
            equivalent.append(item)
    selected = min(equivalent, key=lambda item: (
        item["peak_allocated_bytes"], item["median_step_time_ms"], item["name"],
    ))
    return {"decision": "accept", "selected": selected, "evaluations": evaluations,
            "repeat_summaries": summaries, "shared_seeds": shared_seeds, "failed_checks": []}

```

## Test

Run the problem area first, then execute these cases; check the fixed conditions, per-run gates, and the loss-difference computation, without requiring any rank to necessarily win in real training.


```python
def _lora_selection_fixture():
    """Build a shared example of candidates, gates, and paired repeats."""
    baseline = {
        "model_commit": "m1", "data_commit": "d1", "steps": 12, "seed": 42,
        "rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"],
    }
    gates = {
        "maximum_eval_loss": 1.30,
        "maximum_peak_allocated_bytes": 3_000,
        "minimum_tokens_per_second": 100.0,
        "minimum_repeat_count": 2,
        "maximum_repeat_eval_loss_spread": 0.02,
        "quality_equivalence_band": 0.03,
    }
    candidates = [
        {"name": "rank4", "status": "ok", "final_eval_loss": 1.24, "peak_allocated_bytes": 2_000, "supervised_tokens_per_second": 130.0, "median_step_time_ms": 50.0},
        {"name": "rank8", "status": "ok", "final_eval_loss": 1.18, "peak_allocated_bytes": 2_500, "supervised_tokens_per_second": 120.0, "median_step_time_ms": 55.0},
        {"name": "rank16", "status": "ok", "final_eval_loss": 1.10, "peak_allocated_bytes": 3_500, "supervised_tokens_per_second": 110.0, "median_step_time_ms": 60.0},
    ]
    repeats = [
        {"name": "rank4", "seed": 11, "status": "ok", "final_eval_loss": 1.20},
        {"name": "rank4", "seed": 29, "status": "ok", "final_eval_loss": 1.21},
        {"name": "rank8", "seed": 11, "status": "ok", "final_eval_loss": 1.18},
        {"name": "rank8", "seed": 29, "status": "ok", "final_eval_loss": 1.19},
    ]
    by_name = {candidate["name"]: candidate for candidate in candidates}
    repeats = [{**by_name[item["name"]], **item} for item in repeats]
    return baseline, gates, candidates, repeats


def test_candidate_comparability():
    """Verify that a single-variable change passes and fixed-budget drift is rejected."""
    baseline, _, _, _ = _lora_selection_fixture()
    rank16 = {**baseline, "rank": 16}
    report = check_candidate_comparability(
        baseline, rank16,
        fixed_fields=["model_commit", "data_commit", "steps", "seed"],
        allowed_variant_fields=["rank", "alpha", "dropout", "target_modules"],
    )
    assert report["comparable"] and report["changed_variant_fields"] == ["rank"]
    assert not check_candidate_comparability(
        baseline, {**rank16, "steps": 20},
        ["model_commit", "data_commit", "steps", "seed"],
        ["rank", "alpha", "dropout", "target_modules"],
    )["comparable"]
    assert not check_candidate_comparability(
        baseline, {**baseline, "rank": 16, "alpha": 32},
        ["model_commit", "data_commit", "steps", "seed"],
        ["rank", "alpha", "dropout", "target_modules"],
    )["comparable"]



def test_candidate_hard_gates():
    """Verify that a resource failure cannot be offset by a better quality value."""
    _, gates, candidates, _ = _lora_selection_fixture()
    assert evaluate_lora_candidate(candidates[2], gates)["failed_checks"] == ["memory"]
    boundary = {**candidates[0], "final_eval_loss": gates["maximum_eval_loss"],
                "peak_allocated_bytes": gates["maximum_peak_allocated_bytes"],
                "supervised_tokens_per_second": gates["minimum_tokens_per_second"]}
    checked = evaluate_lora_candidate(boundary, gates)
    assert checked["eligible"] and all(value == 0 for value in checked["margins"].values())
    assert not evaluate_lora_candidate({**boundary, "status": "failed"}, gates)["eligible"]


def test_quality_equivalent_selection():
    """Verify shared-seed pairing, failure handling, and resource selection within the quality-equivalence band."""
    _, gates, candidates, repeats = _lora_selection_fixture()
    selection = select_lora_candidate(candidates, repeats, gates)
    assert selection["decision"] == "accept"
    assert selection["selected"]["name"] == "rank4"
    assert selection["shared_seeds"] == [11, 29]
    assert select_lora_candidate([{**candidates[0], "status": "failed"}], [], gates)["decision"] == "reject"
    missing_pair = [item for item in repeats if not (item["name"] == "rank8" and item["seed"] == 29)]
    assert select_lora_candidate(candidates, missing_pair, gates)["failed_checks"] == ["paired_repeat_incomplete"]
    failed_repeat = [{**item, "status": "failed"} if item["name"] == "rank8" and item["seed"] == 29 else item for item in repeats]
    assert select_lora_candidate(candidates, failed_repeat, gates)["failed_checks"] == ["repeat_execution_failure"]
    unstable = [
        {**repeats[0], "final_eval_loss": 1.10}, {**repeats[1], "final_eval_loss": 1.20},
        {**repeats[2], "final_eval_loss": 1.08}, {**repeats[3], "final_eval_loss": 1.18},
    ]
    assert select_lora_candidate(candidates, unstable, gates)["failed_checks"] == ["repeat_instability"]



def test_undeclared_changes_and_input_validation():
    """Check configuration changes not listed in the comparison table, duplicate names, and invalid gates."""
    baseline, gates, candidates, repeats = _lora_selection_fixture()
    fixed = ["model_commit", "data_commit", "steps", "seed"]
    variants = ["rank", "alpha", "dropout", "target_modules"]
    report = check_candidate_comparability(
        {**baseline, "max_length": 256}, {**baseline, "rank": 16, "max_length": 512},
        fixed, variants,
    )
    assert not report["comparable"] and report["untracked_changes"] == ["max_length"]
    assert not check_candidate_comparability(baseline, baseline, fixed, variants)["comparable"]
    invalid_calls = [
        lambda: check_candidate_comparability(baseline, baseline, fixed + ["steps"], variants),
        lambda: check_candidate_comparability(baseline, baseline, fixed, ["rank", "steps"]),
        lambda: select_lora_candidate(candidates + [candidates[0]], repeats, gates),
        lambda: select_lora_candidate(candidates, repeats + [{**repeats[0], "name": "unknown"}], gates),
        lambda: select_lora_candidate(candidates, [{**repeats[0], "seed": True}] + repeats[1:], gates),
    ]
    for field in ("final_eval_loss", "peak_allocated_bytes", "supervised_tokens_per_second", "median_step_time_ms"):
        for value in (float("nan"), float("inf"), -1):
            invalid_calls.append(lambda field=field, value=value: evaluate_lora_candidate(
                {**candidates[0], field: value}, gates,
            ))
    invalid_calls.extend([
        lambda: evaluate_lora_candidate(candidates[0], {**gates, "minimum_repeat_count": 1.5}),
        lambda: evaluate_lora_candidate(candidates[0], {**gates, "quality_equivalence_band": float("nan")}),
        lambda: select_lora_candidate(candidates, [{**repeats[0], "final_eval_loss": float("nan")}] + repeats[1:], gates),
    ])
    for call in invalid_calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("非法事实或配置不能进入排名")


def test_repeated_measurements_cannot_bypass_gates():
    """When the candidate summary passes, every repeat run must still pass the loss, memory, and throughput gates."""
    _, gates, candidates, repeats = _lora_selection_fixture()
    for field, value, failed_check in (
        ("final_eval_loss", 2.0, "repeat_quality"),
        ("peak_allocated_bytes", 4_000, "repeat_memory"),
        ("supervised_tokens_per_second", 1.0, "repeat_throughput"),
    ):
        changed = [{**item, field: value} if item["name"] == "rank4" else item for item in repeats]
        selection = select_lora_candidate(candidates, changed, gates)
        assert selection["selected"]["name"] == "rank8"
        evaluation = next(item for item in selection["evaluations"] if item["name"] == "rank4")
        assert failed_check in evaluation["failed_checks"]
    resource_changed = [
        {**item, "peak_allocated_bytes": 2_800} if item["name"] == "rank4" else item
        for item in repeats
    ]
    assert select_lora_candidate(candidates, resource_changed, gates)["selected"]["name"] == "rank8"
    duplicate = repeats + [repeats[0]]
    assert select_lora_candidate(candidates, duplicate, gates)["failed_checks"] == ["duplicate_repeat_seed"]
    wrong_seeds = [
        {**item, "seed": 30} if item["name"] == "rank8" and item["seed"] == 29 else item
        for item in repeats
    ]
    assert select_lora_candidate(candidates, wrong_seeds, gates)["failed_checks"] == ["paired_repeat_incomplete"]


def test_paired_differences_and_inclusive_band():
    """Use a nonlinear-median counterexample to distinguish the per-seed difference from the difference of two independent medians."""
    _, gates, candidates, repeats = _lora_selection_fixture()
    gates = {**gates, "minimum_repeat_count": 3, "maximum_repeat_eval_loss_spread": 3.0,
             "maximum_eval_loss": 3.0, "quality_equivalence_band": 0.0}
    base = {item["name"]: item for item in candidates}
    rows = []
    for name, losses, memory in (("rank4", [0.0, 0.0, 2.0], 2_500),
                                ("rank8", [0.0, 1.0, 1.0], 2_000)):
        rows.extend({**base[name], "seed": seed, "final_eval_loss": loss,
                     "peak_allocated_bytes": memory} for seed, loss in enumerate(losses))
    selection = select_lora_candidate(candidates, rows, gates)
    assert selection["selected"]["name"] == "rank8"
    assert selection["selected"]["paired_delta_median"] == 0.0
    assert statistics.median([0, 1, 1]) - statistics.median([0, 0, 2]) == 1
    asymmetric = []
    for name, losses, memory in (("rank4", [1.0, 1.0, 11.0], 2_500),
                                ("rank8", [0.0, 2.0, 10.0], 2_000)):
        asymmetric.extend({**base[name], "seed": seed, "final_eval_loss": loss,
                           "peak_allocated_bytes": memory} for seed, loss in enumerate(losses))
    absolute_gates = {**gates, "maximum_eval_loss": 12.0,
                      "maximum_repeat_eval_loss_spread": 12.0}
    assert select_lora_candidate(candidates, asymmetric, absolute_gates)["selected"]["name"] == "rank4"
    _, gates, candidates, repeats = _lora_selection_fixture()
    boundary = [{**item, "final_eval_loss": 1.25 if item["name"] == "rank4" else 1.125} for item in repeats]
    assert select_lora_candidate(candidates, boundary, {**gates, "quality_equivalence_band": 0.125})["selected"]["name"] == "rank4"
    assert select_lora_candidate(candidates, boundary, {**gates, "quality_equivalence_band": 0.124})["selected"]["name"] == "rank8"
    reversed_selection = select_lora_candidate(list(reversed(candidates)), list(reversed(boundary)),
                                              {**gates, "quality_equivalence_band": 0.125})
    assert reversed_selection["selected"]["name"] == "rank4"

test_candidate_comparability()
test_candidate_hard_gates()
test_quality_equivalent_selection()
test_undeclared_changes_and_input_validation()
test_repeated_measurements_cannot_bypass_gates()
test_paired_differences_and_inclusive_band()
print("LoRA配置比较、逐次门槛与配对选择测试通过。")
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
def _validate_lora_gates(gates: Dict[str, float]) -> None:
    """Check the direction and finite values of the gates and the minimum number of paired repeats."""
    for key in (
        "maximum_eval_loss", "maximum_peak_allocated_bytes",
        "minimum_tokens_per_second", "maximum_repeat_eval_loss_spread",
        "quality_equivalence_band",
    ):
        value = gates[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key}必须为非负有限数")
    if type(gates["minimum_repeat_count"]) is not int or gates["minimum_repeat_count"] < 2:
        raise ValueError("minimum_repeat_count必须为至少2的整数")


def _validate_lora_measurement(candidate: Dict[str, Any]) -> None:
    """Check the name, run status, and quality and resource values before gate comparison."""
    if not isinstance(candidate["name"], str) or not candidate["name"].strip():
        raise ValueError("候选名称不能为空")
    if not isinstance(candidate["status"], str) or not candidate["status"].strip():
        raise ValueError("运行状态不能为空")
    for key in ("final_eval_loss", "peak_allocated_bytes",
                "supervised_tokens_per_second", "median_step_time_ms"):
        value = candidate[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key}必须为非负有限数")
    if candidate["median_step_time_ms"] == 0:
        raise ValueError("完成一步训练的时间必须大于0")


def check_candidate_comparability(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    fixed_fields: List[str],
    allowed_variant_fields: List[str],
) -> Dict[str, Any]:
    """List changes in fixed conditions, candidate configuration, and undeclared fields."""
    for fields in (fixed_fields, allowed_variant_fields):
        if (not isinstance(fields, list) or not fields
                or any(not isinstance(field, str) or not field for field in fields)
                or len(fields) != len(set(fields))):
            raise ValueError("字段列表必须非空、无重复且使用字段名")
    if set(fixed_fields) & set(allowed_variant_fields):
        raise ValueError("固定字段与候选字段不能重叠")
    tracked = set(fixed_fields) | set(allowed_variant_fields)
    if not tracked <= baseline.keys() or not tracked <= candidate.keys():
        raise ValueError("基线或候选缺少需要比较的字段")
    fixed_mismatches = [field for field in fixed_fields if baseline[field] != candidate[field]]
    changed_variant_fields = [
        field for field in allowed_variant_fields if baseline[field] != candidate[field]
    ]
    missing = object()
    untracked_changes = [
        field for field in sorted((baseline.keys() | candidate.keys()) - tracked - {"name"})
        if baseline.get(field, missing) != candidate.get(field, missing)
    ]
    # TODO 1: Check whether the candidates are truly comparable
    comparable = not fixed_mismatches and len(changed_variant_fields) == 1 and not untracked_changes
    return {
        "comparable": comparable,
        "fixed_mismatches": fixed_mismatches,
        "changed_variant_fields": changed_variant_fields,
        "untracked_changes": untracked_changes,
    }


def evaluate_lora_candidate(candidate: Dict[str, Any], gates: Dict[str, float]) -> Dict[str, Any]:
    """Compare loss and the memory upper bound and the throughput lower bound item by item, keeping failures and margins."""
    _validate_lora_gates(gates)
    _validate_lora_measurement(candidate)
    checks = {
        "execution": candidate["status"] == "ok",
        "quality": candidate["final_eval_loss"] <= gates["maximum_eval_loss"],
        "memory": candidate["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"],
        "throughput": candidate["supervised_tokens_per_second"] >= gates["minimum_tokens_per_second"],
    }
    margins = {
        "quality": gates["maximum_eval_loss"] - candidate["final_eval_loss"],
        "memory": gates["maximum_peak_allocated_bytes"] - candidate["peak_allocated_bytes"],
        "throughput": candidate["supervised_tokens_per_second"] - gates["minimum_tokens_per_second"],
    }
    # TODO 2: Check quality and resources item by item
    eligible = all(checks.values())
    return {
        "name": candidate["name"], "eligible": eligible,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "margins": margins,
    }


def select_lora_candidate(
    candidates: List[Dict[str, Any]],
    repeat_results: List[Dict[str, Any]],
    gates: Dict[str, float],
) -> Dict[str, Any]:
    """Check per-seed losses and resources, then compare loss differences and repeat volatility."""
    _validate_lora_gates(gates)
    if not candidates:
        raise ValueError("候选列表不能为空")
    evaluations = [evaluate_lora_candidate(candidate, gates) for candidate in candidates]
    names = [candidate["name"] for candidate in candidates]
    if len(names) != len(set(names)):
        raise ValueError("候选名称不能重复")
    if any(record["name"] not in names for record in repeat_results):
        raise ValueError("重复运行包含未声明的候选")
    if any(type(record["seed"]) is not int or record["seed"] < 0 for record in repeat_results):
        raise ValueError("随机种子必须为非负整数")
    eligible_names = {item["name"] for item in evaluations if item["eligible"]}
    eligible = [candidate for candidate in candidates if candidate["name"] in eligible_names]
    if not eligible:
        return {"decision": "reject", "selected": None, "evaluations": evaluations,
                "failed_checks": ["no_eligible_candidate"]}

    relevant_repeats = [item for item in repeat_results if item["name"] in eligible_names]
    if any(item["status"] != "ok" for item in relevant_repeats):
        return {"decision": "tune", "selected": None, "evaluations": evaluations,
                "failed_checks": ["repeat_execution_failure"]}
    records_by_candidate = {}
    for candidate in eligible:
        records = [item for item in relevant_repeats if item["name"] == candidate["name"]]
        seeds = [item["seed"] for item in records]
        if len(seeds) != len(set(seeds)):
            return {"decision": "tune", "selected": None, "evaluations": evaluations,
                    "failed_checks": ["duplicate_repeat_seed"]}
        if len(seeds) < gates["minimum_repeat_count"]:
            return {"decision": "tune", "selected": None, "evaluations": evaluations,
                    "failed_checks": ["paired_repeat_incomplete"]}
        records_by_candidate[candidate["name"]] = records

    seed_sets = [{record["seed"] for record in records} for records in records_by_candidate.values()]
    if any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
        return {"decision": "tune", "selected": None, "evaluations": evaluations,
                "failed_checks": ["paired_repeat_incomplete"]}
    shared_seeds = sorted(seed_sets[0])
    summaries = []
    losses_by_candidate = {}
    for candidate in eligible:
        records = records_by_candidate[candidate["name"]]
        repeated_checks = [evaluate_lora_candidate(record, gates) for record in records]
        failed = sorted({name for check in repeated_checks for name in check["failed_checks"]})
        if failed:
            evaluation = next(item for item in evaluations if item["name"] == candidate["name"])
            evaluation["eligible"] = False
            evaluation["failed_checks"].extend(f"repeat_{name}" for name in failed)
            continue
        losses_by_candidate[candidate["name"]] = {item["seed"]: item["final_eval_loss"] for item in records}
        losses = list(losses_by_candidate[candidate["name"]].values())
        summaries.append({
            **candidate,
            "repeat_median_loss": statistics.median(losses),
            "repeat_spread": max(losses) - min(losses),
            "peak_allocated_bytes": statistics.median(item["peak_allocated_bytes"] for item in records),
            "median_step_time_ms": statistics.median(item["median_step_time_ms"] for item in records),
        })
    if not summaries:
        return {"decision": "reject", "selected": None, "evaluations": evaluations,
                "failed_checks": ["no_eligible_candidate"]}
    if any(item["repeat_spread"] > gates["maximum_repeat_eval_loss_spread"] for item in summaries):
        return {"decision": "tune", "selected": None, "evaluations": evaluations,
                "failed_checks": ["repeat_instability"]}

    best = min(summaries, key=lambda item: (item["repeat_median_loss"], item["name"]))
    best_losses = losses_by_candidate[best["name"]]
    equivalent = []
    for item in summaries:
        deltas = [losses_by_candidate[item["name"]][seed] - best_losses[seed] for seed in shared_seeds]
        item["paired_delta_median"] = statistics.median(deltas)
        # TODO 3: Judge whether the paired loss difference falls within the allowed range
        quality_equivalent = abs(item["paired_delta_median"]) <= gates["quality_equivalence_band"]
        if quality_equivalent:
            equivalent.append(item)
    selected = min(equivalent, key=lambda item: (
        item["peak_allocated_bytes"], item["median_step_time_ms"], item["name"],
    ))
    return {"decision": "accept", "selected": selected, "evaluations": evaluations,
            "repeat_summaries": summaries, "shared_seeds": shared_seeds, "failed_checks": []}

```

### Analysis

#### TODO 1: Check whether the candidates are truly comparable

- The fixed conditions must be identical, exactly one declared candidate field must change, and other fields not listed in the comparison table must not change silently. The name is only a record identifier and does not count as a training-configuration difference.
- Comparability requires all three conditions at once. While changing the rank, the test also changes the maximum length, which is not in the field table, from 256 to 512, confirming that a change cannot pass merely because the only change inside the table is the rank.

#### TODO 2: Check quality and resources item by item

- Loss and memory must not exceed their upper bounds, throughput must not fall below its lower bound, and the run must succeed; all four must hold at the same time. Invalid facts such as non-finite values and negative numbers are rejected before comparison.
- The candidate with the best quality can still be excluded for exceeding memory. Repeated runs call the same check again: even if the summary qualifies, one run whose loss or resource misses the gate excludes the candidate; sorting uses the median resources of the repeated runs.

#### TODO 3: Judge whether the paired loss difference falls within the allowed range

- Subtract losses under the same seed first, then take the median, and finally compare whether the absolute difference does not exceed the allowed deviation. Taking the median of each candidate and then subtracting is not the same computation.
- In the counterexample the two loss groups are `[0,0,2]` and `[0,1,1]`: the per-seed differences are `[0,1,-1]` with a median of 0, while the difference of the two independent medians is 1. The threshold-equality and input-order tests additionally confirm the boundary and stable selection.

## Step 5: Real LoRA candidate selection

The CPU problem area verifies candidate comparability, the quality-equivalence band, and resource sorting; the real experiment compares three LoRA rank candidates under a fixed model, data, update budget, and shared random seeds.

| Comparison layer | Input | Main evidence | Output and evidence boundary |
|:---|:---|:---|:---|
| CPU selector | Manually constructed candidates and repeat results | Comparability, quality-equivalence interval, resource sorting | Confirms only the selection rules, not real candidates |
| Real candidate matrix | Fixed data, model, and multiple paired random seeds | Evaluation-loss distribution, memory, step time, throughput, and adapters | Outputs the selection manifest; does not extrapolate to other models or tasks |

The valid stages are `prepare → measure → close`. Preparation only checks the contract and the local data manifest; measurement saves the raw matrix and adapters; handoff re-reads the files and generates the report and receipt. After modifying 5.1, run in the six-layer order.

### 5.1 Run intent and configuration

Prepare the `PT-SFT-CUDA` environment according to the [post-training optimization Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart). A 12 GB single GPU uses Qwen2.5-0.5B, length 256, three rank candidates, and the same update budget.

```python
RUN_LABEL = "replace_with_unique_label"  # Unique label for a new run; historical labels are only registered in 5.6.
RUN_STAGE = "prepare"  # prepare only checks, measure collects, close reads and hands off.

```

### 5.2 Environment and input preflight

Preparation and closeout read the fixed contract and the archived data manifest on the CPU; only `measure` checks PT-SFT-CUDA and loads the real model. The upstream manifest binds the SHA256, tokenizer commit, and sample members and does not depend on historical absolute paths.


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
    raise ValueError("采集或交接前请设置唯一标签")
registry = json.loads((PROJECT_ROOT / "benchmarks/project_registry/part02.json").read_text(encoding="utf-8"))
entry = next(item for item in registry["projects"] if item["semantic_id"] == "PT-LORA-VARIANTS")
CONTRACT = json.loads((PROJECT_ROOT / entry["default_experiment_contract"]).read_text(encoding="utf-8"))
upstream = project_runtime.read_lora_data_manifest(PROJECT_ROOT, CONTRACT)
RESULTS_DIR = PROJECT_ROOT / "benchmarks/results/63_lora_variants"
SWEEP_PATH = RESULTS_DIR / f"lora_variant_sweep_{RUN_LABEL}.json"
REPORT_PATH = RESULTS_DIR / f"lora_variant_report_{RUN_LABEL}.json"
DELIVERY_PATH = RESULTS_DIR / f"lora_variant_delivery_{RUN_LABEL}.json"
RECEIPT_PATH = RESULTS_DIR / f"lora_variant_registration_{RUN_LABEL}.json"
ADAPTERS_DIR = RESULTS_DIR / f"adapters_{RUN_LABEL}"
if RUN_STAGE == "measure":
    if any(path.exists() for path in (SWEEP_PATH, REPORT_PATH, DELIVERY_PATH, RECEIPT_PATH, ADAPTERS_DIR)):
        raise FileExistsError("同名证据或适配器已存在；完成采集后使用close，重新采集需新标签")
    import torch
    from tools.project_runtime import environment_preflight
    preflight = environment_preflight(
        torch, required_packages=("transformers", "peft", "datasets", "huggingface_hub"),
        require_gpu=True, environment_profile=CONTRACT["environment_profile"],
    )
    if not preflight["ready"]:
        raise RuntimeError(preflight["reasons"])
if RUN_STAGE == "close" and not SWEEP_PATH.is_file():
    raise FileNotFoundError(f"缺少原始扫描证据：{SWEEP_PATH}")
print({"stage": RUN_STAGE, "profile": CONTRACT["environment_profile"],
       "upstream_label": upstream["run_label"], "sweep_path": str(SWEEP_PATH)})

```

### 5.3 Fixed candidates and gates

| Item | Fixed condition |
|:---|:---|
| Upstream data | The `accept` data admission manifest from section 64 and its dataset commit hash |
| Candidate variable | Only the rank (`rank`) changes and the other LoRA fields are fixed; the actual factor changes with rank as `alpha/r` |
| Comparison budget | The same samples, update steps, learning rate, length, and paired random-seed set |
| Hard gates | Every execution succeeds and the evaluation loss, peak memory, and supervised-token throughput pass |
| Stability | Each candidate reaches the required repeat count and the evaluation-loss range does not exceed the threshold |
| Selection rule | First enter the equivalence band of the best quality, then compare memory and step time |

```python
MODEL_ID = CONTRACT["model"]["id"]
MODEL_COMMIT = CONTRACT["model"]["resolved_commit"]
MAX_LENGTH = CONTRACT["workload"]["max_length"]
TRAIN_EXAMPLES = CONTRACT["workload"]["train_examples"]
EVALUATION_EXAMPLES = CONTRACT["workload"]["evaluation_examples"]
UPDATE_STEPS = CONTRACT["workload"]["update_steps"]
LEARNING_RATE = CONTRACT["workload"]["learning_rate"]
DTYPE = CONTRACT["workload"]["dtype"]
RUN_SEEDS = CONTRACT["workload"]["run_seeds"]
CANDIDATES = CONTRACT["candidates"]
GATES = CONTRACT["gates"]
SCHEMA_VERSION = CONTRACT["schema_version"]
SEMANTIC_ID = CONTRACT["semantic_id"]
CONTRACT_SHA256 = hashlib.sha256(project_runtime.json_record_bytes(CONTRACT)).hexdigest()
if len({item["name"] for item in CANDIDATES}) != len(CANDIDATES):
    raise ValueError("候选名称重复")
for item in CANDIDATES:
    if (not re.fullmatch(r"rank[0-9]+", item["name"]) or type(item["rank"]) is not int
            or item["rank"] <= 0 or any(item[key] != CANDIDATES[0][key]
            for key in ("alpha", "dropout", "target_modules"))):
        raise ValueError("候选只能改变秩，其他LoRA条件须相同")

def select_lora_candidate_for_run(results, gates, expected_names, expected_seeds):
    """Check the candidate and shared-seed matrix, then select a candidate by quality equivalence and resource cost."""
    import statistics

    import math
    if (not expected_names or len(expected_names) != len(set(expected_names))
            or not expected_seeds or len(expected_seeds) != len(set(expected_seeds))
            or any(type(seed) is not int or seed < 0 for seed in expected_seeds)):
        raise ValueError("候选名称与种子必须非空且唯一，种子为非负整数")
    for key, value in gates.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("门槛必须为非负有限数")
    if type(gates["minimum_repeat_count"]) is not int or gates["minimum_repeat_count"] < 2:
        raise ValueError("配对次数至少为2")
    for result in results:
        if type(result["run_seed"]) is not int or result["run_seed"] < 0:
            raise ValueError("运行种子必须为非负整数")
        if result["status"] == "ok":
            for key in ("final_eval_loss", "peak_allocated_bytes", "supervised_tokens_per_second", "median_step_time_ms"):
                value = result[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("运行指标必须为非负有限数")
            if result["median_step_time_ms"] == 0:
                raise ValueError("步时必须大于0")
    grouped = {}
    for result in results:
        grouped.setdefault(result["name"], []).append(result)
    if set(grouped) != set(expected_names):
        return {"decision": "tune", "selected": None, "failed_checks": ["candidate_set_mismatch"], "summaries": []}

    summaries = []
    losses_by_candidate = {}
    for name in expected_names:
        repeats = grouped[name]
        successful = [item for item in repeats if item["status"] == "ok"]
        seeds = [item["run_seed"] for item in successful]
        if len(successful) != len(repeats):
            return {"decision": "tune", "selected": None, "failed_checks": ["repeat_execution_failure"], "summaries": summaries}
        if len(seeds) != len(set(seeds)) or set(seeds) != set(expected_seeds):
            return {"decision": "tune", "selected": None, "failed_checks": ["paired_repeat_incomplete"], "summaries": summaries}
        losses_by_candidate[name] = {item["run_seed"]: item["final_eval_loss"] for item in successful}
        losses = [item["final_eval_loss"] for item in successful]
        checks = {
            "repeat_count": len(successful) >= gates["minimum_repeat_count"],
            "quality": bool(losses) and all(loss <= gates["maximum_eval_loss"] for loss in losses),
            "memory": bool(successful) and all(item["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"] for item in successful),
            "throughput": bool(successful) and all(item["supervised_tokens_per_second"] >= gates["minimum_tokens_per_second"] for item in successful),
        }
        summaries.append({
            "name": name, "eligible": all(checks.values()),
            "failed_checks": [key for key, passed in checks.items() if not passed],
            "repeat_count": len(successful), "repeat_seeds": sorted(seeds),
            "median_eval_loss": statistics.median(losses) if losses else None,
            "eval_loss_spread": max(losses) - min(losses) if len(losses) >= 2 else None,
            "median_peak_allocated_bytes": statistics.median(item["peak_allocated_bytes"] for item in successful) if successful else None,
            "median_step_time_ms": statistics.median(item["median_step_time_ms"] for item in successful) if successful else None,
        })
    eligible = [item for item in summaries if item["eligible"]]
    if not eligible:
        return {"decision": "reject", "selected": None, "failed_checks": ["no_eligible_candidate"], "summaries": summaries}
    if any(item["eval_loss_spread"] > gates["maximum_repeat_eval_loss_spread"] for item in eligible):
        return {"decision": "tune", "selected": None, "failed_checks": ["repeat_instability"], "summaries": summaries}
    best = min(eligible, key=lambda item: (item["median_eval_loss"], item["name"]))
    best_losses = losses_by_candidate[best["name"]]
    for item in eligible:
        deltas = [losses_by_candidate[item["name"]][seed] - best_losses[seed] for seed in expected_seeds]
        item["paired_delta_median"] = statistics.median(deltas)
    equivalent = [item for item in eligible if abs(item["paired_delta_median"]) <= gates["quality_equivalence_band"]]
    selected = min(equivalent, key=lambda item: (item["median_peak_allocated_bytes"], item["median_step_time_ms"], item["name"]))
    return {"decision": "accept", "selected": selected, "failed_checks": [], "shared_seeds": list(expected_seeds), "quality_floor": best["median_eval_loss"], "equivalent_candidates": [item["name"] for item in equivalent], "summaries": summaries}

print({"candidates": CANDIDATES, "workload": CONTRACT["workload"],
       "loss_reduction": CONTRACT["evaluation_reduction"], "contract_sha256": CONTRACT_SHA256})

```

### 5.4 Measure and save raw evidence

Each candidate starts from the same base commit and uses the same training/evaluation samples and random seeds. The first seed saves an adapter and binds its path and hash in that run record; the remaining repeats save quality and resource metrics. This stage does not generate the final manifest.


```python
if RUN_STAGE == "measure":
    from datasets import load_dataset
    from transformers import AutoTokenizer

    dataset = load_dataset(upstream["dataset"]["id"],
                           split=f"train[:{upstream['workload']['sample_count']}]",
                           revision=upstream["dataset"]["resolved_commit"])
    snapshot = upstream["snapshot"]
    train_records = [dict(dataset[index]) for index in snapshot["train_record_indices"][:TRAIN_EXAMPLES]]
    evaluation_records = [dict(dataset[index]) for index in snapshot["evaluation_record_indices"][:EVALUATION_EXAMPLES]]
    for split, records in (("train", train_records), ("evaluation", evaluation_records)):
        ids = [project_runtime.stable_text_hash(tuple(
            project_runtime.normalized_text(row.get(field)) for field in ("instruction", "input", "output")
        )) for row in records]
        if ids != snapshot[f"{split}_sample_ids"][:len(records)]:
            raise ValueError("实际数据内容与已审计样本不匹配")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_COMMIT)
    candidate_results = []
    for candidate in CANDIDATES:
        for repeat_index, run_seed in enumerate(RUN_SEEDS):
            save_directory = ADAPTERS_DIR / candidate["name"] if repeat_index == 0 else None
            result = project_runtime.run_lora_candidate(
                model_id=MODEL_ID, revision=MODEL_COMMIT, tokenizer=tokenizer,
                train_records=train_records, evaluation_records=evaluation_records,
                candidate=candidate, max_length=MAX_LENGTH, update_steps=UPDATE_STEPS,
                learning_rate=LEARNING_RATE, seed=run_seed, dtype_name=DTYPE,
                save_directory=save_directory,
            )
            result["run_seed"] = run_seed
            result["artifact"] = (
                {"path": save_directory.relative_to(PROJECT_ROOT).as_posix(),
                 "sha256": project_runtime.hash_directory(save_directory)}
                if save_directory is not None else None
            )
            candidate_results.append(result)
    sweep = {key: CONTRACT[key] for key in (
        "schema_version", "semantic_id", "measurement_version", "environment_profile",
        "evaluation_reduction", "sequence_protocol", "model", "workload", "gates",
        "upstream_manifest", "upstream_manifest_sha256",
    )}
    sweep.update({"run_mode": "real_gpu", "run_label": RUN_LABEL, "contract_sha256": CONTRACT_SHA256,
                  "upstream_sample_ids_hash": upstream["audit"]["sample_ids_hash"],
                  "candidates": candidate_results})
    project_runtime.publish_json_record(SWEEP_PATH, sweep)
    print({"sweep_path": str(SWEEP_PATH), "runs": len(candidate_results)})
else:
    print({"stage": RUN_STAGE, "measurement": "skipped"})

```

### 5.5 Independently read and check the sweep results

Re-check the label, contract, source, complete candidate matrix, per-run metrics, and adapter hashes from JSON, then select the configuration by paired loss difference. Closeout can run 5.1–5.6 in a new kernel without depending on variables left by the measurement cell.


```python
if RUN_STAGE in {"measure", "close"}:
    sweep, selection = project_runtime.read_lora_selection(
        PROJECT_ROOT, SWEEP_PATH, CONTRACT, RUN_LABEL, select_lora_candidate_for_run,
    )
    print({"decision": selection["decision"], "selected": selection["selected"],
           "failed_checks": selection["failed_checks"], "summaries": selection["summaries"]})
else:
    print({"stage": RUN_STAGE, "evidence_read": "skipped"})

```

### 5.6 Form the selection manifest and save the adapter configuration

`close` saves the project report and registration receipt, and only `accept` generates a handoff manifest; the selected adapter is explicitly bound to the seed that saved it, while the candidate quality summaries come from all repeats. Missing reports or manifests can be filled in, identical content is reused, and a same-name content conflict stops the process.

| Decision item | Measured evidence | Result | Next action |
|:---|:---|:---|:---|
| Paired repeats | Ranks 4 / 8 / 16 all use seeds 42, 123, 2024 | Pass | Keep the complete 3 × 3 matrix |
| Quality equivalence | The median paired loss differences of all three candidates lie within the 0.01 equivalence band | Pass | Compare resource cost next |
| Resource sorting | Rank 4 has the lowest peak allocated memory and median step time | Rank 4 selected | Hand off to 62 for formal training |
| Project decision | The candidate matrix, adapters, and hashes are complete | `accept` | Save the selection manifest |

The following is an archive under the old protocol; the new v3 contract has no real collection record yet. The archive uses per-sample average evaluation loss, rank configurations under a fixed α, and 12 updates, and the three candidates satisfy the preset 0.01 loss-deviation rule. It supports configuration selection under the current short budget and does not use the all-token weighted metric from sections 13/15; when switching the loss algorithm, redefine the gates and re-measure with a new label.

**Current registration result**

| Field | Registered content |
| --- | --- |
| Project and label | Section 63 LoRA rank selection; `lora_variant_selection_v2` |
| Run conditions | rank 4 / 8 / 16; shared seeds 42, 123, 2024; fixed model, data, and update budget |
| Raw evidence | [Candidate sweep](../../benchmarks/results/63_lora_variants/lora_variant_sweep_lora_variant_selection_v2.json) |
| Formal evidence | The candidate sweep stores paired quality, stability, throughput, and memory metrics |
| Manifest and handoff | [Selection manifest](../../benchmarks/results/63_lora_variants/lora_variant_delivery_lora_variant_selection_v2.json); local adapters are recorded by the manifest |
| Conclusion | `accept`: choose rank 4 for the current fixed workload and hand off to section 62 for formal training |

```python
if RUN_STAGE == "close":
    registration = project_runtime.close_lora_selection(
        PROJECT_ROOT, SWEEP_PATH, REPORT_PATH, DELIVERY_PATH, RECEIPT_PATH,
        CONTRACT, RUN_LABEL, select_lora_candidate_for_run,
    )
    print(registration)
else:
    print({"stage": RUN_STAGE, "registration": "skipped"})

```

## Related Reading

After understanding rank configuration selection under a fixed budget, continue by checking the framework implementation, then inspect saving, reloading, and recovery during longer training.

- [PEFT LoRA interface](https://huggingface.co/docs/peft/package_reference/lora): compare rank, scaling, target modules, and adapter configuration.
- [Part 02 · 65 QLoRA Low-Resource Selection](./65_QLoRA_Selection_Project.md): add base precision, quality, and capacity constraints to the comparison.
- [Part 02 · 62 Instruction Fine-Tuning Project](./62_Instruction_Fine_Tuning_Project.md): complete training with the selected configuration and check artifact reloading.
