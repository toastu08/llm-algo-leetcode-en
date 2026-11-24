# 30. Long Context Fine Tuning | Long-Context Fine-Tuning Mechanics
**Difficulty:** Medium | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `post-training`, `long context`, `data organization` | **Audience:** learners of training mechanics

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

After the same sample passes through the chat template and the tokenizer, its actual token length may exceed the model window, that is, the token limit that one sequence can hold; direct truncation may delete answer supervision, while heavy padding wastes computation. Long-context fine-tuning must first judge whether a sample can fully enter the target window and how much supervision is lost when it overflows, and then decide how to organize the samples that pass the check. This section starts from real token lengths and establishes the relationship among window capacity, supervision retention, and training resources.

**Keywords:** `length distribution`, `packing`, `context budget`, `length curriculum`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** By default, use [`BASE-CPU`](../guide.md#base-cpu) to run [the problems and tests in Step 4](#mechanism-practice).
- **Framework check:** If you need to check TRL's Packing data path, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); that environment already contains the basic exercise dependencies, and you can run the [framework conformance check](#framework-check) directly after finishing Step 4.
- **GPU measurement:** If you need to verify the relationship among sequence length, Packing, and training resources, read [Step 5](#gpu-experiment); the experimental environment and fixed workload are given in 5.1 there.

---
## Prerequisite Reading

**Introduction:** Before entering this section, first understand the supervision boundary of SFT and the minimal training baseline, then compare whether the sample length distribution matches the target window.

- [13. SFT Supervision and Loss](./13_SFT_Training_Loop.md)
- [15. SFT Training Lifecycle](./15_End_to_End_Fine_Tuning_Experiment.md)

---

## Step 1: Use real token lengths to judge whether a sample can enter the target window

Length statistics need to answer two questions: how many tokens a sample actually occupies, and how many samples in the dataset exceed the target window. The former determines whether a single sample can be fully retained, and the latter describes how well the current window covers the data body and the long tail. Lengths must be measured on the complete sequence rendered from a “fixed tokenizer + fixed chat template”: unify tokenization first, then count the template, prompt, and supervision parts according to the aligned token spans; you cannot tokenize several text segments separately and then add them up directly.

For sample $i$, the answer together with the end marker participating in supervision forms the supervision length:

$$
L_{\text{sup},i}=L_{\text{response},i}+L_{\text{EOS},i}.
$$

The complete sequence length and the dataset overflow ratio are:

$$
L_{\text{total},i}
=L_{\text{template},i}+L_{\text{prompt},i}+L_{\text{sup},i},
\qquad
r_{\text{overflow}}
=\frac{\left|\left\{i\in\{1,\ldots,N\}:L_{\text{total},i}>C\right\}\right|}{N}.
$$

Here, $i$ is the sample index, $N$ is the number of valid samples participating in the statistics, $|\{\cdot\}|$ denotes the number of samples satisfying the condition, and $C$ is the target context window; $L_{\text{template},i}$, $L_{\text{prompt},i}$, and $L_{\text{sup},i}$ denote template tokens, non-supervised input tokens, and supervised tokens, respectively. If EOS is excluded by the label mask, then $L_{\text{EOS},i}=0$. P50 and P95 describe the length below which at least 50% and 95% of the samples fall, respectively, and are used to observe the data body and the long tail; this example computes them as nearest-rank quantiles after sorting.

| Observation item | How to compute or compare | Impact on training design |
|:---|:---|:---|
| Tokenizer and template version | Fix the model snapshot, chat template, and special token rules | Ensure length results from different experiments are directly comparable |
| Complete sample length | Compute $L_{\text{total},i}$ over the aligned spans of the full rendered sequence | Judge whether a single sample can fully enter the window |
| P50 / P95 / maximum | Aggregate quantiles and extremes over all $L_{\text{total},i}$ | Identify the data body, the long tail, and abnormally long samples |
| Overflow ratio | Compute $r_{\text{overflow}}$ | Estimate the scale of samples that need truncation, rejection, or a longer window |
| Supervised token distribution | Count $L_{\text{sup},i}=L_{\text{response},i}+L_{\text{EOS},i}$ | Judge how much training objective truncation may lose |
| Length bucketing | Count samples in each length interval by $L_{\text{total},i}$ | Design Packing and staged sampling ratios |

![Long-context fine-tuning mechanism chain](../public/02_PyTorch_Algorithms/30_long_context_flow.svg)
## Step 2: How to handle overflow samples and safely concatenate qualified samples

After recording the template, prompt, and answer length of each sample, first check item by item whether it can fully fit into the window. If `template + prompt + supervision` exceeds the target window, keep the template and prompt fixed and perform the specified truncation only at the tail of the supervision; whether or not truncation occurs, both the amount of retained supervision and the supervision loss ratio must pass their thresholds, otherwise the sample is rejected. Sequence packing places several short samples into the same window to reduce padding. It accepts only samples that pass the window policy and preserves supervision and attention boundaries at the same time. For example, two samples of three tokens each are packed into length 6, and the first token of the second sample still has no preceding output from its own sample available, so its label must be masked; neither resetting the position index nor isolating attention can replace this supervision handling.

| Processing step | Invariant that must be maintained | Result when violated |
|:---|:---|:---|
| Length ledger | Record template, prompt, original supervision, and retained supervision tokens separately | Cannot explain why a sample was retained, truncated, or rejected |
| Controlled truncation | Template and prompt stay unchanged; retained supervision and loss ratio pass at the same time | Insufficient residual supervision or corrupted input semantics |
| Packing capacity | Concatenate only admitted samples, and the container's total tokens do not exceed the target window | Training sequence out of bounds or rejected samples mixed in |
| Sample boundary | Labels aligned and sample start masked, position semantics correct, cross-sample attention isolated | Context leakage or supervision contamination |

![Long-context fine-tuning budget](../public/02_PyTorch_Algorithms/30_long_context_budget.svg)
## Step 3: When to expand the long-sample ratio and the target window

Raising the ratio of medium and long samples or the target window stage by stage is called a sequence length curriculum. When comparing a new stage with the short-window baseline, keep the model, optimizer, evaluation set, and the number of effective supervised tokens per parameter update the same. A new stage is entered only when the improvement in the long-context score reaches the lower bound, the short-task regression does not exceed the limit, the loss and gradients are finite, and the failure count and resource usage do not exceed the budget.

| Advancement threshold | Comparison basis | Condition for stopping advancement |
|:---|:---|:---|
| Consistent token budget | Effective supervised tokens per optimizer step of the baseline and the candidate | Supervision token budgets differ, so quality and cost are not directly comparable |
| Long-context gain | Candidate score minus baseline score | Increment below the minimum gain threshold |
| Short-context retention | Baseline score minus candidate score | Regression exceeds the allowed upper limit |
| Numerical stability | Whether loss and gradients are both finite | Either one becomes non-finite |
| Run stability | Number of failed runs | Exceeds the allowed count |
| Resource budget | Peak memory and cost per supervised token | Either one exceeds the budget |
<a id="mechanism-practice"></a>

## Step 4: Implement the window policy and boundary-isolated sequence packing

The code receives a length ledger for which tokenization and span alignment are already complete: `supervised_tokens` includes the answer and the supervised EOS. It first applies the window policy according to the amount of retained supervision, then constructs boundary-isolated sequence packing. The skeleton masks the start label of each sample so that the next-token loss does not cross the boundary. The stage thresholds of the sequence length curriculum are provided as a complete comparison contract, used to verify whether the data produced by the two mechanisms can enter longer-window training.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Apply the window policy<br>`audit_context_fit` | Compute the retained supervision and distinguish full retention, controlled truncation, and rejection | Truncation must satisfy both the minimum supervision amount and the maximum loss ratio | Check the window boundary, valid truncation, strict rejection, zero supervision, and invalid thresholds |
| TODO 2: Isolate sample boundaries<br>`build_boundary_isolated_packing` | Reset the position index of each sample and build an intra-sample causal attention mask | Labels aligned with tokens, the later sample cannot see the earlier sample and cannot borrow its output to predict this sample's start | Check label and position retention, intra-sample causal visibility, cross-sample isolation, start supervision masking, and misaligned input |

```python
import math
from typing import Dict, List

```


```python
def summarize_length_distribution(
    lengths: List[int], short_threshold: int, long_threshold: int
) -> Dict[str, object]:
    """Count length buckets, P50, and P95."""
    if any(type(value) is not int or value < 0 for value in [short_threshold, long_threshold, *lengths]) or long_threshold < short_threshold:
        raise ValueError("长度必须非负，且 short_threshold <= long_threshold")
    ordered = sorted(lengths)
    buckets = {"short": sum(length <= short_threshold for length in ordered), "medium": sum(short_threshold < length <= long_threshold for length in ordered), "long": sum(length > long_threshold for length in ordered)}
    p50_tokens = ordered[max(0, math.ceil(0.50 * len(ordered)) - 1)] if ordered else 0
    p95_tokens = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0
    return {"count": len(ordered), "buckets": buckets, "p50_tokens": p50_tokens, "p95_tokens": p95_tokens}


def audit_context_fit(
    samples: List[Dict[str, object]],
    target_context_len: int,
    template_tokens: int,
    min_kept_supervised_tokens: int = 1,
    max_supervision_loss_ratio: float = 0.0,
) -> Dict[str, object]:
    """Distinguish full retention, controlled truncation, and rejection by the amount of retained supervision."""
    if any(type(value) is not int for value in (target_context_len, template_tokens, min_kept_supervised_tokens)) or target_context_len <= 0 or template_tokens < 0 or min_kept_supervised_tokens <= 0:
        raise ValueError("窗口和最少监督量必须为正，模板长度必须非负")
    if not 0.0 <= max_supervision_loss_ratio <= 1.0:
        raise ValueError("监督损失比例必须位于 [0, 1]")
    records = []
    for sample in samples:
        prompt_tokens = sample["prompt_tokens"]
        supervised_tokens = sample["supervised_tokens"]
        if any(type(value) is not int for value in (prompt_tokens, supervised_tokens)) or prompt_tokens < 0 or supervised_tokens <= 0:
            raise ValueError("提示长度必须非负，监督长度必须为正")
        prompt_and_template_tokens = template_tokens + prompt_tokens
        available_supervision_slots = max(0, target_context_len - prompt_and_template_tokens)
        # ==========================================
        # TODO 1: Compute the retained supervision and apply the window thresholds
        # ==========================================
        # kept_supervised_tokens = ???  # int; number of supervised tokens retained in the window, including the supervised end marker.
        # loss_ratio = ???  # [0, 1]; proportion of the truncated supervision amount in the original supervision amount.
        # admitted = ???  # bool; the retained amount and the loss ratio both pass their respective thresholds.
        raise NotImplementedError("TODO 1：执行窗口策略")
        total_tokens = prompt_and_template_tokens + supervised_tokens
        decision = "overflow" if not admitted else ("fit" if kept_supervised_tokens == supervised_tokens else "truncate")
        records.append({"name": sample["name"], "total_tokens": total_tokens, "kept_supervised_tokens": kept_supervised_tokens if admitted else 0, "supervision_loss_ratio": loss_ratio, "decision": decision})
    fit_names = [item["name"] for item in records if item["decision"] == "fit"]
    truncated_names = [item["name"] for item in records if item["decision"] == "truncate"]
    overflow_names = [item["name"] for item in records if item["decision"] == "overflow"]
    return {"records": records, "fit_names": fit_names, "truncated_names": truncated_names, "overflow_names": overflow_names}


def pack_sample_lengths(lengths: List[int], max_tokens_per_bin: int) -> Dict[str, object]:
    """Use first-fit decreasing to construct Packing bins."""
    if type(max_tokens_per_bin) is not int or max_tokens_per_bin <= 0 or any(type(length) is not int or length <= 0 or length > max_tokens_per_bin for length in lengths):
        raise ValueError("每个长度必须位于 (0, max_tokens_per_bin] 区间")
    bins: List[List[int]] = []
    for length in sorted(lengths, reverse=True):
        target_bin = next((bin_lengths for bin_lengths in bins if sum(bin_lengths) + length <= max_tokens_per_bin), None)
        if target_bin is None:
            bins.append([length])
        else:
            target_bin.append(length)
    capacity = len(bins) * max_tokens_per_bin
    return {"bins": bins, "utilization": sum(lengths) / capacity if capacity else 0.0}


def build_boundary_isolated_packing(samples: List[Dict[str, List[int]]]) -> Dict[str, object]:
    """Concatenate admitted samples while preserving labels and isolating sample boundaries."""
    if not samples:
        raise ValueError("至少需要一条样本")
    input_ids: List[int] = []
    labels: List[int] = []
    segment_ids: List[int] = []
    position_ids: List[int] = []
    for segment_id, sample in enumerate(samples):
        sample_input_ids = list(sample["input_ids"])
        sample_labels = list(sample["labels"])
        if not sample_input_ids or len(sample_input_ids) != len(sample_labels):
            raise ValueError("每条样本必须非空，且 input_ids 与 labels 等长")
        # The start point has no preceding prediction from this sample; mask it so the shifted loss does not borrow the previous sample's output.
        sample_labels[0] = -100
        input_ids.extend(sample_input_ids)
        labels.extend(sample_labels)
        segment_ids.extend([segment_id] * len(sample_input_ids))
        position_ids.extend(range(len(sample_input_ids)))
    # ==========================================
    # TODO 2: Construct the boundary-isolated causal attention mask
    # ==========================================
    # attention_allowed = ???  # [total token count, total token count]; only allows attending to the current and historical positions within the same sample.
    raise NotImplementedError("TODO 2：构造边界隔离的因果注意力掩码")
    return {"input_ids": input_ids, "labels": labels, "segment_ids": segment_ids, "position_ids": position_ids, "attention_allowed": attention_allowed}


def evaluate_length_curriculum_stage(
    baseline: Dict[str, object], candidate: Dict[str, object], limits: Dict[str, float]
) -> Dict[str, object]:
    """Judge whether to enter the next stage by score change, finiteness, failure count, and resource limits."""
    baseline_required = {"long_context_score", "short_context_score", "supervised_tokens_per_optimizer_step"}
    candidate_required = baseline_required | {"loss_finite", "gradients_finite", "failed_runs", "peak_memory_gb", "cost_per_supervised_token"}
    limit_required = {"min_long_context_gain", "max_short_context_regression", "max_failed_runs", "max_peak_memory_gb", "max_cost_per_supervised_token"}
    if baseline_required - baseline.keys() or candidate_required - candidate.keys() or limit_required - limits.keys():
        raise ValueError("序列长度课程比较缺少必要字段")
    for field in ("long_context_score", "short_context_score"):
        if not all(math.isfinite(float(row[field])) for row in (baseline, candidate)):
            raise ValueError("质量指标必须为有限数")
    for row in (baseline, candidate):
        count = row["supervised_tokens_per_optimizer_step"]
        if type(count) is not int or count <= 0:
            raise ValueError("每步有效监督词元数必须为正整数")
    if type(candidate["failed_runs"]) is not int or candidate["failed_runs"] < 0:
        raise ValueError("失败次数必须为非负整数")
    for field in ("peak_memory_gb", "cost_per_supervised_token"):
        value = float(candidate[field])
        if not math.isfinite(value) or value < 0:
            raise ValueError("资源观测必须为非负有限数")
    if any(not math.isfinite(float(value)) or value < 0 for value in limits.values()):
        raise ValueError("阶段门槛必须为非负有限数")
    if type(limits["max_failed_runs"]) is not int:
        raise ValueError("失败次数上限必须为整数")
    evidence = {
        "token_budget_matches": baseline["supervised_tokens_per_optimizer_step"] == candidate["supervised_tokens_per_optimizer_step"],
        "long_context_gain": float(candidate["long_context_score"]) - float(baseline["long_context_score"]),
        "short_context_regression": float(baseline["short_context_score"]) - float(candidate["short_context_score"]),
    }
    gate_failures = [
        ("token_budget_mismatch", not evidence["token_budget_matches"]),
        ("insufficient_long_context_gain", evidence["long_context_gain"] < limits["min_long_context_gain"]),
        ("short_context_regression", evidence["short_context_regression"] > limits["max_short_context_regression"]),
        ("nonfinite_loss", candidate["loss_finite"] is not True),
        ("nonfinite_gradients", candidate["gradients_finite"] is not True),
        ("failed_runs", int(candidate["failed_runs"]) > limits["max_failed_runs"]),
        ("peak_memory_budget", float(candidate["peak_memory_gb"]) > limits["max_peak_memory_gb"]),
        ("cost_budget", float(candidate["cost_per_supervised_token"]) > limits["max_cost_per_supervised_token"]),
    ]
    failed_gates = [name for name, failed in gate_failures if failed]
    return {"decision": "advance" if not failed_gates else "hold", "failed_gates": failed_gates, "evidence": evidence}
```

## Test

Run the CPU mechanism tests below to check the length distribution, the window budget, the sequence packing capacity, sample boundary isolation, and the length-stage advancement thresholds.


```python
def _assert_raises_value_error(callback) -> None:
    """Confirm that invalid lengths, windows, or capacities are explicitly rejected."""
    try:
        callback()
    except ValueError:
        return
    raise AssertionError("非法输入应抛出 ValueError")


def test_context_fit_preserves_supervision() -> None:
    """Length statistics and window admission must preserve real answer supervision."""
    summary = summarize_length_distribution([64, 128, 300, 900], 128, 512)
    assert summary["buckets"] == {"short": 2, "medium": 1, "long": 1}
    assert summary["p50_tokens"] == 128
    assert summary["p95_tokens"] == 900
    samples = [
        {"name": "short", "prompt_tokens": 300, "supervised_tokens": 80},
        {"name": "boundary", "prompt_tokens": 1760, "supervised_tokens": 256},
        {"name": "overflow", "prompt_tokens": 1761, "supervised_tokens": 256},
    ]
    plan = audit_context_fit(samples, 2048, 32)
    assert plan["fit_names"] == ["short", "boundary"]
    assert plan["truncated_names"] == []
    assert plan["overflow_names"] == ["overflow"]
    assert plan["records"][1]["total_tokens"] == 2048
    assert plan["records"][2]["kept_supervised_tokens"] == 0


def test_controlled_truncation() -> None:
    """Truncation is allowed only when the retained supervision and the loss ratio pass at the same time."""
    samples = [{"name": "long-supervision", "prompt_tokens": 80, "supervised_tokens": 40}]
    accepted = audit_context_fit(samples, 112, 8, min_kept_supervised_tokens=20, max_supervision_loss_ratio=0.4)
    rejected = audit_context_fit(samples, 112, 8, min_kept_supervised_tokens=20, max_supervision_loss_ratio=0.1)
    assert accepted["truncated_names"] == ["long-supervision"]
    assert accepted["records"][0]["kept_supervised_tokens"] == 24
    assert rejected["overflow_names"] == ["long-supervision"]


def test_packing_preserves_capacity_and_samples() -> None:
    """Packing must not exceed the bin capacity, nor lose samples."""
    report = pack_sample_lengths([7, 6, 4, 3], 10)
    assert report["bins"] == [[7, 3], [6, 4]]
    assert all(sum(bin_lengths) <= 10 for bin_lengths in report["bins"])
    assert sorted(sum(report["bins"], [])) == [3, 4, 6, 7]
    assert report["utilization"] == 1.0


def test_boundary_isolated_packing() -> None:
    """After packing, labels must be preserved, positions reset, and cross-sample attention forbidden."""
    packed = build_boundary_isolated_packing([
        {"input_ids": [11, 12, 13], "labels": [-100, 12, 13]},
        {"input_ids": [21, 22], "labels": [-100, 22]},
    ])
    assert packed["input_ids"] == [11, 12, 13, 21, 22]
    assert packed["labels"] == [-100, 12, 13, -100, 22]
    assert packed["segment_ids"] == [0, 0, 0, 1, 1]
    assert packed["position_ids"] == [0, 1, 2, 0, 1]
    attention = packed["attention_allowed"]
    assert attention[2] == [True, True, True, False, False]
    assert attention[3] == [False, False, False, True, False]
    assert attention[4] == [False, False, False, True, True]


def test_length_curriculum_stage_decision() -> None:
    """A length stage must pass the score, finiteness, failure count, and resource limits at the same time."""
    baseline = {"long_context_score": 0.56, "short_context_score": 0.82, "supervised_tokens_per_optimizer_step": 8192}
    limits = {"min_long_context_gain": 0.04, "max_short_context_regression": 0.02, "max_failed_runs": 0, "max_peak_memory_gb": 10.5, "max_cost_per_supervised_token": 1.4}
    accepted = evaluate_length_curriculum_stage(baseline, {"long_context_score": 0.63, "short_context_score": 0.81, "supervised_tokens_per_optimizer_step": 8192, "loss_finite": True, "gradients_finite": True, "failed_runs": 0, "peak_memory_gb": 9.8, "cost_per_supervised_token": 1.25}, limits)
    assert accepted["decision"] == "advance"
    assert accepted["failed_gates"] == []
    rejected = evaluate_length_curriculum_stage(baseline, {"long_context_score": 0.64, "short_context_score": 0.77, "supervised_tokens_per_optimizer_step": 4096, "loss_finite": True, "gradients_finite": True, "failed_runs": 0, "peak_memory_gb": 11.2, "cost_per_supervised_token": 1.3}, limits)
    assert rejected["decision"] == "hold"
    assert rejected["failed_gates"] == ["token_budget_mismatch", "short_context_regression", "peak_memory_budget"]
    nonfinite = evaluate_length_curriculum_stage(baseline, {"long_context_score": 0.63, "short_context_score": 0.81, "supervised_tokens_per_optimizer_step": 8192, "loss_finite": False, "gradients_finite": False, "failed_runs": 1, "peak_memory_gb": 9.8, "cost_per_supervised_token": 1.25}, limits)
    assert nonfinite["failed_gates"] == ["nonfinite_loss", "nonfinite_gradients", "failed_runs"]


def test_invalid_length_inputs() -> None:
    """Negative lengths, empty supervision, over-long samples, and misaligned labels must be rejected."""
    _assert_raises_value_error(lambda: summarize_length_distribution([-1, 8], 16, 32))
    _assert_raises_value_error(lambda: audit_context_fit([{"name": "bad", "prompt_tokens": 64, "supervised_tokens": 0}], 128, 8))
    _assert_raises_value_error(lambda: audit_context_fit([], 128, 8, max_supervision_loss_ratio=1.1))
    _assert_raises_value_error(lambda: pack_sample_lengths([129], 128))
    _assert_raises_value_error(lambda: build_boundary_isolated_packing([]))
    _assert_raises_value_error(lambda: build_boundary_isolated_packing([{"input_ids": [1, 2], "labels": [-100]}]))



def test_full_fit_still_requires_supervision_minimum():
    """Fitting fully into the window does not mean reaching the minimum supervision amount; a rejection must not be labeled fit."""
    report = audit_context_fit(
        [{"name": "too-short", "prompt_tokens": 2, "supervised_tokens": 1}],
        16, 1, min_kept_supervised_tokens=2,
    )
    assert report["fit_names"] == []
    assert report["overflow_names"] == ["too-short"]
    assert report["records"][0]["kept_supervised_tokens"] == 0


def test_packing_masks_cross_sample_prediction():
    """Mask the start of each sample so that after the causal shift only targets inside the sample remain."""
    samples = [
        {"input_ids": [11, 12], "labels": [11, 12]},
        {"input_ids": [21, 22, 23], "labels": [21, 22, 23]},
    ]
    packed = build_boundary_isolated_packing(samples)
    assert packed["labels"] == [-100, 12, -100, 22, 23]
    assert samples[1]["labels"][0] == 21, "构造拼接结果时不修改源样本"
    pairs = [(i - 1, i) for i in range(1, len(packed["labels"])) if packed["labels"][i] != -100]
    assert all(packed["segment_ids"][q] == packed["segment_ids"][k] for q, k in pairs)


def test_invalid_discrete_lengths_and_nonfinite_evidence():
    """Discrete lengths must not be silently truncated, and non-finite metrics must not bypass the stage thresholds."""
    _assert_raises_value_error(lambda: summarize_length_distribution([1.5], 2, 4))
    _assert_raises_value_error(lambda: pack_sample_lengths([2], True))
    _assert_raises_value_error(lambda: audit_context_fit([{"name": "bad", "prompt_tokens": 2, "supervised_tokens": 1.5}], 16, 1))
    baseline = {"long_context_score": 0.56, "short_context_score": 0.82, "supervised_tokens_per_optimizer_step": 8192}
    candidate = {**baseline, "long_context_score": 0.63, "loss_finite": True, "gradients_finite": True, "failed_runs": 0, "peak_memory_gb": 9.8, "cost_per_supervised_token": 1.25}
    limits = {"min_long_context_gain": 0.04, "max_short_context_regression": 0.02, "max_failed_runs": 0, "max_peak_memory_gb": 10.5, "max_cost_per_supervised_token": 1.4}
    for field in ("long_context_score", "short_context_score", "peak_memory_gb", "cost_per_supervised_token"):
        _assert_raises_value_error(lambda: evaluate_length_curriculum_stage(baseline, {**candidate, field: float("nan")}, limits))
    _assert_raises_value_error(lambda: evaluate_length_curriculum_stage(baseline, {**candidate, "failed_runs": 0.5}, limits))


test_context_fit_preserves_supervision()
test_controlled_truncation()
test_packing_preserves_capacity_and_samples()
test_boundary_isolated_packing()
test_length_curriculum_stage_decision()
test_invalid_length_inputs()
test_full_fit_still_requires_supervision_minimum()
test_packing_masks_cross_sample_prediction()
test_invalid_discrete_lengths_and_nonfinite_evidence()
print("PASSED: 窗口准入、监督起点、注意力隔离与阶段门槛核对通过。")

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests to pass.<br>
> If you get stuck without any idea how to proceed, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
def summarize_length_distribution(
    lengths: List[int], short_threshold: int, long_threshold: int
) -> Dict[str, object]:
    """Count length buckets, P50, and P95."""
    if any(type(value) is not int or value < 0 for value in [short_threshold, long_threshold, *lengths]) or long_threshold < short_threshold:
        raise ValueError("长度必须非负，且 short_threshold <= long_threshold")
    ordered = sorted(lengths)
    buckets = {"short": sum(length <= short_threshold for length in ordered), "medium": sum(short_threshold < length <= long_threshold for length in ordered), "long": sum(length > long_threshold for length in ordered)}
    p50_tokens = ordered[max(0, math.ceil(0.50 * len(ordered)) - 1)] if ordered else 0
    p95_tokens = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0
    return {"count": len(ordered), "buckets": buckets, "p50_tokens": p50_tokens, "p95_tokens": p95_tokens}


def audit_context_fit(
    samples: List[Dict[str, object]],
    target_context_len: int,
    template_tokens: int,
    min_kept_supervised_tokens: int = 1,
    max_supervision_loss_ratio: float = 0.0,
) -> Dict[str, object]:
    """Distinguish full retention, controlled truncation, and rejection by the amount of retained supervision."""
    if any(type(value) is not int for value in (target_context_len, template_tokens, min_kept_supervised_tokens)) or target_context_len <= 0 or template_tokens < 0 or min_kept_supervised_tokens <= 0:
        raise ValueError("窗口和最少监督量必须为正，模板长度必须非负")
    if not 0.0 <= max_supervision_loss_ratio <= 1.0:
        raise ValueError("监督损失比例必须位于 [0, 1]")
    records = []
    for sample in samples:
        prompt_tokens = sample["prompt_tokens"]
        supervised_tokens = sample["supervised_tokens"]
        if any(type(value) is not int for value in (prompt_tokens, supervised_tokens)) or prompt_tokens < 0 or supervised_tokens <= 0:
            raise ValueError("提示长度必须非负，监督长度必须为正")
        prompt_and_template_tokens = template_tokens + prompt_tokens
        available_supervision_slots = max(0, target_context_len - prompt_and_template_tokens)
        # TODO 1: Compute the retained supervision and apply the window thresholds
        kept_supervised_tokens = min(supervised_tokens, available_supervision_slots)
        loss_ratio = (supervised_tokens - kept_supervised_tokens) / supervised_tokens
        admitted = kept_supervised_tokens >= min_kept_supervised_tokens and loss_ratio <= max_supervision_loss_ratio
        total_tokens = prompt_and_template_tokens + supervised_tokens
        decision = "overflow" if not admitted else ("fit" if kept_supervised_tokens == supervised_tokens else "truncate")
        records.append({"name": sample["name"], "total_tokens": total_tokens, "kept_supervised_tokens": kept_supervised_tokens if admitted else 0, "supervision_loss_ratio": loss_ratio, "decision": decision})
    fit_names = [item["name"] for item in records if item["decision"] == "fit"]
    truncated_names = [item["name"] for item in records if item["decision"] == "truncate"]
    overflow_names = [item["name"] for item in records if item["decision"] == "overflow"]
    return {"records": records, "fit_names": fit_names, "truncated_names": truncated_names, "overflow_names": overflow_names}


def pack_sample_lengths(lengths: List[int], max_tokens_per_bin: int) -> Dict[str, object]:
    """Use first-fit decreasing to construct Packing bins."""
    if type(max_tokens_per_bin) is not int or max_tokens_per_bin <= 0 or any(type(length) is not int or length <= 0 or length > max_tokens_per_bin for length in lengths):
        raise ValueError("每个长度必须位于 (0, max_tokens_per_bin] 区间")
    bins: List[List[int]] = []
    for length in sorted(lengths, reverse=True):
        target_bin = next((bin_lengths for bin_lengths in bins if sum(bin_lengths) + length <= max_tokens_per_bin), None)
        if target_bin is None:
            bins.append([length])
        else:
            target_bin.append(length)
    capacity = len(bins) * max_tokens_per_bin
    return {"bins": bins, "utilization": sum(lengths) / capacity if capacity else 0.0}


def build_boundary_isolated_packing(samples: List[Dict[str, List[int]]]) -> Dict[str, object]:
    """Concatenate admitted samples while preserving labels and isolating sample boundaries."""
    if not samples:
        raise ValueError("至少需要一条样本")
    input_ids: List[int] = []
    labels: List[int] = []
    segment_ids: List[int] = []
    position_ids: List[int] = []
    for segment_id, sample in enumerate(samples):
        sample_input_ids = list(sample["input_ids"])
        sample_labels = list(sample["labels"])
        if not sample_input_ids or len(sample_input_ids) != len(sample_labels):
            raise ValueError("每条样本必须非空，且 input_ids 与 labels 等长")
        # The start point has no preceding prediction from this sample; mask it so the shifted loss does not borrow the previous sample's output.
        sample_labels[0] = -100
        input_ids.extend(sample_input_ids)
        labels.extend(sample_labels)
        segment_ids.extend([segment_id] * len(sample_input_ids))
        position_ids.extend(range(len(sample_input_ids)))
    # TODO 2: Construct the boundary-isolated causal attention mask
    attention_allowed = [
        [query_segment == key_segment and key_position <= query_position for key_segment, key_position in zip(segment_ids, position_ids)]
        for query_segment, query_position in zip(segment_ids, position_ids)
    ]
    return {"input_ids": input_ids, "labels": labels, "segment_ids": segment_ids, "position_ids": position_ids, "attention_allowed": attention_allowed}


def evaluate_length_curriculum_stage(
    baseline: Dict[str, object], candidate: Dict[str, object], limits: Dict[str, float]
) -> Dict[str, object]:
    """Judge whether to enter the next stage by score change, finiteness, failure count, and resource limits."""
    baseline_required = {"long_context_score", "short_context_score", "supervised_tokens_per_optimizer_step"}
    candidate_required = baseline_required | {"loss_finite", "gradients_finite", "failed_runs", "peak_memory_gb", "cost_per_supervised_token"}
    limit_required = {"min_long_context_gain", "max_short_context_regression", "max_failed_runs", "max_peak_memory_gb", "max_cost_per_supervised_token"}
    if baseline_required - baseline.keys() or candidate_required - candidate.keys() or limit_required - limits.keys():
        raise ValueError("序列长度课程比较缺少必要字段")
    for field in ("long_context_score", "short_context_score"):
        if not all(math.isfinite(float(row[field])) for row in (baseline, candidate)):
            raise ValueError("质量指标必须为有限数")
    for row in (baseline, candidate):
        count = row["supervised_tokens_per_optimizer_step"]
        if type(count) is not int or count <= 0:
            raise ValueError("每步有效监督词元数必须为正整数")
    if type(candidate["failed_runs"]) is not int or candidate["failed_runs"] < 0:
        raise ValueError("失败次数必须为非负整数")
    for field in ("peak_memory_gb", "cost_per_supervised_token"):
        value = float(candidate[field])
        if not math.isfinite(value) or value < 0:
            raise ValueError("资源观测必须为非负有限数")
    if any(not math.isfinite(float(value)) or value < 0 for value in limits.values()):
        raise ValueError("阶段门槛必须为非负有限数")
    if type(limits["max_failed_runs"]) is not int:
        raise ValueError("失败次数上限必须为整数")
    evidence = {
        "token_budget_matches": baseline["supervised_tokens_per_optimizer_step"] == candidate["supervised_tokens_per_optimizer_step"],
        "long_context_gain": float(candidate["long_context_score"]) - float(baseline["long_context_score"]),
        "short_context_regression": float(baseline["short_context_score"]) - float(candidate["short_context_score"]),
    }
    gate_failures = [
        ("token_budget_mismatch", not evidence["token_budget_matches"]),
        ("insufficient_long_context_gain", evidence["long_context_gain"] < limits["min_long_context_gain"]),
        ("short_context_regression", evidence["short_context_regression"] > limits["max_short_context_regression"]),
        ("nonfinite_loss", candidate["loss_finite"] is not True),
        ("nonfinite_gradients", candidate["gradients_finite"] is not True),
        ("failed_runs", int(candidate["failed_runs"]) > limits["max_failed_runs"]),
        ("peak_memory_budget", float(candidate["peak_memory_gb"]) > limits["max_peak_memory_gb"]),
        ("cost_budget", float(candidate["cost_per_supervised_token"]) > limits["max_cost_per_supervised_token"]),
    ]
    failed_gates = [name for name, failed in gate_failures if failed]
    return {"decision": "advance" if not failed_gates else "hold", "failed_gates": failed_gates, "evidence": evidence}
```

### Analysis

#### TODO 1: Apply the window policy

- The supervision length includes the answer and the supervised end marker. The remaining window determines how much of the target can be retained at most, and then the minimum retained amount and the maximum truncation ratio are checked at the same time; even if a sample fully fits into the window, it is still rejected when the supervision amount is insufficient.
- The answer computes the retained amount, the loss ratio, and the admission condition. The controlled truncation test checks both thresholds, the full-retention counterexample verifies that the minimum supervision amount cannot be skipped, and rejected records keep the `overflow` state from the window audit.

#### TODO 2: Isolate sample boundaries

- Causal attention satisfies both “belongs to the same sample” and “the key position is not later than the query position”. Position reset describes position semantics, and the attention mask controls the visible range; each has its own responsibility.
- The answer constructs the conjunction of the two conditions; the skeleton additionally masks the start label of each sample. The mask matrix test checks the visible range, and the shifted supervision counterexample checks that every prediction-target pair belongs to the same sample and confirms that the source labels are not modified.
<a id="framework-check"></a>

## Framework Conformance Check (Optional)

Using the same samples and window limit, compare the Step 4 teaching implementation with the tokens, labels, and boundary metadata produced by TRL `bfd` Packing and the padding-free batch processor. The CPU check does not replace verification of cross-sample attention isolation in a real training kernel.

| Object of the check | Step 4 teaching implementation | Mature framework CPU path | Common input and passing condition |
| --- | --- | --- | --- |
| Packing capacity | Check the capacity and sample conservation after concatenation | TRL `pack_dataset(strategy="bfd")` | Use the same samples and window limit; every row is not over-long, and each sample appears exactly once |
| Tokens and labels | Concatenate tokens and labels sample by sample | TRL `pack_dataset` output | Use the same samples; the per-sample token order and internal labels are preserved, and start labels are masked according to the supervision boundary |
| Sample boundaries | Compute boundaries from each sample length and generate position indices | TRL padding-free batch processor | Use the same Packed Row; the length sum, position reset, and start-label masking are consistent |
| Kernel metadata | Derive cumulative boundaries and indices from the sample segments | TRL padding-free batch fields | Use the same `seq_lengths`; the cumulative boundaries and sample indices are consistent, and no ordinary Attention Mask is generated |

```python
from collections import Counter
from importlib.metadata import version

try:
    import torch
    from datasets import Dataset
    from trl import pack_dataset
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    def check_long_context_framework_conformance():
        """Check the TRL Packing layout against the boundary isolation contract of this section."""
        max_length = 6
        source_examples = [
            {"input_ids": [11, 12, 13, 14], "labels": [-100, -100, 13, 14]},
            {"input_ids": [21, 22, 23], "labels": [21, 22, 23]},
            {"input_ids": [31, 32], "labels": [-100, 32]},
        ]
        packed_dataset = pack_dataset(
            Dataset.from_list(source_examples),
            seq_length=max_length,
            strategy="bfd",
        )
        packed_rows = [packed_dataset[index] for index in range(len(packed_dataset))]

        # `bfd` reorders and concatenates samples; only after restoring the segments according to `seq_lengths` can sample conservation be checked.
        reconstructed_samples = []
        for row in packed_rows:
            offset = 0
            for sequence_length in row["seq_lengths"]:
                end = offset + sequence_length
                reconstructed_samples.append({
                    "input_ids": row["input_ids"][offset:end],
                    "labels": row["labels"][offset:end],
                })
                offset = end

        # The order of Packed Rows is not part of the contract; a multiset is used to compare only whether each sample is fully preserved.
        def sample_counter(samples):
            """Ignore the concatenation order and compare sample contents and their occurrence counts."""
            return Counter(
                (tuple(sample["input_ids"]), tuple(sample["labels"]))
                for sample in samples
            )

        # padding-free batching encodes the boundaries into positions, cumulative lengths, and sample indices rather than an ordinary Attention Mask.
        collator = DataCollatorForLanguageModeling(
            pad_token_id=0,
            padding_free=True,
        )
        framework_batch = collator(packed_rows)
        sequence_lengths = [
            sequence_length
            for row in packed_rows
            for sequence_length in row["seq_lengths"]
        ]
        expected_cu_seq_lens = [0]
        for sequence_length in sequence_lengths:
            expected_cu_seq_lens.append(expected_cu_seq_lens[-1] + sequence_length)
        expected_seq_idx = [
            sequence_index
            for sequence_index, sequence_length in enumerate(sequence_lengths)
            for _ in range(sequence_length)
        ]
        manual_contract = build_boundary_isolated_packing(reconstructed_samples)

        checks = {
            "packed_rows_within_capacity": all(
                len(row["input_ids"]) <= max_length
                and sum(row["seq_lengths"]) == len(row["input_ids"])
                for row in packed_rows
            ),
            "sample_identity_preserved": sample_counter(reconstructed_samples) == sample_counter(source_examples),
            "token_order_preserved": framework_batch["input_ids"].tolist()[0] == manual_contract["input_ids"],
            "internal_labels_and_boundary_mask_match": framework_batch["labels"].tolist()[0] == manual_contract["labels"],
            "position_ids_reset": framework_batch["position_ids"].tolist()[0] == manual_contract["position_ids"],
            "cumulative_boundaries_match": framework_batch["cu_seq_lens_q"].tolist() == expected_cu_seq_lens
            and framework_batch["cu_seq_lens_k"].tolist() == expected_cu_seq_lens,
            "sequence_indices_match": framework_batch["seq_idx"].tolist()[0] == expected_seq_idx,
            "boundary_labels_masked": all(
                framework_batch["labels"][0, start].item() == -100
                for start in expected_cu_seq_lens[:-1]
            ),
            "padding_free_fields_present": "attention_mask" not in framework_batch
            and framework_batch["max_length_q"] == max(sequence_lengths)
            and framework_batch["max_length_k"] == max(sequence_lengths),
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise AssertionError(f"框架一致性核对失败：{failed_checks}")
        return {
            "status": "passed",
            "versions": {
                "datasets": version("datasets"),
                "trl": version("trl"),
            },
            "checks": checks,
            "packing_strategy": "bfd",
            "max_length": max_length,
            "packed_row_lengths": [len(row["input_ids"]) for row in packed_rows],
            "sequence_lengths": sequence_lengths,
        }

    framework_check = check_long_context_framework_conformance()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — sequence length and training resource curves

The CPU problems confirm the length distribution, the window budget, and the Packing decisions; the GPU experiment first fixes the real model, the batch, and the input semantics to sweep sequence lengths, then fixes the original samples and the effective supervised tokens to compare padding and boundary-isolated Packing.

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| How a longer sequence changes training resources | Window, coverage, and stage comparison conditions | Time of real-model backward, time per token, and the memory curve |
| Whether Packing reduces wasted computation after preserving sample boundaries | Token ledger of padding and Packing | Fix the original samples and effective supervised tokens, and compare processed tokens, throughput, memory, and boundary isolation |

### 5.1 Environment and fixed workload

This experiment uses [`PT-SFT-CUDA`](../gpu_environment_assets.md#pt-sft-cuda). For the first run, complete the [post-training experiment Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart) first; if the environment already exists, you only need to pass the Profile pre-check and launch JupyterLab from the same interpreter. For the page, workload, and result status, see the [post-training optimization experiment asset table](../topic_discussion/post_training_optimization/experiment_assets.md).

| Configuration layer | Fixed conditions in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | `PT-SFT-CUDA`; a single NVIDIA GPU; reference memory 8 GiB | Stop the experiment when the pre-check fails |
| Model / data source | `Qwen/Qwen2.5-0.5B`; built-in fixed text | Automatically fix the model commit; this experiment does not download a dataset |
| Workload | Length curve: batch 1, lengths 128 / 256 / 512; Packing: 4 fixed samples | Increment the workload version after changing the length matrix, the sample lengths, or the repeat counts |
| Paired variable | The length curve changes only the sequence length; the Packing comparison changes only the padding / boundary-isolated organization | Keep the model, dtype, SDPA backend, original samples, random seed, and hardware consistent |
| Measurement method | Loss and gradient finiteness, effective supervised tokens, processed tokens, forward / backward time, throughput, and peak memory | Packing must first pass the label boundary and cross-sample attention isolation checks |
| Result asset | `benchmarks/results/pt_long_context/pt-long-context_<run_label>.json` | Formal re-measurement uses a unique label and keeps the old results |

```python
RUN_MODE = "dry_run"  # Default dry_run: only register the plan; change to real_gpu to run the length curve and the Packing comparison.
RUN_LABEL = "default"  # Default default; formal re-measurement uses a unique label to avoid overwriting old results.
ENVIRONMENT_PROFILE = "PT-SFT-CUDA"  # Default PT-SFT-CUDA; a Profile pre-check with the same name must pass before running.
MODEL_ID = "Qwen/Qwen2.5-0.5B"  # Default base model; after changing it, results must not be merged directly with old ones.
MODEL_REVISION = "main"  # Default main; 5.2 resolves and records the actual model commit.
WORKLOAD_ID = "pt-long-context"  # Fixed workload identity.
WORKLOAD_VERSION = "v4"  # v4 adds allocator fluctuation tolerance to the memory trend check.
SEQUENCE_LENGTHS = [128, 256, 512]  # Default three token length points; adding lengths increases runtime and memory.
PACKING_SAMPLE_LENGTHS = [48, 96, 32, 64]  # Token lengths of the four fixed samples; padding and Packing reuse the same set of tokens.
BATCH_SIZE = 1  # Default 1; changing it changes both the token workload and the peak memory.
WARMUP_STEPS = 2  # Default 2 times; excluded from timing statistics.
REPEAT_STEPS = 10  # Default 10 times; used to reduce the effect of single-run GPU jitter on the median and P95.
MEMORY_TREND_TOLERANCE = 0.005  # Default 0.005; allows allocator fluctuation within 0.5% between adjacent length points.
ATTENTION_BACKEND = "sdpa"  # Default sdpa; after changing the backend, results cannot be merged directly with this workload.
SEED = 42  # Default 42; fixes the model and input construction.
LOCAL_FILES_ONLY = False  # Default False; change to True when the same commit is already cached and you are running offline.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/pt_long_context/{WORKLOAD_ID}_{RUN_LABEL}.json"  # Repository-relative path derived from the run label.
```

### 5.2 Execute and save JSON

5.2 first constructs three length points from the same model snapshot, then constructs padding and boundary-isolated Packing from the same set of original samples. The two groups of experiments are timed separately; before each measurement, gradients are cleared and the peak memory statistics are reset.

```python
import gc
import platform
import time

import torch
from tools.notebook_runtime import failure_record, package_version, resolve_model_commit, save_json
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot, gradient_l2_norm, median_and_p95

REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH
result = {
    "schema_version": "post-training-mechanism-gpu/v1", "semantic_id": "PT-LONG-CONTEXT",
    "environment_profile": ENVIRONMENT_PROFILE, "run_mode": RUN_MODE, "run_label": RUN_LABEL,
    "framework": {"python": platform.python_version(), "torch": torch.__version__, "transformers": package_version("transformers")},
    "hardware": {"cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda},
    "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": None},
    "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "sequence_lengths": SEQUENCE_LENGTHS, "packing_sample_lengths": PACKING_SAMPLE_LENGTHS, "batch_size": BATCH_SIZE, "warmup_steps": WARMUP_STEPS, "repeat_steps": REPEAT_STEPS, "memory_trend_tolerance": MEMORY_TREND_TOLERANCE, "attention_backend": ATTENTION_BACKEND, "seed": SEED},
    "measurements": [], "packing_comparison": [], "failure": None, "evidence_level": "dry_run", "decision": "not_measured",
}
execution_stage = "environment_preflight"
if RUN_MODE == "real_gpu":
    model = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu，但 CUDA 不可用")
        if not SEQUENCE_LENGTHS or sorted(set(SEQUENCE_LENGTHS)) != SEQUENCE_LENGTHS or min(SEQUENCE_LENGTHS) <= 1:
            raise ValueError("SEQUENCE_LENGTHS 必须是严格递增且大于 1 的唯一长度列表")
        if len(PACKING_SAMPLE_LENGTHS) < 2 or min(PACKING_SAMPLE_LENGTHS) <= 1:
            raise ValueError("PACKING_SAMPLE_LENGTHS 至少包含两个大于 1 的样本长度")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        execution_stage = "revision_and_model"
        model_commit, revision_source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=LOCAL_FILES_ONLY)
        result["model"].update({"resolved_commit": model_commit, "resolution_source": revision_source})
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY)
        seed_ids = tokenizer("Long context training must preserve supervision while controlling memory and time.", add_special_tokens=False)["input_ids"]
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype, attn_implementation=ATTENTION_BACKEND).to(device)
        model.config.use_cache = False
        result["workload"]["parameter_dtype"] = str(dtype).replace("torch.", "")
        model.train()
        execution_stage = "length_matrix"
        for sequence_length in SEQUENCE_LENGTHS:
            repeated = (seed_ids * ((sequence_length + len(seed_ids) - 1) // len(seed_ids)))[:sequence_length]
            input_ids = torch.tensor([repeated] * BATCH_SIZE, dtype=torch.long, device=device)
            batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": input_ids.clone()}
            timings, losses, gradient_norms = [], [], []
            for step in range(WARMUP_STEPS + REPEAT_STEPS):
                model.zero_grad(set_to_none=True)
                if step == WARMUP_STEPS:
                    torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.autocast("cuda", dtype=dtype):
                    loss = model(**batch).loss
                loss.backward()
                torch.cuda.synchronize()
                if step >= WARMUP_STEPS:
                    timings.append((time.perf_counter() - started) * 1000)
                    losses.append(float(loss.detach().item()))
                    gradient_norms.append(gradient_l2_norm(model.parameters()))
            median_ms, p95_ms = median_and_p95(timings)
            result["measurements"].append({"sequence_length": sequence_length, "tokens_per_step": sequence_length * BATCH_SIZE, "median_step_ms": median_ms, "p95_step_ms": p95_ms, "median_ms_per_token": median_ms / (sequence_length * BATCH_SIZE), "losses": losses, "gradient_norms": gradient_norms, "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()), "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())})

        execution_stage = "packing_comparison"
        packing_texts = [
            "Explain why sample boundaries matter in supervised fine-tuning.",
            "Describe how padding changes the amount of work in a training batch.",
            "Give one invariant that a packed sequence must preserve.",
            "Summarize the difference between useful tokens and processed tokens.",
        ]
        sample_token_ids = []
        for text, target_length in zip(packing_texts, PACKING_SAMPLE_LENGTHS):
            base_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            expanded = (base_ids * ((target_length + len(base_ids) - 1) // len(base_ids)))[:target_length]
            sample_token_ids.append(expanded)

        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        padded_length = max(PACKING_SAMPLE_LENGTHS)
        padded_input_ids = torch.full((len(sample_token_ids), padded_length), pad_token_id, dtype=torch.long, device=device)
        padded_attention_mask = torch.zeros_like(padded_input_ids)
        padded_labels = torch.full_like(padded_input_ids, -100)
        for row, token_ids in enumerate(sample_token_ids):
            length = len(token_ids)
            padded_input_ids[row, :length] = torch.tensor(token_ids, dtype=torch.long, device=device)
            padded_attention_mask[row, :length] = 1
            padded_labels[row, :length] = padded_input_ids[row, :length]
            padded_labels[row, 0] = -100
        padded_batch = {"input_ids": padded_input_ids, "attention_mask": padded_attention_mask, "labels": padded_labels}

        packed_ids = torch.tensor([sum(sample_token_ids, [])], dtype=torch.long, device=device)
        total_packed_length = packed_ids.shape[1]
        packed_labels = packed_ids.clone()
        packed_position_ids = torch.empty_like(packed_ids)
        segment_ids = torch.empty(total_packed_length, dtype=torch.long, device=device)
        packed_attention_mask = torch.full((1, 1, total_packed_length, total_packed_length), torch.finfo(dtype).min, dtype=dtype, device=device)
        segment_starts, offset = [], 0
        for segment_id, token_ids in enumerate(sample_token_ids):
            segment_starts.append(offset)
            end = offset + len(token_ids)
            packed_labels[0, offset] = -100
            packed_position_ids[0, offset:end] = torch.arange(len(token_ids), device=device)
            segment_ids[offset:end] = segment_id
            local_causal = torch.tril(torch.ones((len(token_ids), len(token_ids)), dtype=torch.bool, device=device))
            packed_attention_mask[0, 0, offset:end, offset:end].masked_fill_(local_causal, 0.0)
            offset = end
        packed_batch = {"input_ids": packed_ids, "attention_mask": packed_attention_mask, "position_ids": packed_position_ids, "labels": packed_labels}

        def measure_training_batch(candidate_name, candidate_batch):
            timings, losses, gradient_norms = [], [], []
            for step in range(WARMUP_STEPS + REPEAT_STEPS):
                model.zero_grad(set_to_none=True)
                if step == WARMUP_STEPS:
                    torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.autocast("cuda", dtype=dtype):
                    loss = model(**candidate_batch).loss
                loss.backward()
                torch.cuda.synchronize()
                if step >= WARMUP_STEPS:
                    timings.append((time.perf_counter() - started) * 1000)
                    losses.append(float(loss.detach().item()))
                    gradient_norms.append(gradient_l2_norm(model.parameters()))
            median_ms, p95_ms = median_and_p95(timings)
            effective_tokens = int(candidate_batch["labels"][:, 1:].ne(-100).sum().item())
            processed_tokens = int(candidate_batch["input_ids"].numel())
            return {"candidate": candidate_name, "processed_tokens": processed_tokens, "effective_supervised_tokens": effective_tokens, "padding_tokens": processed_tokens - sum(PACKING_SAMPLE_LENGTHS), "padding_ratio": 1.0 - sum(PACKING_SAMPLE_LENGTHS) / processed_tokens, "median_step_ms": median_ms, "p95_step_ms": p95_ms, "effective_tokens_per_second": effective_tokens / (median_ms / 1000.0), "losses": losses, "gradient_norms": gradient_norms, "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()), "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}

        result["packing_comparison"].append(measure_training_batch("padding", padded_batch))
        result["packing_comparison"].append(measure_training_batch("boundary_isolated_packing", packed_batch))
        cross_segment = segment_ids[:, None].ne(segment_ids[None, :])
        packing_checks = {
            "same_effective_supervised_tokens": result["packing_comparison"][0]["effective_supervised_tokens"] == result["packing_comparison"][1]["effective_supervised_tokens"],
            "segment_start_labels_masked": bool(packed_labels[0, segment_starts].eq(-100).all().item()),
            "position_ids_reset": bool(packed_position_ids[0, segment_starts].eq(0).all().item()),
            "cross_sample_attention_blocked": bool((packed_attention_mask[0, 0][cross_segment] < 0).all().item()),
        }
        result["packing_checks"] = packing_checks
        finite = all(torch.isfinite(torch.tensor(item["losses"] + item["gradient_norms"])).all().item() for item in result["measurements"])
        packing_finite = all(torch.isfinite(torch.tensor(item["losses"] + item["gradient_norms"])).all().item() for item in result["packing_comparison"])
        memory_trend_passed = all(right["peak_allocated_bytes"] >= left["peak_allocated_bytes"] * (1 - MEMORY_TREND_TOLERANCE) for left, right in zip(result["measurements"], result["measurements"][1:]))
        result["length_checks"] = {"finite_losses_and_gradients": finite, "memory_non_decreasing_with_tolerance": memory_trend_passed, "memory_trend_tolerance": MEMORY_TREND_TOLERANCE}
        passed = finite and packing_finite and memory_trend_passed and all(packing_checks.values())
        result.update({"hardware": cuda_hardware_snapshot(), "evidence_level": "real_model_length_and_packing_mechanism_benchmark", "decision": "accept_mechanism" if passed else "tune"})
    except Exception as error:
        result["failure"] = failure_record(execution_stage, error)
        result["evidence_level"] = "failed_real_gpu_attempt"
        result["decision"] = "reject_until_fixed"
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
elif RUN_MODE == "dry_run":
    result["decision"] = "ready_to_measure"
else:
    raise ValueError("RUN_MODE 只能是 dry_run 或 real_gpu")
save_json(OUTPUT_PATH, result)
print(OUTPUT_PATH)
print(result["decision"], result["failure"])
```

### 5.3 Read the length curve and the Packing comparison

First check the failure stage and the model commit, then read the length curve and the effective supervised tokens, processed tokens, boundary checks, throughput, and peak memory of padding / boundary-isolated Packing.

```python
import json
if not OUTPUT_PATH.exists():
    print(f"尚未找到结果文件：{OUTPUT_PATH}")
else:
    record = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    print(json.dumps({key: record.get(key) for key in ("run_label", "model", "failure", "evidence_level", "decision")}, ensure_ascii=False, indent=2))
    for item in record.get("measurements", []):
        print({key: item.get(key) for key in ("sequence_length", "tokens_per_step", "median_step_ms", "p95_step_ms", "median_ms_per_token", "peak_allocated_bytes", "peak_reserved_bytes")})
    print("长度趋势检查", record.get("length_checks"))
    print("Packing 边界检查", record.get("packing_checks"))
    for item in record.get("packing_comparison", []):
        print({key: item.get(key) for key in ("candidate", "processed_tokens", "effective_supervised_tokens", "padding_ratio", "median_step_ms", "p95_step_ms", "effective_tokens_per_second", "peak_allocated_bytes")})
```

### 5.4 Interpret length, Packing, and resource evidence

First check `failure`, the model commit, and the fixed conditions of the two experiment groups. The length curve is used to judge how resources change with length; Packing can explain differences in throughput and memory only after the effective supervised tokens are identical, sample start labels are masked, position indices are reset, and cross-sample attention is blocked. The `rtx5070ti_length_packing_v4` measurement on an RTX 5070 Ti has passed the length trend and all four Packing boundary checks.

| Observation item | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and comparability | `failure`, model commit, sequence lengths, packing sample lengths | No failure; lengths 128 / 256 / 512, four fixed Packing samples | The current matrix can be reviewed |
| Length mechanism | `tokens_per_step`, `gradient_norms`, `length_checks` | All three length points have finite gradients; the memory trend passes under the 0.5% tolerance | The small allocation fluctuation from 256→512 is no longer misjudged as a mechanism failure |
| Packing correctness | `packing_checks`, `effective_supervised_tokens` | All four checks pass; both candidates have 236 effective supervised tokens | The performance difference comes from sample organization, not from a change in supervision amount |
| Resources and performance | Processed tokens, `median_step_ms`, effective Token/s, peak memory | 384→240 tokens; 63.4→48.8 ms; 3724→4835 Token/s; highest peak allocation about 2.90 GiB | Boundary-isolated Packing reduces the processed volume by 37.5%, the median time by about 23%, and improves effective throughput by about 30% |
| Evidence and decision | `evidence_level`, `decision` | `accept_mechanism` | Accept the current Packing mechanism evidence; do not treat the loss on repeated text as task quality |
## Related Reading

After completing the length distribution, the context budget, and the CPU observations, you can continue reading about long-context methods, memory actions, and real fine-tuning projects.

- [LongLoRA original paper: Efficient Fine-tuning of Long-Context Large Language Models](https://arxiv.org/abs/2309.12307)
- [Hugging Face Transformers: long-text generation documentation](https://huggingface.co/docs/transformers/main/en/llm_tutorial)
- [32. SFT Dataset Contract and Leakage Audit](./32_Data_Engineering_for_SFT.md)
- [42. Activation Offload](./42_Activation_Offload.md)
- [62. Instruction Fine-Tuning Project](./62_Instruction_Fine_Tuning_Project.md)
