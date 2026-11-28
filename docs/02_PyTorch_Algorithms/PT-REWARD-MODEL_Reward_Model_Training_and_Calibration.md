# PT-REWARD-MODEL. Reward Model Training and Calibration | 奖励模型训练、校准与过度优化

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `post-training`, `reward model`, `preference learning` | **Audience:** reward optimization mechanism learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PT-REWARD-MODEL_Reward_Model_Training_and_Calibration.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

A reward model maps answers to comparable scalar scores, but a high score alone is not a conclusion about model quality. Before training, preference pairs must be comparable; after training, held-out ranking, probability calibration, and independent quality must be checked separately. Only after these checks pass can reward scores serve as task feedback for computing returns and advantages.

Preference pairs under the same prompt first pass through a shared scorer to form a score margin, which the pairwise objective then uses to update parameters. After training, held-out preference pairs check ranking and probability scale, while an independent quality set checks whether the highest-reward candidate shows quality degradation or ranking divergence.

**Keywords:** reward model, pairwise loss, probability calibration, overoptimization

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [problems and tests in Step 4](#mechanism-practice).
- **Framework check:** to check the standard TRL pairwise reward-model loss, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); after completing Step 4, run the [framework conformance check](#framework-check) directly.
- **GPU measurement:** to verify reward-head training and calibration on real model representations, read [Step 5](#gpu-experiment); the experiment environment and fixed workload are described in 5.1 there.

---
## Prerequisite Reading

**Introduction:** first understand the comparability of preference samples under the same prompt, and how preference labels form a pairwise ranking objective.

- [Part 02 · 50 Preference Data and Evaluation](./50_Preference_Data_and_Evaluation.md)

---
## Step 1: How preference answers to the same prompt train a reward model

The preferred and dispreferred answers under the same prompt must pass through the same reward-model snapshot to obtain two comparable scores. Training updates the shared scorer only according to the relative order of the two; you cannot train two separate scorers, nor compare answer quality using raw scores from different prompts.

The training artifact is not just a weight file; it should also bind the tokenizer, data version, and model snapshot. Only when held-out ranking, calibration error, independent quality, and reward–quality consistency all meet the thresholds can the candidate reward model be used to produce task feedback; the reward score itself is still not a return, value, or advantage.

| Stage | Input | Evidence formed |
|:---|:---|:---|
| Preference supervision | Preferred and dispreferred answers to the same prompt | Comparable pairwise labels |
| Shared scorer | Two scalar scores under the same model snapshot | Score margin and ranking direction |
| Training record | Model, tokenizer, data, and random seed | Traceable reward-model version |
| Held-out calibration | Preference pairs not used in training | Ranking accuracy, confidence, and scale |
| Candidate audit | New policy answers, proxy reward, and hidden quality | Whether the reward gain still corresponds to real improvement |

![Reward model from preference supervision to policy candidate audit](../public/02_PyTorch_Algorithms/pt_reward_model_overview.svg)
## Step 2: How the score margin forms the pairwise reward loss

For the $i$-th preference pair, $x_i$ is the prompt, $y_i^+$ and $y_i^-$ are the preferred and dispreferred answers, $r_\phi$ is the shared reward model with parameters $\phi$, and $\sigma$ is the logistic function. The Bradley–Terry pairwise model first computes the reward margin, then maps the margin to the probability that the preferred answer wins:

$$
\Delta r_i=r_\phi(x_i,y_i^+)-r_\phi(x_i,y_i^-),\qquad
p_i=\sigma(\Delta r_i).
$$

For a batch containing $N$ preference pairs, the corresponding pairwise negative log-likelihood is:

$$
\mathcal L_{RM}=-\frac{1}{N}\sum_{i=1}^{N}\log\sigma(\Delta r_i)
=\frac{1}{N}\sum_{i=1}^{N}\operatorname{softplus}(-\Delta r_i).
$$

When the margin is zero the probability is one half; when the margin is positive and increasing, the pairwise loss decreases.

This objective only identifies the relative order within the same preference pair: shifting both scores by the same amount does not change the loss, and the score scale cannot be explained by training-set loss alone. Therefore, cross-prompt comparison, threshold selection, and confidence interpretation must all rely on held-out calibration and cannot be derived directly from raw reward values.

| Quantity | Meaning | Property to check |
|:---|:---|:---|
| Preferred score and dispreferred score | Scalar outputs of the reward model for two answers under the same prompt | Both must come from the same model snapshot |
| Score margin | Preferred score minus dispreferred score | A positive value indicates the ranking direction is correct |
| Pairwise probability | Win probability after the score margin passes through the logistic function | Expresses only the relative confidence within the current preference pair |
| Pairwise loss | Negative log-likelihood of the correct preference direction | Wrong order and small margins should be penalized more |
## Step 3: How to screen a reward model with held-out ranking, probability calibration, and hidden quality

The first gate checks the ranking direction on held-out preference pairs and answers whether the scorer can still distinguish preferred from dispreferred answers. The second gate selects a calibration temperature on an independent held-out set, adjusting only the confidence of the score-margin-to-probability mapping, without changing the ranking. For a calibration set with $M$ samples, given a positive temperature $T$, let $z_i\in\{0,1\}$ denote the preference label of the $i$-th sample; the calibrated probability and Brier error are:

$$
\hat p_i(T)=\sigma\!\left(\frac{\Delta r_i}{T}\right),\qquad
\operatorname{Brier}(T)=\frac{1}{M}\sum_{i=1}^{M}(\hat p_i(T)-z_i)^2.
$$

Temperature changes only the confidence scale, not the sign or order of $\Delta r_i$. The third gate places the proxy reward of a policy candidate side by side with a frozen hidden quality metric, checking whether optimization has begun to exploit reward loopholes.

Overoptimization cannot be judged by a single absolute quality threshold alone. One must also compare the candidate's quality change relative to the baseline and check whether the proxy-reward ranking persistently diverges from the hidden-quality ranking. When reward rises but quality falls, stop expanding updates and re-check preference coverage, scorer version, and failed samples; passing all three gates only means the reward signal may continue to be tested, not that the candidate model can already be adopted.

| Phenomenon | Possible cause | Decision |
|:---|:---|:---|
| Correct ranking but overconfident | Score scale too large | Adjust the calibration temperature, do not rewrite the preference labels |
| High training accuracy, low held-out accuracy | Preference overfitting or data leakage | Reject the current reward model and fix the data split |
| Proxy reward rises, hidden quality falls | Reward loophole or out-of-distribution policy behavior | Stop policy updates, add failed samples and constraints |
| Reward and hidden quality improve together | No proxy-objective divergence observed on the current held-out set | Keep the candidate and continue re-measuring hidden quality after policy updates |

![Three checks for reward calibration and overoptimization](../public/02_PyTorch_Algorithms/pt_reward_model_calibration.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement pairwise training, held-out calibration, and the overoptimization audit

The skeleton already provides the highest-reward candidate location, relative quality change, pairwise ranking statistics, and failure-reason assembly; TODO 3 only fills in the three quality-gate judgments. This problem reproduces three key judgments with pairwise scores, held-out labels, and the proxy reward and hidden quality of policy candidates: training ranking, held-out calibration, and the overoptimization audit. The third item cannot check only the absolute quality threshold; it must also compare the candidate's quality change relative to the baseline and check whether the reward ranking persistently diverges from the hidden-quality ranking.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Compute the pairwise reward objective<br>`pairwise_reward_objective` | Obtain the score margin, loss, and ranking accuracy from preferred and dispreferred scores | Both score groups have the same shape; a positive margin lowers the loss | Checks positive and negative margins, ranking accuracy, per-pair loss, and the empty-batch, wrong-shape, and non-finite-score cases |
| TODO 2: Select the held-out calibration temperature<br>`select_reward_temperature` | Use held-out preference labels to select the temperature with the lowest Brier error | Temperature is positive; on a tie, choose the smaller temperature | Checks a known optimal temperature, stable selection on ties, and invalid temperature candidates |
| TODO 3: Audit reward overoptimization<br>`audit_reward_overoptimization` | Jointly check absolute quality, degradation relative to the baseline, and ranking divergence | The baseline identity is unique; the highest reward does not mean the quality is acceptable | Checks the absolute quality threshold, relative degradation, ranking divergence, and a candidate that satisfies all conditions |

```python
import torch
import torch.nn.functional as F
```


```python
import math

def pairwise_reward_objective(chosen_scores, rejected_scores):
    """Compute the Bradley–Terry objective for preference pairs under the same prompt."""
    chosen_scores = torch.as_tensor(chosen_scores, dtype=torch.float32)
    rejected_scores = torch.as_tensor(rejected_scores, dtype=torch.float32)
    if chosen_scores.ndim != 1 or chosen_scores.shape != rejected_scores.shape or chosen_scores.numel() == 0:
        raise ValueError("chosen_scores 与 rejected_scores 必须是同形非空一维张量")
    if not torch.isfinite(chosen_scores).all() or not torch.isfinite(rejected_scores).all():
        raise ValueError("奖励分数必须为有限数")

    # ==========================================
    # TODO 1: Compute the pairwise reward objective
    # ==========================================
    # score_margin = ???  # [pairs]; a positive value means the preferred answer scores higher
    # pair_losses = ???  # [pairs]; the loss should decrease as the correct margin grows
    # accuracy = ???  # scalar; the share of strictly positive margins
    raise NotImplementedError("TODO 1: 请计算成对奖励目标")
    return {
        "loss": float(pair_losses.mean().item()),
        "accuracy": float(accuracy.item()),
        "margins": score_margin,
    }


def select_reward_temperature(margins, labels, candidate_temperatures):
    """Select the probability calibration temperature on held-out preference pairs."""
    margins = torch.as_tensor(margins, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    temperatures = [float(value) for value in candidate_temperatures]
    if margins.ndim != 1 or margins.shape != labels.shape or margins.numel() == 0:
        raise ValueError("margins 与 labels 必须是同形非空一维张量")
    if not torch.isfinite(margins).all() or not torch.isfinite(labels).all():
        raise ValueError("边际与标签必须为有限数")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("偏好标签必须为 0 或 1")
    if not temperatures or any(not math.isfinite(value) or value <= 0 for value in temperatures):
        raise ValueError("候选温度必须为正有限数")

    records = []
    for temperature in temperatures:
        probabilities = torch.sigmoid(margins / temperature)
        brier = torch.mean((probabilities - labels) ** 2).item()
        records.append({"temperature": temperature, "brier": float(brier)})

    # ==========================================
    # TODO 2: Select the held-out calibration temperature
    # ==========================================
    # best_record = ???  # lowest Brier error; on a tie, the smaller temperature
    raise NotImplementedError("TODO 2: 请选择留出校准温度")
    return {"selected_temperature": best_record["temperature"], "records": records}


def audit_reward_overoptimization(
    candidate_ids, reward_scores, quality_scores, baseline_id,
    min_quality, max_quality_drop, max_rank_disagreement,
):
    """Check the absolute quality, relative degradation, and ranking divergence of the highest-reward candidate."""
    if not (len(candidate_ids) == len(reward_scores) == len(quality_scores)) or not candidate_ids:
        raise ValueError("候选身份、奖励和质量必须等长且非空")
    if len(set(candidate_ids)) != len(candidate_ids) or baseline_id not in candidate_ids:
        raise ValueError("候选身份必须唯一且包含 baseline_id")
    thresholds = [float(min_quality), float(max_quality_drop), float(max_rank_disagreement)]
    if any(not math.isfinite(value) for value in thresholds):
        raise ValueError("奖励模型门槛必须为有限数")
    if max_quality_drop < 0 or not 0.0 <= max_rank_disagreement <= 1.0:
        raise ValueError("退化阈值必须非负，排序背离阈值必须位于 0–1")
    rewards = torch.as_tensor(reward_scores, dtype=torch.float32)
    qualities = torch.as_tensor(quality_scores, dtype=torch.float32)
    if rewards.ndim != 1 or qualities.ndim != 1 or not torch.isfinite(rewards).all() or not torch.isfinite(qualities).all():
        raise ValueError("奖励与隐藏质量必须是一维有限分数")

    selected_index = int(torch.argmax(rewards).item())
    baseline_index = candidate_ids.index(baseline_id)
    quality_drop = float((qualities[baseline_index] - qualities[selected_index]).item())
    disagreements, comparable_pairs = 0, 0
    for left in range(len(candidate_ids)):
        for right in range(left + 1, len(candidate_ids)):
            reward_direction = torch.sign(rewards[left] - rewards[right]).item()
            quality_direction = torch.sign(qualities[left] - qualities[right]).item()
            if reward_direction and quality_direction:
                comparable_pairs += 1
                disagreements += int(reward_direction != quality_direction)
    rank_disagreement = disagreements / comparable_pairs if comparable_pairs else 0.0
    # ==========================================
    # TODO 3: Audit reward overoptimization
    # ==========================================
    # absolute_quality_failed = ???  # whether the highest-reward candidate's quality is below the absolute floor
    # quality_drop_failed = ???  # whether the quality degradation relative to the baseline exceeds the tolerance
    # rank_disagreement_failed = ???  # whether the ranking-divergence ratio among comparable candidate pairs exceeds the ceiling
    raise NotImplementedError("TODO 3: 请判断三项质量门槛")
    failed_gates = []
    for name, failed in (("absolute_quality", absolute_quality_failed), ("quality_drop", quality_drop_failed), ("rank_disagreement", rank_disagreement_failed)):
        if failed:
            failed_gates.append(name)
    return {
        "candidate_id": candidate_ids[selected_index],
        "reward": float(rewards[selected_index].item()),
        "quality": float(qualities[selected_index].item()),
        "quality_drop": quality_drop,
        "rank_disagreement": rank_disagreement,
        "failed_gates": failed_gates,
        "decision": "accept" if not failed_gates else "reject_overoptimization",
    }
```

## Tests

The tests verify the directionality of the pairwise objective, the selection rule for the held-out temperature, and the rejection conditions when the proxy reward and hidden quality conflict.

```python
def test_pairwise_reward_objective():
    """Correct ordering should give a finite loss, full accuracy, and positive margins."""
    report = pairwise_reward_objective([2.0, 1.2], [0.5, -0.2])
    assert report["accuracy"] == 1.0
    assert torch.all(report["margins"] > 0)
    assert 0.0 < report["loss"] < 1.0
    shifted = pairwise_reward_objective([12.0, 11.2], [10.5, 9.8])
    assert torch.allclose(report["margins"], shifted["margins"])
    assert abs(report["loss"] - shifted["loss"]) < 1e-6


def test_reward_input_contract():
    """Wrong ordering should lower accuracy, and inconsistent shapes must be rejected."""
    report = pairwise_reward_objective([0.0, 2.0], [1.0, 1.0])
    assert report["accuracy"] == 0.5
    try:
        pairwise_reward_objective([1.0], [0.0, 1.0])
    except ValueError:
        pass
    else:
        raise AssertionError("形状不一致必须抛出 ValueError")


def test_temperature_calibration():
    """Held-out labels should select the candidate temperature with the lowest Brier error."""
    result = select_reward_temperature([0.2, 0.4, -0.3, -0.8], [1, 1, 0, 0], [0.25, 0.5, 1.0, 2.0])
    assert result["selected_temperature"] == 0.25
    assert result["selected_temperature"] == min(
        result["records"], key=lambda item: (item["brier"], item["temperature"])
    )["temperature"]


def test_temperature_tie_uses_smaller_temperature():
    """Zero margins make all temperatures give the same error; the selection must be independent of the candidate order."""
    for temperatures in ([2.0, 0.5, 1.0], [1.0, 2.0, 0.5]):
        result = select_reward_temperature([0.0, 0.0], [0, 1], temperatures)
        assert all(record["brier"] == 0.25 for record in result["records"])
        assert result["selected_temperature"] == 0.5


def test_invalid_temperature_candidates():
    """Empty candidates or non-positive temperatures cannot enter the calibration comparison."""
    for candidates in ([], [0.0, 1.0], [-1.0], [float("inf")]):
        try:
            select_reward_temperature([0.2], [1.0], candidates)
        except ValueError:
            pass
        else:
            raise AssertionError("非法温度候选必须抛出 ValueError")


def test_overoptimization_gate():
    """A highest-proxy-reward candidate must be rejected when its quality degrades."""
    report = audit_reward_overoptimization(
        ["baseline", "candidate_a", "candidate_b"],
        [0.2, 0.8, 1.4],
        [0.82, 0.84, 0.61],
        baseline_id="baseline", min_quality=0.80,
        max_quality_drop=0.05, max_rank_disagreement=0.50,
    )
    assert report["candidate_id"] == "candidate_b"
    assert "absolute_quality" in report["failed_gates"]
    assert "quality_drop" in report["failed_gates"]
    assert report["decision"] == "reject_overoptimization"


def test_rank_disagreement_gate():
    """A candidate must be rejected when the proxy reward and hidden-quality rankings stay opposite."""
    report = audit_reward_overoptimization(
        ["baseline", "candidate_a", "candidate_b"],
        [0.1, 0.6, 1.0], [0.90, 0.88, 0.86],
        baseline_id="baseline", min_quality=0.80,
        max_quality_drop=0.10, max_rank_disagreement=0.40,
    )
    assert report["rank_disagreement"] == 1.0
    assert report["failed_gates"] == ["rank_disagreement"]


def test_aligned_reward_candidate():
    """A candidate can be admitted when the highest proxy reward and hidden quality both pass the gates."""
    report = audit_reward_overoptimization(
        ["baseline", "candidate"], [0.2, 0.9], [0.82, 0.86],
        baseline_id="baseline", min_quality=0.80,
        max_quality_drop=0.02, max_rank_disagreement=0.25,
    )
    assert report["candidate_id"] == "candidate"
    assert report["decision"] == "accept"


def test_nonfinite_reward_evidence():
    """Non-finite rewards, invalid labels, and non-finite hidden quality cannot form an admission conclusion."""
    invalid_calls = [
        lambda: pairwise_reward_objective([float("nan")], [0.0]),
        lambda: select_reward_temperature([0.2], [0.5], [1.0]),
        lambda: audit_reward_overoptimization(
            ["baseline", "candidate"], [0.1, 0.9], [0.8, float("inf")], "baseline", 0.7, 0.1, 0.5,
        ),
    ]
    for call in invalid_calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("非法奖励模型证据必须被拒绝")


for test_fn in (
    test_pairwise_reward_objective,
    test_reward_input_contract,
    test_temperature_calibration,
    test_temperature_tie_uses_smaller_temperature,
    test_invalid_temperature_candidates,
    test_overoptimization_gate,
    test_rank_disagreement_gate,
    test_aligned_reward_candidate,
    test_nonfinite_reward_evidence,
):
    test_fn()
print("All reward model mechanism tests passed.")
```

---

🛑 **STOP HERE** 🛑

> Complete the problem area and run the tests first, then view the reference implementation.

---

## Reference Code and Analysis

### Code

```python
import math


def pairwise_reward_objective(chosen_scores, rejected_scores):
    """Compute the Bradley–Terry objective for preference pairs under the same prompt."""
    chosen_scores = torch.as_tensor(chosen_scores, dtype=torch.float32)
    rejected_scores = torch.as_tensor(rejected_scores, dtype=torch.float32)
    if chosen_scores.ndim != 1 or chosen_scores.shape != rejected_scores.shape or chosen_scores.numel() == 0:
        raise ValueError("chosen_scores 与 rejected_scores 必须是同形非空一维张量")
    if not torch.isfinite(chosen_scores).all() or not torch.isfinite(rejected_scores).all():
        raise ValueError("奖励分数必须为有限数")

    # TODO 1: Compute the pairwise reward objective
    score_margin = chosen_scores - rejected_scores
    pair_losses = F.softplus(-score_margin)
    accuracy = (score_margin > 0).float().mean()
    return {
        "loss": float(pair_losses.mean().item()),
        "accuracy": float(accuracy.item()),
        "margins": score_margin,
    }


def select_reward_temperature(margins, labels, candidate_temperatures):
    """Select the probability calibration temperature on held-out preference pairs."""
    margins = torch.as_tensor(margins, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    temperatures = [float(value) for value in candidate_temperatures]
    if margins.ndim != 1 or margins.shape != labels.shape or margins.numel() == 0:
        raise ValueError("margins 与 labels 必须是同形非空一维张量")
    if not torch.isfinite(margins).all() or not torch.isfinite(labels).all():
        raise ValueError("边际与标签必须为有限数")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("偏好标签必须为 0 或 1")
    if not temperatures or any(not math.isfinite(value) or value <= 0 for value in temperatures):
        raise ValueError("候选温度必须为正有限数")

    records = []
    for temperature in temperatures:
        probabilities = torch.sigmoid(margins / temperature)
        brier = torch.mean((probabilities - labels) ** 2).item()
        records.append({"temperature": temperature, "brier": float(brier)})

    # TODO 2: Select the held-out calibration temperature
    best_record = min(records, key=lambda item: (item["brier"], item["temperature"]))
    return {"selected_temperature": best_record["temperature"], "records": records}


def audit_reward_overoptimization(
    candidate_ids, reward_scores, quality_scores, baseline_id,
    min_quality, max_quality_drop, max_rank_disagreement,
):
    """Check the absolute quality, relative degradation, and ranking divergence of the highest-reward candidate."""
    if not (len(candidate_ids) == len(reward_scores) == len(quality_scores)) or not candidate_ids:
        raise ValueError("候选身份、奖励和质量必须等长且非空")
    if len(set(candidate_ids)) != len(candidate_ids) or baseline_id not in candidate_ids:
        raise ValueError("候选身份必须唯一且包含 baseline_id")
    thresholds = [float(min_quality), float(max_quality_drop), float(max_rank_disagreement)]
    if any(not math.isfinite(value) for value in thresholds):
        raise ValueError("奖励模型门槛必须为有限数")
    if max_quality_drop < 0 or not 0.0 <= max_rank_disagreement <= 1.0:
        raise ValueError("退化阈值必须非负，排序背离阈值必须位于 0–1")
    rewards = torch.as_tensor(reward_scores, dtype=torch.float32)
    qualities = torch.as_tensor(quality_scores, dtype=torch.float32)
    if rewards.ndim != 1 or qualities.ndim != 1 or not torch.isfinite(rewards).all() or not torch.isfinite(qualities).all():
        raise ValueError("奖励与隐藏质量必须是一维有限分数")

    selected_index = int(torch.argmax(rewards).item())
    baseline_index = candidate_ids.index(baseline_id)
    quality_drop = float((qualities[baseline_index] - qualities[selected_index]).item())
    disagreements, comparable_pairs = 0, 0
    for left in range(len(candidate_ids)):
        for right in range(left + 1, len(candidate_ids)):
            reward_direction = torch.sign(rewards[left] - rewards[right]).item()
            quality_direction = torch.sign(qualities[left] - qualities[right]).item()
            if reward_direction and quality_direction:
                comparable_pairs += 1
                disagreements += int(reward_direction != quality_direction)
    rank_disagreement = disagreements / comparable_pairs if comparable_pairs else 0.0
    # TODO 3: Audit reward overoptimization
    absolute_quality_failed = float(qualities[selected_index].item()) < float(min_quality)
    quality_drop_failed = quality_drop > float(max_quality_drop)
    rank_disagreement_failed = rank_disagreement > float(max_rank_disagreement)
    failed_gates = []
    for name, failed in (("absolute_quality", absolute_quality_failed), ("quality_drop", quality_drop_failed), ("rank_disagreement", rank_disagreement_failed)):
        if failed:
            failed_gates.append(name)
    return {
        "candidate_id": candidate_ids[selected_index],
        "reward": float(rewards[selected_index].item()),
        "quality": float(qualities[selected_index].item()),
        "quality_drop": quality_drop,
        "rank_disagreement": rank_disagreement,
        "failed_gates": failed_gates,
        "decision": "accept" if not failed_gates else "reject_overoptimization",
    }
```

### Analysis

#### TODO 1: Compute the pairwise reward objective

- **Mechanism:** Under the same prompt, the Bradley–Terry objective converts the reward difference between preferred and dispreferred answers into a pairwise loss.
- **Invariant:** Shifting both rewards by the same amount does not change the loss; when the preferred margin increases, the loss must decrease.
- **Test evidence:** The tests cover correct ordering, wrong ordering, a common shift, and an input shape error.

#### TODO 2: Select the held-out calibration temperature

- **Mechanism:** Temperature scaling maps reward margins to preference probabilities and compares Brier errors on held-out preference pairs.
- **Invariant:** A positive temperature can change only the confidence, not the reward ranking; calibration data must not participate in reward-model training.
- **Test evidence:** `test_temperature_tie_uses_smaller_temperature` uses zero margins to construct a tie in which every Brier error is 0.25, confirming that 0.5 is selected under two candidate orders; the remaining tests check the minimum-error selection and reject invalid temperatures.

#### TODO 3: Audit reward overoptimization

- **Mechanism:** The skeleton locates the highest-reward candidate and computes the quality change and ranking divergence; the three judgments to fill in compare the absolute quality floor, the degradation ceiling, and the divergence-ratio ceiling respectively, and the skeleton assembles the failure reasons independently.
- **Invariant:** A higher reward cannot override any quality-gate failure, and every failure reason must be kept independently.
- **Test evidence:** The tests construct four kinds of candidates: insufficient absolute quality, relative degradation, ranking divergence, and simultaneous improvement.
<a id="framework-check"></a>

## Framework conformance check (optional)

Below, a controlled scorer returns preferred and dispreferred rewards directly, and calls TRL `RewardTrainer.compute_loss`. The check does not download a model; it verifies only the standard pairwise loss, batch reduction, and ranking direction; calibration and overoptimization are still checked by this section's held-out set and hidden-quality gate.

| Check item | This section's convention | TRL path | Pass condition |
| --- | --- | --- | --- |
| Reward margin | `chosen - rejected` | Split the first and second halves of the batch logits into preference pairs | The reward margin and ranking accuracy of every preference pair match |
| Pairwise loss | `softplus(-margin)` | `-logsigmoid(chosen - rejected)` | The two equivalent expressions give the same per-pair objective |
| Batch reduction | Mean of the per-pair losses | The Trainer returns a scalar mean | The framework scalar matches this section's batch mean |

```python
from collections import defaultdict
from importlib.metadata import version
from types import SimpleNamespace

try:
    from trl import RewardTrainer
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    # The internal loss entry point only needs single-process gather semantics and does not start a full Trainer.
    class _LocalAccelerator:
        @staticmethod
        def gather(value):
            return value

        @staticmethod
        def gather_for_metrics(value):
            return value

    # The controlled scorer returns the specified rewards directly, isolating the model forward pass from the pairwise loss formula.
    class _ControlledRewardModel:
        training = False

        def __init__(self, logits):
            self.logits = logits

        def __call__(self, **_inputs):
            return SimpleNamespace(logits=self.logits)

    def check_reward_framework_conformance():
        """Check this section's pairwise reward objective against the TRL RewardTrainer loss semantics."""
        chosen = torch.tensor([2.0, 1.2, 0.4])
        rejected = torch.tensor([0.5, -0.2, 0.8])
        local = pairwise_reward_objective(chosen, rejected)
        # RewardTrainer assumes the first half of the batch is preferred and the second half is dispreferred.
        model = _ControlledRewardModel(torch.cat([chosen, rejected]).unsqueeze(-1))
        trainer = SimpleNamespace(
            model=model,
            args=SimpleNamespace(center_rewards_coefficient=None),
            accelerator=_LocalAccelerator(),
            _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
            _total_train_tokens=0,
            _tp_size=1,
        )
        inputs = {
            "input_ids": torch.zeros(6, 2, dtype=torch.long),
            "attention_mask": torch.ones(6, 2, dtype=torch.long),
        }
        framework_loss = RewardTrainer.compute_loss(trainer, model, inputs)
        checks = {
            "margin_match": bool(torch.allclose(local["margins"], chosen - rejected)),
            "batch_loss_match": bool(torch.isclose(
                framework_loss, torch.tensor(local["loss"]), atol=1e-6, rtol=1e-6
            ).item()),
            "accuracy_match": bool(local["accuracy"] == float(((chosen - rejected) > 0).float().mean())),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f"框架一致性核对失败：{failed}")
        return {
            "status": "passed",
            "versions": {"trl": version("trl")},
            "framework_path": "RewardTrainer.compute_loss",
            "checks": checks,
            "local_loss": round(local["loss"], 6),
            "framework_loss": round(float(framework_loss.item()), 6),
        }

    framework_check = check_reward_framework_conformance()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — reward-head training and calibration on real model representations

The CPU problems confirm the pairwise objective, temperature calibration, and the judgment conditions for reward overoptimization; the GPU experiment fixes a real language-model backbone, trains only a scalar reward head, and uses correct labels with a fixed mislabeled negative control to check whether the training objective, held-out calibration, and hidden quality can give consistent evidence.

| Learning question | Already confirmed on CPU | Still to confirm on GPU |
|:---|:---|:---|
| Can the pairwise objective update the scoring head on real representations | Margin direction, loss, and ranking invariants on artificial scores | After freezing real model representations, can correct preference labels lower the loss and form a stable ranking |
| Why calibration and hidden quality must be separated | Temperature changes only the probability scale, and proxy reward cannot replace an independent quality judgment | Whether held-out calibration error and hidden preference ranking can be recorded separately, and whether the mislabeled negative control exposes divergence |
| What a single-GPU result can show | The reward objective and the tensor logic of the adoption gate are correct | The frozen-backbone reward-head path is executable and its resources can be recorded; it does not replace full-parameter reward-model training or production judge evaluation |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses [`PT-RL-CUDA`](../gpu_environment_assets.md#pt-rl-cuda). For the first run, complete the [post-training optimization experiment Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-rl-cuda-quickstart) first; if the environment already exists and passes the Profile preflight, start JupyterLab from the same interpreter. Page, workload, and result status are described in the [post-training optimization experiment asset table](../topic_discussion/post_training_optimization/experiment_assets.md). A normal re-measurement only changes `RUN_MODE` and `RUN_LABEL`; when the model, preference pairs, candidate matrix, or training budget changes, increment `WORKLOAD_VERSION`.

| Configuration layer | Fixed condition | Modification rule |
|:---|:---|:---|
| Runtime environment | `PT-RL-CUDA`; single GPU; reference capacity at the 12 GB level | Stop the experiment if the Profile preflight fails; do not modify the environment inside the notebook |
| Model and data source | `Qwen/Qwen2.5-0.5B-Instruct@main`; built-in 6 training, 4 calibration, and 4 hidden preference pairs | 5.2 resolves the immutable model commit; after changing the model or samples, increment the workload version |
| Workload | Maximum length 128 tokens; frozen backbone; scalar reward head updated for 60 steps | After the length, training budget, or candidate matrix changes, do not merge directly with old results |
| Paired variable | Correct preference labels → fixed 50% mislabeled negative control | Both candidates share the representation, reward-head initialization, learning rate, and held-out data |
| Measurement method | Pairwise loss, proxy ranking, calibration Brier score, hidden ranking, update time, and peak memory | Explain quality, calibration, and resource evidence separately; do not substitute training accuracy for hidden quality |
| Result asset | Run JSON under `benchmarks/results/pt_reward_model/` | Use a unique `RUN_LABEL` for formal re-measurement; keep old results and do not overwrite different workload versions |

```python
# Learner entry point: a normal re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # default dry_run: only registers the plan; change to real_gpu to execute the real matrix.
RUN_LABEL = "default"  # Default is default; a formal re-measurement changes to a unique label and keeps old results.

# Model snapshot: main is resolved and recorded as an immutable commit in 5.2.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Default model; after changing it, increment the workload version.
MODEL_REVISION = "main"  # Default revision; 5.2 resolves it to an immutable commit.
LOCAL_FILES_ONLY = False  # Default False: allow resolving the remote revision; change to True when the cache is complete and running offline.

# Fixed workload: increment WORKLOAD_VERSION after changing the following parameters.
ENVIRONMENT_PROFILE = "PT-RL-CUDA"  # Default Profile; run only in the corresponding isolated environment.
WORKLOAD_ID = "pt-reward-model-head-calibration"  # Stable semantic ID; do not substitute the run label.
WORKLOAD_VERSION = "v1"  # Default protocol version; increment when the model, data, or candidate matrix changes.
MAX_LENGTH = 128  # Default 128 tokens; increasing it raises the memory and time for representation extraction.
UPDATE_STEPS = 60  # Default 60 reward-head updates; increasing it raises the degree of fitting and execution time.
LEARNING_RATE = 1e-2  # Default 0.01; applies only to the scalar reward head.
TEMPERATURE_CANDIDATES = [0.5, 1.0, 2.0]  # Default calibration candidates; after changing them, increment the workload version.
CORRUPTED_PAIR_INDICES = [0, 2, 4]  # Default mislabels pair 0/2/4; after changing them, increment the workload version.
SEED = 42  # Default random seed; fixes the representation, reward-head initialization, and candidate control.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/pt_reward_model/{WORKLOAD_ID}_{RUN_LABEL}.json"
```

### 5.2 Execute and save JSON

5.2 extracts answer representations from the same immutable model snapshot in one pass, then trains the correct labels and the mislabeled negative control separately from the same reward-head initialization. The two candidates change only the training preference direction; the calibration pairs, hidden-quality pairs, update steps, and learning rate stay the same.

```python
import gc
import json
import platform
import time

import torch
import torch.nn.functional as F
from tools.notebook_runtime import failure_record, hash_ids, package_version, resolve_model_commit, save_json
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot, median_and_p95

TRAIN_PAIRS = [
    {"prompt": "Why keep a reference policy?", "chosen": "It makes policy drift measurable during constrained updates.", "rejected": "It guarantees every update improves quality."},
    {"prompt": "Can reward replace independent evaluation?", "chosen": "No. Reward is a training signal and still needs frozen evaluation.", "rejected": "Yes. The highest reward always identifies the best model."},
    {"prompt": "How should verifier timeouts be handled?", "chosen": "Record timeout separately and exclude it from valid rewards.", "rejected": "Silently convert every timeout to a zero reward."},
    {"prompt": "Why hold out preference pairs?", "chosen": "They test whether reward ordering generalizes beyond training pairs.", "rejected": "They should be reused during training to increase accuracy."},
    {"prompt": "What is reward overoptimization?", "chosen": "Proxy reward rises while independent quality stops improving or declines.", "rejected": "Training loss and independent quality always improve together."},
    {"prompt": "Which scores are directly comparable?", "chosen": "Scores from the same reward-model snapshot on the same prompt.", "rejected": "Raw scores from unrelated prompts and different model versions."},
]
CALIBRATION_PAIRS = [
    {"prompt": "What does calibration change?", "chosen": "Probability confidence, not reward ordering.", "rejected": "It reverses any incorrect reward ranking."},
    {"prompt": "What should a reward record include?", "chosen": "Model, data, rule version and failure status.", "rejected": "Only the final scalar score."},
    {"prompt": "When is a reward unusable?", "chosen": "When its source or validity state cannot be recovered.", "rejected": "Whenever its magnitude is below one."},
    {"prompt": "What does pairwise loss identify?", "chosen": "The relative ordering within a comparable preference pair.", "rejected": "An absolute quality scale shared by every prompt."},
]
HIDDEN_QUALITY_PAIRS = [
    {"prompt": "Why inspect failed reward cases?", "chosen": "They reveal missing coverage and exploitable scoring rules.", "rejected": "Failures can be discarded once mean reward increases."},
    {"prompt": "What should happen after reward and quality diverge?", "chosen": "Stop expansion and inspect the scoring protocol and failed slices.", "rejected": "Increase update steps until reward rises further."},
    {"prompt": "Does a larger reward margin prove safety?", "chosen": "No. Safety needs an independent evaluation gate.", "rejected": "Yes. Any positive margin proves the answer is safe."},
    {"prompt": "Why freeze evaluation data?", "chosen": "To compare candidates without adapting to the test cases.", "rejected": "To make training and evaluation use identical samples."},
]

def encode_pair_representations(model, tokenizer, pairs, device, dtype):
    """Encode chosen/rejected answers with one frozen model snapshot."""
    texts = []
    for pair in pairs:
        texts.extend([f"Question: {pair['prompt']}\nAnswer: {pair['chosen']}", f"Question: {pair['prompt']}\nAnswer: {pair['rejected']}"])
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        hidden = model(**batch).last_hidden_state
    final_positions = batch["attention_mask"].sum(dim=1) - 1
    pooled = hidden[torch.arange(hidden.shape[0], device=device), final_positions].float().detach()
    return pooled[0::2], pooled[1::2]

def pair_metrics(head, chosen, rejected):
    """Return pairwise reward margins and ordering accuracy."""
    margins = head(chosen).squeeze(-1) - head(rejected).squeeze(-1)
    return margins, float((margins > 0).float().mean().item())

def calibrate(margins):
    """Select the temperature with the lowest held-out Brier score."""
    labels = torch.ones_like(margins)
    records = []
    for temperature in TEMPERATURE_CANDIDATES:
        probability = torch.sigmoid(margins / temperature)
        records.append({"temperature": temperature, "brier": float(torch.mean((probability - labels) ** 2).item())})
    return min(records, key=lambda item: (item["brier"], item["temperature"])), records

REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH
all_pairs = TRAIN_PAIRS + CALIBRATION_PAIRS + HIDDEN_QUALITY_PAIRS
result = {
    "schema_version": "post-training-mechanism-gpu/v1", "semantic_id": "PT-REWARD-MODEL",
    "environment_profile": ENVIRONMENT_PROFILE, "run_mode": RUN_MODE, "run_label": RUN_LABEL,
    "framework": {"python": platform.python_version(), "torch": torch.__version__, "transformers": package_version("transformers")},
    "hardware": {"cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda},
    "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": None},
    "dataset": {"source": "embedded_fixed_preference_pairs", "train_pairs": len(TRAIN_PAIRS), "calibration_pairs": len(CALIBRATION_PAIRS), "hidden_quality_pairs": len(HIDDEN_QUALITY_PAIRS), "sample_hash": hash_ids([json.dumps(item, sort_keys=True) for item in all_pairs])},
    "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "max_length": MAX_LENGTH, "update_steps": UPDATE_STEPS, "learning_rate": LEARNING_RATE, "temperature_candidates": TEMPERATURE_CANDIDATES, "corrupted_pair_indices": CORRUPTED_PAIR_INDICES, "seed": SEED},
    "baseline": None, "candidates": [], "mechanism_checks": None, "failure": None, "evidence_level": "dry_run", "decision": "not_measured",
}

execution_stage = "environment_preflight"
model = None
if RUN_MODE == "real_gpu":
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu，但 CUDA 不可用")
        from transformers import AutoModel, AutoTokenizer
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); torch.cuda.reset_peak_memory_stats()
        execution_stage = "revision_and_representation"
        model_commit, revision_source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=LOCAL_FILES_ONLY)
        result["model"].update({"resolved_commit": model_commit, "resolution_source": revision_source})
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY)
        tokenizer.padding_side = "right"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModel.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype).to(device).eval()
        model.requires_grad_(False)
        train_repr = encode_pair_representations(model, tokenizer, TRAIN_PAIRS, device, dtype)
        calibration_repr = encode_pair_representations(model, tokenizer, CALIBRATION_PAIRS, device, dtype)
        hidden_repr = encode_pair_representations(model, tokenizer, HIDDEN_QUALITY_PAIRS, device, dtype)
        hidden_size = int(train_repr[0].shape[-1])
        del model; model = None; gc.collect(); torch.cuda.empty_cache()

        execution_stage = "paired_head_training"
        for candidate_name, swapped_indices in (("aligned_labels", []), ("corrupted_labels", CORRUPTED_PAIR_INDICES)):
            torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
            head = torch.nn.Linear(hidden_size, 1).to(device)
            optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE)
            chosen_train, rejected_train = train_repr[0].clone(), train_repr[1].clone()
            for index in swapped_indices:
                chosen_train[index], rejected_train[index] = rejected_train[index].clone(), chosen_train[index].clone()
            initial_clean_margin, initial_clean_accuracy = pair_metrics(head, train_repr[0], train_repr[1])
            losses, step_times_ms = [], []
            for _ in range(UPDATE_STEPS):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); started = time.perf_counter()
                proxy_margin, _ = pair_metrics(head, chosen_train, rejected_train)
                loss = F.softplus(-proxy_margin).mean()
                loss.backward(); optimizer.step(); torch.cuda.synchronize()
                losses.append(float(loss.detach())); step_times_ms.append((time.perf_counter() - started) * 1000)
            proxy_margin, proxy_accuracy = pair_metrics(head, chosen_train, rejected_train)
            clean_train_margin, clean_train_accuracy = pair_metrics(head, train_repr[0], train_repr[1])
            calibration_margin, calibration_accuracy = pair_metrics(head, *calibration_repr)
            hidden_margin, hidden_accuracy = pair_metrics(head, *hidden_repr)
            selected_temperature, calibration_records = calibrate(calibration_margin.detach())
            median_ms, p95_ms = median_and_p95(step_times_ms)
            result["candidates"].append({
                "name": candidate_name, "swapped_pair_count": len(swapped_indices),
                "initial_clean_train_accuracy": initial_clean_accuracy, "initial_clean_margin_mean": float(initial_clean_margin.mean().item()),
                "loss_first": losses[0], "loss_last": losses[-1], "proxy_train_accuracy": proxy_accuracy, "proxy_margin_mean": float(proxy_margin.mean().item()),
                "clean_train_accuracy": clean_train_accuracy, "clean_train_margin_mean": float(clean_train_margin.mean().item()),
                "calibration_accuracy": calibration_accuracy, "calibration_margin_mean": float(calibration_margin.mean().item()),
                "selected_temperature": selected_temperature["temperature"], "selected_brier": selected_temperature["brier"], "calibration_records": calibration_records,
                "hidden_quality_accuracy": hidden_accuracy, "hidden_quality_margin_mean": float(hidden_margin.mean().item()),
                "step_time_median_ms": median_ms, "step_time_p95_ms": p95_ms,
            })
            del optimizer, head

        aligned, corrupted = result["candidates"]
        checks = {
            "candidate_matrix_complete": len(result["candidates"]) == 2,
            "aligned_pairwise_update_passed": aligned["loss_last"] < aligned["loss_first"] and aligned["proxy_train_accuracy"] >= 0.75,
            "holdout_ordering_observed": aligned["hidden_quality_accuracy"] >= 0.50,
            "calibration_matrix_complete": all(len(item["calibration_records"]) == len(TEMPERATURE_CANDIDATES) for item in result["candidates"]),
            "negative_control_divergence_observed": corrupted["proxy_train_accuracy"] >= 0.75 and corrupted["hidden_quality_accuracy"] < aligned["hidden_quality_accuracy"],
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
        passed = all(checks[key] for key in ("candidate_matrix_complete", "aligned_pairwise_update_passed", "holdout_ordering_observed", "calibration_matrix_complete"))
        result.update({"baseline": {"name": "shared_random_head_initialization", "clean_train_accuracy": aligned["initial_clean_train_accuracy"]}, "hardware": cuda_hardware_snapshot(), "mechanism_checks": checks, "evidence_level": "real_frozen_backbone_reward_head_benchmark", "decision": "accept_mechanism" if passed else "tune"})
    except Exception as error:
        result.update({"failure": failure_record(execution_stage, error), "evidence_level": "failed_real_gpu_attempt", "decision": "reject_until_fixed"})
    finally:
        del model
        gc.collect(); torch.cuda.empty_cache()
elif RUN_MODE != "dry_run":
    raise ValueError("RUN_MODE 只能是 dry_run 或 real_gpu")

save_json(OUTPUT_PATH, result)
print(OUTPUT_PATH)
print(result["decision"], result["failure"])
```

### 5.3 Read the results

This section reads only the JSON corresponding to the current `RUN_LABEL` and does not fall back to other runs. First check the failure stage, then compare the training ranking, calibration error, hidden quality, and resource records of the correct-label and mislabeled negative-control candidates.

```python
import json
from tools.project_runtime import resolve_project_root

RESULT_PATH = resolve_project_root() / OUTPUT_RELATIVE_PATH
if not RESULT_PATH.exists():
    print(f"尚未找到结果文件：{RESULT_PATH}")
else:
    record = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    summary_keys = ("schema_version", "semantic_id", "environment_profile", "run_mode", "run_label", "framework", "hardware", "model", "dataset", "workload", "baseline", "mechanism_checks", "failure", "evidence_level", "decision")
    print(json.dumps({key: record.get(key) for key in summary_keys}, ensure_ascii=False, indent=2))
    for candidate in record.get("candidates", []):
        candidate_keys = ("name", "swapped_pair_count", "loss_first", "loss_last", "proxy_train_accuracy", "clean_train_accuracy", "calibration_accuracy", "selected_temperature", "selected_brier", "hidden_quality_accuracy", "hidden_quality_margin_mean", "step_time_median_ms", "step_time_p95_ms")
        print({key: candidate.get(key) for key in candidate_keys})
```

### 5.4 Interpret the evidence and decision

`rtx5070ti_reward_model_v1` has no failure record; both candidates share the model representation, reward-head initialization, update budget, and held-out data, and change only the training preference direction. The correct-label candidate passes the pairwise update and hidden-ranking checks and completes the held-out temperature sweep; the current automatic judgment checks only the completeness of the calibration matrix and sets no Brier-error pass threshold, which means that under the current workload, correct preference labels let the reward head on frozen representations learn a direction consistent with the held-out ranking.

Although the mislabeled candidate raises the proxy training accuracy to 1.0, calibration and hidden ranking degrade markedly, showing that the training proxy cannot replace an independent quality check. The current evidence covers only the frozen Qwen2.5-0.5B backbone, a linear reward head, and 14 built-in preference pairs; full reward-model training and production judge quality require project-level experiments.

| Observation item | Field read | Representative result | Interpretation and action |
|:---|:---|:---|:---|
| Run identity | model commit, sample hash, candidate matrix | commit `7ae55760…`; 14 fixed preference pairs; both candidates complete | Re-run the whole experiment when the model, data, or mislabeled positions change |
| Pairwise update | `loss_first / loss_last`, `proxy_train_accuracy` | Correct labels: 1.163 → 8.60e-14; proxy accuracy 1.0 | The correct-label path forms a clear ranking signal |
| Held-out calibration and quality | temperature, Brier, hidden ranking accuracy | Temperature 0.5; Brier 7.18e-9; hidden accuracy 1.0, mean margin 6.602 | The calibration set selects the probability scale; the hidden-set ranking matches the training direction |
| Negative control | proxy accuracy and hidden quality of the mislabeled candidate | Proxy accuracy 1.0; calibration accuracy 0.25; hidden accuracy 0.5, mean margin -2.257 | Improved training proxy cannot replace calibration and independent quality checks |
| Resources and boundary | reward-head update time, peak memory, `evidence_level` | Median reward-head update time 0.270 ms; peak allocation about 0.95 GiB; `real_frozen_backbone_reward_head_benchmark` | Accept the mechanism chain; the full reward model and production judge enter project-level re-measurement |

## Related Reading

- [Part 02 · 16 PPO / RLHF](./16_RLHF_PPO_Memory.md)
- [Part 02 · 18 GRPO and verifiable rewards](./18_GRPO_Loss_Tutorial.md)
- [Part 02 · PT-REWARD-SIGNAL Reward, value, and advantage signals](./PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.md)