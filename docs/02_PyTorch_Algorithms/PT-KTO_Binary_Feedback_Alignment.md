# PT-KTO. Binary Feedback Alignment | 二元反馈对齐

**Difficulty:** Hard | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `post-training alignment`, `KTO`, `binary feedback` | **Audience:** learners of training mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PT-KTO_Binary_Feedback_Alignment.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

DPO requires a paired preferred and non-preferred response under the same prompt, but real feedback often arrives as a single like, dislike, or acceptance result. KTO uses response-level binary labels directly and builds the update objective from the log-probability shift of the current policy relative to the reference policy. After completing this section, you should be able to distinguish paired preferences from unpaired feedback, explain how the KL baseline provides a comparison anchor for the shift, and verify that the positive and negative sample weights do not quietly change the training objective.

**Keywords:** `KTO`, `binary feedback`, `reference policy`, `KL baseline`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** by default use [`BASE-CPU`](../guide.md#base-cpu) and run [the Step 4 problem and tests](#mechanism-practice).
- **Framework check:** to check the TRL KTO loss entry point, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); this environment already contains the basic exercise dependencies, so you can run the [framework conformance check](#framework-check) directly after completing Step 4.

---
## Prerequisite Reading

- [13 SFT Supervision Boundary](./13_SFT_Training_Loop.md): the reference policy comes from a fixed SFT baseline.
- [17 DPO](./17_DPO_Loss_Tutorial.md): compare paired preferences with single binary feedback.
- [50 Preference Data and Evaluation](./50_Preference_Data_and_Evaluation.md): first fix the feedback source, the label meaning, and the data split.

---
## Step 1: How a single feedback replaces a paired preference

Each sample consists of a prompt $x$, a response $y$, and a binary label $c\in\{1,0\}$; $c=1$ means desirable and $c=0$ means undesirable. KTO does not require preparing both a positive and a negative response for the same prompt, so unpaired feedback such as likes, dislikes, and acceptance results can enter training directly. This change only removes the pairing requirement; it does not remove data governance: labels must point at a complete response, prompts and responses must not repeat across splits, and the acceptance criteria within the same feedback source must stay stable.

![Comparison of the data shapes of DPO paired preferences and KTO single binary feedback](../public/02_PyTorch_Algorithms/pt_kto_binary_feedback.svg)

| Data shape | Required fields | What it can express | Main risk |
|:---|:---|:---|:---|
| Paired preference | prompt, chosen, rejected | Relative preference within the same context | Pairing cost and response leakage |
| Binary feedback | prompt, response, label | Whether a single response is accepted | Label-ratio imbalance and drift in feedback meaning |
| Mixed feedback sources | prompt, response, label, source | Acceptance results from different channels | Different sources use the same label for different meanings |
## Step 2: How the policy shift becomes positive and negative sample losses

First aggregate the token log-probabilities within the response. Let $\pi_\theta$ denote the current policy, $y_{<t}$ the response prefix before position $t$, and $m_t\in\{0,1\}$ marks the valid positions in the response; the prompt, Padding, and positions after EOS do not participate in the sum. The response sequence score of the current policy is:

$$s_\theta(x,y)=\sum_t m_t\log\pi_\theta(y_t\mid x,y_{<t}).$$

Let $s_{ref}(x,y)$ denote the response sequence score that the fixed reference policy obtains over the same token range. The sequence-level shift between the current policy and the reference policy is:

$$d_\theta(x,y)=s_\theta(x,y)-s_{ref}(x,y).$$

KTO also uses KL samples that are independent of the current binary-label batch to estimate the average policy shift. Suppose that batch contains $B_{KL}$ prompt—response pairs, and $(x_j^{KL},y_j^{KL})$ denotes the $j$-th sample; then the non-negative baseline is:

$$z_{KL}=\max\left(0,\frac{1}{B_{KL}}\sum_{j=1}^{B_{KL}}d_\theta(x_j^{KL},y_j^{KL})\right),$$

$z_{KL}$ stops the gradient before entering the objective and cannot be constructed from the ratio of the current positive and negative labels or from the test set. $\beta>0$ controls the shift scale; positive samples want $d_\theta$ above the baseline, and negative samples want it below the baseline:

$$\ell^+(d)=1-\sigma(\beta(d-z_{KL})),\qquad \ell^-(d)=1-\sigma(\beta(z_{KL}-d)).$$

Here $\sigma$ is the sigmoid. The Reference and the KL baseline only provide comparison anchors and do not receive the gradient of the current objective.
## Step 3: How the class weights, batch reduction, and diagnostics work together

The training loss selects $\ell^+$ or $\ell^-$ according to the label, then multiplies by the desirable and undesirable weights respectively. Let $B$ be the current training batch size, $c_i\in\{0,1\}$ the binary label of the $i$-th response, and $w_+,w_->0$ the two class weights; the batch objective weights each sample and then takes the mean:

$$\mathcal L_{KTO}=\frac{1}{B}\sum_{i=1}^{B}\left[c_iw_+\ell^+(d_i)+(1-c_i)w_-\ell^-(d_i)\right].$$

The per-sample weighted losses are then averaged over the batch to obtain $\mathcal L_{KTO}$. This interface makes per-class diagnostics convenient, and it also requires the caller to explicitly perform the Batch reduction. Class weights express the sampling ratio or the cost of errors and should not automatically be equated with the inverse class frequency. Besides the total loss, you should also record the number of positive and negative samples separately, the class means of the implicit reward $r_i=\beta d_i$, and the difference between the two class rewards; otherwise a change in the class ratio may be misjudged as a policy improvement.

![Binary labels form the KTO loss through the policy shift, the KL baseline, and the class weights](../public/02_PyTorch_Algorithms/pt_kto_loss_path.svg)

| Check item | Normal behavior | Must stop or redo |
|:---|:---|:---|
| Positive sample direction | Increasing $d_\theta$ lowers the positive sample loss | The positive and negative label directions are reversed |
| Negative sample direction | Decreasing $d_\theta$ lowers the negative sample loss | The Reference participates in the gradient update |
| Class weights | Only the contribution of the corresponding class changes | Comparing different runs without recording the weights and class counts |
| KL baseline | Estimated independently, truncated to be non-negative, and gradient-stopped | Constructing the baseline from the current labels or the test set |
| Reward diagnostics | Recording the positive and negative means and their difference separately | Looking only at the mixed total loss |
<a id="mechanism-practice"></a>

## Step 4: Implement the KTO binary feedback loss

The problem area reproduces the KTO objective using token log-probabilities, a response mask, reference policy scores, and binary labels. The skeleton provides input validation and the batch report; learners complete the response score, the independent KL baseline, the positive and negative sample objective, and the batch diagnostics. The tests cover variable-length responses, non-finite padding, negative baseline truncation, a single class, and invalid labels.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Aggregate the response score<br>`aggregate_response_logps` | Aggregate the valid tokens in each response | Same mask shape and every response non-empty | Variable-length responses and non-finite Padding |
| TODO 2: Estimate the non-negative KL baseline<br>`estimate_kl_baseline` | Estimate the non-negative KL baseline from independent samples | Policy / Reference same shape; the result stops the gradient | Negative-mean truncation and gradient isolation |
| TODO 3: Compute the weighted binary objective<br>`kto_loss` | Compute the per-sample policy shift, the implicit reward, and the weighted loss | Reference and KL baseline stop the gradient; labels are 0/1; weights are positive | Exact values, two-sided weights, baseline effect, and gradient isolation |
| TODO 4: Summarize the class rewards<br>`summarize_kto_batch` | Compute the class reward means and the reward difference | A single-class batch does not fabricate the other class mean | All classes, positive only, negative only, and invalid labels |

```python
import torch
import torch.nn.functional as F
```


```python
import math

def aggregate_response_logps(token_logps, response_mask):
    """Aggregate the token log-probabilities of each response according to the response mask."""
    if token_logps.ndim != 2 or token_logps.shape != response_mask.shape:
        raise ValueError("token_logps 与 response_mask 必须是同形二维张量")
    if response_mask.dtype != torch.bool:
        raise ValueError("response_mask 必须是布尔张量")
    mask = response_mask
    if torch.any(mask.sum(dim=-1) == 0):
        raise ValueError("每条回答至少需要一个有效 Token")
    if not torch.isfinite(token_logps[mask]).all():
        raise ValueError("有效回答位置的 token_logps 必须为有限数")
    # TODO 1: Only aggregate the tokens inside the response mask.
    raise NotImplementedError("TODO 1：聚合回答对数概率")


def estimate_kl_baseline(policy_kl_logps, reference_kl_logps):
    """Estimate a gradient-stopped non-negative baseline from independent KL samples."""
    if policy_kl_logps.ndim != 1 or policy_kl_logps.shape != reference_kl_logps.shape:
        raise ValueError("KL 样本的策略与参考得分必须是同形一维张量")
    if policy_kl_logps.numel() == 0:
        raise ValueError("KL 样本不能为空")
    if not torch.isfinite(policy_kl_logps).all() or not torch.isfinite(reference_kl_logps).all():
        raise ValueError("KL 样本必须为有限数")
    # TODO 2: Compute the average policy shift, truncate it to be non-negative, and stop the gradient.
    raise NotImplementedError("TODO 2：估计 KL 基线")


def kto_loss(policy_logps, reference_logps, desirable, kl_baseline=0.0, beta=0.1, desirable_weight=1.0, undesirable_weight=1.0):
    """Return the per-sample KTO loss and the implicit reward."""
    if policy_logps.ndim != 1 or policy_logps.numel() == 0 or policy_logps.shape != reference_logps.shape or policy_logps.shape != desirable.shape:
        raise ValueError("策略、参考与标签必须是同形非空一维张量")
    parameters = [float(beta), float(desirable_weight), float(undesirable_weight)]
    if any(not math.isfinite(value) or value <= 0 for value in parameters):
        raise ValueError("beta 与类别权重必须为正有限数")
    if not torch.isfinite(policy_logps).all() or not torch.isfinite(reference_logps).all():
        raise ValueError("策略与参考回答得分必须为有限数")
    if not torch.all((desirable == 0) | (desirable == 1)):
        raise ValueError("desirable 只能包含 0 或 1")
    labels = desirable.bool()
    # TODO 3: Compute the gradient-stopped comparison quantity, the implicit reward, and the weighted per-sample loss.
    # log_ratios = ???  # Policy—Reference sequence score difference; the Reference does not receive gradients.
    # baseline = ???  # Scalar on the same device and of the same type as log_ratios, and does not receive gradients.
    # implicit_rewards = ???  # Per-sample policy shift after beta scaling.
    # losses = ???  # Select the oppositely directed sigmoid objective according to labels and apply the two-sided weights.
    raise NotImplementedError("TODO 3：构造 KTO 损失")
    return losses, implicit_rewards


def summarize_kto_batch(implicit_rewards, desirable):
    """Summarize the label counts, class reward means, and reward difference of a KTO batch."""
    if implicit_rewards.ndim != 1 or implicit_rewards.shape != desirable.shape:
        raise ValueError("implicit_rewards 与 desirable 必须是同形一维张量")
    if not torch.isfinite(implicit_rewards).all():
        raise ValueError("implicit_rewards 必须为有限数")
    if not torch.all((desirable == 0) | (desirable == 1)):
        raise ValueError("desirable 只能包含 0 或 1")
    labels = desirable.bool()
    desirable_values = implicit_rewards[labels]
    undesirable_values = implicit_rewards[~labels]
    # TODO 4: Compute the two class means and the reward difference; return None for a missing class instead of fabricating a mean.
    # desirable_mean = ???  # None when there are no positive samples.
    # undesirable_mean = ???  # None when there are no negative samples.
    # margin = ???  # Computed only when both class means exist.
    raise NotImplementedError("TODO 4：汇总 KTO 批次")
    return {
        "desirable_count": desirable_values.numel(),
        "undesirable_count": undesirable_values.numel(),
        "desirable_reward_mean": desirable_mean,
        "undesirable_reward_mean": undesirable_mean,
        "reward_margin": margin,
    }
```

## Tests

```python
def test_kto_aggregation_and_contract():
    token_logps = torch.tensor([[-1.0, -2.0, -float("inf")], [-0.5, -1.5, -2.0]])
    mask = torch.tensor([[True, True, False], [False, True, True]])
    assert torch.allclose(aggregate_response_logps(token_logps, mask), torch.tensor([-3.0, -3.5]))
    try:
        aggregate_response_logps(torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.bool))
    except ValueError:
        return
    raise AssertionError("空回答必须被拒绝")


def test_kto_kl_baseline():
    policy = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
    reference = torch.tensor([-2.0, -2.0, -2.0], requires_grad=True)
    baseline = estimate_kl_baseline(policy, reference)
    assert torch.allclose(baseline, torch.tensor(0.0))
    assert not baseline.requires_grad, "KL 基线必须停止梯度"
    positive = estimate_kl_baseline(policy + 2.0, reference)
    assert torch.allclose(positive, torch.tensor(2.0))


def test_kto_direction_weights_and_gradients():
    policy = torch.tensor([-1.0, -3.0, -0.8, -2.8], requires_grad=True)
    reference = torch.full((4,), -2.0, requires_grad=True)
    labels = torch.tensor([1, 0, 1, 0])
    baseline = torch.tensor(0.25, requires_grad=True)
    beta, positive_weight, negative_weight = 0.1, 2.0, 3.0
    losses, rewards = kto_loss(
        policy, reference, labels, kl_baseline=baseline, beta=beta,
        desirable_weight=positive_weight, undesirable_weight=negative_weight,
    )
    log_ratios = policy.detach() - reference.detach()
    expected_rewards = beta * log_ratios
    expected_positive = 1.0 - torch.sigmoid(beta * (log_ratios - baseline.detach()))
    expected_negative = 1.0 - torch.sigmoid(beta * (baseline.detach() - log_ratios))
    expected_losses = torch.where(
        labels.bool(), positive_weight * expected_positive, negative_weight * expected_negative
    )
    assert losses.shape == rewards.shape == (4,) and torch.isfinite(losses).all()
    assert torch.allclose(rewards, expected_rewards)
    assert torch.allclose(losses, expected_losses)
    assert torch.allclose(losses.mean(), expected_losses.mean())
    no_baseline = kto_loss(
        policy, reference, labels, kl_baseline=0.0, beta=beta,
        desirable_weight=positive_weight, undesirable_weight=negative_weight,
    )[0]
    assert not torch.allclose(losses, no_baseline), "损失必须使用独立 KL 基线"
    assert losses[0] > kto_loss(policy + torch.tensor([1.0, 0.0, 0.0, 0.0]), reference, labels, kl_baseline=baseline, beta=beta, desirable_weight=positive_weight, undesirable_weight=negative_weight)[0][0]
    assert losses[1] > kto_loss(policy + torch.tensor([0.0, -1.0, 0.0, 0.0]), reference, labels, kl_baseline=baseline, beta=beta, desirable_weight=positive_weight, undesirable_weight=negative_weight)[0][1]
    losses.mean().backward()
    assert policy.grad is not None and reference.grad is None and baseline.grad is None


def test_kto_batch_summary():
    rewards = torch.tensor([0.4, -0.2, 0.2, -0.6])
    labels = torch.tensor([1, 0, 1, 0])
    summary = summarize_kto_batch(rewards, labels)
    assert summary["desirable_count"] == summary["undesirable_count"] == 2
    assert abs(summary["desirable_reward_mean"] - 0.3) < 1e-6
    assert abs(summary["reward_margin"] - 0.7) < 1e-6
    only_positive = summarize_kto_batch(torch.tensor([0.1, 0.2]), torch.ones(2, dtype=torch.long))
    assert only_positive["undesirable_reward_mean"] is None and only_positive["reward_margin"] is None
    only_negative = summarize_kto_batch(torch.tensor([-0.1, -0.3]), torch.zeros(2, dtype=torch.long))
    assert only_negative["desirable_reward_mean"] is None and only_negative["reward_margin"] is None
    try:
        summarize_kto_batch(torch.tensor([0.1, 0.2]), torch.tensor([0, 2]))
    except ValueError:
        return
    raise AssertionError("批次诊断必须拒绝非二元标签")


def test_kto_input_checks():
    values = torch.zeros(2)
    try:
        kto_loss(values, values, torch.tensor([1, 2]))
    except ValueError:
        pass
    else:
        raise AssertionError("非二元标签必须被拒绝")
    invalid_calls = [
        lambda: kto_loss(values, values, torch.tensor([1, 0]), beta=0.0),
        lambda: kto_loss(values, values, torch.tensor([1, 0]), kl_baseline=torch.tensor([0.0, 0.1])),
        lambda: kto_loss(torch.tensor([float("nan"), 0.0]), values, torch.tensor([1, 0])),
        lambda: estimate_kl_baseline(torch.tensor([float("inf")]), torch.zeros(1)),
        lambda: aggregate_response_logps(torch.zeros(1, 2), torch.ones(1, 2)),
    ]
    for call in invalid_calls:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("非法 KTO 数值、基线或掩码必须被拒绝")


def run_kto_tests():
    test_kto_aggregation_and_contract()
    test_kto_kl_baseline()
    test_kto_direction_weights_and_gradients()
    test_kto_batch_summary()
    test_kto_input_checks()
    print("✅ KTO 回答聚合、KL 基线、标签方向、批次诊断与梯度隔离通过。")


run_kto_tests()
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you are running in Colab and get stuck without any idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
import math


import math


def aggregate_response_logps(token_logps, response_mask):
    """Aggregate the token log-probabilities of each response according to the response mask."""
    if token_logps.ndim != 2 or token_logps.shape != response_mask.shape:
        raise ValueError("token_logps 与 response_mask 必须是同形二维张量")
    if response_mask.dtype != torch.bool:
        raise ValueError("response_mask 必须是布尔张量")
    mask = response_mask
    if torch.any(mask.sum(dim=-1) == 0):
        raise ValueError("每条回答至少需要一个有效 Token")
    if not torch.isfinite(token_logps[mask]).all():
        raise ValueError("有效回答位置的 token_logps 必须为有限数")
    return token_logps.masked_fill(~mask, 0.0).sum(dim=-1)


def estimate_kl_baseline(policy_kl_logps, reference_kl_logps):
    """Estimate a gradient-stopped non-negative baseline from independent KL samples."""
    if policy_kl_logps.ndim != 1 or policy_kl_logps.shape != reference_kl_logps.shape:
        raise ValueError("KL 样本的策略与参考得分必须是同形一维张量")
    if policy_kl_logps.numel() == 0:
        raise ValueError("KL 样本不能为空")
    if not torch.isfinite(policy_kl_logps).all() or not torch.isfinite(reference_kl_logps).all():
        raise ValueError("KL 样本必须为有限数")
    return (policy_kl_logps - reference_kl_logps).mean().clamp_min(0.0).detach()


def kto_loss(policy_logps, reference_logps, desirable, kl_baseline=0.0, beta=0.1, desirable_weight=1.0, undesirable_weight=1.0):
    """Return the per-sample KTO loss and the implicit reward."""
    if policy_logps.ndim != 1 or policy_logps.numel() == 0 or policy_logps.shape != reference_logps.shape or policy_logps.shape != desirable.shape:
        raise ValueError("策略、参考与标签必须是同形非空一维张量")
    parameters = [float(beta), float(desirable_weight), float(undesirable_weight)]
    if any(not math.isfinite(value) or value <= 0 for value in parameters):
        raise ValueError("beta 与类别权重必须为正有限数")
    if not torch.isfinite(policy_logps).all() or not torch.isfinite(reference_logps).all():
        raise ValueError("策略与参考回答得分必须为有限数")
    if not torch.all((desirable == 0) | (desirable == 1)):
        raise ValueError("desirable 只能包含 0 或 1")
    labels = desirable.bool()
    log_ratios = policy_logps - reference_logps.detach()
    baseline = torch.as_tensor(kl_baseline, dtype=log_ratios.dtype, device=log_ratios.device).detach()
    if baseline.numel() != 1 or not torch.isfinite(baseline):
        raise ValueError("kl_baseline 必须是有限标量")
    implicit_rewards = beta * log_ratios
    losses = torch.where(
        labels,
        desirable_weight * (1.0 - torch.sigmoid(beta * (log_ratios - baseline))),
        undesirable_weight * (1.0 - torch.sigmoid(beta * (baseline - log_ratios))),
    )
    return losses, implicit_rewards


def summarize_kto_batch(implicit_rewards, desirable):
    """Summarize the label counts, class reward means, and reward difference of a KTO batch."""
    if implicit_rewards.ndim != 1 or implicit_rewards.shape != desirable.shape:
        raise ValueError("implicit_rewards 与 desirable 必须是同形一维张量")
    if not torch.isfinite(implicit_rewards).all():
        raise ValueError("implicit_rewards 必须为有限数")
    if not torch.all((desirable == 0) | (desirable == 1)):
        raise ValueError("desirable 只能包含 0 或 1")
    labels = desirable.bool()
    desirable_values = implicit_rewards[labels]
    undesirable_values = implicit_rewards[~labels]
    desirable_mean = desirable_values.mean().item() if desirable_values.numel() else None
    undesirable_mean = undesirable_values.mean().item() if undesirable_values.numel() else None
    margin = desirable_mean - undesirable_mean if desirable_mean is not None and undesirable_mean is not None else None
    return {
        "desirable_count": desirable_values.numel(),
        "undesirable_count": undesirable_values.numel(),
        "desirable_reward_mean": desirable_mean,
        "undesirable_reward_mean": undesirable_mean,
        "reward_margin": margin,
    }
```

### Analysis

#### TODO 1: Aggregate the response score

- The response score accumulates only the log-probabilities of the valid tokens; first zero out the invalid positions and then sum, rather than multiplying by the mask directly, because a masked `-inf` multiplied by zero still produces a non-finite value.
- `test_kto_aggregation_and_contract` checks the score with variable-length responses and `-inf` padding, and verifies that an empty response is rejected.

#### TODO 2: Estimate the non-negative KL baseline

- The average policy shift of independent samples may be negative because of the finite sample; truncate it to zero first and then stop the gradient, so that the baseline of that batch becomes a fixed comparison quantity rather than an additional trainable objective.
- `test_kto_kl_baseline` checks the zero baseline and the positive baseline separately and verifies that the baseline does not receive gradients; the caller guarantees the source of the independent samples, and the function cannot tell from the scores alone whether the samples are independent.

#### TODO 3: Compute the weighted binary objective

- Both the reference score and the KL baseline stop the gradient; positive samples want the policy shift above the baseline and negative samples want it below, and the two classes use sigmoid objectives in opposite directions, each multiplied by its own weight. The batch objective takes the mean of the weighted per-sample losses and does not divide by the sum of the weights.
- `test_kto_direction_weights_and_gradients` checks the hand-computed losses of the two classes, different weights, and a non-zero baseline, changes the positive and negative sample scores separately to verify the loss direction, and confirms that only the current policy receives gradients.

#### TODO 4: Summarize the class rewards

- Compute the mean of the implicit reward for the two classes separately, and compute the reward difference only when both classes exist; a missing class returns `None`, and zero cannot be used to fabricate a comparison object.
- `test_kto_batch_summary` checks the means and the reward difference for both classes, and tests missing values with positive-only and negative-only batches; invalid labels must also be rejected.

<a id="framework-check"></a>

## Framework conformance check (optional)

Below, the controlled Policy, Reference, and independent KL samples are fed into TRL `KTOTrainer._compute_loss` to check the KL baseline, the binary labels, and the standard KTO loss, without downloading a model.

| Check item | Implementation in this section | TRL path | Pass condition |
|:---|:---|:---|:---|
| Response score | Sum of the response token log-probabilities | The Trainer aggregates the per-token log-probabilities | The sequence scores match |
| KL baseline | Mean shift of independent samples, non-negative truncation | `calculate_KL=True` | The controlled KL baseline matches |
| Binary objective | Select the positive or negative sigmoid loss according to the label | `loss_type='kto'` | The Batch loss matches under the same $\beta$, baseline, and weights |

```python
from collections import defaultdict
from importlib.metadata import version
from types import SimpleNamespace

try:
    from trl import KTOTrainer
except ImportError:
    framework_check = {"status": "skipped", "reason": "请使用 PT-CPU 环境运行本单元"}
else:
    class _LocalAccelerator:
        device = torch.device("cpu")

        @staticmethod
        def gather_for_metrics(value):
            return value

    class _ControlledPolicy:
        training = True

        def __init__(self, output):
            self.output = output

        def __call__(self, **kwargs):
            return self.output

    def check_kto_framework_conformance():
        """Check the binary feedback loss of this section against the internal TRL KTO loss entry point."""
        policy = torch.tensor([-1.0, -3.0, -0.8, -2.8])
        reference = torch.full((4,), -2.0)
        labels = torch.tensor([1, 0, 1, 0], dtype=torch.bool)
        beta = 0.1
        policy_kl = torch.tensor([0.4, 0.2, 0.3, 0.1])
        reference_kl = torch.zeros(4)
        baseline = estimate_kl_baseline(policy_kl, reference_kl)
        local_losses, _ = kto_loss(policy, reference, labels, kl_baseline=baseline, beta=beta)
        per_token_logps = policy[:, None].repeat(1, 2) / 2
        output = SimpleNamespace(
            log_probs=per_token_logps, entropy=torch.zeros_like(per_token_logps),
            mean_logits=torch.zeros_like(per_token_logps),
        )
        model = _ControlledPolicy(output)
        trainer = SimpleNamespace(
            model=model, accelerator=_LocalAccelerator(),
            _compute_kl_logps=lambda model, batch: policy_kl,
            aux_loss_enabled=False, precompute_ref_logps=True, calculate_KL=True,
            loss_type="kto", beta=beta, desirable_weight=1.0, undesirable_weight=1.0,
            _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
            _total_train_tokens=0, _tp_size=1,
        )
        inputs = {
            "label": labels,
            "input_ids": torch.zeros(4, 3, dtype=torch.long),
            "attention_mask": torch.ones(4, 3, dtype=torch.long),
            "completion_mask": torch.ones(4, 3, dtype=torch.long),
            "ref_logps": reference, "ref_KL_logps": reference_kl,
        }
        framework_loss = KTOTrainer._compute_loss(trainer, model, inputs, False)
        checks = {
            "sequence_sum_match": bool(torch.allclose(per_token_logps.sum(dim=1), policy)),
            "kl_baseline_match": bool(torch.allclose(baseline, torch.tensor(0.25))),
            "batch_loss_match": bool(torch.isclose(framework_loss, local_losses.mean(), atol=1e-6, rtol=1e-6).item()),
        }
        if not all(checks.values()):
            raise AssertionError(f"KTO 框架一致性核对失败：{checks}")
        return {
            "status": "passed", "versions": {"trl": version("trl")},
            "framework_path": "KTOTrainer._compute_loss", "checks": checks,
        }

    framework_check = check_kto_framework_conformance()

framework_check
```

## Related Reading

- [17 DPO](./17_DPO_Loss_Tutorial.md)
- [50 Preference Data and Evaluation](./50_Preference_Data_and_Evaluation.md)
- [TRL KTO Trainer](https://huggingface.co/docs/trl/kto_trainer)
- [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)