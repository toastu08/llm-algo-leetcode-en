# 18. GRPO Loss Tutorial | 组相对策略优化与可验证奖励

**Difficulty:** Medium-Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `post-training alignment`, `GRPO`, `RLVR` | **Audience:** learners who already understand the basics of preference and policy optimization

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

A single prompt can often be sampled into multiple candidate responses. Group Relative Policy Optimization (GRPO) first compares candidate rewards within the same group, then feeds the relative advantages into a clipped policy update, thereby reducing the dependence on an explicit value model.

GRPO specifies how the policy is updated, while reinforcement learning with verifiable rewards (RLVR) specifies how rewards are produced by answer checking, code execution, or the terminal state of an environment; the two are not the same concept. This section builds the mechanism chain of “candidate group—verifier reward—intra-group advantage—constrained update” and examines why training results cannot be adopted directly when rewards show no difference, verifier coverage is insufficient, or proxy metrics are distorted.
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [Step 4 problems and tests](#mechanism-practice).
- **Framework check:** To check TRL's standard GRPO objective, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); this environment already contains the basic exercise dependencies, and the [framework conformance check](#framework-check) can be run directly after completing Step 4.
- **GPU experiment:** To verify the verifier rewards, intra-group advantages, and update resources of a real model, read [Step 5](#gpu-experiment); the experiment environment and fixed workload are described in 5.1 therein.

---
## Prerequisite Reading

**Overview:** First understand the minimal SFT loop and PPO's policy ratio and clipping, then see how multiple candidates for the same prompt form a group-relative training signal.

- [15. End-to-End Fine-Tuning Experiment](../02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.md)
- [16. RLHF PPO Memory](../02_PyTorch_Algorithms/16_RLHF_PPO_Memory.md)

---
## Step 1: How candidates for the same input become a relative training signal

GRPO samples multiple candidate responses for the same input or task; in tool-use scenarios, each candidate can also be a complete trajectory. Rewards can come from a reward model, a rule-based verifier, or environment feedback, while the update direction is determined by the candidate's relative position within its group. Both PPO and GRPO can use online rewards, whereas DPO uses existing offline preference pairs; RLVR is a reward source that the former two can connect to, not a third policy-update algorithm. Intra-group normalization can reduce the effect of reward scales across different tasks, but it cannot prove that the reward rules cover true task quality.

| Dimension | What GRPO answers | What RLVR answers | Evidence both require |
|:---|:---|:---|:---|
| Candidate organization | Which responses or trajectories under the same prompt enter a group | Which results can be checked by rules or the environment | Group size, sampling strategy, and candidate identity |
| Feedback source | Receives candidate-level rewards without restricting the reward provider | Produces checkable rewards from answers, tests, or the environment's terminal state | Verifier version, inputs and outputs, and failure types |
| Relative baseline | Builds advantages from the intra-group center and scale | Does not specify how advantages are computed | Reward dispersion and the proportion of zero-variance groups |
| Policy update | Updates parameters using the policy ratio, clipping, and the valid response range | Can be paired with GRPO or with PPO | Policy version, clip fraction, and update stability |
| Quality judgment | Only optimizes the received relative signal | Only verifies rules that have already been encoded | Independent evaluation, failure samples, and reward hacking checks |

![Overview of GRPO from candidate groups to policy updates](../public/02_PyTorch_Algorithms/18_grpo_overview_cn.svg)


## Step 2: How intra-group advantages, policy clipping, and the reference policy jointly constrain the update

Each candidate group first establishes a comparison baseline from the intra-group mean reward, then normalizes the relative differences by the intra-group scale. The intra-group advantage determines whether to “increase or decrease” the candidate probability, the ratio between the current policy and the sampling policy limits the magnitude of a single update, and the reference-policy KL limits long-term drift of the policy away from a stable baseline. The sampling policy and the reference policy may come from the same snapshot, but they serve different responsibilities.

For candidate $i$ in group $g$, first compute the candidate-level advantage:

$$
A_i = \frac{r_i-\mu_g}{\max(\sigma_g, \varepsilon)}.
$$

For a valid Token $t$ in the candidate, the policy ratio and the clipped objective are:

$$
\rho_{i,t}=\exp\!\left(\log \pi_\theta(y_{i,t})-\log \pi_{old}(y_{i,t})\right),
$$

$$
s_{i,t}=\min\!\left(\rho_{i,t}A_i,\;\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right).
$$

This section uses the non-negative per-Token KL estimate used by the standard TRL GRPO path:

$$
d_{i,t}=\log \pi_{ref}(y_{i,t})-\log \pi_\theta(y_{i,t}),\qquad
\widehat D_{KL,i,t}=\exp(d_{i,t})-d_{i,t}-1.
$$

Each candidate is first averaged over its own valid response Tokens, and then the candidates are equally weighted:

$$
\mathcal L_{GRPO}=
\frac{1}{G}\sum_{i=1}^{G}
\frac{1}{\sum_t m_{i,t}}
\sum_t m_{i,t}\left[-s_{i,t}+\beta\widehat D_{KL,i,t}\right].
$$

When $\beta=0$, no reference-policy penalty is used; when rewards are identical or there is only one candidate, $A_i=0$, and the intra-group comparison should not manufacture an update direction out of nothing.

| Constraint | Comparison target | Mechanism effect | Risk when it fails |
| --- | --- | --- | --- |
| Intra-group advantage | Candidate rewards for the same prompt | Removes the shared baseline across tasks | Reward scales across tasks dominate the update |
| Policy clipping | Current policy and sampling policy | Limits the probability ratio of one update | A single step updates too strongly |
| Reference KL | Current policy and reference policy | Limits long-term drift | Reward hacking or capability degradation |
| Response mask | Valid response Tokens | Excludes prompt and Padding | Invalid positions contaminate the objective |

![Constraints and aggregation path of the GRPO objective](../public/02_PyTorch_Algorithms/18_grpo_objective_constraints.svg)

## Step 3: Verify intra-group ranking separately from true quality

Intra-group advantages, policy ratios, clip fractions, and KL can only show whether the optimization process is stable; they cannot prove that the true quality of candidates is improving. RLVR must also prove that each reward component comes from a reproducible verification process, and use independent evidence to investigate reward hacking: the verifier version, input contract, timeouts, and unjudgeable behavior must be fixed, and correctness, format, execution results, and constraint signals should also be recorded separately; if only a mixed total score is kept, it is impossible to distinguish whether the model has learned the task or only learned to pass a certain rule.

| Reward component | Common source | Distortion symptom | Evidence that must also be checked |
| --- | --- | --- | --- |
| Correctness | Answer matching, unit tests, environment terminal state | Exploiting verifier loopholes | Hidden evaluation and failure samples |
| Format | Tags, JSON, tool-call structure | Format passes but the task fails | Format pass rate and independent correctness rate |
| Length and style | Length penalty, redundancy and style rules | Truncated reasoning or templated output | Output length distribution and task quality |
| Safety and policy constraints | Classifier, rules, or human preference | Excessive refusal or distribution bias | Refusal rate, helpfulness, and grouped results |
| Stability constraints | Difference between current and reference policy | Updates too strong or stagnating | KL, policy ratio, clip fraction, and failed runs |
| Verification status | Pass, fail, timeout, or unjudgeable | Recording a system failure as a task failure | Verifier version, error type, and retry records |

<a id="mechanism-practice"></a>

## Step 4: Implement intra-group advantages, the clipped objective, and the reference-policy constraint

The problem area reproduces the GRPO objective using two-dimensional Token log-probabilities, response masks, candidate rewards, and group identifiers. The skeleton provides a fixed old policy, a reference policy, and rewards; learners complete the intra-group advantages, policy ratio, clipped objective, optional reference-policy KL, and candidate equal-weight aggregation. The tests cover multiple groups, single-element groups, near-zero variance, variable-length responses, and gradient isolation.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `compute_group_advantages` | Compute candidate-level relative advantages by `group_ids` | Each group has zero mean, and a single-element group has zero advantage | Multiple groups, single-element groups, and near-zero variance |
| TODO 2 / `compute_grpo_loss`: policy ratio | Compare the current policy with the sampling policy | The old policy is fixed and receives no gradient | Ratio and gradient isolation |
| TODO 3 / `compute_grpo_loss`: constrained Token loss | Combine the clipped objective with the optional Reference KL | Preserve the advantage direction; KL is non-negative; Reference is fixed | Clipping boundaries, KL, and gradient isolation |
| TODO 4 / `compute_grpo_loss`: candidate equal-weight aggregation | Average each Response over its valid Tokens | Each candidate has at least one valid Token | Variable-length Mask and candidate weights |

```python
import torch

```


```python
import math

def compute_group_advantages(rewards, group_ids, eps=1e-6):
    """Standardize candidate rewards within each prompt group."""
    if rewards.ndim != 1 or rewards.numel() == 0 or rewards.shape != group_ids.shape:
        raise ValueError("rewards 与 group_ids 必须是同形非空一维张量")
    eps = float(eps)
    if not torch.isfinite(rewards).all() or not math.isfinite(eps) or eps <= 0:
        raise ValueError("rewards 必须有限且 eps 必须为正有限数")
    advantages = torch.zeros_like(rewards)
    for group_id in group_ids.unique(sorted=True):
        group_mask = group_ids == group_id
        group_rewards = rewards[group_mask]
        # ==========================================
        # TODO 1: Compute the centered reward, stable scale, and relative advantage for each group.
        # centered = ???
        # scale = ???
        # advantages[group_mask] = ???
        # ==========================================
        raise NotImplementedError("TODO 1：计算组内相对优势")
    return advantages


def compute_grpo_loss(log_probs_new, log_probs_old, rewards, group_ids, response_mask=None, clip_range=0.2, eps=1e-6, log_probs_ref=None, beta=0.0):
    """Compute the simplified GRPO loss: intra-group relative advantages with PPO-style clipping.

    Args:
        log_probs_new: Token log-probabilities of the current policy, shape [number of candidates, sequence length].
        log_probs_old: Log-probabilities at the same positions from the old policy used at sampling time.
        rewards: External reward for each candidate, shape [number of candidates].
        group_ids: Integer IDs marking which prompt group each candidate belongs to.
        response_mask: Boolean mask of valid response tokens.
        clip_range: Allowed single-step deviation of the ratio.
        eps: Numerical safeguard for the intra-group standard deviation.
        log_probs_ref: Optional log-probabilities at the same positions from the reference policy.
        beta: Non-negative weight of the Reference KL; when zero, this constraint is disabled.

    Note:
        The reward is only responsible for forming the intra-group ordering; independent quality still needs to be confirmed on a held-out evaluation.
    """
    if log_probs_new.ndim != 2 or log_probs_new.numel() == 0 or log_probs_new.shape != log_probs_old.shape:
        raise ValueError("新旧策略 log_probs 必须是同形非空二维张量")
    if rewards.shape[0] != log_probs_new.shape[0] or group_ids.shape != rewards.shape:
        raise ValueError("rewards / group_ids 必须与候选维一致")
    clip_range, beta = float(clip_range), float(beta)
    if any(not math.isfinite(value) or value < 0 for value in (clip_range, beta)):
        raise ValueError("clip_range 与 beta 必须是非负有限数")
    if not torch.isfinite(log_probs_new).all() or not torch.isfinite(log_probs_old).all():
        raise ValueError("新旧策略 log_probs 必须为有限数")
    if log_probs_ref is not None and log_probs_ref.shape != log_probs_new.shape:
        raise ValueError("参考策略 log_probs 必须与当前策略同形")
    if response_mask is None:
        response_mask = torch.ones_like(log_probs_new, dtype=torch.bool)
    if response_mask.shape != log_probs_new.shape or response_mask.dtype != torch.bool or not torch.all(response_mask.any(dim=-1)):
        raise ValueError("response_mask 必须是同形布尔张量，且每条候选至少包含一个有效位置")
    if log_probs_ref is not None and not torch.isfinite(log_probs_ref).all():
        raise ValueError("参考策略 log_probs 必须为有限数")

    advantages = compute_group_advantages(rewards, group_ids, eps=eps)

    # ==========================================
    # TODO 2: Freeze the old-policy record, and compute the token-level policy ratio and its clipped value.
    raise NotImplementedError("TODO 2：请完成当前机制")
    # ratio = ???
    # clipped_ratio = ???
    # ==========================================

    # ==========================================
    # TODO 3: Broadcast the candidate advantages, and construct the clipped objective and the optional Reference KL.
    raise NotImplementedError("TODO 3：请完成当前机制")
    # token_advantages = ???
    # surrogate = ???
    # clipped_surrogate = ???
    # conservative = ???
    # per_token_loss = ???
    # ==========================================

    # ==========================================
    # TODO 4: First average each candidate over its valid tokens, then aggregate candidates with equal weight.
    raise NotImplementedError("TODO 4：请完成当前机制")
    # token_counts = ???
    # per_candidate = ???
    # loss = ???
    # ==========================================
    return loss, advantages
```

## Test

```python
# Test objectives: separately verify intra-group normalization, clipping, Reference KL, gradients, and the input contract.

def _grpo_fixture():
    """Construct GRPO examples with multiple groups, variable-length masks, and single-element groups."""
    return (
        torch.tensor([[-1.0, -0.5], [-0.5, -0.7], [-1.5, -0.4], [-0.2, -0.9], [-0.8, -1.0]], requires_grad=True),
        torch.tensor([[-1.1, -0.4], [-0.4, -0.8], [-1.6, -0.5], [-0.3, -0.8], [-0.8, -1.1]], requires_grad=True),
        torch.tensor([[-1.2, -0.7], [-0.8, -0.9], [-1.7, -0.8], [-0.6, -1.1], [-0.9, -1.2]], requires_grad=True),
        torch.tensor([1.0, 2.0, 0.5, 1.5, 3.0]),
        torch.tensor([0, 0, 1, 1, 2]),
        torch.tensor([[True, True], [True, False], [True, True], [True, True], [True, False]]),
    )

def test_grpo_group_advantage():
    """Verify intra-group advantage centering and single-element group handling."""
    new, old, ref, rewards, group_ids, mask = _grpo_fixture()
    _, advantages = compute_grpo_loss(new, old, rewards, group_ids, mask)
    for gid in group_ids.unique(sorted=True):
        group_adv = advantages[group_ids == gid]
        assert torch.allclose(group_adv.mean(), torch.tensor(0.0), atol=1e-6)
    assert advantages[-1].item() == 0.0, "单元素组没有相对排序信号"

def test_grpo_constraints_and_gradient():
    """Verify clipping, Reference KL, and gradient isolation of the fixed targets."""
    new, old, ref, rewards, group_ids, mask = _grpo_fixture()
    loss_without_kl, _ = compute_grpo_loss(new, old, rewards, group_ids, mask)
    loss, _ = compute_grpo_loss(
        new, old, rewards, group_ids, mask, log_probs_ref=ref, beta=0.1
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert loss >= loss_without_kl, "非负 KL 项不应降低同一批次损失"
    assert torch.all(torch.exp(new.detach() - old.detach()) > 0)
    loss.backward()
    assert new.grad is not None and torch.isfinite(new.grad).all()
    assert old.grad is None, "采样策略不应接收梯度"
    assert ref.grad is None, "参考策略不应接收梯度"

def test_grpo_candidate_equal_weighting():
    """Verify that candidates with different response lengths are aggregated first and then equally weighted."""
    new = torch.zeros(2, 2)
    old = torch.zeros(2, 2)
    rewards = torch.tensor([0.0, 2.0])
    group_ids = torch.tensor([0, 0])
    mask = torch.tensor([[True, True], [True, False]])
    loss, _ = compute_grpo_loss(new, old, rewards, group_ids, mask)
    assert torch.allclose(loss, torch.tensor(0.0)), "长短候选应先各自聚合再等权"

def test_grpo_input_contract():
    """Verify the input contract for tensor shapes and numeric parameters."""
    new, old, ref, rewards, group_ids, mask = _grpo_fixture()
    invalid_calls = (
        lambda: compute_grpo_loss(new, old[:-1], rewards, group_ids, mask),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask, eps=0.0),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask, log_probs_ref=ref[:-1]),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask, beta=-0.1),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask.float()),
        lambda: compute_grpo_loss(new, old, torch.tensor([float("nan"), 2.0, 0.5, 1.5, 3.0]), group_ids, mask),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask, clip_range=float("inf")),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask.float()),
        lambda: compute_grpo_loss(new, old, torch.tensor([float("nan"), 2.0, 0.5, 1.5, 3.0]), group_ids, mask),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask, clip_range=float("inf")),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask.float()),
        lambda: compute_grpo_loss(new, old, torch.tensor([float("nan"), 2.0, 0.5, 1.5, 3.0]), group_ids, mask),
        lambda: compute_grpo_loss(new, old, rewards, group_ids, mask, clip_range=float("inf")),
    )
    for invalid_call in invalid_calls:
        try:
            invalid_call()
        except ValueError:
            continue
        raise AssertionError("非法输入应被拒绝")

def run_grpo_tests():
    """Run all named mechanism tests in the GRPO problem area."""
    test_grpo_group_advantage()
    test_grpo_constraints_and_gradient()
    test_grpo_candidate_equal_weighting()
    test_grpo_input_contract()
    print("✅ GRPO 组内优势、裁剪、Reference KL、候选等权与输入契约测试通过。")

run_grpo_tests()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you are running in Colab and are stuck without an idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Explanation

### Code

```python
import math


import math


import math


def compute_group_advantages(rewards, group_ids, eps=1e-6):
    """Standardize candidate rewards within each prompt group."""
    if rewards.ndim != 1 or rewards.numel() == 0 or rewards.shape != group_ids.shape:
        raise ValueError("rewards 与 group_ids 必须是同形非空一维张量")
    eps = float(eps)
    if not torch.isfinite(rewards).all() or not math.isfinite(eps) or eps <= 0:
        raise ValueError("rewards 必须有限且 eps 必须为正有限数")
    advantages = torch.zeros_like(rewards)
    for group_id in group_ids.unique(sorted=True):
        group_mask = group_ids == group_id
        group_rewards = rewards[group_mask]
        # TODO 1: A candidate is compared only with the mean and scale of its own prompt group.
        centered = group_rewards - group_rewards.mean()
        scale = group_rewards.std(unbiased=False).clamp_min(eps)
        advantages[group_mask] = centered / scale
    return advantages


def compute_grpo_loss(log_probs_new, log_probs_old, rewards, group_ids, response_mask=None, clip_range=0.2, eps=1e-6, log_probs_ref=None, beta=0.0):
    """Compute the simplified GRPO loss: intra-group relative advantages with PPO-style clipping."""
    if log_probs_new.ndim != 2 or log_probs_new.numel() == 0 or log_probs_new.shape != log_probs_old.shape:
        raise ValueError("新旧策略 log_probs 必须是同形非空二维张量")
    if rewards.shape[0] != log_probs_new.shape[0] or group_ids.shape != rewards.shape:
        raise ValueError("rewards / group_ids 必须与候选维一致")
    clip_range, beta = float(clip_range), float(beta)
    if any(not math.isfinite(value) or value < 0 for value in (clip_range, beta)):
        raise ValueError("clip_range 与 beta 必须是非负有限数")
    if not torch.isfinite(log_probs_new).all() or not torch.isfinite(log_probs_old).all():
        raise ValueError("新旧策略 log_probs 必须为有限数")
    if log_probs_ref is not None and log_probs_ref.shape != log_probs_new.shape:
        raise ValueError("参考策略 log_probs 必须与当前策略同形")
    if response_mask is None:
        response_mask = torch.ones_like(log_probs_new, dtype=torch.bool)
    if response_mask.shape != log_probs_new.shape or response_mask.dtype != torch.bool or not torch.all(response_mask.any(dim=-1)):
        raise ValueError("response_mask 必须是同形布尔张量，且每条候选至少包含一个有效位置")
    if log_probs_ref is not None and not torch.isfinite(log_probs_ref).all():
        raise ValueError("参考策略 log_probs 必须为有限数")

    advantages = compute_group_advantages(rewards, group_ids, eps=eps)

    # TODO 2: The current policy and the sampling policy form a token-level ratio.
    ratio = torch.exp(log_probs_new - log_probs_old.detach())
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)

    # TODO 3: Broadcast candidate advantages to Tokens; the optional Reference KL limits long-term drift.
    token_advantages = advantages.detach().unsqueeze(-1)
    surrogate = ratio * token_advantages
    clipped_surrogate = clipped_ratio * token_advantages
    conservative = torch.minimum(surrogate, clipped_surrogate)
    per_token_loss = -conservative
    if log_probs_ref is not None and beta > 0:
        ref_delta = log_probs_ref.detach() - log_probs_new
        per_token_kl = torch.exp(ref_delta) - ref_delta - 1.0
        per_token_loss = per_token_loss + beta * per_token_kl

    # TODO 4: First average within each candidate over its valid Tokens, then make candidates equally weighted.
    mask = response_mask.bool()
    token_counts = mask.sum(dim=-1)
    per_candidate = (per_token_loss * mask).sum(dim=-1) / token_counts
    loss = per_candidate.mean()
    return loss, advantages
```

### Explanation

#### TODO 1: Compute candidate-level intra-group advantages

- For each `group_id`, compute `centered = reward - group_mean`, then divide by `std.clamp_min(eps)`.
- A single-element group has centered equal to zero, and the test confirms that no relative advantage is manufactured out of nothing.

#### TODO 2: Compute the policy ratio

- Use `torch.exp(log_probs_new - log_probs_old.detach())` to form the per-token ratio.
- `torch.clamp` gives the allowed interval, and the gradient test confirms that the old policy receives no gradient.

#### TODO 3: Construct the constrained Token-level loss

- Use `unsqueeze(-1)` to broadcast the candidate-level advantage to the candidate's tokens.
- The original and clipped Surrogate form the conservative objective through `torch.minimum`.
- When a Reference is provided, a non-negative per-Token KL is added; `detach()` ensures that the Reference receives no gradient.

#### TODO 4: Let candidates participate in the update with equal weight

- Each response is first divided by its own number of valid tokens, then averaged over the candidate dimension.
- The variable-length mask test confirms that a long candidate does not receive a larger weight merely because it has more tokens.

<a id="framework-check"></a>

## Framework Conformance Check (Optional)

Below, two deterministic reward functions first pass through the `GRPOTrainer` reward entry point, and then controlled per-Token log-probabilities are used to call the standard `grpo` loss path. The check covers reward-function outputs, unscorable values, intra-group advantages, Token-level policy ratios, two-sided clipping, Reference KL, and equal-weight response reduction; no model is downloaded throughout.

| Check item | Computation in this section | TRL path | Pass condition |
| --- | --- | --- | --- |
| Reward function | Correctness and format each return a response-level score | `GRPOTrainer._calculate_rewards` | Each reward enters a separate column, and `None` becomes `NaN` |
| Reward combination | Each score is multiplied by a fixed weight; a response missing all items is unscorable | `reward_weights` and the `NaN` rule | Scorable responses get the expected total score, and unscorable responses remain `NaN` |
| Intra-group advantage | Rewards in each group are centered and scaled by the intra-group standard deviation | `scale_rewards='group'` | The two groups of responses each get relative advantages in $[-1,1]$ |
| Policy constraint | Token-level ratio and two-sided clipping | `importance_sampling_level='token'`, `loss_type='grpo'` | The configuration entry preserves standard Token-level GRPO computation |
| Reference constraint | $\exp(d)-d-1$, with weight $\beta$ | `beta > 0` and Bias correction disabled | The objective value matches under the same Reference score and $\beta$ |
| Reduction | Each candidate is averaged over valid Tokens, then candidates are averaged | Standard `grpo` reduction | The framework loss matches the complete objective in this section numerically |

```python
from collections import defaultdict
from importlib.metadata import version
from types import SimpleNamespace

try:
    from trl import GRPOConfig, GRPOTrainer
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    # The internal loss entry point only needs single-process reduction and gather semantics, so a full Trainer is not started.
    class _LocalAccelerator:
        num_processes = 1
        device = torch.device("cpu")
        is_main_process = False

        @staticmethod
        def reduce(value, reduction="sum"):
            return value

        @staticmethod
        def gather(value):
            return value

        @staticmethod
        def gather_for_metrics(value):
            return value

    class _ControlledPolicy:
        training = False

    def check_grpo_framework_conformance():
        """Check the GRPO objective in this section against the internal loss path under a fixed TRL configuration."""
        new = torch.tensor([[-1.0, -0.5], [-0.5, -0.7], [-1.5, -0.4], [-0.2, -0.9]])
        old = torch.tensor([[-1.1, -0.4], [-0.4, -0.8], [-1.6, -0.5], [-0.3, -0.8]])
        ref = torch.tensor([[-1.2, -0.7], [-0.8, -0.9], [-1.7, -0.8], [-0.6, -1.1]])
        rewards = torch.tensor([1.0, 2.0, 0.5, 1.5])
        group_ids = torch.tensor([0, 0, 1, 1])
        mask = torch.tensor([[True, True], [True, False], [True, True], [True, True]])
        beta, clip_range = 0.1, 0.2
        local_loss, advantages = compute_grpo_loss(
            new, old, rewards, group_ids, mask,
            clip_range=clip_range, log_probs_ref=ref, beta=beta,
        )

        # Bypass the real model forward pass and provide TRL only with the same controlled Token log-probabilities used in this section.
        def controlled_logps(_model, *_args, **_kwargs):
            return new, torch.zeros_like(new), None

        config = GRPOConfig(
            output_dir="/tmp/grpo-conformance",
            use_cpu=True, report_to="none",
            loss_type="grpo", scale_rewards="group",
            importance_sampling_level="token",
            epsilon=clip_range, beta=beta,
            use_bias_correction_kl=False,
        )
        model = _ControlledPolicy()
        # Only fill in the configuration and state read by the internal loss entry point, to isolate the objective function rather than the training lifecycle.
        trainer = SimpleNamespace(
            model=model,
            _get_per_token_logps_and_entropies=controlled_logps,
            aux_loss_enabled=False, top_entropy_quantile=1.0,
            off_policy_mask_threshold=None,
            importance_sampling_level=config.importance_sampling_level,
            beta=config.beta, args=config,
            loss_type=config.loss_type,
            epsilon_low=config.epsilon,
            epsilon_high=config.epsilon_high if config.epsilon_high is not None else config.epsilon,
            use_vllm=False,
            vllm_importance_sampling_correction=False,
            current_gradient_accumulation_steps=1,
            _entropy_bonus_enabled=False,
            accelerator=_LocalAccelerator(),
            _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
            state=SimpleNamespace(global_step=0),
            _log_completion_extra=lambda *args, **kwargs: None,
            _log_metric=lambda *args, **kwargs: None,
            environments=None,
        )

        def correctness_reward(prompts, completions, expected_answer, **kwargs):
            """A correct answer scores 1; responses that cannot be parsed are handled by other reward functions."""
            scores = []
            for completion, answer in zip(completions, expected_answer):
                text = completion.strip()
                scores.append(None if text == "?" else float(text == answer))
            return scores

        def integer_format_reward(prompts, completions, **kwargs):
            """Give a format score only for pure-integer strings; return missing for the rest."""
            return [1.0 if completion.strip().isdigit() else None for completion in completions]

        reward_inputs = [
            {"prompt": "p0", "completion": "4", "expected_answer": "4"},
            {"prompt": "p0", "completion": "wrong", "expected_answer": "4"},
            {"prompt": "p1", "completion": "9", "expected_answer": "9"},
            {"prompt": "p1", "completion": "?", "expected_answer": "9"},
        ]
        prompts = [item["prompt"] for item in reward_inputs]
        completions = [item["completion"] for item in reward_inputs]
        trainer.reward_funcs = [correctness_reward, integer_format_reward]
        trainer.reward_processing_classes = [None, None]
        trainer.reward_func_names = ["correctness", "integer_format"]
        trainer.reward_weights = torch.tensor([0.9, 0.1])
        rewards_per_func = GRPOTrainer._calculate_rewards(
            trainer, reward_inputs, prompts, completions, [[0]] * len(prompts)
        )
        unscorable = torch.isnan(rewards_per_func).all(dim=1)
        combined_rewards = (rewards_per_func * trainer.reward_weights.unsqueeze(0)).nansum(dim=1)
        combined_rewards[unscorable] = torch.nan
        inputs = {
            "prompt_ids": torch.zeros(4, 1, dtype=torch.long),
            "prompt_mask": torch.ones(4, 1),
            "completion_ids": torch.zeros(4, 2, dtype=torch.long),
            "completion_mask": mask,
            "advantages": advantages,
            "old_per_token_logps": old,
            "ref_per_token_logps": ref,
        }
        framework_loss = GRPOTrainer._compute_loss(trainer, model, inputs)
        checks = {
            "config_contract_match": bool(
                config.loss_type == "grpo"
                and config.scale_rewards == "group"
                and config.importance_sampling_level == "token"
            ),
            "group_advantage_match": bool(torch.allclose(
                advantages, torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-6
            )),
            "reward_columns_match": bool(torch.allclose(
                rewards_per_func[:3],
                torch.tensor([[1.0, 1.0], [0.0, torch.nan], [1.0, 1.0]]),
                equal_nan=True,
            )),
            "unscorable_preserved": bool(
                torch.isnan(rewards_per_func[3]).all() and torch.isnan(combined_rewards[3])
            ),
            "weighted_rewards_match": bool(torch.allclose(
                combined_rewards[:3], torch.tensor([1.0, 0.0, 1.0]), atol=1e-6
            )),
            "objective_match": bool(torch.isclose(
                framework_loss, local_loss, atol=1e-6, rtol=1e-6
            ).item()),
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise AssertionError(f"框架一致性核对失败：{failed_checks}")
        return {
            "status": "passed",
            "versions": {"trl": version("trl")},
            "framework_paths": ["GRPOTrainer._calculate_rewards", "GRPOTrainer._compute_loss"],
            "checks": checks,
            "local_loss": round(float(local_loss.item()), 6),
            "framework_loss": round(float(framework_loss.item()), 6),
            "absolute_error": abs(float(local_loss.item()) - float(framework_loss.item())),
        }

    framework_check = check_grpo_framework_conformance()

framework_check

```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — verifier rewards, intra-group advantages, and limited updates

The CPU problems confirm intra-group normalization, the policy ratio, and the clipped objective; the GPU experiment lets a deterministic verifier generate correctness and format rewards item by item for fixed candidates, then compares the intra-group advantages and limited updates of the minimal candidate group and the expanded candidate group. Fixed candidates are used to isolate sampling noise; this experiment uses the exponential of the difference in sequence-mean log-probabilities as a response-level proxy ratio, verifying only the local mechanism by which rewards feed into the intra-group advantage update; it differs from the per-Token GRPO objective in Step 2 and does not constitute a GPU-equivalent validation of that objective, and it does not attribute the difference between the two tiers to a pure change in group size.

| Learning question | Confirmed on CPU | To confirm on GPU |
|:---|:---|:---|
| How the verifier produces rewards | Rewards are fixed candidate-level inputs | Whether correctness, format, and verification status are recorded separately and can be recomputed |
| How intra-group rewards enter the update | The mean, scale, and sign direction of advantages | Whether real response log-probabilities separate along the intra-group advantage direction |
| What candidate coverage changes | Candidates are compared only within the same group | How rewards, advantages, and resource evidence change after adding format anomalies and unjudgeable candidates |
| What happens when rewards collapse | Near-zero variance is protected by `eps` | Identical rewards produce zero advantages, and valid update evidence should not be fabricated |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses [`PT-RL-CUDA`](../gpu_environment_assets.md#pt-rl-cuda). For the first run, first complete the [post-training optimization experiment Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-rl-cuda-quickstart); after an existing environment passes the Profile preflight, start JupyterLab from the same interpreter. Page, workload, and result status are described in the [post-training optimization experiment asset table](../topic_discussion/post_training_optimization/experiment_assets.md). A normal re-measurement only changes `RUN_MODE` and `RUN_LABEL`.

| Configuration item | Default value | Role |
|:---|:---|:---|
| Profile | `PT-RL-CUDA` | Single-GPU preference optimization and RL mechanism environment; reference capacity is a 12 GB-class single GPU |
| Model | `Qwen/Qwen2.5-0.5B-Instruct@main` | 5.2 automatically resolves and records the immutable commit |
| Candidate groups | 2 prompts, at most 4 fixed candidates per group | Keeps candidate content and reward rules reviewable |
| Verifier | `integer-answer-v1` | Records answer correctness, format, and unjudgeable status separately |
| Candidate condition | `minimal_pair` / `expanded_group` | Compares the minimal correct/incorrect pair with an expanded candidate group containing edge states |
| Update budget | LoRA, 4 optimizer steps | Verifies only real-model gradients, separation direction, and resources |

```python
# Learner entry point: a normal re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run; change to real_gpu to execute a real GRPO update.
RUN_LABEL = "default"  # Default default; for a formal re-measurement use a unique label to avoid overwriting results.

# Model snapshot: main is automatically resolved and recorded as an immutable commit in 5.2.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "main"
LOCAL_FILES_ONLY = False  # Default False; change to True when the same snapshot is already cached and offline execution is required.

# Fixed workload: increment WORKLOAD_VERSION after changing the following parameters.
ENVIRONMENT_PROFILE = "PT-RL-CUDA"
WORKLOAD_ID = "pt-grpo-real-model-update"
WORKLOAD_VERSION = "v3"  # v3 defines the two tiers of input as candidate-coverage conditions and removes automatic best-selection.
VERIFIER_ID = "integer-answer-v1"  # Version of the fixed answer parsing, correctness, and format rules.
CORRECTNESS_WEIGHT = 1.0  # Default weight of the correctness reward.
FORMAT_WEIGHT = 0.1  # Default weight of the format reward that only outputs an integer.
CANDIDATE_SETS = [{"name": "minimal_pair", "group_size": 2}, {"name": "expanded_group", "group_size": 4}]  # The two tiers change both the candidate count and edge-state coverage.
MAX_LENGTH = 96  # Maximum number of Tokens after prompt and response are combined.
CLIP_RANGE = 0.2  # Symmetric clipping range for the old/new policy ratio.
LORA_RANK = 8  # Rank of the low-rank adapter; fixes the trainable-parameter budget.
LORA_ALPHA = 16  # LoRA scaling numerator; the effective scale is alpha / rank.
UPDATE_STEPS = 4  # Each tier of candidate condition uses the same number of effective updates.
LEARNING_RATE = 2e-4  # Only LoRA parameters are updated.
SEED = 42
OUTPUT_RELATIVE_PATH = f"benchmarks/results/pt_grpo/{WORKLOAD_ID}_{RUN_LABEL}.json"

```

### 5.2 Run the intra-group comparison and save JSON

5.2 first uses the same verifier version to generate reward components for fixed candidates, then restarts each tier of candidate condition from the same model snapshot. The results record verifier pass rates, the number of unjudgeable cases, reward dispersion, non-zero advantages, policy separation, clip fraction, update time, and peak memory; identical rewards are used only to verify the zero-variance guard.


```python
import gc
import platform
import re
import time

import torch
from tools.notebook_runtime import failure_record, hash_ids, package_version, resolve_model_commit, save_json
from tools.post_training_runtime import build_response_batch, move_response_batch, response_sequence_logps
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot, gradient_l2_norm, median_and_p95

GROUP_FIXTURES = [
    {"prompt": "Return only the integer result of 2 + 2.", "expected_answer": 4, "responses": ["4", "5", "The answer is 4.", "I do not know."]},
    {"prompt": "Return only the integer result of 3 * 3.", "expected_answer": 9, "responses": ["9", "6", "The answer is 9.", "10"]},
]

def verify_integer_response(response, expected_answer):
    stripped = response.strip()
    matches = re.findall(r"-?\d+", stripped)
    parsed_answer = int(matches[-1]) if matches else None
    correctness = float(parsed_answer == expected_answer) if parsed_answer is not None else 0.0
    format_pass = float(re.fullmatch(r"-?\d+", stripped) is not None)
    status = "ok" if parsed_answer is not None else "unjudgeable"
    total_reward = CORRECTNESS_WEIGHT * correctness + FORMAT_WEIGHT * format_pass
    return {"verifier_id": VERIFIER_ID, "status": status, "parsed_answer": parsed_answer, "correctness": correctness, "format_pass": format_pass, "total_reward": total_reward}
REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH
result = {
    "schema_version": "post-training-mechanism-gpu/v1",
    "semantic_id": "PT-GRPO-LOSS",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE, "run_label": RUN_LABEL,
    "framework": {"python": platform.python_version(), "torch": torch.__version__, "transformers": package_version("transformers"), "peft": package_version("peft")},
    "hardware": {"cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda},
    "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": None},
    "dataset": {"source": "embedded_fixed_candidate_groups_with_verifier", "groups": len(GROUP_FIXTURES), "sample_hash": hash_ids([str(item) for item in GROUP_FIXTURES])},
    "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "candidate_sets": CANDIDATE_SETS, "comparison_scope": "candidate_coverage_not_group_size_causality", "max_length": MAX_LENGTH, "clip_range": CLIP_RANGE, "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "update_steps": UPDATE_STEPS, "learning_rate": LEARNING_RATE, "seed": SEED},
    "verifier": {"id": VERIFIER_ID, "correctness_weight": CORRECTNESS_WEIGHT, "format_weight": FORMAT_WEIGHT, "failure_policy": "unjudgeable_receives_zero"},
    "baseline": {"name": "sampling_policy_before_update"},
    "candidates": [], "failure": None, "evidence_level": "dry_run", "decision": "not_measured",
}

def group_advantages(rewards, group_ids, eps=1e-6):
    advantages = torch.zeros_like(rewards)
    for group_id in group_ids.unique(sorted=True):
        mask = group_ids == group_id
        values = rewards[mask]
        advantages[mask] = (values - values.mean()) / values.std(unbiased=False).clamp_min(eps)
    return advantages

execution_stage = "environment_preflight"
if RUN_MODE == "real_gpu":
    model = optimizer = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu，但 CUDA 不可用")
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        execution_stage = "revision_and_tokenization"
        model_commit, revision_source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=LOCAL_FILES_ONLY)
        result["model"].update({"resolved_commit": model_commit, "resolution_source": revision_source})
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY)

        for candidate_set in CANDIDATE_SETS:
            candidate_set_name = candidate_set["name"]
            group_size = candidate_set["group_size"]
            execution_stage = f"candidate_set_{candidate_set_name}"
            prompts, responses, reward_values, group_values, verifier_records = [], [], [], [], []
            for group_id, fixture in enumerate(GROUP_FIXTURES):
                prompts.extend([fixture["prompt"]] * group_size)
                responses.extend(fixture["responses"][:group_size])
                group_records = [verify_integer_response(response, fixture["expected_answer"]) for response in fixture["responses"][:group_size]]
                reward_values.extend(record["total_reward"] for record in group_records)
                verifier_records.extend(group_records)
                group_values.extend([group_id] * group_size)
            batch = move_response_batch(build_response_batch(tokenizer, prompts, responses, max_length=MAX_LENGTH), device)
            rewards = torch.tensor(reward_values, dtype=torch.float32, device=device)
            group_ids = torch.tensor(group_values, dtype=torch.long, device=device)
            advantages = group_advantages(rewards, group_ids)
            collapsed_advantages = group_advantages(torch.ones_like(rewards), group_ids)

            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
            base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype).to(device)
            base.config.use_cache = False
            model = get_peft_model(base, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM))
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                old_logps, _ = response_sequence_logps(model, batch, normalize=True)
            old_logps = old_logps.detach()
            update_times_ms, losses, gradient_norms, clip_fractions = [], [], [], []
            model.train()
            for _ in range(UPDATE_STEPS):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); started = time.perf_counter()
                with torch.autocast("cuda", dtype=dtype):
                    new_logps, _ = response_sequence_logps(model, batch, normalize=True)
                    ratio = torch.exp(new_logps - old_logps)
                    clipped_ratio = ratio.clamp(1.0 - CLIP_RANGE, 1.0 + CLIP_RANGE)
                    loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()
                loss.backward(); gradient_norms.append(gradient_l2_norm(trainable)); optimizer.step()
                torch.cuda.synchronize(); update_times_ms.append((time.perf_counter() - started) * 1000); losses.append(float(loss.detach())); clip_fractions.append(float((ratio.ne(clipped_ratio)).float().mean()))
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                final_logps, _ = response_sequence_logps(model, batch, normalize=True)
            shifts = final_logps - old_logps
            positive = shifts[advantages > 0].mean()
            negative = shifts[advantages < 0].mean()
            separation = float(positive - negative)
            median_ms, p95_ms = median_and_p95(update_times_ms)
            result["candidates"].append({"candidate_set": candidate_set_name, "group_size": group_size, "verifier_records": verifier_records, "correctness_pass_rate": sum(record["correctness"] for record in verifier_records) / len(verifier_records), "format_pass_rate": sum(record["format_pass"] for record in verifier_records) / len(verifier_records), "unjudgeable_count": sum(record["status"] == "unjudgeable" for record in verifier_records), "reward_std_mean": float(torch.stack([rewards[group_ids == gid].std(unbiased=False) for gid in group_ids.unique()]).mean()), "nonzero_advantages": int(advantages.ne(0).sum()), "zero_variance_guard_passed": bool(collapsed_advantages.eq(0).all()), "losses": losses, "policy_separation": separation, "gradient_norms": gradient_norms, "mean_clip_fraction": sum(clip_fractions) / len(clip_fractions), "median_update_ms": median_ms, "p95_update_ms": p95_ms, "peak_allocated_bytes": int(torch.cuda.max_memory_allocated())})
            del optimizer, model, base; optimizer = model = None

        highest_separation = max(result["candidates"], key=lambda item: item["policy_separation"])
        passed = all(item["policy_separation"] > 0 and item["zero_variance_guard_passed"] and item["reward_std_mean"] > 0 for item in result["candidates"])
        result.update({"hardware": cuda_hardware_snapshot(), "highest_separation_candidate": {"candidate_set": highest_separation["candidate_set"], "group_size": highest_separation["group_size"], "interpretation": "diagnostic_only_not_configuration_selection"}, "evidence_level": "real_model_grpo_rlvr_mechanism_benchmark", "decision": "accept_mechanism" if passed else "tune"})
    except Exception as error:
        result.update({"failure": failure_record(execution_stage, error), "evidence_level": "failed_real_gpu_attempt", "decision": "reject_until_fixed"})
    finally:
        del optimizer, model
        gc.collect(); torch.cuda.empty_cache()
elif RUN_MODE != "dry_run":
    raise ValueError("RUN_MODE 只能是 dry_run 或 real_gpu")

save_json(OUTPUT_PATH, result)
print(OUTPUT_PATH)
print(result["decision"], result["failure"])

```

### 5.3 Read the results

This section only reads the JSON corresponding to the current `RUN_LABEL`. First confirm that the verifier identity, reward components, and unjudgeable status have all been recorded, then check reward dispersion and the zero-variance guard, and finally compare policy separation, clip fraction, time, and memory across the two tiers of candidate-coverage conditions.


```python
import json

if not OUTPUT_PATH.exists():
    print(f"尚未找到结果文件：{OUTPUT_PATH}")
else:
    record = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    print(json.dumps({key: record.get(key) for key in ("run_label", "model", "highest_separation_candidate", "failure", "evidence_level", "decision")}, ensure_ascii=False, indent=2))
    for candidate in record.get("candidates", []):
        print({key: candidate.get(key) for key in ("candidate_set", "group_size", "correctness_pass_rate", "format_pass_rate", "unjudgeable_count", "reward_std_mean", "nonzero_advantages", "zero_variance_guard_passed", "policy_separation", "mean_clip_fraction", "median_update_ms", "peak_allocated_bytes")})

```

### 5.4 Interpret the evidence and decision

First check the verifier version, reward components, and unjudgeable status, then interpret the intra-group advantages and policy separation. The v3 `default3` run on an RTX 5070 Ti has completed the comparison between the minimal candidate group and the expanded candidate group; both tiers produce valid advantages and policy separation, and the highest separation is only a diagnostic field, not an indication that the expanded candidate group or a larger group size is better.

| Observation item | Field read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Run and protocol | `failure`, model commit, workload version | v3 `default3` has no failure; model commit is `7ae5576…`; workload is v3 | Re-run in full when candidates, verifier rules, or the update budget change |
| Verifier contract | `verifier`, `correctness_pass_rate`, `format_pass_rate`, `unjudgeable_count` | Minimal group / expanded group: correctness is 0.50 for both; format pass rate 1.00 / 0.625; the expanded group has 1 unjudgeable candidate | Verifier components and failure status are recomputable; do not keep only the total reward |
| Mechanism and path | `reward_std_mean`, `nonzero_advantages`, `zero_variance_guard_passed` | Reward standard deviation 0.500 / 0.489; non-zero advantages 4 / 8; zero-variance guard passed | The mechanism chain from rewards to intra-group advantages holds |
| Correctness or quality | `policy_separation`, `mean_clip_fraction`, `gradient_norms` | Minimal group / expanded group: separation 1.476 / 1.731; clip fraction 0.438 / 0.594; the final-step gradient norm in the expanded group is 0 | Both tiers have the correct direction; the expanded group already shows signs of clipping saturation |
| Resources and performance | `median_update_ms`, `p95_update_ms`, `peak_allocated_bytes` | Minimal group / expanded group: median update time 47.58 / 76.88 ms; peak memory 2.16 / 3.29 GB | Describes only the cost of this candidate-coverage change; do not attribute it purely to group size |
| Evidence and decision | `evidence_level`, `decision`, `highest_separation_candidate` | v3 is `accept_mechanism`; the expanded group has higher separation but a clip rate of 0.594 and a final-step gradient of 0 | Accept the mechanism from verifier rewards to the GRPO update; the expanded group is used to expose clipping saturation, not as an automatic best-selection result |

## Related Reading

- [Part 02 · 17 DPO Offline Preference Optimization](../02_PyTorch_Algorithms/17_DPO_Loss_Tutorial.md)
- [Part 02 · 50 Preference Data and Evaluation](../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.md)
- [Part 02 · 85 GRPO Groupwise Alignment Project](../02_PyTorch_Algorithms/85_GRPO_Groupwise_Alignment_Project.md)
- [DeepSeekMath / GRPO paper](https://arxiv.org/abs/2402.03300)
- [TRL GRPOTrainer documentation](https://huggingface.co/docs/trl/grpo_trainer)