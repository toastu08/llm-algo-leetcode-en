# PT-RLOO. Leave One Out Policy Optimization | 留一基线策略优化

**Difficulty:** Hard | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `post-training alignment`, `RLOO`, `online policy optimization` | **Audience:** learners of training mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Online policy optimization needs to turn the rewards of sampled responses into a low-variance update signal. RLOO samples multiple responses for the same prompt and uses "the mean of the remaining rewards excluding the current response" as the baseline, so it does not need to train a separate value model (Critic). After completing this section, you should be able to compute the leave-one-out advantage, explain how it differs from the GRPO group-mean baseline, and check the sequence-level clipped objective.

**Keywords:** `RLOO`, `leave-one-out baseline`, `policy ratio`, `online reinforcement learning`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [`BASE-CPU`](../guide.md#base-cpu) by default and run [the problems and tests in Step 4](#mechanism-practice).
- **Framework check:** To check TRL's RLOO loss entry point, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); this environment already includes the basic-exercise dependencies, so after completing Step 4 you can directly run the [framework conformance check](#framework-check).

---
## Prerequisite Reading

- [PT-REWARD-SIGNAL](./PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.md): distinguish reward, return, value, and advantage.
- [18 GRPO](./18_GRPO_Loss_Tutorial.md): compare within-group reward centering and relative updates.
- [PT-ROLLOUT-LIFECYCLE](./PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.md): fix the sampling policy version and trajectory identity.

---
## Step 1: How responses to the same prompt form a comparable sampling group

RLOO samples $K\ge2$ responses for the same prompt $x_g$ and records the sampling policy version, reward function version, and group boundary. Only responses in the same group share a baseline; responses from different prompts, different reward definitions, or different policy versions cannot be mixed together just to fill the group size. The reward function may return a missing value; in that case the response cannot enter the baseline denominator of other responses, nor can it receive an update signal.

The leave-one-out baseline must exclude the current response, so that the same reward does not appear in both the evaluated item and the comparison baseline. Let $S_g$ be the index set of scorable responses in group $g$, and let $R_{g,i}$ be the shaped reward of response $i$ before it enters the leave-one-out computation. For $i\in S_g$, the leave-one-out baseline and the response-level advantage are:

$$b_{g,-i}=\frac{1}{|S_g|-1}\sum_{j\in S_g,\,j\ne i}R_{g,j},\qquad A_{g,i}=R_{g,i}-b_{g,-i}.$$

$b_{g,-i}$ is the baseline after excluding the current response, and $A_{g,i}$ is the response-level advantage. If a group has only one scorable response, there is no comparable object, and the advantage of that response is set to zero.

![Multiple rewards for the same prompt each remove the current response to form a leave-one-out baseline](../public/02_PyTorch_Algorithms/pt_rloo_leave_one_out.svg)
## Step 2: How external rewards and Reference KL form the shaped reward

An external reward can be obtained by weighting multiple components. To keep the sampling policy from drifting away from the fixed Reference, RLOO first accumulates the first-order log ratio over the response tokens and then subtracts the KL penalty from the external reward:

$$r_i^{ext}=\sum_m w_m r_{i,m},\qquad k_i=\sum_t m_{i,t}\left[\log\pi_{old}(y_{i,t})-\log\pi_{ref}(y_{i,t})\right],$$

$$R_i=r_i^{ext}-\beta k_i,\qquad \beta\ge0.$$

$m_{i,t}$ is the valid position of the response, $\pi_{old}$ is the sampling policy that generated the response, and $\pi_{ref}$ is the fixed reference policy. Here $k_i$ is a first-order per-token estimate and may be negative for an individual sample; it is used as a reward shaping term and should not be conflated with the non-negative KL approximation in the GRPO objective.

GRPO commonly uses the group mean including the current response and may scale by the group standard deviation; RLOO instead excludes the current response in the shaped reward. Both rely on multiple responses to the same prompt, but their baselines, KL positions, and reduction methods cannot be interchanged.

| Method | Baseline | Requires a Critic | Conditions that must be fixed |
|:---|:---|:---|:---|
| PPO + GAE | Learned $V_\phi(s_t)$ | Yes | Trajectory state, value target, and GAE parameters |
| GRPO | Group mean, optional standard-deviation scaling | No | Group boundary, standard-deviation computation, and zero-variance rule |
| RLOO | Leave-one-out mean of the shaped reward | No | Number of scorable responses per group, reward weights, KL coefficient, and leave-one-out rule |
## Step 3: How the leave-one-out advantage enters the constrained update

The current policy sums only over valid response tokens to obtain the sequence score, and then compares it with the old-policy sequence score saved when the response was generated:

$$\rho_i=\exp\left(\log\pi_\theta(y_i\mid x_i)-\log\pi_{old}(y_i\mid x_i)\right).$$

Given the lower clipping $\epsilon_l$ and upper clipping $\epsilon_h$, the sequence-level objective is:

$$L_i=-\min\left(\rho_iA_i,\operatorname{clip}(\rho_i,1-\epsilon_l,1+\epsilon_h)A_i\right).$$

where $A_i$ is the leave-one-out advantage produced by the shaped reward. When $A_i>0$, the main effect is to limit too-rapid probability increase; when $A_i<0$, the main effect is to limit too-rapid probability decrease. Gradients should be stopped for the old-policy scores, Reference scores, and advantages; after the sampling policy, reward function, or group boundary changes, old advantages cannot continue to be reused.

![Rewards pass through the leave-one-out baseline to form advantages, which then combine with the sequence policy ratio into the clipped objective](../public/02_PyTorch_Algorithms/pt_rloo_update_path.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement the leave-one-out advantage and the sequence clipped objective

The problem area reproduces the RLOO update using token log probabilities, response masks, rewards, and group identifiers. The skeleton provides input validation and the result structure; learners complete the sequence score, KL reward shaping, the missing-reward-aware leave-one-out advantage, and the asymmetric clipped objective. The tests cover variable-length responses, missing rewards, single-element groups, positive and negative advantages, and gradient boundaries.

| TODO / Function | Mechanism completed by the learner | Constraint that must be met | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Aggregate valid response tokens<br>`aggregate_sequence_logps` | Aggregate valid response tokens | The mask is same-shaped and each response is non-empty | Variable-length responses and Padding isolation |
| TODO 2: Shape the response-level reward<br>`shape_rloo_rewards` | Use Reference KL as a sequence reward penalty | External rewards are in the same batch; old policy and Reference are fixed | Manually computed KL value, missing rewards, and gradient isolation |
| TODO 3: Compute the missing-reward-aware leave-one-out advantage<br>`leave_one_out_advantages` | Use only scorable sibling responses in the same group to compute the baseline | A single scorable response and missing rewards produce no signal | Manually computed values within the group, zero-sum property, and singleton boundary |
| TODO 4: Construct the asymmetric clipped objective<br>`rloo_policy_loss` | Construct the sequence ratio and the asymmetric clipped objective | Upper and lower clipping are positive; old policy and advantages are fixed | Positive and negative advantages, finite loss, and gradient boundaries |

```python
import torch
```


```python
import math

def aggregate_sequence_logps(token_logps, completion_mask):
    """Aggregate sequence log probabilities over valid response tokens."""
    if token_logps.ndim != 2 or token_logps.shape != completion_mask.shape:
        raise ValueError("token_logps 与 completion_mask 必须是同形二维张量")
    if completion_mask.dtype != torch.bool:
        raise ValueError("completion_mask 必须是布尔张量")
    mask = completion_mask
    if torch.any(mask.sum(dim=-1) == 0):
        raise ValueError("每条回答至少需要一个有效 Token")
    if not torch.isfinite(token_logps[mask]).all():
        raise ValueError("有效回答位置的 token_logps 必须为有限数")
    # ==========================================
    # TODO 1: Aggregate valid response tokens
    # ==========================================
    # sequence_logps = ???  # [batch]; Padding and non-finite placeholder values cannot enter the sequence score.
    raise NotImplementedError("TODO 1：聚合有效回答 Token")
    return sequence_logps


def shape_rloo_rewards(external_rewards, old_token_logps, reference_token_logps, completion_mask, beta=0.0):
    """Shape external rewards with the response-level KL penalty between the old policy and the Reference."""
    if external_rewards.ndim != 1 or old_token_logps.shape != reference_token_logps.shape:
        raise ValueError("外部奖励必须是一维，旧策略与 Reference Token 得分必须同形")
    if old_token_logps.ndim != 2 or old_token_logps.shape != completion_mask.shape:
        raise ValueError("Token 得分、Reference 得分与 mask 必须是同形二维张量")
    beta = float(beta)
    if external_rewards.shape[0] != old_token_logps.shape[0] or not math.isfinite(beta) or beta < 0:
        raise ValueError("奖励批次大小必须匹配且 beta 必须是非负有限数")
    if torch.isinf(external_rewards).any():
        raise ValueError("外部奖励可用 NaN 表示缺失，但不能包含无穷值")
    if completion_mask.dtype != torch.bool:
        raise ValueError("completion_mask 必须是布尔张量")
    mask = completion_mask
    if not torch.isfinite(old_token_logps[mask]).all() or not torch.isfinite(reference_token_logps[mask]).all():
        raise ValueError("有效回答位置的旧策略与 Reference 得分必须有限")
    if torch.any(mask.sum(dim=-1) == 0):
        raise ValueError("每条回答至少需要一个有效 Token")
    # ==========================================
    # TODO 2: Shape the response-level reward
    # ==========================================
    # sequence_kl = ???  # [batch]; aggregate only the response range, and freeze the old policy and Reference.
    # shaped_rewards = ???  # [batch]; missing external rewards must remain missing.
    raise NotImplementedError("TODO 2：塑形回答级奖励")
    return shaped_rewards, sequence_kl


def leave_one_out_advantages(rewards, group_ids):
    """Compute response-level leave-one-out advantages by prompt group."""
    if rewards.ndim != 1 or rewards.numel() == 0 or group_ids.shape != rewards.shape:
        raise ValueError("rewards 与 group_ids 必须是同形非空一维张量")
    if torch.isinf(rewards).any():
        raise ValueError("缺失奖励只能使用 NaN，不能使用无穷值")
    advantages = torch.zeros_like(rewards)
    for group_id in group_ids.unique(sorted=True):
        mask = group_ids == group_id
        group_rewards = rewards[mask]
        scorable = ~torch.isnan(group_rewards)
        count = int(scorable.sum().item())
        if count < 2:
            continue
        group_sum = group_rewards[scorable].sum()
        # ==========================================
        # TODO 3: Compute the missing-reward-aware leave-one-out advantage
        # ==========================================
        # baselines = ???  # [scorable_count]; each entry uses only the other scorable responses in the same group.
        # group_advantages = ???  # [group_size]; missing-reward positions remain zero.
        raise NotImplementedError("TODO 3：计算缺失奖励感知的留一优势")
        advantages[mask] = group_advantages
    return advantages


def rloo_policy_loss(new_logps, old_logps, advantages, epsilon_low=0.2, epsilon_high=0.2):
    """Return the sequence-level RLOO clipped loss and policy ratios."""
    if new_logps.ndim != 1 or new_logps.numel() == 0 or not (new_logps.shape == old_logps.shape == advantages.shape):
        raise ValueError("新旧得分与优势必须是同形非空一维张量")
    epsilon_low, epsilon_high = float(epsilon_low), float(epsilon_high)
    if not math.isfinite(epsilon_low) or not math.isfinite(epsilon_high) or not 0 < epsilon_low < 1 or epsilon_high <= 0:
        raise ValueError("epsilon_low 必须位于 0 与 1 之间，epsilon_high 必须为正有限数")
    if not torch.isfinite(new_logps).all() or not torch.isfinite(old_logps).all() or not torch.isfinite(advantages).all():
        raise ValueError("策略得分与优势必须为有限数")
    # ==========================================
    # TODO 4: Construct the asymmetric clipped objective
    # ==========================================
    # ratios = ???  # [batch]; only the new-policy scores keep gradients.
    # fixed_advantages = ???  # [batch]; advantages must stop gradients after sampling.
    # clipped = ???  # [batch]; use independent upper and lower clipping ranges.
    # losses = ???  # [batch]; choose the conservative value of the two surrogate objectives per response.
    raise NotImplementedError("TODO 4：构造非对称裁剪目标")
    return losses, ratios
```

## Tests

```python
def test_rloo_sequence_aggregation():
    """Verify that variable-length responses aggregate only valid tokens and that Padding placeholder values do not propagate."""
    token_logps = torch.tensor([[-1.0, -2.0, -float("inf")], [-0.5, -1.5, -2.0]])
    mask = torch.tensor([[True, True, False], [False, True, True]])
    assert torch.allclose(aggregate_sequence_logps(token_logps, mask), torch.tensor([-3.0, -3.5]))


def test_rloo_reward_shaping():
    """Verify response-level KL shaping, missing-reward preservation, and gradient isolation of fixed tensors."""
    external = torch.tensor([2.0, float("nan")])
    old = torch.tensor([[-0.8, -0.4], [-0.5, -0.5]], requires_grad=True)
    reference = torch.tensor([[-1.0, -0.5], [-0.4, -0.7]], requires_grad=True)
    mask = torch.tensor([[True, True], [True, False]])
    shaped, sequence_kl = shape_rloo_rewards(external, old, reference, mask, beta=0.5)
    assert torch.allclose(sequence_kl, torch.tensor([0.3, -0.1]))
    assert torch.allclose(shaped[0], torch.tensor(1.85)) and torch.isnan(shaped[1])
    assert not shaped.requires_grad and old.grad is None and reference.grad is None


def test_leave_one_out_advantages():
    """Use two groups of manually computed rewards to verify the leave-one-out baseline, group isolation, and missing-value handling."""
    rewards = torch.tensor([1.0, 2.0, 4.0, 3.0, float("nan"), 7.0])
    groups = torch.tensor([0, 0, 0, 1, 1, 1])
    advantages = leave_one_out_advantages(rewards, groups)
    expected = torch.tensor([-2.0, -0.5, 2.5, -4.0, 0.0, 4.0])
    assert torch.allclose(advantages, expected)
    assert torch.allclose(advantages[:3].sum(), torch.tensor(0.0))
    assert torch.allclose(advantages[3:].sum(), torch.tensor(0.0))


def test_leave_one_out_contract():
    """Verify that no spurious update signal is produced when there is no comparable sibling."""
    singleton = leave_one_out_advantages(torch.tensor([1.0, 2.0]), torch.tensor([0, 1]))
    assert torch.equal(singleton, torch.zeros(2)), "没有可比较兄弟时优势应为零"


def test_rloo_policy_loss():
    """Verify the sequence clipping results for positive and negative advantages and the gradient boundary between the new and old policies."""
    new = torch.tensor([-1.0, -0.5, -1.5, -0.2], requires_grad=True)
    old = torch.tensor([-1.1, -0.4, -1.6, -0.3], requires_grad=True)
    advantages = torch.tensor([-1.0, 1.0, -1.0, 1.0], requires_grad=True)
    losses, ratios = rloo_policy_loss(new, old, advantages, epsilon_low=0.1, epsilon_high=0.2)
    assert torch.allclose(ratios, torch.exp(new.detach() - old.detach()))
    assert losses.shape == (4,) and torch.isfinite(losses).all()
    losses.mean().backward()
    assert new.grad is not None and old.grad is None and advantages.grad is None


def test_rloo_asymmetric_clipping_boundaries():
    """Hit the asymmetric upper and lower bounds separately, and verify that an offset in the opposite direction is not incorrectly clipped."""
    ratios = torch.tensor([1.5, 0.6, 0.6, 1.5], dtype=torch.float64)
    old = torch.full((4,), -2.0, dtype=torch.float64)
    new = (old + ratios.log()).requires_grad_()
    advantages = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    losses, actual_ratios = rloo_policy_loss(new, old, advantages, epsilon_low=0.1, epsilon_high=0.3)
    assert torch.allclose(actual_ratios, ratios)
    assert torch.allclose(losses, torch.tensor([-1.3, 0.9, -0.6, 1.5], dtype=torch.float64))
    losses.sum().backward()
    assert torch.allclose(new.grad[:2], torch.zeros(2, dtype=torch.float64))
    assert torch.allclose(new.grad[2:], torch.tensor([-0.6, 1.5], dtype=torch.float64))
    boundary_ratios = torch.tensor([0.9, 1.3], dtype=torch.float64)
    boundary_losses, _ = rloo_policy_loss(old[:2] + boundary_ratios.log(), old[:2], advantages[:2], epsilon_low=0.1, epsilon_high=0.3)
    assert torch.allclose(boundary_losses, torch.tensor([-0.9, 1.3], dtype=torch.float64))


def test_rloo_input_checks():
    """Verify that shape mismatches and invalid clipping ranges are explicitly rejected."""
    values = torch.zeros(2)
    try:
        rloo_policy_loss(values, values[:-1], values)
    except ValueError:
        pass
    else:
        raise AssertionError("形状不一致必须被拒绝")
    invalid_calls = [
        lambda: rloo_policy_loss(values, values, values, epsilon_low=1.0),
        lambda: rloo_policy_loss(values, values, values, epsilon_high=float("inf")),
        lambda: leave_one_out_advantages(torch.tensor([1.0, float("inf")]), torch.tensor([0, 0])),
        lambda: aggregate_sequence_logps(torch.zeros(1, 2), torch.ones(1, 2)),
    ]
    for call in invalid_calls:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("非法 RLOO 数值、裁剪范围或掩码必须被拒绝")


def run_rloo_tests():
    """Run the RLOO tests for sequence aggregation, reward shaping, leave-one-out advantages, and the policy objective."""
    test_rloo_sequence_aggregation()
    test_rloo_reward_shaping()
    test_leave_one_out_advantages()
    test_leave_one_out_contract()
    test_rloo_policy_loss()
    test_rloo_asymmetric_clipping_boundaries()
    test_rloo_input_checks()
    print("✅ RLOO 序列聚合、奖励塑形、缺失奖励、留一优势与非对称裁剪通过。")


run_rloo_tests()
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


def aggregate_sequence_logps(token_logps, completion_mask):
    """Aggregate sequence log probabilities over valid response tokens."""
    if token_logps.ndim != 2 or token_logps.shape != completion_mask.shape:
        raise ValueError("token_logps 与 completion_mask 必须是同形二维张量")
    if completion_mask.dtype != torch.bool:
        raise ValueError("completion_mask 必须是布尔张量")
    mask = completion_mask
    if torch.any(mask.sum(dim=-1) == 0):
        raise ValueError("每条回答至少需要一个有效 Token")
    if not torch.isfinite(token_logps[mask]).all():
        raise ValueError("有效回答位置的 token_logps 必须为有限数")
    # TODO 1: Aggregate valid response tokens.
    sequence_logps = token_logps.masked_fill(~mask, 0.0).sum(dim=-1)
    return sequence_logps


def shape_rloo_rewards(external_rewards, old_token_logps, reference_token_logps, completion_mask, beta=0.0):
    """Shape external rewards with the response-level KL penalty between the old policy and the Reference."""
    if external_rewards.ndim != 1 or old_token_logps.shape != reference_token_logps.shape:
        raise ValueError("外部奖励必须是一维，旧策略与 Reference Token 得分必须同形")
    if old_token_logps.ndim != 2 or old_token_logps.shape != completion_mask.shape:
        raise ValueError("Token 得分、Reference 得分与 mask 必须是同形二维张量")
    beta = float(beta)
    if external_rewards.shape[0] != old_token_logps.shape[0] or not math.isfinite(beta) or beta < 0:
        raise ValueError("奖励批次大小必须匹配且 beta 必须是非负有限数")
    if torch.isinf(external_rewards).any():
        raise ValueError("外部奖励可用 NaN 表示缺失，但不能包含无穷值")
    if completion_mask.dtype != torch.bool:
        raise ValueError("completion_mask 必须是布尔张量")
    mask = completion_mask
    if not torch.isfinite(old_token_logps[mask]).all() or not torch.isfinite(reference_token_logps[mask]).all():
        raise ValueError("有效回答位置的旧策略与 Reference 得分必须有限")
    if torch.any(mask.sum(dim=-1) == 0):
        raise ValueError("每条回答至少需要一个有效 Token")
    # TODO 2: Shape the response-level reward.
    sequence_kl = (old_token_logps.detach() - reference_token_logps.detach()).masked_fill(~mask, 0.0).sum(dim=-1)
    shaped_rewards = external_rewards.detach() - beta * sequence_kl
    return shaped_rewards, sequence_kl


def leave_one_out_advantages(rewards, group_ids):
    """Compute response-level leave-one-out advantages by prompt group."""
    if rewards.ndim != 1 or rewards.numel() == 0 or group_ids.shape != rewards.shape:
        raise ValueError("rewards 与 group_ids 必须是同形非空一维张量")
    if torch.isinf(rewards).any():
        raise ValueError("缺失奖励只能使用 NaN，不能使用无穷值")
    # TODO 3: Compute the missing-reward-aware leave-one-out advantage.
    advantages = torch.zeros_like(rewards)
    for group_id in group_ids.unique(sorted=True):
        mask = group_ids == group_id
        group_rewards = rewards[mask]
        scorable = ~torch.isnan(group_rewards)
        count = int(scorable.sum().item())
        if count < 2:
            continue
        group_sum = group_rewards[scorable].sum()
        baselines = (group_sum - group_rewards[scorable]) / (count - 1)
        group_advantages = torch.zeros_like(group_rewards)
        group_advantages[scorable] = group_rewards[scorable] - baselines
        advantages[mask] = group_advantages
    return advantages


def rloo_policy_loss(new_logps, old_logps, advantages, epsilon_low=0.2, epsilon_high=0.2):
    """Return the sequence-level RLOO clipped loss and policy ratios."""
    if new_logps.ndim != 1 or new_logps.numel() == 0 or not (new_logps.shape == old_logps.shape == advantages.shape):
        raise ValueError("新旧得分与优势必须是同形非空一维张量")
    epsilon_low, epsilon_high = float(epsilon_low), float(epsilon_high)
    if not math.isfinite(epsilon_low) or not math.isfinite(epsilon_high) or not 0 < epsilon_low < 1 or epsilon_high <= 0:
        raise ValueError("epsilon_low 必须位于 0 与 1 之间，epsilon_high 必须为正有限数")
    if not torch.isfinite(new_logps).all() or not torch.isfinite(old_logps).all() or not torch.isfinite(advantages).all():
        raise ValueError("策略得分与优势必须为有限数")
    # TODO 4: Construct the asymmetric clipped objective.
    ratios = torch.exp(new_logps - old_logps.detach())
    fixed_advantages = advantages.detach()
    clipped = ratios.clamp(1.0 - epsilon_low, 1.0 + epsilon_high)
    losses = -torch.minimum(ratios * fixed_advantages, clipped * fixed_advantages)
    return losses, ratios
```

### Analysis

#### TODO 1: Aggregate valid response tokens

- **Basis for judgment:** The sequence ratio can cover only response tokens; the Prompt, Padding, and placeholder values cannot enter the score.
- **Implementation and evidence:** First require the input to be a boolean mask, then zero out invalid positions before summing; the variable-length response test also inserts `-inf` Padding to prove that invalid values do not propagate.

#### TODO 2: Shape the response-level reward

- **Basis for judgment:** KL shaping uses the old policy and Reference fixed when the response was generated, and a missing external reward cannot be disguised as a valid reward by the penalty term.
- **Implementation and evidence:** Aggregate the gradient-stopped log ratio within the response mask, and then subtract the penalty from the external reward; the tests check the manually computed value, `NaN` preservation, and gradient isolation.

#### TODO 3: Compute the missing-reward-aware leave-one-out advantage

- **Basis for judgment:** The current response cannot enter its own baseline, and different prompts cannot share comparison items; when there are fewer than two scorable responses, there is no leave-one-out reference.
- **Implementation and evidence:** Filter missing rewards by group, and construct the sibling mean by subtracting the current reward from the group sum; the manual test verifies that the within-group advantages sum to zero, and the singleton test verifies the zero-signal rule.

#### TODO 4: Construct the asymmetric clipped objective

- **Basis for judgment:** The old policy and the advantages are both fixed evidence after sampling, and only the new-policy scores participate in the update; positive and negative advantages must share the same conservative clipping rule.
- **Implementation and evidence:** Construct the ratio from the sequence log-probability difference, clip within the asymmetric bounds, and then take the smaller surrogate objective per sample; `test_rloo_asymmetric_clipping_boundaries` uses a lower bound of 0.9 and an upper bound of 1.3 to check the exact loss for upper clipping of a positive advantage, lower clipping of a negative advantage, and no clipping in the opposite direction, and confirms that the gradient on the saturated side is zero; another test confirms that the old policy and the advantages do not receive gradients.
<a id="framework-check"></a>

## Framework conformance check (optional)

Below, controlled per-token log probabilities and leave-one-out advantages are provided to TRL `RLOOTrainer._compute_loss` to check the sequence sum, policy ratio, and clipped objective, without downloading a model.

| Check item | This section's implementation | TRL path | Pass condition |
|:---|:---|:---|:---|
| Sequence score | Sum of response token log probabilities | The Trainer sums according to `completion_mask` | The controlled sequence scores match |
| Clipped objective | Response-level advantage and sequence-level policy ratio | `RLOOTrainer._compute_loss` | The Batch loss matches under the same advantages and clipping range |

```python
from collections import defaultdict
from importlib.metadata import version
from types import SimpleNamespace

try:
    from trl import RLOOTrainer
except ImportError:
    framework_check = {"status": "skipped", "reason": "请使用 PT-CPU 环境运行本单元"}
else:
    class _LocalAccelerator:
        @staticmethod
        def reduce(value, reduction="sum"):
            return value

        @staticmethod
        def gather(value):
            return value

    class _ControlledPolicy:
        training = False

    def check_rloo_framework_conformance():
        """Check this section's sequence clipped objective against the internal loss entry point of TRL RLOO."""
        new = torch.tensor([-1.0, -0.5, -1.5, -0.2])
        old = torch.tensor([-1.1, -0.4, -1.6, -0.3])
        advantages = torch.tensor([-1.0, 1.0, -1.0, 1.0])
        local_losses, _ = rloo_policy_loss(new, old, advantages, epsilon_low=0.2, epsilon_high=0.2)
        per_token_logps = new[:, None].repeat(1, 2) / 2

        def controlled_logps(*args, **kwargs):
            return per_token_logps, torch.zeros_like(per_token_logps), None

        model = _ControlledPolicy()
        trainer = SimpleNamespace(
            model=model, _get_per_token_logps_and_entropies=controlled_logps,
            aux_loss_enabled=False, epsilon_low=0.2, epsilon_high=0.2,
            _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
            accelerator=_LocalAccelerator(),
        )
        inputs = {
            "prompt_ids": torch.zeros(4, 1, dtype=torch.long),
            "prompt_mask": torch.ones(4, 1),
            "completion_ids": torch.zeros(4, 2, dtype=torch.long),
            "completion_mask": torch.ones(4, 2),
            "old_logps": old, "advantages": advantages,
        }
        framework_loss = RLOOTrainer._compute_loss(trainer, model, inputs)
        checks = {
            "sequence_sum_match": bool(torch.allclose(per_token_logps.sum(dim=1), new)),
            "batch_loss_match": bool(torch.isclose(framework_loss, local_losses.mean(), atol=1e-6, rtol=1e-6).item()),
        }
        if not all(checks.values()):
            raise AssertionError(f"RLOO 框架一致性核对失败：{checks}")
        return {
            "status": "passed", "versions": {"trl": version("trl")},
            "framework_path": "RLOOTrainer._compute_loss", "checks": checks,
        }

    framework_check = check_rloo_framework_conformance()

framework_check
```

## Related Reading

- [18 GRPO](./18_GRPO_Loss_Tutorial.md)
- [PT-ROLLOUT-LIFECYCLE](./PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.md)
- [TRL RLOO Trainer](https://huggingface.co/docs/trl/rloo_trainer)
- [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback](https://arxiv.org/abs/2402.14740)