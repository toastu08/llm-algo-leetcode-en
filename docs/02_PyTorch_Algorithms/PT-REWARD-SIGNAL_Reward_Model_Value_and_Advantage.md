# PT-REWARD-SIGNAL. Reward Model Value and Advantage | 奖励、价值与优势信号

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `post-training`, `reward signal`, `advantage estimation` | **Audience:** learners of reward optimization mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

In post-training, task feedback, reward, return, value, and advantage may all appear as numbers, but they sit at different stages. Task feedback and the sampled log-probability ratio constraint first form action-position rewards, and the rewards are then accumulated backward into returns; PPO uses a per-token value baseline to form advantages, while GRPO uses candidate groups under the same prompt to form response-level advantages.

Inputs include task feedback, the log probabilities of the current policy and the reference policy on the sampled tokens, and the action mask; outputs include action-position rewards, discounted returns, PPO per-token advantages, and GRPO intra-group advantages.

**Keywords:** task reward, sampled log-probability ratio constraint, return, value, advantage

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** by default use [`BASE-CPU`](../guide.md#base-cpu) to run [the Step 4 problems and tests](#mechanism-practice).
- **Framework check:** if you need to check TRL's log probabilities of sampled tokens and the GRPO intra-group scaling convention, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); after completing Step 4, run the [framework conformance check](#framework-check).
- **GPU measurement:** if you need to verify the policy shift and reward-signal matrix on a real model, read [Step 5](#gpu-experiment); the experiment environment and fixed workload are in 5.1 of that step.

---
## Prerequisite Reading

**Introduction:** First distinguish the language-model loss, the policy log probabilities, and task feedback; when using a learned reward, also confirm that the reward model has passed hold-out calibration.

- [Part 02 · 13 SFT Training Loop](./13_SFT_Training_Loop.md): understand the token-level prediction target and valid supervision positions.
- [Part 02 · 50 Preference Data and Alignment Evaluation](./50_Preference_Data_and_Evaluation.md): understand the boundary between task feedback and independent evaluation.
- Learned-reward branch: [Part 02 · PT-REWARD-MODEL Reward Model Training and Calibration](./PT-REWARD-MODEL_Reward_Model_Training_and_Calibration.md).
  
---
## Step 1: How task feedback and the reference-policy constraint form the token reward

The policy model first generates a response or trajectory, and the environment, a rule verifier, or a reward model gives task feedback on the result. The frozen reference policy does not evaluate task quality; instead, it provides comparison log probabilities for the same batch of sampled tokens, so that the shift of the current policy can be constrained.

The log-probability difference between the current policy and the reference policy on the sampled tokens is used to construct the penalty term. It is a per-sample estimate of the log-probability ratio and is not equivalent to the exact KL divergence computed over the entire vocabulary distribution. Task feedback and this constraint term first form the reward sequence, from which the return and advantage are then computed. Let $s_t$ and $a_t$ denote the state and the sampled action at position $t$, respectively, $m_t\in\{0,1\}$ denote the action mask, $T$ be the terminal position, $r^{task}$ be the task feedback, $\pi_\theta$ and $\pi_{ref}$ be the current policy and the frozen reference policy, respectively, and $\beta_{KL}\geq0$ be the constraint coefficient. The token reward used in this section is:

$$
r_t=m_t\left[\mathbf 1(t=T)r^{task}-\beta_{KL}\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{ref}(a_t\mid s_t)\right)\right].
$$

The log-probability difference here is computed only on the actions that have already been sampled; it is a sample estimate of the KL constraint and cannot replace the exact KL over the full vocabulary distribution.

| Signal | Source | Question it answers |
|:---|:---|:---|
| Task feedback | Environment, rule verifier, or reward model | How well was this result completed? |
| Reference-policy constraint | Log-probability difference between the current policy and the reference policy on the sampled tokens | What is the cost of deviating from the baseline? |
| Return | Discounted cumulative reward starting from the current position | How much feedback was actually obtained after this state? |
| Value | The value model's estimate of the future return | How much feedback can usually be obtained in the current state? |
| Advantage | Difference between the return and some baseline | How much better is this action or response than the baseline? |

![The transformation chain from reward signal to policy update](../public/02_PyTorch_Algorithms/pt_reward_signal_overview.svg)
## Step 2: How the terminal reward propagates backward to every valid token

Task correctness usually cannot be judged until the response ends, whereas the policy update acts on every generated token. For a trajectory with only terminal feedback, the task reward can be written into the last valid token, the reference-policy constraint can be added at each valid position, and the discounted return can then be accumulated from back to front. If the task provides process rewards, they should be written into the corresponding action positions and must not all be moved to the endpoint.

`gamma` controls the decay rate at which distant feedback propagates forward: `gamma=1` retains the full terminal feedback, and a smaller `gamma` weakens the distant signal received by early tokens. Padding, prompt tokens, and environment observations are not policy actions and must be excluded by the mask; otherwise rewards will be written into the wrong positions.

Let $r_k$ be the token reward at position $k$, and $\gamma\in[0,1]$ be the discount factor. The discounted return from position $t$ to the terminal position $T$ is:

$$
G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k
=r_t+\gamma G_{t+1},\qquad G_{T+1}=0.
$$

This recursion explains why an implementation must scan from back to front, and also explains how $\gamma$, the terminal position, and the action mask jointly change the training signal received by early tokens.

| Timeline object | Typical granularity | Common risk |
|:---|:---|:---|
| Task feedback | Response / trajectory level, or a few process positions | Sparse and delayed; cannot directly distinguish all intermediate actions |
| Reference-policy constraint | Valid action token level | Too large a coefficient suppresses learning; too small a coefficient causes policy drift |
| Discounted return | token-level cumulative target | Discount, length, and mask change the weight of different positions |
| Relative advantage | token level or response level | Baseline bias, tied scores, or excessive variance make updates unstable |

![Terminal task reward, sampled log-probability ratio constraint, and backward cumulative return](../public/02_PyTorch_Algorithms/pt_reward_signal_timeline.svg)
## Step 3: Which baseline PPO and GRPO each use to compute advantages

PPO trains a value model to estimate state values and constructs per-position advantages from the difference between the return and the value estimate. GRPO usually does not maintain a separate value model; instead, it normalizes the rewards within a group of candidate responses to the same prompt, first obtaining a response-level relative advantage and then applying that signal to the valid action tokens of the corresponding response.

Reward model, value, and advantage cannot be substituted for one another: the reward model evaluates results, value predicts future cumulative feedback, and advantage measures improvement over a baseline. The state-value baseline of PPO and the intra-group comparison unit of GRPO also cannot be mixed. If the reward proxy has loopholes, both methods may raise the proxy score while lowering the real task quality; therefore reward components, independent evaluation, and failure samples must be recorded together.

Let $V_\phi(s_t)$ denote the value model with parameters $\phi$ and its return estimate for state $s_t$. The exercises in this section use the most direct return baseline:

$$
A_t^{PPO}=G_t-V_\phi(s_t).
$$

Complete PPO often uses generalized advantage estimation (GAE) to control the bias–variance trade-off, where $\delta_t$ is the temporal-difference residual and $\lambda\in[0,1]$ controls the decay of multi-step residuals:

$$
\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),\qquad
A_t^{GAE}=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}.
$$

GRPO does not use a state value model; instead, it forms response-level advantages within the candidate group $g$ of the same prompt. Here $R_i$ is the reward of the $i$-th response, $\mu_g$ and $\sigma_g$ are the intra-group mean and standard deviation, and $\varepsilon>0$ prevents division by zero when the variance is near zero:

$$
A_i^{GRPO}=\begin{cases}(R_i-\mu_g)/(\sigma_g+\varepsilon),&\sigma_g>\varepsilon,\\0,&\sigma_g\le\varepsilon.\end{cases}
$$

GAE is used to explain the complete PPO mechanism, but Step 4 implements only $G_t-V(s_t)$, so that the return recursion, the value baseline, and the intra-group baseline can be checked separately. Intra-group standard deviation also has statistical-convention differences: the population standard deviation divides directly by the number of candidates, while the sample standard deviation uses the Bessel correction; neither changes the centering direction, but they do change the scaling magnitude for a finite candidate group, so experiments and reproductions must record which convention was used.

| Method | Relative baseline | Strength | Main failure mode |
|:---|:---|:---|:---|
| PPO | The value model's state-value estimate | Can use state information and supports per-position advantage estimation | Value bias, extra model state, and training cost |
| GRPO | Intra-group reward statistics of candidate responses under the same prompt | Removes the separate value model; intra-group comparison is direct | Too few candidates, tied rewards, or incorrect ranking |
<a id="mechanism-practice"></a>

## Step 4: Implement token rewards, returns, and two kinds of advantages

The problem area first combines the terminal task feedback with the sampled token log-probability ratio within the action mask, and then computes the discounted return from back to front. Finally, it implements PPO's per-token value baseline and GRPO's intra-group response baseline separately, avoiding blending the two advantage estimates into a single formula.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Combine token rewards<br>`build_token_rewards` | Combine the task reward and the sampled log-probability ratio constraint on valid actions | Log probabilities and action mask have the same shape; the task reward is added only at the valid terminal position | Constraint sign, mask, terminal position, input contract |
| TODO 2: Accumulate returns in reverse<br>`discounted_returns` | Accumulate future rewards from back to front | `gamma` lies in `[0, 1]` | Recursion direction and discount value |
| TODO 3: Compute PPO advantages<br>`compute_advantages` | Build the relative update signal from per-token value estimates | Returns and value estimates have the same shape | Baseline subtraction and optional normalization |
| TODO 4: Compute GRPO intra-group advantages<br>`group_relative_advantages` | Form response-level advantages from the reward statistics of a candidate group under the same prompt | Rewards are a non-empty one-dimensional tensor; the standard-deviation correction must be legal; stay finite at near-zero variance | Translation invariance, the two standard-deviation conventions, and degenerate groups |

```python
import torch
```


```python
import math

# Problem area: complete the training signal in the order reward → return → PPO / GRPO advantage.
def build_token_rewards(task_reward, actor_log_probs, reference_log_probs, beta_kl, terminal_index=-1, action_mask=None):
    """Construct the token-level reward sequence.

    task_reward: scalar feedback after the response / trajectory completes.
    actor_log_probs/reference_log_probs: log probabilities of the same batch of sampled tokens.
    beta_kl: strength of the sampled token log-probability ratio constraint; when larger, the policy stays closer to the reference policy.
    terminal_index: token position that receives the terminal task reward.
    action_mask: True only at generated action positions; prompt and padding positions do not participate in the update.
    """
    if actor_log_probs.ndim != 1 or actor_log_probs.shape != reference_log_probs.shape:
        raise ValueError("actor/reference log probabilities must be same-shape 1D tensors")
    if not torch.isfinite(actor_log_probs).all() or not torch.isfinite(reference_log_probs).all():
        raise ValueError("actor/reference 对数概率必须为有限数")
    task_reward_tensor = torch.as_tensor(task_reward, dtype=actor_log_probs.dtype, device=actor_log_probs.device)
    if task_reward_tensor.numel() != 1 or not torch.isfinite(task_reward_tensor):
        raise ValueError("task_reward 必须是有限标量")
    beta_kl = float(beta_kl)
    if not math.isfinite(beta_kl) or beta_kl < 0:
        raise ValueError("beta_kl 必须是非负有限数")
    if action_mask is None:
        action_mask = torch.ones_like(actor_log_probs, dtype=torch.bool)
    if action_mask.shape != actor_log_probs.shape or action_mask.dtype != torch.bool:
        raise ValueError("action_mask 必须是与对数概率同形的布尔张量")
    action_mask = action_mask.to(device=actor_log_probs.device)
    if not -actor_log_probs.numel() <= terminal_index < actor_log_probs.numel():
        raise IndexError("terminal_index 超出 Token 序列范围")
    if not bool(action_mask[terminal_index]):
        raise ValueError("terminal_index 必须指向有效动作 Token")
    # ==========================================
    # TODO 1: Combine the sampled log-probability ratio constraint and the terminal task reward only on valid actions.
    # sampled_log_ratio = ???  # Log-probability difference between the current policy and the reference policy on the sampled tokens.
    # token_rewards = ???  # Prompt and padding positions must stay zero.
    # ==========================================
    raise NotImplementedError("TODO 1：构造 Token 奖励")
    return token_rewards


def discounted_returns(token_rewards, gamma=1.0):
    """Compute the discounted cumulative reward at each position from the end of the sequence backward."""
    if token_rewards.ndim != 1:
        raise ValueError("token_rewards must be a 1D tensor")
    gamma = float(gamma)
    if not torch.isfinite(token_rewards).all() or not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("token_rewards 必须有限且 gamma 必须位于 [0, 1]")
    # ==========================================
    # TODO 2: Recurse backward as G_t = r_t + gamma * G_{t+1}.
    # running_return = ???  # Cumulative return starting from the end of the sequence.
    # returns = ???  # Per-position returns with the same shape as the reward sequence.
    # ==========================================
    raise NotImplementedError("TODO 2：计算折扣回报")
    return returns


def compute_advantages(returns, values, normalize=False, eps=1e-8):
    """Compute the advantage of the return relative to the value baseline, with optional zero-mean normalization."""
    if returns.shape != values.shape:
        raise ValueError("returns and values must have the same shape")
    eps = float(eps)
    if not torch.isfinite(returns).all() or not torch.isfinite(values).all():
        raise ValueError("returns 与 values 必须为有限数")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps 必须是正有限数")
    # ==========================================
    # TODO 3: Compute the advantage of the return relative to the value baseline.
    # advantages = ???  # Per-position return minus the value estimate.
    # std = ???  # Compute the population standard deviation only when normalization is enabled.
    # ==========================================
    raise NotImplementedError("TODO 3：计算优势")
    return advantages


def group_relative_advantages(group_rewards, eps=1e-8, correction=0):
    """Compute the response-level relative advantage of the candidate group under the same prompt using the specified standard-deviation correction."""
    if group_rewards.ndim != 1 or group_rewards.numel() == 0:
        raise ValueError("group_rewards 必须是非空一维张量")
    eps = float(eps)
    if not torch.isfinite(group_rewards).all() or not math.isfinite(eps) or eps <= 0:
        raise ValueError("组奖励必须有限且 eps 必须为正有限数")
    if correction not in (0, 1) or group_rewards.numel() <= correction:
        raise ValueError("标准差修正量必须为 0 或 1，且小于候选数量")
    # ==========================================
    # TODO 4: Use the group mean as the baseline and scale by the group standard deviation when the variance is valid.
    # centered = ???  # Each response reward minus the group mean.
    # scale = ???  # correction=0 is the population standard deviation, correction=1 is the sample standard deviation.
    # ==========================================
    raise NotImplementedError("TODO 4：计算 GRPO 组内优势")
    return advantages
```

## Tests

The tests focus on four mechanisms: the placement of the terminal reward and the sampled log-probability ratio constraint, the backward recursion of returns, PPO's response to the value baseline, and the translation invariance of the GRPO intra-group advantage.

```python
def test_token_reward_placement():
    """The terminal reward may enter only the designated position, and the sign of the sampled log-probability ratio constraint must be correct."""
    actor = torch.tensor([-0.2, -0.3, -0.4])
    reference = torch.tensor([-0.3, -0.3, -0.2])
    rewards = build_token_rewards(
        1.0, actor, reference, beta_kl=0.5,
        action_mask=torch.tensor([False, True, True]),
    )
    expected = torch.tensor([0.0, 0.0, 1.10])
    assert torch.allclose(rewards, expected)


def test_discounted_return_direction():
    """The return must recurse from the end of the sequence backward."""
    rewards = torch.tensor([0.0, 0.0, 1.0])
    expected = torch.tensor([0.25, 0.5, 1.0])
    assert torch.allclose(discounted_returns(rewards, gamma=0.5), expected)


def test_advantage_baseline_and_normalization():
    """The advantage should respond to the value baseline and complete normalization when enabled."""
    returns = torch.tensor([1.0, 2.0, 4.0])
    values = torch.tensor([0.5, 2.5, 2.0])
    raw = compute_advantages(returns, values)
    assert torch.allclose(raw, torch.tensor([0.5, -0.5, 2.0]))
    normalized = compute_advantages(returns, values, normalize=True)
    assert torch.isclose(normalized.mean(), torch.tensor(0.0), atol=1e-6)


def test_group_relative_advantage():
    """The GRPO advantage is insensitive to reward shifts and keeps a zero intra-group mean."""
    rewards = torch.tensor([0.0, 1.0, 2.0])
    first = group_relative_advantages(rewards)
    shifted = group_relative_advantages(rewards + 7.0)
    assert torch.allclose(first, shifted)
    assert torch.isclose(first.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.all(group_relative_advantages(torch.ones(3)) == 0)
    sample_scaled = group_relative_advantages(rewards, eps=1e-4, correction=1)
    expected = (rewards - rewards.mean()) / (rewards.std(correction=1) + 1e-4)
    assert torch.allclose(sample_scaled, expected)


def test_signal_input_contracts():
    """Illegal discount coefficients and terminal positions must be rejected by the input contract."""
    try:
        discounted_returns(torch.ones(2), gamma=1.2)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid gamma must raise ValueError")
    try:
        build_token_rewards(1.0, torch.ones(2), torch.ones(2), 0.1, terminal_index=3)
    except IndexError:
        pass
    else:
        raise AssertionError("invalid terminal_index must raise IndexError")
    invalid_calls = [
        lambda: build_token_rewards(float("nan"), torch.ones(2), torch.ones(2), 0.1),
        lambda: build_token_rewards(1.0, torch.tensor([float("nan"), 0.0]), torch.ones(2), 0.1),
        lambda: build_token_rewards(1.0, torch.ones(2), torch.ones(2), 0.1, action_mask=torch.tensor([1, 1])),
        lambda: compute_advantages(torch.ones(2), torch.zeros(2), normalize=True, eps=0.0),
        lambda: group_relative_advantages(torch.tensor([0.0, float("inf")]), eps=1e-8),
    ]
    for call in invalid_calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("非有限信号、非布尔掩码或非法 eps 必须被拒绝")


test_token_reward_placement()
test_discounted_return_direction()
test_advantage_baseline_and_normalization()
test_group_relative_advantage()
test_signal_input_contracts()
print("All reward-signal tests passed.")
```

---

🛑 **STOP HERE** 🛑

> Complete the problem area and run the tests first, then view the reference implementation.

---

## Reference Code and Analysis

```python
import math


def build_token_rewards(task_reward, actor_log_probs, reference_log_probs, beta_kl, terminal_index=-1, action_mask=None):
    """Combine the sampled log-probability ratio constraint and the terminal task feedback on valid actions."""
    if actor_log_probs.ndim != 1 or actor_log_probs.shape != reference_log_probs.shape:
        raise ValueError("actor/reference log probabilities must be same-shape 1D tensors")
    if not torch.isfinite(actor_log_probs).all() or not torch.isfinite(reference_log_probs).all():
        raise ValueError("actor/reference 对数概率必须为有限数")
    task_reward_tensor = torch.as_tensor(task_reward, dtype=actor_log_probs.dtype, device=actor_log_probs.device)
    if task_reward_tensor.numel() != 1 or not torch.isfinite(task_reward_tensor):
        raise ValueError("task_reward 必须是有限标量")
    beta_kl = float(beta_kl)
    if not math.isfinite(beta_kl) or beta_kl < 0:
        raise ValueError("beta_kl 必须是非负有限数")
    if action_mask is None:
        action_mask = torch.ones_like(actor_log_probs, dtype=torch.bool)
    if action_mask.shape != actor_log_probs.shape or action_mask.dtype != torch.bool:
        raise ValueError("action_mask 必须是与对数概率同形的布尔张量")
    action_mask = action_mask.to(device=actor_log_probs.device)
    if not -actor_log_probs.numel() <= terminal_index < actor_log_probs.numel():
        raise IndexError("terminal_index 超出 Token 序列范围")
    if not bool(action_mask[terminal_index]):
        raise ValueError("terminal_index 必须指向有效动作 Token")
    sampled_log_ratio = actor_log_probs - reference_log_probs
    token_rewards = torch.where(
        action_mask, -beta_kl * sampled_log_ratio, torch.zeros_like(sampled_log_ratio)
    )
    token_rewards = token_rewards.clone()
    token_rewards[terminal_index] += task_reward_tensor
    return token_rewards


def discounted_returns(token_rewards, gamma=1.0):
    """Compute the discounted cumulative reward from the end of the sequence backward."""
    if token_rewards.ndim != 1:
        raise ValueError("token_rewards must be a 1D tensor")
    gamma = float(gamma)
    if not torch.isfinite(token_rewards).all() or not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("token_rewards 必须有限且 gamma 必须位于 [0, 1]")
    returns = torch.empty_like(token_rewards)
    running_return = torch.zeros((), dtype=token_rewards.dtype, device=token_rewards.device)
    for index in range(token_rewards.numel() - 1, -1, -1):
        running_return = token_rewards[index] + gamma * running_return
        returns[index] = running_return
    return returns


def compute_advantages(returns, values, normalize=False, eps=1e-8):
    """Compute the advantage of the return relative to the value, with optional normalization."""
    if returns.shape != values.shape:
        raise ValueError("returns and values must have the same shape")
    eps = float(eps)
    if not torch.isfinite(returns).all() or not torch.isfinite(values).all():
        raise ValueError("returns 与 values 必须为有限数")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps 必须是正有限数")
    advantages = returns - values
    if normalize:
        std = advantages.std(unbiased=False)
        if std > eps:
            advantages = (advantages - advantages.mean()) / (std + eps)
        else:
            advantages = advantages - advantages.mean()
    return advantages


def group_relative_advantages(group_rewards, eps=1e-8, correction=0):
    """Compute the response-level relative advantage of the candidate group under the same prompt using the specified standard-deviation correction."""
    if group_rewards.ndim != 1 or group_rewards.numel() == 0:
        raise ValueError("group_rewards 必须是非空一维张量")
    eps = float(eps)
    if not torch.isfinite(group_rewards).all() or not math.isfinite(eps) or eps <= 0:
        raise ValueError("组奖励必须有限且 eps 必须为正有限数")
    if correction not in (0, 1) or group_rewards.numel() <= correction:
        raise ValueError("标准差修正量必须为 0 或 1，且小于候选数量")
    centered = group_rewards - group_rewards.mean()
    scale = group_rewards.std(correction=correction)
    return centered / (scale + eps) if scale > eps else torch.zeros_like(centered)
```

### Analysis

#### TODO 1: Construct token rewards

- **Mechanism:** write the sampled log-probability ratio constraint between the current policy and the reference policy at action positions, and add the task reward to the valid terminal position.
- **Invariant:** prompt positions keep zero reward; the difference is an estimate on the sampled tokens, not the exact KL over the entire vocabulary distribution.
- **Test evidence:** the tests check the constraint sign, the action mask, the terminal reward position, and input shape errors.

#### TODO 2: Accumulate returns in reverse

- **Mechanism:** accumulate the discounted return backward from the end of the sequence according to `G_t = r_t + gamma × G_{t+1}`.
- **Invariant:** terminal feedback can propagate only backward in time, and the discount coefficient must lie in the legal range.
- **Test evidence:** the tests check the return at each position with a hand-computable sequence and reject an illegal `gamma`.

#### TODO 3: Compute relative advantages

- **Mechanism:** the PPO path subtracts the per-token value baseline from the return and can zero-center and scale-normalize the advantage.
- **Invariant:** returns and values must have the same shape; a noise scale must not amplify advantages when the variance is near zero.
- **Test evidence:** the tests check the raw advantage, the normalized mean, the zero-variance branch, and shape errors.

#### TODO 4: Compute GRPO intra-group advantages

- **Mechanism:** the GRPO path subtracts the group mean from the rewards within the candidate group under the same prompt, then scales by the chosen standard-deviation convention.
- **Invariant:** shifting all rewards in the group does not change the advantages; population and sample standard deviation must be explicitly distinguished; when all rewards in the group are identical, zero advantages are returned.
- **Test evidence:** the tests cover translation invariance, the two standard-deviation corrections, zero-variance groups, and the input contract.

<a id="framework-check"></a>

## Framework conformance check (optional)

The following uses TRL's public tensor utilities to check the two steps most prone to implementation drift: reading the log probabilities of sampled tokens from the model logits, and computing GRPO intra-group advantages according to the TRL convention. This unit does not start a Trainer, and it does not count the PPO Trainer that current TRL no longer provides as covered.

| Check item | Convention in this section | TRL path | Pass condition |
|:---|:---|:---|:---|
| Sampled token log probabilities | Read by token index after `log_softmax`, with invalid positions excluded by the action mask | `selective_log_softmax` | Values match at valid positions, and invalid positions stay zero |
| GRPO intra-group centering | Subtract the intra-group mean from each response reward | The intra-group scaling convention in which `nanstd` is used | Centered results match the intra-group zero mean |
| GRPO standard-deviation scaling | `correction=1`, `eps=1e-4` | TRL sample standard deviation and the stabilization term | Non-degenerate group advantages match, and zero-variance groups stay zero |

```python
from importlib.metadata import version

try:
    from trl.trainer.utils import nanstd, selective_log_softmax
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    def check_reward_signal_framework_conformance():
        """Check whether this section's sampled log probabilities and GRPO intra-group scaling match TRL."""
        logits = torch.tensor([
            [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]],
            [[1.0, 3.0, 0.0], [2.0, 0.0, 1.0], [0.0, 1.0, 3.0]],
        ])
        sampled_ids = torch.tensor([[0, 1, 2], [1, 0, 2]])
        action_mask = torch.tensor([[True, True, False], [True, False, True]])
        framework_logps = selective_log_softmax(
            logits, sampled_ids, row_mask=action_mask
        )
        local_logps = torch.gather(
            logits.log_softmax(dim=-1), -1, sampled_ids.unsqueeze(-1)
        ).squeeze(-1)
        local_logps = torch.where(action_mask, local_logps, torch.zeros_like(local_logps))

        rewards = torch.tensor([0.0, 1.0, 2.0])
        framework_scale = nanstd(rewards)
        framework_advantages = (rewards - rewards.mean()) / (framework_scale + 1e-4)
        local_advantages = group_relative_advantages(
            rewards, eps=1e-4, correction=1
        )
        constant = torch.ones(3)
        constant_advantages = group_relative_advantages(
            constant, eps=1e-4, correction=1
        )
        checks = {
            "sampled_log_probs_match": bool(torch.allclose(framework_logps, local_logps)),
            "masked_positions_zero": bool(torch.all(framework_logps[~action_mask] == 0)),
            "sample_std_match": bool(torch.isclose(framework_scale, rewards.std(correction=1))),
            "group_advantages_match": bool(torch.allclose(framework_advantages, local_advantages)),
            "zero_variance_group_safe": bool(torch.all(constant_advantages == 0)),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f"框架一致性核对失败：{failed}")
        return {
            "status": "passed",
            "versions": {"trl": version("trl"), "torch": torch.__version__},
            "framework_path": "trl.trainer.utils.selective_log_softmax + nanstd",
            "checks": checks,
        }

    framework_check = check_reward_signal_framework_conformance()

framework_check
```

## Step 5: Optional GPU experiment — real-model policy shift and reward-signal matrix

The CPU problems confirm the action mask, the return recursion, and the two kinds of advantages of PPO and GRPO; the GPU experiment uses the same real-model snapshot to prepare a frozen reference policy and a limited LoRA behavior policy, then sweeps the constraint strength and the discount coefficient to observe how the sampled log-probability ratio on real response tokens changes the rewards and returns. The experiment uses a zero value baseline to isolate the signal construction and does not verify the Critic or GRPO group sampling.

| Learning question | Confirmed on CPU | Still to confirm on GPU |
|:---|:---|:---|
| Whether the sampled log-probability ratio constraint acts on the real policy shift | The sign, action mask, and terminal position on artificial log probabilities | The current / reference policy log-probability difference on real-model response tokens |
| What `beta_kl` and `gamma` each change | The reward strength and the time-propagation formula | The paired signal matrix under a fixed policy, samples, and task rewards |
| What single-GPU results can show | The PPO and GRPO signal formulas and the input contract are correct | The reward–return path on a real model is executable and resources can be recorded; does not verify Critic updates, GRPO group sampling, the PPO training loop, or online quality |
### 5.1 Environment and fixed workload

This experiment uses [`PT-RL-CUDA`](../gpu_environment_assets.md#pt-rl-cuda). On the first run, complete the [post-training optimization experiment Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-rl-cuda-quickstart) first; after an existing environment passes the Profile preflight, start JupyterLab from the same interpreter. See the [post-training optimization experiment asset table](../topic_discussion/post_training_optimization/experiment_assets.md) for the page, workload, and result status. A normal re-measurement changes only `RUN_MODE` and `RUN_LABEL`; increment `WORKLOAD_VERSION` when the model, fixed responses, task rewards, behavior-policy preparation method, or candidate matrix changes.

| Configuration item | Default value | Role |
|:---|:---|:---|
| Profile | `PT-RL-CUDA` | Single-GPU preference and policy-signal mechanism environment; the reference capacity is a 12 GB-class single GPU |
| Model | `Qwen/Qwen2.5-0.5B-Instruct@main` | 5.2 automatically resolves and records the immutable commit |
| Fixed samples | 3 sets of prompt, response, and task reward | Isolates data changes and compares only the signal construction |
| Behavior policy | LoRA, 2 fixed supervised updates | Forms a non-zero, reviewable policy shift from the same reference snapshot |
| Candidate matrix | `beta_kl = 0 / 0.05 / 0.20`, `gamma = 0.90 / 1.00` | Observe the deviation penalty and terminal-feedback propagation separately |

```python
# Learner entry point: a normal re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run; change to real_gpu to execute the real-model experiment.
RUN_LABEL = "default"  # Default default; for a formal re-measurement use a unique label to avoid overwriting results.

# Model snapshot: main is resolved in 5.2 and recorded as an immutable commit.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "main"
LOCAL_FILES_ONLY = False  # Default False; change to True when the same snapshot is already cached and offline execution is needed.

# Fixed workload: increment WORKLOAD_VERSION after changing the following parameters.
ENVIRONMENT_PROFILE = "PT-RL-CUDA"
WORKLOAD_ID = "pt-reward-signal-matrix"
WORKLOAD_VERSION = "v1"
BETA_KL_CANDIDATES = [0.0, 0.05, 0.20]  # Three penalty strengths for the current / reference policy shift.
GAMMA_CANDIDATES = [0.90, 1.00]  # Two discounts for terminal feedback propagating to early tokens.
MAX_LENGTH = 128  # Maximum token count after concatenating the prompt and the fixed responses.
LORA_RANK = 4  # Behavior-policy adapter rank; used only to form a fixed non-zero policy shift.
LORA_ALPHA = 8  # LoRA scaling numerator; the actual scale is alpha / rank.
PREPARE_STEPS = 2  # Number of fixed supervised updates executed by the behavior policy.
LEARNING_RATE = 1e-4  # Only LoRA parameters are updated.
SEED = 42
OUTPUT_RELATIVE_PATH = f"benchmarks/results/pt_reward_signal/{WORKLOAD_ID}_{RUN_LABEL}.json"
```

### 5.2 Execute the paired experiment and save JSON

5.2 obtains the reference-policy token log probabilities from the same immutable model snapshot, then prepares the behavior policy with fixed LoRA updates. The candidate matrix changes only `beta_kl` and `gamma` and does not retrain the model.

```python
import gc
import platform
import time

import torch
import torch.nn.functional as F
from tools.notebook_runtime import failure_record, hash_ids, package_version, resolve_model_commit, save_json
from tools.post_training_runtime import build_response_batch, build_token_rewards, compute_advantages, discounted_returns, move_response_batch
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot

FIXED_TRAJECTORIES = [
    {"prompt": "Answer briefly: Why keep a reference policy?", "response": "It makes policy drift measurable during constrained updates.", "task_reward": 1.0},
    {"prompt": "Answer briefly: What does an advantage represent?", "response": "It measures return relative to a baseline expectation.", "task_reward": 0.6},
    {"prompt": "Answer briefly: Can reward replace evaluation?", "response": "No, reward is a training signal and still needs independent evaluation.", "task_reward": 0.9},
]

def response_token_logps(model, batch):
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    targets = batch["input_ids"][:, 1:]
    mask = batch["response_mask"][:, 1:]
    token_logps = F.log_softmax(outputs.logits[:, :-1].float(), dim=-1)
    selected = token_logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return selected, mask

REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH
result = {
    "schema_version": "post-training-mechanism-gpu/v1",
    "semantic_id": "PT-REWARD-SIGNAL",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE, "run_label": RUN_LABEL,
    "framework": {"python": platform.python_version(), "torch": torch.__version__, "transformers": package_version("transformers"), "peft": package_version("peft")},
    "hardware": {"cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda},
    "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": None},
    "dataset": {"source": "embedded_fixed_trajectories", "samples": len(FIXED_TRAJECTORIES), "sample_hash": hash_ids([str(item) for item in FIXED_TRAJECTORIES])},
    "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "beta_kl_candidates": BETA_KL_CANDIDATES, "gamma_candidates": GAMMA_CANDIDATES, "max_length": MAX_LENGTH, "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "prepare_steps": PREPARE_STEPS, "learning_rate": LEARNING_RATE, "seed": SEED},
    "baseline": {"name": "frozen_reference"}, "actor_preparation": None,
    "candidates": [], "failure": None, "evidence_level": "dry_run", "decision": "not_measured",
}

execution_stage = "environment_preflight"
model = optimizer = None
if RUN_MODE == "real_gpu":
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu，但 CUDA 不可用")
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()
        execution_stage = "revision_and_tokenization"
        model_commit, revision_source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=LOCAL_FILES_ONLY)
        result["model"].update({"resolved_commit": model_commit, "resolution_source": revision_source})
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY)
        batch = build_response_batch(tokenizer, [item["prompt"] for item in FIXED_TRAJECTORIES], [item["response"] for item in FIXED_TRAJECTORIES], max_length=MAX_LENGTH)
        batch = move_response_batch(batch, device)

        execution_stage = "reference_and_actor_preparation"
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype).to(device)
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM))
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
        model.eval()
        with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=dtype):
            reference_logps, response_mask = response_token_logps(model, batch)
        losses, prepare_times_ms = [], []
        model.train()
        for _ in range(PREPARE_STEPS):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); started = time.perf_counter()
            with torch.autocast("cuda", dtype=dtype):
                actor_logps, response_mask = response_token_logps(model, batch)
                loss = -(actor_logps * response_mask).sum() / response_mask.sum()
            loss.backward(); optimizer.step(); torch.cuda.synchronize()
            losses.append(float(loss.detach())); prepare_times_ms.append((time.perf_counter() - started) * 1000)
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            actor_logps, response_mask = response_token_logps(model, batch)
        result["actor_preparation"] = {"losses": losses, "times_ms": prepare_times_ms, "mean_absolute_logp_shift": float(((actor_logps - reference_logps).abs() * response_mask).sum() / response_mask.sum())}

        execution_stage = "signal_candidate_matrix"
        terminal_checks = []
        for beta_kl in BETA_KL_CANDIDATES:
            for gamma in GAMMA_CANDIDATES:
                starts, terminal_returns, advantage_stds = [], [], []
                for index, item in enumerate(FIXED_TRAJECTORIES):
                    valid = response_mask[index]
                    actor_row = actor_logps[index][valid].detach().cpu()
                    reference_row = reference_logps[index][valid].detach().cpu()
                    rewards = build_token_rewards(item["task_reward"], actor_row, reference_row, beta_kl)
                    returns = discounted_returns(rewards, gamma=gamma)
                    advantages = compute_advantages(returns, torch.zeros_like(returns), normalize=True)
                    starts.append(float(returns[0])); terminal_returns.append(float(returns[-1])); advantage_stds.append(float(advantages.std(unbiased=False)))
                    terminal_checks.append(abs(float(rewards[-1] + beta_kl * (actor_row[-1] - reference_row[-1]) - item["task_reward"])) < 1e-5)
                result["candidates"].append({"beta_kl": beta_kl, "gamma": gamma, "mean_start_return": sum(starts) / len(starts), "mean_terminal_return": sum(terminal_returns) / len(terminal_returns), "mean_normalized_advantage_std": sum(advantage_stds) / len(advantage_stds)})
        matrix_complete = len(result["candidates"]) == len(BETA_KL_CANDIDATES) * len(GAMMA_CANDIDATES)
        passed = result["actor_preparation"]["mean_absolute_logp_shift"] > 0 and matrix_complete and all(terminal_checks)
        result.update({"hardware": cuda_hardware_snapshot(), "mechanism_checks": {"candidate_matrix_complete": matrix_complete, "terminal_reward_placement_passed": all(terminal_checks), "peak_allocated_bytes": int(torch.cuda.max_memory_allocated())}, "evidence_level": "real_model_reward_signal_benchmark", "decision": "accept_mechanism" if passed else "tune"})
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

This section reads only the JSON corresponding to the current `RUN_LABEL` and does not fall back to other runs. Check the failure record first, then compare the policy shift, the terminal-reward placement checks, and the six signal candidates.

```python
import json

if not OUTPUT_PATH.exists():
    print(f"尚未找到结果文件：{OUTPUT_PATH}")
else:
    record = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    print(json.dumps({key: record.get(key) for key in ("run_label", "model", "actor_preparation", "mechanism_checks", "failure", "evidence_level", "decision")}, ensure_ascii=False, indent=2))
    for candidate in record.get("candidates", []):
        print({key: candidate.get(key) for key in ("beta_kl", "gamma", "mean_start_return", "mean_terminal_return", "mean_normalized_advantage_std")})
```

### 5.4 Interpret the evidence and decision

First confirm that the behavior policy really produces a non-zero shift relative to the reference policy, that the task reward still lands only at the terminal position, and that the six candidates use the same model, samples, and behavior policy. The zero value baseline is used only to isolate the reward and return mechanisms and does not mean that a Critic has been trained. The RTX 5070 Ti run completed all candidates and verified that the sampled log-probability ratio constraint strength and the discount coefficient change the constraint magnitude and the time propagation, respectively.

| Observation item | Fields read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Run identity | `failure`, model commit, fixed samples, behavior-policy preparation | `rtx5070ti_reward_signal_v3`; no failure; fixed commit | Re-run the whole experiment when the model, samples, or policy preparation change |
| Mechanism and path | Policy shift, terminal-position checks, candidate-matrix completeness | Mean absolute log-probability shift at action positions 0.0902; terminal-position checks passed; 6/6 candidates complete | The reference policy stays frozen, and the task reward is written only at the terminal position |
| Correctness or quality | `mean_start_return`, `mean_terminal_return`, advantage standard deviation | As `beta_kl` increases, the start and terminal returns decrease; with `gamma=0.9`, terminal feedback is discounted as it propagates forward | The two candidate axes control the constraint strength and the propagation range, respectively |
| Resources and performance | Behavior-policy preparation time, peak memory | Two-step preparation about 76.59 / 41.95 ms; peak about 2.16 GB | Explains only the resources of the current signal experiment, not PPO / GRPO system throughput |
| Evidence and decision | `evidence_level`, `decision` | `real_model_reward_signal_benchmark`; `accept_mechanism` | Accept the reward-signal mechanism chain; the Critic and online systems are verified separately |

## Related Reading

- [Part 02 · 16 PPO Resources and State](./16_RLHF_PPO_Memory.md)
- [Part 02 · 18 GRPO Loss](./18_GRPO_Loss_Tutorial.md)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)