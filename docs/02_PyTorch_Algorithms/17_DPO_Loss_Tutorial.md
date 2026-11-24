# 17. DPO Loss Tutorial | 直接偏好优化损失

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `post-training alignment`, `DPO`, `preference optimization` | **Audience:** learners of training mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/17_DPO_Loss_Tutorial.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Reinforcement learning from human feedback (RLHF) can adjust the model's preference tendencies, but the training chain of proximal policy optimization (PPO) is relatively heavy: it must maintain the policy model, reference model, reward model, and value model, and also handle sampling, scoring, and the stability of policy updates.

The entry point of DPO is more direct: the preference data already provides the preferred response (`chosen`) and the non-preferred response (`rejected`) under the same prompt, so the comparison relation between the two can be written as an optimizable loss that makes the current policy favor the preferred response more than the reference policy does. After completing this, you should be able to explain how the preference comparison turns into a log-probability difference, and why DPO can simplify the full RLHF loop.

**Keywords:** `DPO`, `preference optimization`, `loss`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default and runs the [Step 4 questions and tests](#mechanism-practice).
- **Framework check:** To check the standard DPO loss of TRL, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); this environment already contains the basic-exercise dependencies, so you can run the [framework consistency check](#framework-check) directly after completing Step 4.
- **Real GPU measurement:** To verify the preference margin and update resources of a real model, read [Step 5](#gpu-experiment); the experiment environment and fixed workload are described in 5.1 there.

---
## Prerequisite Reading

**Overview:** First understand how SFT provides a stable initial policy and why PPO needs a relatively heavy online chain, then use preference data to see how DPO writes the comparison of chosen / rejected as an offline loss.

- [15. End-to-End Fine-Tuning Experiment](../02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.md)
- [16. RLHF PPO Memory](../02_PyTorch_Algorithms/16_RLHF_PPO_Memory.md)


---
## Step 1: Why offline preference pairs can replace part of the PPO chain

The premise of DPO is that credible offline preference pairs already exist: under the same input, the preferred response better meets the established quality, safety, or helpfulness standard than the non-preferred response. It no longer trains a separate reward model and value model for each round of updates; instead, it compares the relative preference of the current policy and the frozen reference policy over the same pair of responses.

| Dimension | PPO / RLHF | DPO |
| --- | --- | --- |
| Main feedback | Reward and advantage after sampling | Labeled preferred / non-preferred response pairs |
| Main model state | Policy, reference, reward, and value models | Current policy and frozen reference policy |
| Active exploration | Yes, relies on sampling and feedback | No, relies on offline data coverage |
| Suitable conditions | Environment feedback, exploration, or verifiable rewards | Preference pairs are already reliable and stable offline training is needed |

![Overview of DPO from preference data to policy update](../public/02_PyTorch_Algorithms/17_dpo_overview_cn.svg)

## Step 2: What training contract do preference pairs and the reference policy form

A DPO sample must let the current policy and the reference policy compare the preferred and non-preferred responses under the same input. The reference policy usually comes from a fixed version that has completed supervised fine-tuning: supervised fine-tuning first establishes the format and basic task ability, so DPO can interpret subsequent changes as preference adjustment rather than relearning the task format.

| Contract | Fact that needs confirmation | Risk when not met |
| --- | --- | --- |
| Pairing | The preferred and non-preferred responses correspond to the same input and constraints | What is compared is not a preference difference |
| Preference source | The difference comes from correctness, helpfulness, or a safety standard | The model learns length, template, or leakage cues |
| Reference policy | Comes from a fixed supervised fine-tuning version | It is impossible to tell what baseline the current policy deviates from |
| Response range | Both policies score exactly the same response content | Prompt or length differences mix into the comparison |
| Data split | Training and evaluation are isolated from each other | Training memorization is mistaken for improved preference quality |

## Step 3: How the implicit reward, β, and the DPO loss connect

DPO first aggregates token log probabilities over the response range, then compares the shift of the current policy relative to the reference policy on the two kinds of responses. Let $m_t$ be 1 only on response tokens; then the response score is:

$$s_{\pi}(y\mid x)=\sum_{t=1}^{T}m_t\log \pi(y_t\mid x,y_{<t})$$

The length-normalized form is $\bar{s}_{\pi}=s_{\pi}/\sum_t m_t$. Sum and mean define different comparison conventions; the current policy, the reference policy, and the preferred and non-preferred responses must all use the same convention.

The reference policy only provides a fixed comparison anchor. $\operatorname{sg}$ denotes stop-gradient:

$$d_y=s_{\pi_\theta}(y\mid x)-\operatorname{sg}\!\left(s_{\pi_{\mathrm{ref}}}(y\mid x)\right), \qquad y\in\{y^+,y^-\}$$

The coefficient $\beta$ scales the relative shift between the preferred and non-preferred responses. The per-sample loss of standard sigmoid DPO can be written as:

$$z=\beta(d_{y^+}-d_{y^-}), \qquad \ell_{\mathrm{DPO}}=-\log\sigma(z)=\operatorname{softplus}(-z)$$

Because $\partial \ell/\partial z=\sigma(z)-1<0$, widening the relative preference margin of the preferred response lowers the loss. During training, average over $B$ preference pairs:

$$\mathcal{L}_{\mathrm{batch}}=\frac{1}{B}\sum_{i=1}^{B}\ell_{\mathrm{DPO}}^{(i)}$$

| Quantity | Computation | Role |
| --- | --- | --- |
| Preferred response shift $d_{+}$ | Change of the current policy relative to the reference policy | Measures how much the preferred response is strengthened |
| Non-preferred response shift $d_{-}$ | Change of the current policy relative to the reference policy | Measures how much the non-preferred response is strengthened or suppressed |
| Preference margin $z$ | Difference between the two response shifts multiplied by $\beta$ | The preferred response is expected to obtain a larger relative shift |
| DPO objective | Stable log-logistic objective of the preference margin | The larger the margin, the smaller the loss; the batch then applies mean reduction |

![DPO loss computation path](../public/02_PyTorch_Algorithms/17_dpo_loss_flow_cn.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement the pairwise preference loss of DPO

The problem section first aggregates token log probability by the response mask into a comparable score for each response, then builds the chosen / rejected shift of the Policy relative to the Reference, and finally constructs a numerically stable pairwise preference loss. The aggregation method is fixed by the caller; a single comparison must not mix sum and mean.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Aggregate response scores<br>`aggregate_response_logps` | Aggregate only the token log probabilities inside the response mask | At least one valid token per response; the sum / mean convention is explicitly fixed; masked positions do not propagate non-finite values | Check sum / mean aggregation, masked positions, zero valid tokens, and input shapes |
| TODO 2: Compute the shift relative to the reference policy<br>`dpo_loss` | Compute the shift of chosen / rejected relative to the Reference | The four response-score shapes agree; the Reference is fixed and receives no gradients | Check the implicit rewards of chosen / rejected and confirm that gradients enter only the Policy |
| TODO 3: Construct a stable preference objective<br>`dpo_loss` | Construct the preference logit and a per-sample stable loss | `beta` is positive; the chosen / rejected direction must not be reversed; batch reduction is done by the caller | Check the preference direction, finite values under extreme margins, the per-sample shape, and the batch mean |


```python
import torch
import torch.nn.functional as F

```


```python
import math

def aggregate_response_logps(token_logps, response_mask, normalize=False):
    """Aggregate the token log probability of each response according to the response mask."""
    if token_logps.shape != response_mask.shape or token_logps.ndim != 2:
        raise ValueError("token_logps 与 response_mask 必须是同形二维张量")
    if response_mask.dtype != torch.bool:
        raise ValueError("response_mask 必须是布尔张量")
    mask = response_mask
    counts = mask.sum(dim=-1)
    if torch.any(counts == 0):
        raise ValueError("每条回复至少需要一个有效 token")
    if not torch.isfinite(token_logps[mask]).all():
        raise ValueError("有效回复位置的 token_logps 必须为有限数")
    # ==========================================
    # TODO 1: Aggregate only the tokens inside the response mask; normalize by the valid length when normalize=True.
    # response_logps = ???
    # ==========================================
    raise NotImplementedError("TODO 1：聚合 response token log probability")
    return response_logps


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the DPO loss of chosen / rejected under the same prompt.

    The four sets of log probability must use the same tokenization and response range; the Reference is fixed to the
    SFT baseline and is used to measure the preference shift of the Policy.
    """
    tensors = (policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps)
    if not (policy_chosen_logps.shape == policy_rejected_logps.shape == reference_chosen_logps.shape == reference_rejected_logps.shape):
        raise ValueError("policy / reference 的 chosen-rejected logps 形状必须一致")
    if policy_chosen_logps.ndim != 1 or policy_chosen_logps.numel() == 0:
        raise ValueError("DPO 回答得分必须是非空一维张量")
    if any(not torch.isfinite(tensor).all() for tensor in tensors):
        raise ValueError("DPO 回答得分必须为有限数")
    beta = float(beta)
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta 必须是正有限数")

    # ==========================================
    # TODO 2: Freeze the Reference and compute the Policy—Reference shift of chosen / rejected separately.
    # chosen_log_ratio = ???
    # rejected_log_ratio = ???
    # ==========================================
    raise NotImplementedError("TODO 2：计算 chosen / rejected 相对 Reference 的偏移")

    chosen_rewards = beta * chosen_log_ratio
    rejected_rewards = beta * rejected_log_ratio

    # ==========================================
    # TODO 3: Form the preference logit from the two implicit rewards and compute a stable DPO loss.
    # preference_logits = ???
    # losses = ???
    # ==========================================
    raise NotImplementedError("TODO 3：构造 preference logit 与 DPO loss")
    return losses, chosen_rewards, rejected_rewards

```


```python
# Test goals: separately check response aggregation, implicit rewards, preference direction, numerical stability, and the input contract.

def _dpo_fixture():
    """Construct a paired-preference log-prob sample for the Policy and the Reference."""
    return (
        torch.tensor([-1.0, -1.2, -0.8, -1.5], requires_grad=True),
        torch.tensor([-3.0, -2.5, -4.0, -2.8], requires_grad=True),
        torch.tensor([-2.0, -2.0, -2.0, -2.0], requires_grad=True),
        torch.tensor([-2.0, -2.0, -2.0, -2.0], requires_grad=True),
    )

def test_response_logp_aggregation():
    """Verify sum and length-normalized aggregation under the response mask."""
    token_logps = torch.tensor([[-1.0, -2.0, -9.0], [-0.5, -1.5, -2.5]])
    mask = torch.tensor([[True, True, False], [False, True, True]])
    assert torch.allclose(aggregate_response_logps(token_logps, mask), torch.tensor([-3.0, -4.0]))
    assert torch.allclose(aggregate_response_logps(token_logps, mask, normalize=True), torch.tensor([-1.5, -2.0]))
    non_finite_masked = torch.tensor([[-1.0, -2.0, -float("inf")]])
    assert torch.allclose(
        aggregate_response_logps(non_finite_masked, torch.tensor([[True, True, False]])),
        torch.tensor([-3.0]),
    ), "被屏蔽的非有限值不应污染回答得分"

def test_response_logp_input_contract():
    """Verify the shape and non-empty contract of the response mask."""
    try:
        aggregate_response_logps(torch.zeros(1, 2), torch.zeros(1, 3, dtype=torch.bool))
    except ValueError:
        pass
    else:
        raise AssertionError("不同形状的 token_logps 与 response_mask 应被拒绝")
    try:
        aggregate_response_logps(torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.bool))
    except ValueError:
        return
    raise AssertionError("空回答掩码应被拒绝")


def test_dpo_implicit_rewards():
    """Verify the direction and shape of the implicit rewards for chosen and rejected."""
    values = _dpo_fixture()
    losses, chosen_rewards, rejected_rewards = dpo_loss(*values, beta=0.1)
    assert losses.shape == chosen_rewards.shape == rejected_rewards.shape == (4,)
    assert torch.allclose(chosen_rewards[0], torch.tensor(0.1))
    assert torch.allclose(rejected_rewards[0], torch.tensor(-0.1))

def test_dpo_preference_direction_and_stability():
    """Verify the preference direction, numerical stability, and the paired-order counterexample."""
    values = _dpo_fixture()
    losses, _, _ = dpo_loss(*values, beta=0.1)
    assert torch.all(torch.isfinite(losses))
    expected = -F.logsigmoid(torch.tensor(0.2))
    assert torch.allclose(losses[0], expected)
    worse = dpo_loss(values[1], values[0], values[2], values[3], beta=0.1)[0]
    assert torch.all(worse > losses), "chosen / rejected 颠倒后 loss 应变大"
    extreme = dpo_loss(
        torch.tensor([1e4]), torch.tensor([-1e4]),
        torch.tensor([0.0]), torch.tensor([0.0]), beta=1.0,
    )[0]
    assert torch.all(torch.isfinite(extreme)), "极端偏好间隔下损失仍应保持有限"

def test_dpo_batch_reduction():
    """Verify that the function returns per-sample losses and that the caller performs mean reduction for the batch scalar."""
    values = _dpo_fixture()
    losses, _, _ = dpo_loss(*values, beta=0.1)
    batch_loss = losses.mean()
    assert losses.ndim == 1 and losses.shape[0] == values[0].shape[0]
    assert batch_loss.ndim == 0 and torch.isfinite(batch_loss)

def test_dpo_gradient_path():
    """Verify that the Policy receives gradients while the Reference stays frozen."""
    values = _dpo_fixture()
    losses, _, _ = dpo_loss(*values, beta=0.1)
    losses.mean().backward()
    assert values[0].grad is not None and values[1].grad is not None, "Policy 应接收梯度"
    assert values[2].grad is None and values[3].grad is None, "Reference 必须保持冻结"

def test_dpo_input_contract():
    """Verify the input contract of log-prob shapes and beta."""
    values = _dpo_fixture()
    try:
        dpo_loss(values[0], values[1][:-1], values[2], values[3])
    except ValueError:
        pass
    else:
        raise AssertionError("不一致的 log-prob 形状应被拒绝")
    invalid_calls = [
        lambda: dpo_loss(*values, beta=0.0),
        lambda: dpo_loss(*values, beta=float("nan")),
        lambda: dpo_loss(torch.tensor([float("nan")]), *(torch.zeros(1) for _ in range(3))),
        lambda: aggregate_response_logps(torch.zeros(1, 2), torch.ones(1, 2)),
        lambda: aggregate_response_logps(torch.tensor([[float("nan"), 0.0]]), torch.tensor([[True, False]])),
    ]
    for call in invalid_calls:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("非法 DPO 数值或掩码必须被拒绝")

def run_dpo_tests():
    """Run all named mechanism tests in the DPO problem section."""
    test_response_logp_aggregation()
    test_response_logp_input_contract()
    test_dpo_implicit_rewards()
    test_dpo_preference_direction_and_stability()
    test_dpo_batch_reduction()
    test_dpo_gradient_path()
    test_dpo_input_contract()
    print("✅ DPO 回复聚合、隐式奖励、偏好方向、梯度隔离、稳定性与输入契约测试通过。")

run_dpo_tests()

```

## Reference Code and Analysis

### Code

```python
import math


import math


import math


def aggregate_response_logps(token_logps, response_mask, normalize=False):
    """Aggregate the token log probability of each response according to the response mask."""
    if token_logps.shape != response_mask.shape or token_logps.ndim != 2:
        raise ValueError("token_logps 与 response_mask 必须是同形二维张量")
    if response_mask.dtype != torch.bool:
        raise ValueError("response_mask 必须是布尔张量")
    mask = response_mask
    counts = mask.sum(dim=-1)
    if torch.any(counts == 0):
        raise ValueError("每条回复至少需要一个有效 token")
    if not torch.isfinite(token_logps[mask]).all():
        raise ValueError("有效回复位置的 token_logps 必须为有限数")
    # TODO 1: prompt / padding does not enter the response score; normalize controls the sum or mean convention.
    response_logps = token_logps.masked_fill(~mask, 0.0).sum(dim=-1)
    if normalize:
        response_logps = response_logps / counts
    return response_logps


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the DPO loss of chosen / rejected under the same prompt.

    The four sets of log probability must use the same tokenization and response range; the Reference is fixed to the
    SFT baseline and is used to measure the preference shift of the Policy.
    """
    tensors = (policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps)
    if not (policy_chosen_logps.shape == policy_rejected_logps.shape == reference_chosen_logps.shape == reference_rejected_logps.shape):
        raise ValueError("policy / reference 的 chosen-rejected logps 形状必须一致")
    if policy_chosen_logps.ndim != 1 or policy_chosen_logps.numel() == 0:
        raise ValueError("DPO 回答得分必须是非空一维张量")
    if any(not torch.isfinite(tensor).all() for tensor in tensors):
        raise ValueError("DPO 回答得分必须为有限数")
    beta = float(beta)
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta 必须是正有限数")

    # TODO 2: Compute the Policy—Reference shift of chosen / rejected separately.
    chosen_log_ratio = policy_chosen_logps - reference_chosen_logps.detach()

    rejected_log_ratio = policy_rejected_logps - reference_rejected_logps.detach()

    # TODO 3: Form the preference logit from the two implicit rewards and construct a numerically stable DPO loss.
    chosen_rewards = beta * chosen_log_ratio
    rejected_rewards = beta * rejected_log_ratio
    preference_logits = chosen_rewards - rejected_rewards
    losses = -F.logsigmoid(preference_logits)
    return losses, chosen_rewards, rejected_rewards

```

### Analysis

#### TODO 1: Aggregate the response log-prob

- Use `masked_fill(~response_mask, 0)` to exclude prompt and padding, then sum along the token dimension.
- When `normalize=True`, divide by the number of valid tokens; the test checks sum, mean, and the variable-length mask separately.

#### TODO 2: Compute the shift relative to the Reference

- Compute `policy_logp - reference_logp.detach()` for chosen and rejected separately.
- The Reference is fixed as the comparison anchor, and the gradient test confirms that only the two Policy branches receive gradients.

#### TODO 3: Construct the pairwise preference loss

- `beta` scales the two implicit rewards, and `chosen_reward - rejected_reward` forms the preference logit.
- Use `-F.logsigmoid(preference_logits)` to keep numerical stability; the direction-swap test confirms that the loss increases.

<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Below, controlled per-token log probabilities are used to call the standard sigmoid DPO loss path of TRL, without downloading a model. The check compares only the response token sum and the batch loss; because it uses the internal loss entry point of the fixed `PT-CPU` version, the entry semantics must be re-checked whenever the version changes.

| Check item | Convention in this section | TRL path | Passing condition |
| --- | --- | --- | --- |
| Response score | Sum of log probabilities of valid response tokens | `DPOTrainer._compute_loss` aggregates per-token log probabilities | The controlled token scores reproduce the given preferred and non-preferred sequence scores |
| Standard DPO | reverse KL, sigmoid, fixed Reference | `f_divergence_type='reverse_kl'`, `loss_types=['sigmoid']` | With the same $\beta$ and Reference scores, the batch losses of both paths agree |
| Batch reduction | Mean of per-sample losses | The Trainer returns the scalar mean | The framework scalar equals the mean of the per-sample losses in this section |


```python
from collections import defaultdict
from importlib.metadata import version
from types import SimpleNamespace

try:
    from trl import DPOTrainer
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    # The internal loss entry point only needs single-process gather semantics and does not start the full Trainer.
    class _LocalAccelerator:
        device = torch.device("cpu")

        @staticmethod
        def gather_for_metrics(value):
            return value

        @staticmethod
        def gather(value):
            return value

    # The controlled policy returns the specified log probabilities directly, avoiding extra error introduced by a model forward.
    class _ControlledPolicy:
        training = True

        def __init__(self, output):
            self.output = output

        def __call__(self, **_kwargs):
            return self.output

    def check_dpo_framework_conformance():
        """Check the DPO sequence scores in this section against the TRL internal loss entry point."""
        beta = 0.1
        policy_chosen = torch.tensor([-1.0, -1.2, -0.8, -1.5])
        policy_rejected = torch.tensor([-3.0, -2.5, -4.0, -2.8])
        reference_chosen = torch.full((4,), -2.0)
        reference_rejected = torch.full((4,), -2.0)
        local_losses, _, _ = dpo_loss(
            policy_chosen, policy_rejected,
            reference_chosen, reference_rejected, beta=beta,
        )

        # TRL arranges the batch with preferred first and non-preferred second, and sums over response tokens.
        sequence_scores = torch.cat([policy_chosen, policy_rejected])
        per_token_logps = sequence_scores[:, None].repeat(1, 2) / 2
        controlled_output = SimpleNamespace(
            log_probs=per_token_logps,
            entropy=torch.zeros_like(per_token_logps),
            mean_logits=torch.zeros_like(per_token_logps),
            is_top1=torch.zeros_like(per_token_logps, dtype=torch.bool),
            log_sum_sq_probs=torch.zeros_like(per_token_logps),
        )
        model = _ControlledPolicy(controlled_output)
        trainer = SimpleNamespace(
            model=model, accelerator=_LocalAccelerator(), aux_loss_enabled=False,
            ld_alpha=None, precompute_ref_logps=True,
            f_divergence_type="reverse_kl", f_alpha_divergence_coef=0.5,
            loss_types=["sigmoid"], loss_weights=[1.0], beta=beta,
            use_weighting=False,
            _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
            _total_train_tokens=0, _tp_size=1,
        )
        pair_count = policy_chosen.shape[0]
        inputs = {
            "input_ids": torch.zeros(2 * pair_count, 3, dtype=torch.long),
            "attention_mask": torch.ones(2 * pair_count, 3, dtype=torch.long),
            "completion_mask": torch.ones(2 * pair_count, 3, dtype=torch.long),
            "ref_chosen_logps": reference_chosen,
            "ref_rejected_logps": reference_rejected,
        }
        framework_loss = DPOTrainer._compute_loss(trainer, model, inputs, False)
        expected_scores = per_token_logps.sum(dim=1)
        checks = {
            "sequence_sum_match": bool(torch.allclose(expected_scores, sequence_scores)),
            "batch_loss_match": bool(torch.isclose(
                framework_loss, local_losses.mean(), atol=1e-6, rtol=1e-6
            ).item()),
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise AssertionError(f"框架一致性核对失败：{failed_checks}")

        local_loss = float(local_losses.mean().item())
        framework_loss_value = float(framework_loss.item())
        return {
            "status": "passed",
            "versions": {"trl": version("trl")},
            "framework_path": "DPOTrainer._compute_loss",
            "checks": checks,
            "pair_count": pair_count,
            "local_loss": round(local_loss, 6),
            "framework_loss": round(framework_loss_value, 6),
            "absolute_error": abs(local_loss - framework_loss_value),
        }

    framework_check = check_dpo_framework_conformance()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — real-model preference margin and limited updates

The CPU problems confirm the direction, numerical stability, and gradient isolation of the DPO objective; the GPU experiment scans `beta` under the same model snapshot, the same preference pairs, and the same LoRA configuration, and observes the preference margin, update cost, and memory of a real model.

| Learning question | Already confirmed on CPU | To confirm on GPU |
|:---|:---|:---|
| Whether DPO pushes the update toward chosen | Tensor-level loss and gradient direction | Whether the chosen/rejected margin of real response log-probs increases |
| What `beta` changes | Scaling of the preference logit | Changes in loss, margin, and gradients under the same update budget |
| What single-GPU mechanism evidence can show | The Reference stays frozen | LoRA updates are executable and resources can be recorded; this does not replace dataset-level quality evaluation |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses [`PT-RL-CUDA`](../gpu_environment_assets.md#pt-rl-cuda). On the first run, complete the [post-training optimization experiment Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-rl-cuda-quickstart) first; an existing environment only needs to pass the Profile pre-check and start JupyterLab from the same interpreter. For the page, workload, and result status, see the [post-training optimization experiment asset table](../topic_discussion/post_training_optimization/experiment_assets.md). A normal re-run only changes `RUN_MODE` and `RUN_LABEL`; when the model, preference pairs, LoRA configuration, or candidate `beta` changes, increment `WORKLOAD_VERSION`.

| Configuration item | Default value | Role |
|:---|:---|:---|
| Profile | `PT-RL-CUDA` | Single-GPU DPO / GRPO mechanism environment; reference capacity is a 12 GB-class single GPU |
| Model | `Qwen/Qwen2.5-0.5B-Instruct@main` | 5.2 automatically resolves and records an immutable commit |
| Preference data | 4 fixed prompt/chosen/rejected groups | Isolate data changes and compare only the DPO update mechanism |
| Candidates | `beta = 0.05 / 0.10 / 0.30` | Compare the effect of constraint scaling on the real preference margin |
| Update budget | LoRA, 4 optimizer steps | Form reviewable limited-update evidence within a 12 GB-class single GPU |


```python
# Learner entry point: a normal re-run usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run; change to real_gpu to execute real DPO updates.
RUN_LABEL = "default"  # Default default; for a formal re-run change to a unique label to avoid overwriting results.

# Model snapshot: main is automatically resolved in 5.2 and recorded as an immutable commit.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "main"
LOCAL_FILES_ONLY = False  # Default False; change to True when the same snapshot is cached and an offline run is needed.

# Fixed workload: increment WORKLOAD_VERSION after changing the parameters below.
ENVIRONMENT_PROFILE = "PT-RL-CUDA"
WORKLOAD_ID = "pt-dpo-real-model-update"
WORKLOAD_VERSION = "v1"
BETA_CANDIDATES = [0.05, 0.10, 0.30]  # Three scaling candidates for the DPO preference logit.
MAX_LENGTH = 128  # Maximum number of tokens after prompt and response are concatenated.
LORA_RANK = 8  # Rank of the low-rank adapter; fixes the trainable parameter budget.
LORA_ALPHA = 16  # LoRA scaling numerator; the actual scaling is alpha / rank.
UPDATE_STEPS = 4  # Each beta uses the same number of effective optimizer updates.
LEARNING_RATE = 2e-4  # Only LoRA parameters are updated.
SEED = 42
OUTPUT_RELATIVE_PATH = f"benchmarks/results/pt_dpo/{WORKLOAD_ID}_{RUN_LABEL}.json"

```

### 5.2 Execute the paired experiment and save the JSON

5.2 restarts from the same immutable model snapshot for each `beta`: first disable LoRA to obtain the frozen Reference scores, then perform the same number of DPO updates, and finally record the real preference margin, elapsed time, and peak memory.


```python
import gc
import platform
import time

import torch
import torch.nn.functional as F
from tools.notebook_runtime import failure_record, hash_ids, package_version, resolve_model_commit, save_json
from tools.post_training_runtime import build_response_batch, move_response_batch, response_sequence_logps
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot, gradient_l2_norm, median_and_p95

PREFERENCE_PAIRS = [
    {"prompt": "Answer with one sentence: Why do gradients accumulate?", "chosen": "Gradients add across micro-batches before one optimizer update.", "rejected": "Gradients disappear after every backward pass."},
    {"prompt": "Answer with one sentence: What does LoRA train?", "chosen": "LoRA trains small low-rank adapters while keeping the base weights frozen.", "rejected": "LoRA retrains every base-model parameter."},
    {"prompt": "Answer with one sentence: What is a validation split for?", "chosen": "It estimates behavior on examples excluded from parameter updates.", "rejected": "It supplies extra gradients when training loss is high."},
    {"prompt": "Answer with one sentence: Why freeze a DPO reference model?", "chosen": "A fixed reference makes policy preference shifts measurable.", "rejected": "A changing reference guarantees every response is correct."},
]
REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH
result = {
    "schema_version": "post-training-mechanism-gpu/v1",
    "semantic_id": "PT-DPO-LOSS",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE, "run_label": RUN_LABEL,
    "framework": {"python": platform.python_version(), "torch": torch.__version__, "transformers": package_version("transformers"), "peft": package_version("peft")},
    "hardware": {"cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda},
    "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": None},
    "dataset": {"source": "embedded_fixed_preference_pairs", "pairs": len(PREFERENCE_PAIRS), "sample_hash": hash_ids([str(item) for item in PREFERENCE_PAIRS])},
    "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "beta_candidates": BETA_CANDIDATES, "max_length": MAX_LENGTH, "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "update_steps": UPDATE_STEPS, "learning_rate": LEARNING_RATE, "seed": SEED},
    "baseline": {"name": "frozen_reference", "initial_preference_margin": 0.0},
    "candidates": [], "failure": None, "evidence_level": "dry_run", "decision": "not_measured",
}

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
        prompts = [item["prompt"] for item in PREFERENCE_PAIRS]
        chosen_batch = build_response_batch(tokenizer, prompts, [item["chosen"] for item in PREFERENCE_PAIRS], max_length=MAX_LENGTH)
        rejected_batch = build_response_batch(tokenizer, prompts, [item["rejected"] for item in PREFERENCE_PAIRS], max_length=MAX_LENGTH)
        chosen_batch = move_response_batch(chosen_batch, device)
        rejected_batch = move_response_batch(rejected_batch, device)

        for beta in BETA_CANDIDATES:
            execution_stage = f"beta_{beta}"
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
            base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype).to(device)
            base.config.use_cache = False
            model = get_peft_model(base, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM))
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
            model.eval()
            with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=dtype):
                ref_chosen, _ = response_sequence_logps(model, chosen_batch)
                ref_rejected, _ = response_sequence_logps(model, rejected_batch)
            update_times_ms, losses, gradient_norms = [], [], []
            model.train()
            for _ in range(UPDATE_STEPS):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); started = time.perf_counter()
                with torch.autocast("cuda", dtype=dtype):
                    policy_chosen, _ = response_sequence_logps(model, chosen_batch)
                    policy_rejected, _ = response_sequence_logps(model, rejected_batch)
                    logits = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
                    loss = -F.logsigmoid(logits).mean()
                loss.backward(); gradient_norms.append(gradient_l2_norm(trainable)); optimizer.step()
                torch.cuda.synchronize(); update_times_ms.append((time.perf_counter() - started) * 1000); losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                final_chosen, _ = response_sequence_logps(model, chosen_batch)
                final_rejected, _ = response_sequence_logps(model, rejected_batch)
            chosen_shift = final_chosen - ref_chosen
            rejected_shift = final_rejected - ref_rejected
            preference_margin = chosen_shift - rejected_shift
            median_ms, p95_ms = median_and_p95(update_times_ms)
            result["candidates"].append({"beta": beta, "losses": losses, "mean_chosen_shift": float(chosen_shift.mean()), "mean_rejected_shift": float(rejected_shift.mean()), "mean_preference_margin": float(preference_margin.mean()), "preference_accuracy": float((preference_margin > 0).float().mean()), "gradient_norms": gradient_norms, "median_update_ms": median_ms, "p95_update_ms": p95_ms, "peak_allocated_bytes": int(torch.cuda.max_memory_allocated())})
            del optimizer, model, base; optimizer = model = None

        selected = max(result["candidates"], key=lambda item: (item["preference_accuracy"], item["mean_preference_margin"]))
        passed = selected["preference_accuracy"] >= 0.75 and selected["mean_preference_margin"] > 0
        result.update({"hardware": cuda_hardware_snapshot(), "selected_candidate": {"beta": selected["beta"]}, "evidence_level": "real_model_dpo_mechanism_benchmark", "decision": "accept_mechanism" if passed else "tune"})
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

This section only reads the JSON corresponding to the current `RUN_LABEL` and does not fall back to other runs. First check failure, then compare the preference accuracy, mean margin, update time, and peak memory of the three `beta` candidates.


```python
import json

if not OUTPUT_PATH.exists():
    print(f"尚未找到结果文件：{OUTPUT_PATH}")
else:
    record = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    print(json.dumps({key: record.get(key) for key in ("run_label", "model", "selected_candidate", "failure", "evidence_level", "decision")}, ensure_ascii=False, indent=2))
    for candidate in record.get("candidates", []):
        print({key: candidate.get(key) for key in ("beta", "mean_preference_margin", "preference_accuracy", "median_update_ms", "p95_update_ms", "peak_allocated_bytes")})

```

### 5.4 Interpret the evidence and the decision

First confirm that the three candidates come from the same model commit, preference pairs, and update budget, then judge the margin direction; speed and memory are only used to describe this limited update, and no claim is made from them that the model's overall preference quality has improved. In the RTX 5070 Ti measurement, all three candidates form a positive preference margin, so the mechanism chain is acceptable.

| Observation | Field read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Run and convention | `failure`, model commit, preference-pair hash, update budget | `rtx5070ti_dpo_v1`; no failure; fixed commit | Re-run everything when any fixed condition changes |
| Mechanism and path | Reference frozen state, `beta`, `losses`, `gradient_norms` | Loss decreases for all three candidates; gradients are finite | The Reference freezing and the update path hold |
| Correctness or quality | `preference_accuracy`, `mean_preference_margin` | Accuracy is 1.0 for all; mean margin 7.57–8.12 | Only proves the update direction on the fixed preference pairs |
| Resources and performance | `median_update_ms`, `p95_update_ms`, `peak_allocated_bytes` | Median update time 117.72–122.65 ms; peak about 3.43 GB | Do not extrapolate overall preference quality or full training throughput |
| Evidence and decision | `evidence_level`, `decision` | `real_model_dpo_mechanism_benchmark`; `accept_mechanism` | Accept the DPO mechanism direction; real quality still needs independent evaluation |

## Related Reading

- [Part 02 · 18 GRPO: Group Relative Policy Optimization Loss](../02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.md)
- [Part 02 · 50 Preference Data and Evaluation](../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.md)
- [The original DPO paper](https://arxiv.org/abs/2305.18290)
- [TRL DPOTrainer documentation](https://huggingface.co/docs/trl/dpo_trainer)
