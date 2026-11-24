# 12. Optimizer Updates and Learning Rate Scheduling | 优化器更新与学习率调度

**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `training control`, `optimizer update`, `learning rate scheduling` | **Audience:** training and fine-tuning learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/12_Optimizer_Updates_and_Learning_Rate_Scheduling.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The optimizer decides "how to update the parameters along the gradient," and the learning-rate scheduler decides "how large a step each update takes." In the early stage of training, the statistics and parameter directions are not yet stable; the main training stage needs to keep a sufficient update magnitude; and as training approaches its end, the step size has to be reduced gradually so that convergence is possible. WSD (Warmup–Stable–Decay) organizes these three requirements into a single learning-rate curve.

This section focuses on the rhythm of effective parameter updates: the learning-rate stage advances only with successful parameter updates. Gradient accumulation combines several micro-batches into one effective update; the supervised fine-tuning training loop then connects the data, the loss, the optimizer, and the evaluation.
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [Step 4 problems and tests](#mechanism-practice).
- **Framework check:** Use [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart), and run the [framework conformance check](#framework-check) after completing Step 4.

---
## Prerequisite Reading

**Overview:** If you already understand how the loss produces gradients but are not clear about when the parameters actually update, you can first review the optimizer and the minimal training loop; then map the update count to the learning-rate stage.

- [P0: 11. PyTorch Optimizers and Loss](../00_Prerequisites/11_PyTorch_Optimizers_and_Loss.md)
- [P0: 12. PyTorch Data Interface and Training Lifecycle](../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.md)

---
## Step 1: How parameter updates form the scheduling clock

One training update consists of gradient formation, the validity check, writing the parameters back, and preparing the learning rate for the next step. The scheduling clock does not advance by the number of forward or backward passes but by successful parameter-change events; in this way neither gradient accumulation nor a skipped step makes the learning rate run out ahead of time.

| Event | Do the parameters change? | Scheduling clock | Role |
|:---|:---|:---|:---|
| Gradient formation | No | Does not advance | Aggregate the direction for one candidate update |
| Validity check | No | Does not advance | Decide whether this round may write the parameters back |
| Successful parameter update | Yes | Advances one step | Consume the current learning rate and move to the next update step |
| Skipped update | No | Stays unchanged | Keep the learning-rate progress from running ahead of the real parameter state |

![Learning-rate scheduling overview](../public/02_PyTorch_Algorithms/12_scheduler_overview.svg)
## Step 2: How Warmup, Stable, and Decay form the WSD curve

The stage lengths of WSD are counted in effective parameter updates. Let the base learning rate be $\eta_{max}$, the minimum ratio be $r$, the update counts of Warmup, Stable, and Decay be $T_w,T_s,T_d$ respectively, and the index of the current successful update be $t$. One endpoint-aligned discrete form of WSD is:

$$
\eta_t=
\begin{cases}
\eta_{max}\dfrac{t}{T_w-1}, & 0\le t<T_w,\\
\eta_{max}, & T_w\le t<T_w+T_s,\\
r\eta_{max}+(1-r)\eta_{max}\dfrac{1+\cos(\pi u_t)}{2}, & T_w+T_s\le t<T_w+T_s+T_d,
\end{cases}
$$

where $u_t=\dfrac{t-T_w-T_s}{T_d-1}$ is the progress within the Decay stage; a single-step stage needs its endpoints defined separately to avoid a zero denominator. This formula maps the startup, stable-training, and convergence stages onto the same curve, which is driven only by successful updates.

| Phase | Input | Learning-rate behavior | Boundary to verify |
|:---|:---|:---|:---|
| Warmup | Current effective update step | Increases linearly from 0 to the base learning rate | Starts at 0 and reaches the base learning rate at the last step |
| Stable | Current effective update step | Keeps the base learning rate | The learning rate does not change at any step |
| Cosine Decay | Progress within the decay stage | Decreases by cosine to the minimum ratio | The first step joins the base learning rate and the last step reaches the minimum learning rate |

![WSD phase determination](../public/02_PyTorch_Algorithms/12_scheduler_phase_logic.svg)
## Step 3: Why only successful updates may advance the schedule

Let $u$ denote the number of attempted updates, and $s(u)=\sum_{j=1}^{u}\mathbf 1[\text{update }j\text{ succeeded}]$ the count of successful updates. The scheduler reads $s(u)$, not $u$. A micro-batch contributes only one forward pass, one loss, and one backward pass; the parameters actually change only after accumulation is complete and the gradient passes the validity check. The scheduler should be bound to successful parameter-change events; otherwise gradient accumulation or mixed-precision overflow makes the learning-rate curve finish faster than the actual parameter updates. For the scaling, finite-value checks, and step-skipping order under mixed precision, continue reading [TRAIN-MIXED-PRECISION-BACKWARD](./TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.md).

| Object | Frequency | Role | Advances the WSD phase? |
|:---|:---|:---|:---|
| Micro-batch | Every compute batch | Forward pass, loss, backward pass, and gradient accumulation | No |
| Effective batch completion | After several micro-batches | Form the gradient needed for one candidate update | No |
| Successful parameter update | When the gradient is valid and a write-back is allowed | Change the parameters and prepare the learning rate for the next step | Yes |
| Overflow or skipped step | When the gradient is invalid | Keep the parameters and the learning-rate phase unchanged | No |
<a id="mechanism-practice"></a>

## Step 4: Implement the WSD Scheduler and verify the update semantics

The exercise section provides the configuration validation, phase determination, and stable-phase path of WSD. Learners only compute the linear Warmup progress and the cosine coefficient of Decay; the tests cover phase boundaries, single-step stages, the configuration contract, and whether the scheduling clock advances only with effective updates.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Compute the Warmup progress<br>`WSD_Scheduler._lr_for_step` | Map the update step within the phase to a linear progress | A multi-step phase goes from 0 to 1; a single-step phase uses the base learning rate directly | `test_warmup_and_stable` checks the start point, the end point, and the stable phase |
| TODO 2: Compute the cosine decay<br>`WSD_Scheduler._lr_for_step` | Convert the decay-phase progress into a learning-rate coefficient | A multi-step phase goes from the base learning rate to the minimum ratio; a single-step phase goes directly to the minimum | `test_cosine_decay` checks the boundaries, monotonicity, and the single-step phase |

```python
import math
import torch
from torch.optim.lr_scheduler import LRScheduler
```


```python
# Exercise design: complete the two varying segments of the WSD curve within the given configuration contract and phase skeleton.
# step always denotes the number of successful parameter updates, not the number of micro-batches.
class WSD_Scheduler(LRScheduler):
    """Run Warmup-Stable-Decay learning-rate scheduling by effective parameter updates.

    Args:
        optimizer: the optimizer that holds the parameters and the base learning rate.
        num_warmup_steps: the number of effective Warmup updates, which may be 0.
        num_stable_steps: the number of effective Stable updates, which may be 0.
        num_decay_steps: the number of effective Cosine Decay updates, which may be 0.
        min_lr_ratio: the ratio of the final learning rate to the base learning rate, in [0, 1].

    Note:
        An external training loop should call
        `optimizer.step()` and `scheduler.step()` in sequence after one effective update; micro-batches of gradient accumulation do not advance the scheduler separately.
    """
    def __init__(
        self,
        optimizer,
        num_warmup_steps,
        num_stable_steps,
        num_decay_steps,
        min_lr_ratio=0.1,
        last_epoch=-1,
    ):
        self.num_warmup_steps = num_warmup_steps
        self.num_stable_steps = num_stable_steps
        self.num_decay_steps = num_decay_steps
        self.min_lr_ratio = min_lr_ratio
        self.total_steps = num_warmup_steps + num_stable_steps + num_decay_steps

        invalid_lengths = any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in (num_warmup_steps, num_stable_steps, num_decay_steps)
        )
        invalid_ratio = not isinstance(min_lr_ratio, (int, float)) or not 0.0 <= min_lr_ratio <= 1.0
        if invalid_lengths or self.total_steps == 0 or invalid_ratio:
            raise ValueError("invalid WSD schedule configuration")
        super().__init__(optimizer, last_epoch)

    def _lr_for_step(self, base_lr, step):
        """Return the WSD value of one base learning rate at the given effective update step."""
        if step < self.num_warmup_steps:
            if self.num_warmup_steps == 1:
                return base_lr
            # ==========================================
            # TODO 1: Compute the Warmup progress
            # ==========================================
            # warmup_progress = ???  # The first step of the phase is 0 and the last step is 1
            raise NotImplementedError("TODO 1: 请计算 Warmup 进度")
            return base_lr * warmup_progress

        stable_end = self.num_warmup_steps + self.num_stable_steps
        if step < stable_end:
            return base_lr

        if self.num_decay_steps == 0:
            return base_lr * self.min_lr_ratio

        min_lr = base_lr * self.min_lr_ratio
        if self.num_decay_steps == 1:
            return min_lr
        decay_step = min(step - stable_end, self.num_decay_steps - 1)
        # ==========================================
        # TODO 2: Compute the cosine decay
        # ==========================================
        # decay_progress = ???  # The first step of the decay phase is 0 and the last step is 1
        # cosine_factor = ???  # Decreases monotonically from 1 to 0
        raise NotImplementedError("TODO 2: 请计算余弦衰减系数")
        return min_lr + (base_lr - min_lr) * cosine_factor

    def get_lr(self):
        step = self._step_count - 1
        return [self._lr_for_step(base_lr, step) for base_lr in self.base_lrs]
```

## Test

```python
# Each test function verifies the WSD numerical mechanism, a configuration boundary, or the scheduling clock.
def _collect_wsd_lrs(warmup, stable, decay, max_lr=3e-4, min_lr_ratio=0.1):
    """Advance the scheduler by effective optimizer updates and collect the learning rate used before each update."""
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr)
    scheduler = WSD_Scheduler(
        optimizer,
        num_warmup_steps=warmup,
        num_stable_steps=stable,
        num_decay_steps=decay,
        min_lr_ratio=min_lr_ratio,
    )
    lrs = []
    for _ in range(warmup + stable + decay):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


def test_wsd_input_contract():
    """Invalid phase lengths, an empty schedule, and an invalid minimum ratio must be rejected."""
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    invalid_configs = [(-1, 1, 1, 0.1), (0, 0, 0, 0.1), (1, 1, 1, 1.2)]
    for warmup, stable, decay, ratio in invalid_configs:
        try:
            WSD_Scheduler(optimizer, warmup, stable, decay, ratio)
        except ValueError:
            continue
        raise AssertionError("非法 WSD 配置必须抛出 ValueError")


def test_warmup_and_stable():
    """Verify TODO 1: multi-step and single-step Warmup, and Stable keeping the base learning rate."""
    warmup, stable, max_lr = 3, 4, 3e-4
    lrs = _collect_wsd_lrs(warmup, stable, 0, max_lr=max_lr)
    assert lrs[0] == 0.0, "warmup 的第一个 update 应从 0 开始"
    assert abs(lrs[warmup - 1] - max_lr) < 1e-8, "warmup 末步应达到基础学习率"
    assert all(abs(lr - max_lr) < 1e-8 for lr in lrs[warmup:warmup + stable]), "stable 应保持基础学习率"
    single = _collect_wsd_lrs(1, 0, 0, max_lr=2e-4, min_lr_ratio=0.2)
    assert abs(single[0] - 2e-4) < 1e-8, "单步 Warmup 应直接使用基础学习率"


def test_cosine_decay():
    """Verify TODO 2: the endpoints, monotonicity, and single-step boundary of the cosine decay."""
    warmup, stable, decay = 2, 2, 3
    max_lr, min_lr_ratio = 3e-4, 0.1
    lrs = _collect_wsd_lrs(warmup, stable, decay, max_lr, min_lr_ratio)
    decay_lrs = lrs[warmup + stable:warmup + stable + decay]
    assert abs(decay_lrs[0] - max_lr) < 1e-8, "decay 首步应衔接基础学习率"
    assert abs(decay_lrs[-1] - max_lr * min_lr_ratio) < 1e-8, "decay 末步应达到最小学习率"
    assert all(left >= right for left, right in zip(decay_lrs, decay_lrs[1:])), "decay 阶段不应升高"
    decay_only = _collect_wsd_lrs(0, 0, 1, max_lr=2e-4, min_lr_ratio=0.2)
    assert abs(decay_only[0] - 4e-5) < 1e-8, "单步 Decay 应直接使用最小学习率"


def test_scheduler_update_clock():
    """Verify that micro-batch backward passes do not advance the scheduler and that one successful parameter update advances it once."""
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = WSD_Scheduler(optimizer, 2, 1, 1, min_lr_ratio=0.1)
    initial_lr = optimizer.param_groups[0]["lr"]
    for _ in range(2):
        loss = model(torch.ones(1, 2)).sum()
        loss.backward()
    assert optimizer.param_groups[0]["lr"] == initial_lr, "微批次反向不应推进调度器"
    optimizer.step()
    scheduler.step()
    assert abs(optimizer.param_groups[0]["lr"] - 1.0) < 1e-8, "一次有效更新后应推进到下一 WSD 阶段位置"


test_wsd_input_contract()
test_warmup_and_stable()
test_cosine_decay()
test_scheduler_update_clock()
print("✅ WSD 配置、阶段边界和有效更新计数通过。")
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
# Reference implementation: keep the same class, parameters, methods, and TODO locations as the exercise section, and only complete the mechanism rules.
class WSD_Scheduler(LRScheduler):
    """Run Warmup-Stable-Decay learning-rate scheduling by effective parameter updates."""
    def __init__(
        self,
        optimizer,
        num_warmup_steps,
        num_stable_steps,
        num_decay_steps,
        min_lr_ratio=0.1,
        last_epoch=-1,
    ):
        self.num_warmup_steps = num_warmup_steps
        self.num_stable_steps = num_stable_steps
        self.num_decay_steps = num_decay_steps
        self.min_lr_ratio = min_lr_ratio
        self.total_steps = num_warmup_steps + num_stable_steps + num_decay_steps

        # The configuration contract is provided by the skeleton to keep the phase lengths and the minimum learning-rate ratio interpretable.
        invalid_lengths = any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in (num_warmup_steps, num_stable_steps, num_decay_steps)
        )
        invalid_ratio = not isinstance(min_lr_ratio, (int, float)) or not 0.0 <= min_lr_ratio <= 1.0
        if invalid_lengths or self.total_steps == 0 or invalid_ratio:
            raise ValueError("invalid WSD schedule configuration")
        super().__init__(optimizer, last_epoch)

    def _lr_for_step(self, base_lr, step):
        """Return the WSD value of one base learning rate at the given effective update step."""
        if step < self.num_warmup_steps:
            # TODO 1: Compute the Warmup progress
            if self.num_warmup_steps == 1:
                return base_lr
            warmup_progress = step / (self.num_warmup_steps - 1)
            return base_lr * warmup_progress

        stable_end = self.num_warmup_steps + self.num_stable_steps
        if step < stable_end:
            return base_lr

        if self.num_decay_steps == 0:
            return base_lr * self.min_lr_ratio

        # TODO 2: Compute the cosine decay
        min_lr = base_lr * self.min_lr_ratio
        if self.num_decay_steps == 1:
            return min_lr
        decay_step = min(step - stable_end, self.num_decay_steps - 1)
        decay_progress = decay_step / (self.num_decay_steps - 1)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return min_lr + (base_lr - min_lr) * cosine_factor

    def get_lr(self):
        step = self._step_count - 1
        return [self._lr_for_step(base_lr, step) for base_lr in self.base_lrs]
```

### Explanation

**TODO 1: Compute the Warmup progress**

- Multi-step Warmup maps the first and last steps of the phase to 0 and 1; a single-step phase has no intermediate progress and uses the base learning rate directly.
- `test_warmup_and_stable` checks the multi-step boundaries, the single-step boundary, and the stable phase at the same time.

**TODO 2: Compute the cosine decay**

- The decay progress is first converted from the global update step into a within-phase ratio, and then the cosine coefficient smoothly decreases from 1 to 0.
- `test_cosine_decay` checks the endpoints, monotonicity, and the convention that a single step goes directly to the minimum learning rate.
<a id="framework-check"></a>

## Framework Conformance Check (Optional)

The check below expresses the same WSD curve with PyTorch `LambdaLR` and advances both schedulers only after a successful parameter update.

| Check item | Implementation in this section | Mature framework entry | Pass condition |
| --- | --- | --- | --- |
| WSD learning-rate sequence | `WSD_Scheduler` | PyTorch `LambdaLR` | Under the same phase configuration, the learning rate matches at every successful update step |
| Scheduling clock | Successful update count | Call `scheduler.step` after `optimizer.step` | A skipped step keeps the learning rate, and the clock counts only successful updates |

```python
from importlib.metadata import version


def check_scheduler_framework_conformance():
    """Check the WSD curve against PyTorch LambdaLR and verify that a skipped step does not advance the scheduling clock."""
    warmup, stable, decay, min_ratio = 2, 2, 3, 0.1

    def factor(step):
        if step < warmup:
            return 1.0 if warmup == 1 else step / (warmup - 1)
        stable_end = warmup + stable
        if step < stable_end:
            return 1.0
        if decay == 1:
            return min_ratio
        progress = min(step - stable_end, decay - 1) / (decay - 1)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    parameter_a = torch.nn.Parameter(torch.tensor(1.0))
    parameter_b = torch.nn.Parameter(torch.tensor(1.0))
    optimizer_a = torch.optim.SGD([parameter_a], lr=1.0)
    optimizer_b = torch.optim.SGD([parameter_b], lr=1.0)
    local_scheduler = WSD_Scheduler(optimizer_a, warmup, stable, decay, min_ratio)
    framework_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer_b, lr_lambda=factor)
    local_curve = [local_scheduler._lr_for_step(1.0, step) for step in range(7)]
    framework_curve = [factor(step) for step in range(7)]

    successful_updates = 0
    lr_during_attempts = []
    for update_succeeded in (True, False, True):
        before_attempt = framework_scheduler.get_last_lr()[0]
        if update_succeeded:
            optimizer_b.step()
            framework_scheduler.step()
            successful_updates += 1
        lr_during_attempts.append((before_attempt, framework_scheduler.get_last_lr()[0]))
    checks = {
        'piecewise_curve_match': all(
            math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
            for left, right in zip(local_curve, framework_curve)
        ),
        'skipped_update_holds_lr': math.isclose(lr_during_attempts[1][0], lr_during_attempts[1][1], rel_tol=0.0, abs_tol=0.0),
        'clock_counts_successful_updates': framework_scheduler.last_epoch == successful_updates,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f'框架一致性核对失败：{failed}')
    return {
        'status': 'passed',
        'check_kind': 'framework_conformance',
        'versions': {'torch': version('torch')},
        'checks': checks,
    }


framework_check = check_scheduler_framework_conformance()
framework_check
```

## Related Reading

- [11. Gradient Accumulation](./11_Gradient_Accumulation.md)
- [PyTorch LRScheduler documentation](https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate)
- [Hugging Face Transformers Scheduler API](https://huggingface.co/docs/transformers/main_classes/optimizer_schedules)