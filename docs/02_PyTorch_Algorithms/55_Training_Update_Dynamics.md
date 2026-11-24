# 55. Training Update Dynamics | 训练更新动力学

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `training control`, `learning rate`, `gradient clipping`, `effective batch`, `update dynamics` | **Audience:** learners who already understand gradient accumulation and the scheduling clock and want to explain why one update is too large or stalls

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/55_Training_Update_Dynamics.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The learning rate, the effective batch, the gradient norm, clipping, and the scheduler do not each decide whether training is stable; together they decide how far one successful update actually moves the parameters. This section links these quantities into the chain "gradient signal → transformed update → observable state". After completing it, you should be able to distinguish three different judgments: a large gradient, a large update, and an improvement in model capability.

**Keywords:** `effective batch`, `gradient norm`, `gradient clipping`, `parameter update`, `update ratio`
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [problems and tests in Step 4](#mechanism-practice).
- **Framework check:** use [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart), and after finishing Step 4 run the [framework conformance check](#framework-check).
- **GPU measurement:** use `TRAIN-CUDA-MECHANISM`, and configure and run it as described in [Step 5](#gpu-experiment).

---
## Prerequisite Reading

**Introduction:** First confirm how multiple micro-batches form one effective update, and why the scheduler only advances with successful updates; then use this section to explain how the same gradient produces different parameter changes under different learning rates and clipping conditions.

- [Part 02 · 11 Gradient Accumulation](./11_Gradient_Accumulation.md)
- [Part 02 · 12 Optimizer Updates and Learning Rate Scheduling](./12_Optimizer_Updates_and_Learning_Rate_Scheduling.md)
- [Part 02 · TRAIN-MIXED-PRECISION-BACKWARD Mixed Precision Backward](./TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.md)

---
## Step 1: How clipping and the learning rate jointly determine the parameter displacement

One parameter update does not write the raw gradient directly into the weights; it first limits abnormal scale, and then the learning rate and optimizer state convert the gradient into a parameter displacement. The figure below first shows this causal chain, and then the simplest SGD case makes the relations among the quantities explicit.

![Gradient passes through clipping and the learning rate to form a parameter displacement](../public/02_PyTorch_Algorithms/55_update_dynamics_overview.svg)

Let the raw gradient vector be $g$ and the clipping threshold be $m$. The global-norm clipping coefficient $c$, the clipped gradient $\tilde g$, and the SGD parameter displacement $\Delta\theta$ can be written as

$$
c=\min\left(1,\frac{m}{\lVert g\rVert_2}\right),\qquad
\tilde g=cg,\qquad
\Delta\theta=-\eta\tilde g.
$$

To compare the relative update magnitude across parameter groups or checkpoints, normalize the parameter displacement by the current parameter vector $\theta$:

$$
\rho=\frac{\lVert\Delta\theta\rVert_2}{\lVert\theta\rVert_2+\varepsilon}.
$$

| Symbol | Meaning | Role in the update chain | What it cannot establish on its own |
|:---|:---|:---|:---|
| $g$, $\lVert g\rVert_2$ | Raw gradient and its global L2 norm | Gives the unclipped direction and scale for this round | How far the parameters ultimately move |
| $m$, $c$ | Clipping threshold and the clipping coefficient in $[0,1]$ | Shrinks the gradient only when its norm exceeds the threshold | Whether model quality improves |
| $\tilde g$ | Effective gradient after clipping | Serves as the simplest SGD update direction | The effect of momentum or per-coordinate scaling |
| $\eta$ | Learning rate used by the current successful update step | Controls the global scale of the parameter displacement | Whether the gradient signal is reliable |
| $\theta$, $\Delta\theta$ | Parameters before the update and this round's parameter change | Describes the actual parameter write-back result | The degree of generalization or forgetting |
| $\rho$, $\varepsilon$ | Relative update ratio and a small positive number that prevents division by zero | Compares update magnitude across parameter scales | Capability changes on independent tasks |
## Step 2: How micro-batch gradients are merged into one effective update

Gradient accumulation is equivalent to one complete logical batch only when the supervision weights stay consistent. If the $i$-th micro-batch contains $n_i$ valid targets and produces a gradient $g_i$ averaged over valid targets, then the logical-batch gradient should be weighted by the target count:

$$
g_{eff}=\sum_i\frac{n_i}{\sum_j n_j}g_i.
$$

Here $i$ and $j$ both denote micro-batch indices, $n_i$ is the number of valid supervised tokens in the $i$-th micro-batch, $g_i$ is the average gradient of that micro-batch, $\sum_j n_j$ is the total number of valid targets in the logical batch, and $g_{eff}$ is the merged gradient actually used by one parameter update. The figure below shows how micro-batches of different lengths share one update boundary.

![Micro-batches of different lengths are merged by valid target count](../public/02_PyTorch_Algorithms/55_effective_batch_update.svg)

| Fixed condition | Changed item | Quantity that changes | Comparison condition that must hold |
|:---|:---|:---|:---|
| A single logical update | Micro-batch split | Per-call activation peak and number of backward passes | Samples, valid token weights, and the total of one update |
| A fixed token budget | Effective batch size | Number of updates and scheduler steps | Data order, total tokens, and the scheduler definition |
| A fixed learning rate | Effective batch size | Gradient-estimation noise and the parameter trajectory | Different update counts must not be treated as the same training process |
## Step 3: How finiteness, clipping, and parameter displacement locate anomalies

A training record should keep at least the loss, gradient norm, clipping coefficient, parameter displacement, finiteness state, and successful update step at the same time. Only by observing these quantities together can you distinguish three cases: "the raw gradient is large but already controlled", "a gradient exists but the parameters barely moved", and "the values have already failed".

| Observation combination | What to check first | Partial conclusion that can be drawn | Next step |
|:---|:---|:---|:---|
| Non-finite loss, gradient, or parameters | dtype, scaling, inputs, and the most recent update | This update is not trustworthy | Stop the candidate comparison and locate the first non-finite value |
| Zero gradient norm | Supervision mask, frozen parameters, and the computation graph | The current parameter group receives no training signal | Check the label range and `requires_grad` |
| High gradient norm and a clipping coefficient far below 1 | Threshold and learning rate | The raw gradient is frequently compressed | Compare the threshold, the learning rate, and task evaluation together |
| Finite gradient and a parameter displacement near zero | Learning rate, optimizer state, frozen parameters | The write-back magnitude may be insufficient | Check the parameter groups and the scheduler stage |
| Stable update records but no evaluation improvement | Independent evaluation and data distribution | A stable update does not equal a capability improvement | Move to the training project's quality and retention-set evaluation |
<a id="mechanism-practice"></a>

## Step 4: Implement gradient merging, clipping, and update diagnosis

The problem area simulates one logical update with vector gradients. Learners need to complete global clipping, merge micro-batch gradients by valid target count, and form a state record from finiteness, gradient norm, clipping coefficient, and parameter displacement.

| TODO / function | Mechanism the learner completes | Constraints that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: compute the global clipping coefficient<br>`global_clip_scale` | Map the gradient norm and threshold to a scaling coefficient in $[0,1]$ | The threshold and gradient norm must be finite; a zero gradient is not amplified; only values above the threshold are shrunk | Returns 1 within the threshold and $m/\lVert g\rVert_2$ outside it |
| TODO 2: merge effective supervised gradients<br>`merge_token_weighted_gradients` | Construct the logical-batch average gradient from each micro-batch's valid target count | Target counts are positive; tensor shapes match; weights sum to 1 | The result for unequal-length micro-batches matches the average over the complete logical batch |
| TODO 3: record the update state<br>`summarize_update_state` | Explain values, gradients, clipping, and parameter displacement by priority | Metric ranges are valid; non-finite values block first; a stable state is not written as a quality conclusion | Distinguishes no gradient, heavy clipping, low displacement, and ready for further evaluation |

```python
import math
import torch

```


```python
# Problem design: organize the raw gradient, effective supervision weights, and parameter write-back result into one diagnosable update record.

def global_clip_scale(gradient: torch.Tensor, max_norm: float) -> float:
    """Return the global-norm clipping coefficient; do not modify the input gradient directly."""
    # TODO 1: Validate the threshold and the gradient norm, and compute the scaling coefficient in [0, 1].
    raise NotImplementedError

def merge_token_weighted_gradients(gradient_parts: list[torch.Tensor], valid_target_counts: list[int]) -> torch.Tensor:
    """Merge the average gradients of multiple micro-batches by valid supervised token count."""
    # TODO 2: Validate the inputs and construct the weighted average gradient for one logical update.
    raise NotImplementedError

def summarize_update_state(*, finite: bool, gradient_norm: float, clip_scale: float, parameter_delta_norm: float) -> dict:
    """Turn the partial state of one update into a next-check suggestion without judging model capability."""
    # TODO 3: Validate the metric ranges, then judge in the order non-finite, no gradient, heavy clipping, and low displacement.
    raise NotImplementedError

```

## Test

```python
# Each test function verifies one mechanism invariant or diagnostic priority.

def test_global_clip_scale():
    """The clipping coefficient keeps the correct boundaries at zero gradient, within the threshold, and outside the threshold."""
    assert global_clip_scale(torch.tensor([0.0, 0.0]), 1.0) == 1.0
    assert global_clip_scale(torch.tensor([3.0, 4.0]), 5.0) == 1.0
    assert math.isclose(global_clip_scale(torch.tensor([3.0, 4.0]), 2.5), 0.5)
    for gradient, max_norm in [(torch.tensor([1.0]), -1.0), (torch.tensor([float('inf')]), 1.0)]:
        try:
            global_clip_scale(gradient, max_norm)
        except ValueError:
            continue
        raise AssertionError('非法阈值或非有限梯度必须被拒绝')

def test_token_weighted_gradient_merge():
    """Micro-batches of different lengths must be weighted by valid supervised token count, not split evenly."""
    merged = merge_token_weighted_gradients([torch.tensor([2.0, 4.0]), torch.tensor([8.0, 10.0])], [1, 3])
    assert torch.allclose(merged, torch.tensor([6.5, 8.5]))
    try:
        merge_token_weighted_gradients([torch.tensor([1.0]), torch.tensor([1.0, 2.0])], [1, 1])
    except ValueError:
        pass
    else:
        raise AssertionError('不同形状不能合并')

def test_update_state_priority():
    """A non-finite state has priority; other states are explained by gradient, clipping, and parameter displacement."""
    assert summarize_update_state(finite=False, gradient_norm=1.0, clip_scale=1.0, parameter_delta_norm=0.1)['state'] == 'blocked_nonfinite'
    assert summarize_update_state(finite=True, gradient_norm=0.0, clip_scale=1.0, parameter_delta_norm=0.0)['state'] == 'no_gradient'
    assert summarize_update_state(finite=True, gradient_norm=20.0, clip_scale=0.02, parameter_delta_norm=0.1)['state'] == 'heavily_clipped'
    assert summarize_update_state(finite=True, gradient_norm=1.0, clip_scale=1.0, parameter_delta_norm=0.0)['state'] == 'low_parameter_motion'
    assert summarize_update_state(finite=True, gradient_norm=1.0, clip_scale=1.0, parameter_delta_norm=0.1)['state'] == 'observe_with_evaluation'
    try:
        summarize_update_state(finite=True, gradient_norm=1.0, clip_scale=1.5, parameter_delta_norm=0.1)
    except ValueError:
        pass
    else:
        raise AssertionError('裁剪系数超出 [0, 1] 必须被拒绝')

test_global_clip_scale()
test_token_weighted_gradient_merge()
test_update_state_priority()
print('✅ 更新动力学机制测试通过')

```

---

🛑 **STOP HERE** 🛑

> Complete the problem area and run the tests first, then view the reference code.

---
## Reference Code and Analysis

### Code

```python
# Reference implementation: keep the functions, parameters, and TODO positions of the problem area, and only complete the mechanism rules.

def global_clip_scale(gradient: torch.Tensor, max_norm: float) -> float:
    """Return the global-norm clipping coefficient; do not modify the input gradient directly."""
    # TODO 1: Validate the threshold and the gradient norm, and compute the scaling coefficient in [0, 1].
    if not math.isfinite(max_norm) or max_norm < 0:
        raise ValueError('max_norm 必须是有限非负数')
    gradient_norm = float(torch.linalg.vector_norm(gradient.detach().float()))
    if not math.isfinite(gradient_norm):
        raise ValueError('梯度范数必须有限')
    if gradient_norm == 0.0 or gradient_norm <= max_norm:
        return 1.0
    return max_norm / gradient_norm

def merge_token_weighted_gradients(gradient_parts: list[torch.Tensor], valid_target_counts: list[int]) -> torch.Tensor:
    """Merge the average gradients of multiple micro-batches by valid supervised token count."""
    # TODO 2: Validate the inputs and construct the weighted average gradient for one logical update.
    if not gradient_parts or len(gradient_parts) != len(valid_target_counts):
        raise ValueError('梯度与有效目标数必须一一对应且非空')
    if any(count <= 0 for count in valid_target_counts):
        raise ValueError('有效目标数必须为正')
    reference_shape = gradient_parts[0].shape
    if any(part.shape != reference_shape for part in gradient_parts):
        raise ValueError('所有微批次梯度形状必须一致')
    total_targets = sum(valid_target_counts)
    return sum(part * (count / total_targets) for part, count in zip(gradient_parts, valid_target_counts))

def summarize_update_state(*, finite: bool, gradient_norm: float, clip_scale: float, parameter_delta_norm: float) -> dict:
    """Turn the partial state of one update into a next-check suggestion without judging model capability."""
    # TODO 3: Validate the metric ranges, then judge in the order non-finite, no gradient, heavy clipping, and low displacement.
    if not finite:
        return {'state': 'blocked_nonfinite', 'next_check': '检查输入、dtype、缩放和首个非有限值'}
    values = (gradient_norm, clip_scale, parameter_delta_norm)
    if not all(math.isfinite(value) for value in values):
        raise ValueError('更新指标必须有限')
    if gradient_norm < 0 or parameter_delta_norm < 0 or not 0.0 <= clip_scale <= 1.0:
        raise ValueError('更新指标超出合法范围')
    if gradient_norm == 0.0:
        return {'state': 'no_gradient', 'next_check': '核对监督掩码、冻结参数和计算图'}
    if clip_scale < 0.1:
        return {'state': 'heavily_clipped', 'next_check': '核对学习率、裁剪阈值和梯度来源'}
    if parameter_delta_norm <= 1e-12:
        return {'state': 'low_parameter_motion', 'next_check': '核对学习率、冻结参数和优化器状态'}
    return {'state': 'observe_with_evaluation', 'next_check': '进入独立评测，不把局部稳定性当成能力提升'}

```

### Analysis

#### TODO 1: Compute the global clipping coefficient

First compute the FP32 global norm detached from the computation graph, then compare it with the threshold. Both a zero gradient and a gradient within the threshold return 1, which prevents the clipping process from amplifying the original signal; a non-finite threshold or gradient norm has no interpretable scaling ratio, so it is rejected directly.

#### TODO 2: Merge effective supervised gradients

The average gradient of each micro-batch is weighted by its valid supervised token count, and the weights sum to 1. This way, changing the micro-batch split does not change the average gradient of the same logical batch; an empty input, a non-positive target count, or inconsistent shapes cannot define this merge.

#### TODO 3: Form the update state

The state judgment first handles non-finite updates, then confirms the metric ranges, and then identifies no gradient, heavy clipping, and low parameter displacement in order. The final "can continue observing" only means that the local update chain is interpretable; model capability still requires independent evaluation.
<a id="framework-check"></a>

## Framework Conformance Check (Optional)

The following compares this section's update ledger with PyTorch's native global-norm clipping and SGD parameter write-back on the same parameters and gradient.

| Check target | This section's implementation | Mature framework entry point | Pass condition |
| --- | --- | --- | --- |
| Global gradient norm | The L2 norm used by `global_clip_scale` | The return value of `clip_grad_norm_` | The global norm before clipping matches |
| Clipped gradient | Raw gradient multiplied by this section's clipping coefficient | The gradient written back by `clip_grad_norm_` | Element-wise match |
| Parameter displacement | Learning rate multiplied by the clipped gradient | Parameter difference before and after PyTorch SGD write-back | The direction and magnitude of the displacement match |

```python
from importlib.metadata import version


def check_update_dynamics_framework_conformance():
    """Check whether the clipping coefficient and parameter displacement match PyTorch's native clipping and SGD write-back."""
    initial = torch.tensor([3.0, 4.0])
    raw_gradient = torch.tensor([6.0, 8.0])
    max_norm = 5.0
    local_scale = global_clip_scale(raw_gradient, max_norm)
    parameter = torch.nn.Parameter(initial.clone())
    parameter.grad = raw_gradient.clone()
    framework_norm = torch.nn.utils.clip_grad_norm_([parameter], max_norm=max_norm)
    clipped_gradient = parameter.grad.detach().clone()
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    optimizer.step()
    parameter_delta = parameter.detach() - initial
    checks = {
        'gradient_norm_match': math.isclose(float(framework_norm), float(torch.linalg.vector_norm(raw_gradient))),
        'clip_scale_match': bool(torch.allclose(clipped_gradient, raw_gradient * local_scale)),
        'parameter_delta_match': bool(torch.allclose(parameter_delta, -0.1 * clipped_gradient)),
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


framework_check = check_update_dynamics_framework_conformance()
framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU Experiment — Update Magnitude and Stability Comparison

The CPU problems confirm clipping, token weighting, and diagnostic priority; the GPU experiment compares, on a real model computation graph, the gradient norm, parameter increment, finiteness, peak memory, and single-step time of the same batch under different learning-rate and clipping combinations. It does not judge model capability, nor does it replace the independent evaluation of a training project.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| How the learning rate and clipping jointly change one real update | Clipping coefficient, token weighting, and state priority | Whether the local update is finite, whether clipping triggers frequently, and how the parameter increment and per-step resources change; the result is used by the training project to choose candidate configurations |

#### 5.1 Environment and Fixed Workload

This experiment uses `TRAIN-CUDA-MECHANISM`. On the first run, complete the [topic Quickstart](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cuda-mechanism-quickstart) first, and pass the Profile pre-check of the same name.

| Configuration layer | Fixed basis in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `TRAIN-CUDA-MECHANISM` | Stop when the pre-check does not return `status=ok` |
| Workload | `Qwen/Qwen2.5-0.5B`; batch 2; length 128; 8 measured updates | Use a new `RUN_LABEL` after the model, commit, batch, or length changes |
| Comparison variable | `reference`, `high_lr_no_clip`, `high_lr_clipped` | Change only the learning rate and the global clipping threshold |
| Fixed conditions | Initial weights, input order, dtype, optimizer, seed, and update count | Any change to a fixed condition cannot be compared directly with old results |
| Measurement | loss, gradient norm, clipping coefficient, parameter increment, finiteness, step median/P95, peak memory | Do not use a loss drop within the same training batch to judge a capability improvement |
| Result asset | `benchmarks/results/train_update_dynamics/<semantic_id>_<run_label>.json` | Read it in 5.3 after saving; do not overwrite old results |

```python
RUN_MODE = 'dry_run'  # dry_run by default; change to real_gpu to run the real-model comparison.
RUN_LABEL = 'default'  # Use a unique label for a formal re-measurement so old results are not overwritten.
PROFILE_ID = 'TRAIN-CUDA-MECHANISM'
SEMANTIC_ID = 'TRAIN-UPDATE-DYNAMICS'
MODEL_ID = 'Qwen/Qwen2.5-0.5B'
MODEL_REVISION = 'main'
LOCAL_FILES_ONLY = False  # After the cache is complete, this can be changed to True for offline re-measurement.
GPU_CONFIG = {
    'parameter_dtype': 'float32',
    'batch_size': 2,
    'seq_len': 128,
    'warmup_steps': 1,
    'repeat_steps': 8,
    'seed': 42,
    'prompts': ['Explain why gradient clipping changes an update.', 'Compare learning rate and parameter delta.'],
    'candidates': [
        {'name': 'reference', 'learning_rate': 1e-4, 'max_grad_norm': 1.0},
        {'name': 'high_lr_no_clip', 'learning_rate': 2e-3, 'max_grad_norm': None},
        {'name': 'high_lr_clipped', 'learning_rate': 2e-3, 'max_grad_norm': 1.0},
    ],
}
RESULTS_RELATIVE_DIR = 'benchmarks/results/train_update_dynamics'

```

#### 5.2 Execute and Save JSON

Each candidate is reloaded from the same immutable checkpoint. Warmup is excluded from the statistics; each measured update records the gradient norm, the actual clipping coefficient, and the increment of the parameter probe.

```python
from pathlib import Path
import gc
import json
import math
import statistics
import torch
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot, gradient_l2_norm, load_causal_lm, median_and_p95, move_batch, prepare_causal_lm_batch

REPO_ROOT = resolve_project_root()
RESULTS_DIR = REPO_ROOT / RESULTS_RELATIVE_DIR

if RUN_MODE == 'real_gpu':
    if PROFILE_ID != 'TRAIN-CUDA-MECHANISM':
        raise RuntimeError('本页只接受 TRAIN-CUDA-MECHANISM。')
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU；无 GPU 时保持 RUN_MODE=\'dry_run\'。')
    dtype_map = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}
    parameter_dtype = dtype_map[GPU_CONFIG['parameter_dtype']]
    device = torch.device('cuda')
    torch.manual_seed(GPU_CONFIG['seed'])
    torch.cuda.manual_seed_all(GPU_CONFIG['seed'])
    prepared = prepare_causal_lm_batch(MODEL_ID, MODEL_REVISION, GPU_CONFIG['prompts'], GPU_CONFIG['batch_size'], GPU_CONFIG['seq_len'], local_files_only=LOCAL_FILES_ONLY)
    resolved_commit = prepared.pop('resolved_model_commit')
    resolution_source = prepared.pop('revision_resolution_source')
    tokenizer_class = prepared.pop('tokenizer_class')
    batch = move_batch(prepared, device)

    def one_update(model, optimizer, max_grad_norm):
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        raw_norm = gradient_l2_norm(model.parameters())
        if max_grad_norm is None:
            clip_scale = 1.0
        else:
            clip_scale = min(1.0, max_grad_norm / raw_norm) if raw_norm else 1.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        finite = bool(torch.isfinite(loss).item()) and math.isfinite(raw_norm)
        optimizer.step()
        return float(loss.detach()), raw_norm, clip_scale, finite

    metrics = []
    for candidate in GPU_CONFIG['candidates']:
        model = load_causal_lm(MODEL_ID, resolved_commit, device, parameter_dtype=parameter_dtype, local_files_only=LOCAL_FILES_ONLY)
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=candidate['learning_rate'])
        probe_name, probe = next((name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad)
        for _ in range(GPU_CONFIG['warmup_steps']):
            one_update(model, optimizer, candidate['max_grad_norm'])
        step_ms, peak_mb, losses, grad_norms, clip_scales, deltas, finite_flags = [], [], [], [], [], [], []
        for _ in range(GPU_CONFIG['repeat_steps']):
            probe_before = probe.detach().float().reshape(-1)[:4096].cpu().clone()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            loss, grad_norm, clip_scale, finite = one_update(model, optimizer, candidate['max_grad_norm'])
            end.record()
            torch.cuda.synchronize(device)
            step_ms.append(start.elapsed_time(end))
            peak_mb.append(torch.cuda.max_memory_allocated(device) / 2**20)
            losses.append(loss)
            grad_norms.append(grad_norm)
            clip_scales.append(clip_scale)
            deltas.append(float(torch.linalg.vector_norm(probe.detach().float().reshape(-1)[:4096].cpu() - probe_before)))
            finite_flags.append(finite)
        median_ms, p95_ms = median_and_p95(step_ms)
        metrics.append({
            'name': candidate['name'], 'learning_rate': candidate['learning_rate'], 'max_grad_norm': candidate['max_grad_norm'],
            'loss_start': losses[0], 'loss_end': losses[-1], 'gradient_norm_median': statistics.median(grad_norms),
            'clip_scale_median': statistics.median(clip_scales), 'parameter_delta_norm_median': statistics.median(deltas),
            'finite_all': all(finite_flags), 'median_step_ms': median_ms, 'p95_step_ms': p95_ms, 'peak_allocated_mb': max(peak_mb),
            'probe_parameter': probe_name,
        })
        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()
    record = {
        'schema_version': 'training-update-dynamics/v1', 'semantic_id': SEMANTIC_ID, 'environment_profile': PROFILE_ID,
        'run_mode': RUN_MODE, 'run_label': RUN_LABEL, 'workload': {**GPU_CONFIG, 'model_id': MODEL_ID, 'requested_revision': MODEL_REVISION, 'resolved_commit': resolved_commit, 'revision_resolution_source': resolution_source, 'tokenizer_class': tokenizer_class},
        'hardware': cuda_hardware_snapshot(), 'metrics': metrics, 'evidence_level': 'local_mechanism_benchmark',
        'decision': 'observe_with_independent_evaluation',
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f'{SEMANTIC_ID.lower()}_{RUN_LABEL}.json'
    result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'result_path': str(result_path), 'candidates': [item['name'] for item in metrics]}, ensure_ascii=False, indent=2))
else:
    print('dry_run：已核对固定工作负载；改 RUN_MODE 后执行真实 GPU 对照。')

```

#### 5.3 Read the Results

Read the result file of the same `RUN_LABEL` without re-running training; first check finiteness and clipping triggers, then compare the parameter increment, peak memory, and time.

```python
if RUN_MODE == 'real_gpu':
    result_path = RESULTS_DIR / f'{SEMANTIC_ID.lower()}_{RUN_LABEL}.json'
    if not result_path.is_file():
        raise FileNotFoundError(f'未找到结果，请先运行 5.2：{result_path}')
    record = json.loads(result_path.read_text(encoding='utf-8'))
    for item in record['metrics']:
        print(f"{item['name']} | finite={item['finite_all']} | grad={item['gradient_norm_median']:.3e} | clip={item['clip_scale_median']:.3f} | delta={item['parameter_delta_norm_median']:.3e} | median={item['median_step_ms']:.2f} ms | peak={item['peak_allocated_mb']:.1f} MB")
    print(f"decision={record['decision']} | evidence={record['evidence_level']}")
else:
    print('dry_run：没有读取 GPU 结果。')

```

#### 5.4 Interpret the Evidence and Decision

First confirm that the three paths use the same model commit, inputs, update count, and dtype; then check `finite_all`. When a non-finite value appears, that candidate can only enter fault localization and cannot be compared with the other paths. If the high-learning-rate path clips frequently, explain the difference between the raw gradient and the actual parameter displacement; if the parameter increment is near zero, look back at the learning rate, frozen parameters, or optimizer state.

The `decision` of this page is fixed to `observe_with_independent_evaluation`: a stable local update only means that the update under this set of conditions can continue to be observed; it does not mean the model is better on independent tasks. After bringing the candidate into Part 02 · 62 or a later continual pretraining project, you must still compare the validation set, the retention set, and recoverability.
## Related Reading

- [Part 02 · 12 Optimizer Updates and Learning Rate Scheduling](./12_Optimizer_Updates_and_Learning_Rate_Scheduling.md)
- [Part 02 · TRAIN-MIXED-PRECISION-BACKWARD Mixed Precision Backward](./TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.md)
- [PyTorch `clip_grad_norm_` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
- [Post-Training Optimization topic: Training Control](../topic_discussion/post_training_optimization/03_training_control.md)