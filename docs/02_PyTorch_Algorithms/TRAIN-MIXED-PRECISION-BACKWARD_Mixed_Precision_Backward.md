# TRAIN-MIXED-PRECISION-BACKWARD. Mixed Precision Backward | 混合精度反向传播与梯度安全

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `mixed precision`, `backpropagation`, `gradient safety` | **Audience:** learners of training mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

A low-precision forward pass forms a complete mixed-precision training path only when the gradients can be safely restored and enter one effective update. Following loss scale, backward propagation, unscale, finite-value checks, gradient clipping, and the optimizer step, this section explains why an update must be skipped when FP16 overflows, and why BF16 and FP16 have different update responsibilities.

The learning focus is to distinguish the order of low-precision computation, gradient scaling, finite-value checks, and effective updates, and to judge candidate paths with evidence on numerical safety, capacity, and time.
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default and runs [the Step 4 problems and tests](#mechanism-practice).
- **Framework check:** Uses [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart); after completing Step 4, run the [framework conformance check](#framework-check).
- **GPU measurement:** Uses `TRAIN-CUDA-MECHANISM`; configure and run it as described in [Step 5](#gpu-experiment).

---
## Prerequisite Reading

- [Part 01 · 01: Data Formats and Mixed Precision](../01_Hardware_Math_and_Systems/01_Data_Types_and_Precision.md): Understand the dynamic range of FP16, BF16, and FP32.
- [Part 02 · 11 Gradient Accumulation](./11_Gradient_Accumulation.md): Understand micro-batches and the effective-update boundary.
- [Part 02 · 09 Activation and Loss Backward](./09_Activation_and_Loss_Backward.md): Understand how the loss forms parameter gradients.
## Step 1: How a low-precision forward pass safely reaches a parameter update

`autocast` chooses a low-precision or FP32 path according to operator characteristics; loss scaling amplifies the backward signal and reduces the probability that small FP16 gradients underflow. Let the original loss be $L$, the scaling factor be $s>0$, and the parameters be $\theta$; then the scaled backward first yields

$$
L'=sL,\qquad g'=\nabla_\theta L'=s\nabla_\theta L,
\qquad g=\frac{g'}{s}.
$$

Here $g'$ is the scaled gradient in the parameter buffer, and only $g$ is the true-scale gradient used for the finite-value check, clipping, and update. A scaled gradient cannot be used directly for clipping or parameter updates.

| Stage | Main object | Constraint that must hold |
|:---|:---|:---|
| Autocast forward | activation and operator output | Sensitive operators may still keep higher precision |
| Scale loss / backward | scaled gradients | All micro-batches use a consistent effective scale |
| Unscale / finite check | true gradients | Completed before clipping and update |
| Step or skip | parameters, optimizer state | No update when any key gradient is non-finite |
| Scale update | next-round scaling factor | Lower on overflow, and may rise gradually after stable operation |

![The gradient safety chain in mixed-precision training](../public/02_PyTorch_Algorithms/train_mixed_precision_flow.svg)
## Step 2: Which computation and state FP16, BF16, and FP32 each carry

FP16 has a narrower exponent range, so smaller gradients easily underflow and larger intermediate values easily overflow; it is therefore usually paired with dynamic loss scaling. BF16 has lower mantissa precision but an exponent range close to FP32, and common paths usually do not need `GradScaler`; it can still produce NaN/Inf, so finite-value checks and gradient-norm monitoring remain meaningful. Whether the optimizer master state stays in FP32 is decided by the training stack and the optimizer implementation.

| dtype path | Main benefit | Main risk | Common protection |
|:---|:---|:---|:---|
| FP16 | Tensor Cores and fewer activation bytes | underflow and overflow | dynamic loss scaling, finite-value checks |
| BF16 | exponent range close to FP32 and low-precision throughput | lower mantissa precision | finite-value and convergence monitoring, usually without scaling |
| FP32 | numerical-range and precision baseline | higher computation and state cost | used as the baseline for sensitive operators or master state |
## Step 3: At which update boundary to restore the gradient scale and decide whether to write back parameters

When one effective update consists of $K$ micro-batches, and the weight of the $i$-th micro-batch in the complete effective batch is $w_i$, the scaled gradients first accumulate as $g'_{acc}=s\sum_{i=1}^{K}w_i g_i$ and are restored uniformly at the update boundary:

$$
g_{acc}=\frac{g'_{acc}}{s}=\sum_{i=1}^{K}w_i g_i,
\qquad \sum_{i=1}^{K}w_i=1.
$$

Therefore every micro-batch performs a scaled backward, and gradients keep accumulating on the parameters; only at the end of the $K$-th micro-batch are they unscaled uniformly, checked for finite values, clipped, and passed to `optimizer.step()` or skipped. Unscaling or stepping on every micro-batch would break the gradient scale and the effective-batch semantics.

| Operation | Every micro-batch | Effective-update boundary |
|:---|:---:|:---:|
| autocast forward | yes | yes |
| scaled backward | yes | yes |
| unscale / finite check | no | yes |
| gradient clipping | no | yes |
| optimizer step / skip | no | yes |
| scaler update / zero grad | no | yes |

![Scaling and the update boundary in gradient accumulation](../public/02_PyTorch_Algorithms/train_mixed_precision_accumulation.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement gradient unscale, finite-value checks, and the update plan

The problem area does not simulate the complete `GradScaler`; it keeps the three mechanisms that decide whether an update is safe: restoring the true gradients, computing the global norm, and generating an update plan from finite values and the clipping threshold. The tests cover the normal update, clipping, and overflow-skip paths.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1 · `unscale_gradients` | Restore the true gradients | scale must be positive; do not modify the input in place | values and empty list |
| TODO 2 · `global_grad_norm` | Aggregate the gradient norm across parameters | Accumulate the sum of squares in FP32 first | multi-tensor norm |
| TODO 3 · `plan_mixed_precision_update` | finite check, clipping, and the step / skip decision | Non-finite gradients must be skipped | clipping coefficient and next scale |

```python
import torch
```


```python
def unscale_gradients(scaled_gradients, scale):
    """Return a copy of the gradients restored to the true scale; None means the parameter has no gradient this round."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    # ==========================================
    # TODO 1: Restore the true gradient scale
    # Purpose: preserve None and return a new tensor divided by scale for each valid gradient.
    # gradients = ???  # gradient list as long as scaled_gradients
    # ==========================================
    raise NotImplementedError("TODO 1：请生成 gradients")
    return gradients


def global_grad_norm(gradients):
    """Compute the global L2 norm of all valid gradients using an FP32 sum of squares."""
    squared_sum = torch.zeros((), dtype=torch.float32)
    for gradient in gradients:
        if gradient is not None:
            # ==========================================
            # TODO 2: Accumulate the sum of squares of the true gradients
            # Purpose: convert to FP32 first, then add the squares of all elements of the current tensor to the total.
            # squared_sum = ???  # updated cross-parameter sum of squares
            # ==========================================
            raise NotImplementedError("TODO 2：请更新 squared_sum")
    return squared_sum.sqrt()


def plan_mixed_precision_update(scaled_gradients, scale, max_norm, backoff_factor=0.5):
    """Generate one update plan and return the gradients, norm, clipping coefficient, step decision, and next scale."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    gradients = unscale_gradients(scaled_gradients, scale)
    # ==========================================
    # TODO 3: Check whether all true gradients are finite
    # Purpose: skip the update when any gradient contains NaN/Inf, so that clipping does not mask overflow.
    # finite = ???  # global finite-value check ignoring None
    # ==========================================
    raise NotImplementedError("TODO 3：请计算 finite")
    if not finite:
        return {
            'gradients': gradients, 'grad_norm': torch.tensor(float('inf')),
            'clip_coefficient': 0.0, 'should_step': False,
            'next_scale': scale * backoff_factor, 'reason': 'non_finite_gradient',
        }
    grad_norm = global_grad_norm(gradients)
    coefficient = min(1.0, max_norm / (float(grad_norm) + 1e-12))
    clipped = [None if gradient is None else gradient * coefficient for gradient in gradients]
    return {
        'gradients': clipped, 'grad_norm': grad_norm,
        'clip_coefficient': coefficient, 'should_step': True,
        'next_scale': scale, 'reason': 'finite_gradient',
    }
```

## Tests

The tests separately verify scale restoration with an unchanged input, the global norm across parameters, clipping of finite gradients, and the safe skip triggered by Inf.
## Tests

```python
# Mechanism tests: unscale, global norm, clipping, and overflow skip.
def test_unscale_without_mutation():
    """Verify that unscaling restores the true gradients without modifying the input tensors."""
    source = torch.tensor([6.0, 8.0])
    gradients = unscale_gradients([source, None], scale=2.0)
    assert torch.allclose(gradients[0], torch.tensor([3.0, 4.0]))
    assert gradients[1] is None
    assert torch.allclose(source, torch.tensor([6.0, 8.0]))


def test_global_norm_across_parameters():
    """Verify the global gradient norm across parameter tensors."""
    norm = global_grad_norm([torch.tensor([3.0, 4.0]), torch.tensor([12.0])])
    assert torch.isclose(norm, torch.tensor(13.0))


def test_finite_update_and_clipping():
    """Verify that finite gradients are unscaled and clipped in the correct order and allow an update."""
    plan = plan_mixed_precision_update([torch.tensor([6.0, 8.0])], scale=2.0, max_norm=2.5)
    assert plan['should_step'] is True
    assert torch.isclose(plan['grad_norm'], torch.tensor(5.0))
    assert abs(plan['clip_coefficient'] - 0.5) < 1e-6
    assert torch.allclose(plan['gradients'][0], torch.tensor([1.5, 2.0]))


def test_overflow_skips_update():
    """Verify that non-finite gradients trigger a skip and lower the next-round scale."""
    plan = plan_mixed_precision_update([torch.tensor([float('inf')])], scale=1024.0, max_norm=1.0)
    assert plan['should_step'] is False
    assert plan['next_scale'] == 512.0
    assert plan['reason'] == 'non_finite_gradient'


test_unscale_without_mutation()
test_global_norm_across_parameters()
test_finite_update_and_clipping()
test_overflow_skips_update()
print("All mixed-precision backward tests passed.")
```

---

## Reference Code and Analysis
## Reference Code and Analysis

```python
def unscale_gradients(scaled_gradients, scale):
    """Return a copy of the gradients restored to the true scale."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    return [None if gradient is None else gradient / scale for gradient in scaled_gradients]


def global_grad_norm(gradients):
    """Compute the global L2 norm of all valid gradients in FP32."""
    squared_sum = torch.zeros((), dtype=torch.float32)
    for gradient in gradients:
        if gradient is not None:
            squared_sum = squared_sum + gradient.float().square().sum()
    return squared_sum.sqrt()


def plan_mixed_precision_update(scaled_gradients, scale, max_norm, backoff_factor=0.5):
    """Complete the finite check and clipping, and generate a step-or-skip plan."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    gradients = unscale_gradients(scaled_gradients, scale)
    finite = all(gradient is None or bool(torch.isfinite(gradient).all()) for gradient in gradients)
    if not finite:
        return {
            'gradients': gradients, 'grad_norm': torch.tensor(float('inf')),
            'clip_coefficient': 0.0, 'should_step': False,
            'next_scale': scale * backoff_factor, 'reason': 'non_finite_gradient',
        }
    grad_norm = global_grad_norm(gradients)
    coefficient = min(1.0, max_norm / (float(grad_norm) + 1e-12))
    clipped = [None if gradient is None else gradient * coefficient for gradient in gradients]
    return {
        'gradients': clipped, 'grad_norm': grad_norm,
        'clip_coefficient': coefficient, 'should_step': True,
        'next_scale': scale, 'reason': 'finite_gradient',
    }
```

### Analysis

**TODO 1: Restore the true gradient scale**

- However many times the loss is amplified, the backward gradient is amplified by the same factor, so it must be divided by the same `scale` before the update.
- The implementation keeps `None` gradients and returns new tensors; the corresponding test checks both the numerical restoration and the fact that the input is not modified in place.

**TODO 2: Aggregate the global gradient norm**

- Gradient clipping acts on the overall vector formed by all parameter gradients; the norm of each tensor cannot be computed separately and clipped independently.
- The implementation sums the squares of all gradients in FP32 and then takes the square root; the test uses multiple tensors to verify cross-tensor aggregation.

**TODO 3: Decide whether the current update is valid**

- The finite-value check must precede gradient clipping, because a non-finite gradient cannot be restored to a reliable value by multiplying a scaling coefficient.
- The implementation requires all effective gradients to be finite; the tests separately verify the gate behavior for a normal update and for skipping on overflow.
<a id="framework-check"></a>

## Framework conformance check (optional)

The following uses the CPU path of PyTorch `GradScaler` to check the unscale and the non-finite-gradient skip; real low-precision throughput and memory are still measured in Step 5.

| Check target | Implementation in this section | Mature framework entry point | Pass condition |
| --- | --- | --- | --- |
| True-scale gradients | `unscale_gradients` | `GradScaler.unscale_` | Restored gradients match under the same scale |
| Non-finite gradient handling | `plan_mixed_precision_update` | `GradScaler.step` / `update` | Both paths skip the parameter update and lower the scale by the same ratio |

```python
from importlib.metadata import version


def check_amp_framework_conformance():
    """Check whether the local unscale and the overflow skip match PyTorch GradScaler semantics."""
    parameter = torch.nn.Parameter(torch.tensor([2.0, -1.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scaler = torch.amp.GradScaler('cpu', init_scale=8.0, backoff_factor=0.5)
    loss = parameter.square().sum()
    scaler.scale(loss).backward()
    scaled_gradient = parameter.grad.detach().clone()
    local_gradient = unscale_gradients([scaled_gradient], scaler.get_scale())[0]
    scaler.unscale_(optimizer)
    framework_gradient = parameter.grad.detach().clone()

    overflow_parameter = torch.nn.Parameter(torch.tensor([1.0]))
    overflow_optimizer = torch.optim.SGD([overflow_parameter], lr=0.1)
    overflow_scaler = torch.amp.GradScaler('cpu', init_scale=8.0, backoff_factor=0.5)
    overflow_scaler.scale(overflow_parameter.square().sum()).backward()
    overflow_parameter.grad.fill_(float('inf'))
    before = overflow_parameter.detach().clone()
    local_plan = plan_mixed_precision_update(
        [overflow_parameter.grad.detach().clone()], overflow_scaler.get_scale(), max_norm=1.0
    )
    overflow_scaler.step(overflow_optimizer)
    overflow_scaler.update()
    checks = {
        'unscaled_gradient_match': bool(torch.allclose(local_gradient, framework_gradient)),
        'local_overflow_skips': local_plan['should_step'] is False,
        'framework_overflow_skips': bool(torch.equal(before, overflow_parameter.detach())),
        'scale_backoff_match': overflow_scaler.get_scale() == local_plan['next_scale'],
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


framework_check = check_amp_framework_conformance()
framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — AMP update semantics and resource evidence

The CPU problems confirm the order of gradient restoration, the global norm, and the update gate; the GPU experiment further checks the real dtype path, overflow handling, time, and peak memory of PyTorch AMP.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether a mixed-precision backward can form a safe and worthwhile update path | the numerical relationships of unscale, the global norm, and the finite-value gate | whether AMP hits the target dtype, whether an update is skipped on overflow, and the time and memory under the current workload; the results can enter a training-strategy re-measurement |

#### 5.1 Environment and fixed workload

This experiment uses `TRAIN-CUDA-MECHANISM`. On the first run, first complete the [topic Quickstart](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cuda-mechanism-quickstart); with an existing environment, pass the same-name Profile preflight first. This page downloads a fixed Qwen2.5-0.5B checkpoint and constructs training batches from fixed text; it does not download an external dataset.

| Configuration layer | Fixed convention in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | a single CUDA GPU; `TRAIN-CUDA-MECHANISM` | Stop the experiment when the Profile preflight does not return `status=ok` |
| Resource tier | the default matrix recommends at least 8 GiB; on an RTX 5070 Ti the measured `max_memory_allocated` is 4.84 GB for FP32 and 4.32 GB for AMP | If memory is insufficient, first reduce the sequence length to 64; both FP32 and AMP must succeed, and the allocator peak cannot be taken directly as the minimum memory requirement |
| Workload | `Qwen/Qwen2.5-0.5B`; batch 1; sequence length 128 | After changing the model, commit, length, or repeat count, use a new run label |
| Paired variables | FP32 → FP16/BF16 autocast; FP16 uses `GradScaler` | Share initialization, input, optimizer, and random seed; change only the precision path |
| Measurement method | on the normal path record step median/P95, peak memory, and gradient norm; on the overflow path check the parameters and scale | Overflow cases are not included in the performance mean |
| Result asset | `benchmarks/results/train_mixed_precision_backward/train-amp-backward_<run_label>.json` | Formal re-measurements use a unique label and keep the old results |

```python
RUN_MODE = 'dry_run'  # Defaults to dry_run: check the configuration only; change to real_gpu to run the real GPU matrix.
RUN_LABEL = 'default'  # Defaults to default; for a formal re-measurement use a unique label to avoid overwriting old results.
PROFILE_ID = 'TRAIN-CUDA-MECHANISM'  # Default environment Profile; this section does not support mixing it with other topic environments.
SEMANTIC_ID = 'TRAIN-AMP-BACKWARD'  # Default stable mechanism ID; result aggregation and cross-page references both use this value.
MODEL_ID = 'Qwen/Qwen2.5-0.5B'  # Default real model; the four sections share the same checkpoint.
MODEL_REVISION = 'main'  # Defaults to requesting the main branch; 5.2 resolves and records an immutable commit.
LOCAL_FILES_ONLY = False  # Download is allowed on the first run by default; after caching, set to True for offline re-measurement.
GPU_CONFIG = {
    'candidate_dtype': 'float16',  # Default float16; can be changed to bfloat16, which does not enable GradScaler.
    'batch_size': 1,               # Default 1; mechanism baseline for a 12 GiB single GPU.
    'seq_len': 128,                # Default 128 tokens; increasing it raises activation memory.
    'repeats': 20,                 # Default 20; used for a stable comparison of median and P95.
    'warmup': 1,                   # Default 1; number of CUDA and kernel warmup iterations.
    'learning_rate': 1e-4,         # Default 1e-4; shared by FP32 and AMP so that parameter changes remain observable.
    'initial_scale': 65536.0,      # Default 65536; FP16 starts from this scale and backs off dynamically.
    'max_scale_backoff_steps': 12, # Default 12; only overflow backoff is allowed, and failed steps are not counted in performance.
    'seed': 2026,                  # Default 2026; fixes the model initialization, input, and target.
    'prompts': ['Explain mixed precision training.'],  # Fixed text constructs the same causal language model batch.
}
RESULTS_RELATIVE_DIR = 'benchmarks/results/train_mixed_precision_backward'  # Default result directory; formal results are saved per RUN_LABEL.

```

#### 5.2 Execute and save JSON

Execute the FP32, AMP, and overflow comparisons with the same initialization and input; the normal candidate compares time and memory, while the overflow case only verifies the update gate and does not participate in the performance mean.

```python
from pathlib import Path
import gc
import json
import torch
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import (
    cuda_hardware_snapshot, load_causal_lm, median_and_p95, move_batch, prepare_causal_lm_batch,
)

REPO_ROOT = resolve_project_root()
RESULTS_DIR = REPO_ROOT / RESULTS_RELATIVE_DIR

if RUN_MODE == 'real_gpu':
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU；无 GPU 时保持 RUN_MODE="dry_run"。')
    device = torch.device('cuda')
    dtype_map = {'float16': torch.float16, 'bfloat16': torch.bfloat16}
    candidate_dtype = dtype_map[GPU_CONFIG['candidate_dtype']]
    if candidate_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError('当前 GPU 不支持 BF16；请保持 candidate_dtype=float16。')
    prepared = prepare_causal_lm_batch(
        MODEL_ID, MODEL_REVISION, GPU_CONFIG['prompts'], GPU_CONFIG['batch_size'], GPU_CONFIG['seq_len'],
        local_files_only=LOCAL_FILES_ONLY,
    )
    resolved_commit = prepared.pop('resolved_model_commit')
    resolution_source = prepared.pop('revision_resolution_source')
    tokenizer_class = prepared.pop('tokenizer_class')

    def run_amp_path(label, amp_dtype=None, inject_overflow=False):
        torch.manual_seed(GPU_CONFIG['seed'])
        model = load_causal_lm(MODEL_ID, resolved_commit, device, local_files_only=LOCAL_FILES_ONLY)
        model.train()
        batch = move_batch(prepared, device)
        optimizer = torch.optim.SGD(model.parameters(), lr=GPU_CONFIG['learning_rate'])
        use_amp = amp_dtype is not None
        use_scaler = amp_dtype == torch.float16
        scaler = torch.amp.GradScaler(
            'cuda',
            enabled=use_scaler,
            init_scale=GPU_CONFIG['initial_scale'],
            growth_interval=1000,
        )
        probe_name, probe_parameter = next(
            (name, parameter)
            for name, parameter in model.named_parameters()
            if name.endswith('self_attn.q_proj.weight') and parameter.requires_grad
        )
        times, measured_updates = [], []
        successful_steps = 0
        backoff_steps = 0
        attempted_steps = 0
        last_grad_norm = None
        last_grad_is_finite = False
        last_parameter_delta = 0.0
        initial_scale = float(scaler.get_scale())
        scale_before = initial_scale
        scale_after = initial_scale
        torch.cuda.reset_peak_memory_stats(device)
        required_successes = GPU_CONFIG['warmup'] + GPU_CONFIG['repeats']
        max_attempts = 1 if inject_overflow else required_successes + GPU_CONFIG['max_scale_backoff_steps']
        for _ in range(max_attempts):
            attempted_steps += 1
            optimizer.zero_grad(set_to_none=True)
            before = probe_parameter.detach().clone()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                loss = model(**batch).loss
                if inject_overflow:
                    loss = loss * torch.tensor(float('inf'), device=device)
            scale_before = float(scaler.get_scale())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            last_grad_is_finite = bool(torch.isfinite(grad_norm_tensor).item())
            last_grad_norm = float(grad_norm_tensor) if last_grad_is_finite else None
            scaler.step(optimizer)
            scaler.update()
            scale_after = float(scaler.get_scale())
            end.record()
            torch.cuda.synchronize()
            elapsed_ms = start.elapsed_time(end)
            last_parameter_delta = float((probe_parameter.detach() - before).abs().max())
            update_applied = last_parameter_delta > 0.0

            if inject_overflow:
                measured_updates.append(update_applied)
                break
            if not last_grad_is_finite or not update_applied:
                backoff_steps += 1
                continue

            successful_steps += 1
            if successful_steps > GPU_CONFIG['warmup']:
                times.append(elapsed_ms)
                measured_updates.append(update_applied)
            if len(times) == GPU_CONFIG['repeats']:
                break

        completed = inject_overflow or len(times) == GPU_CONFIG['repeats']
        median_ms, p95_ms = median_and_p95(times) if times else (None, None)
        result = {
            'label': label,
            'dtype': str(amp_dtype or torch.float32),
            'status': 'measured' if completed else 'failed_to_stabilize',
            'step_median_ms': median_ms,
            'step_p95_ms': p95_ms,
            'peak_allocated_mb': torch.cuda.max_memory_allocated(device) / 2**20,
            'grad_norm': last_grad_norm,
            'grad_is_finite': last_grad_is_finite,
            'probe_parameter': probe_name,
            'parameter_delta_max': last_parameter_delta,
            'scale_initial': initial_scale,
            'scale_before': scale_before,
            'scale_after': scale_after,
            'scale_backoff_steps': backoff_steps,
            'attempted_steps': attempted_steps,
            'successful_steps': successful_steps,
            'step_applied': bool(measured_updates) and all(measured_updates),
        }
        del optimizer, model, batch
        gc.collect()
        torch.cuda.empty_cache()
        return result

    baseline = run_amp_path('fp32')
    candidate = run_amp_path('amp', candidate_dtype)
    overflow = run_amp_path('overflow', torch.float16, inject_overflow=True)
    safe_update = (
        baseline['status'] == 'measured'
        and candidate['status'] == 'measured'
        and baseline['grad_is_finite']
        and candidate['grad_is_finite']
        and baseline['step_applied']
        and candidate['step_applied']
        and not overflow['step_applied']
        and overflow['scale_after'] < overflow['scale_before']
    )
    failure = None if safe_update else {
        'type': 'training_update_gate_failed',
        'message': 'FP32/AMP 正常路径未完成有限梯度更新，或溢出路径未正确跳过更新。',
    }
    record = {'schema_version': 'training-mechanism-gpu/v3', 'semantic_id': SEMANTIC_ID, 'profile_id': PROFILE_ID, 'run_label': RUN_LABEL, 'model': {'id': MODEL_ID, 'requested_revision': MODEL_REVISION, 'resolved_commit': resolved_commit, 'resolution_source': resolution_source, 'tokenizer_class': tokenizer_class}, 'workload': GPU_CONFIG, 'hardware': cuda_hardware_snapshot(), 'metrics': {'baseline': baseline, 'candidate': candidate, 'overflow': overflow}, 'failure': failure, 'evidence_level': 'real_model_mechanism_benchmark', 'decision': 'accept' if safe_update else 'reject'}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_PATH = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    RESULT_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'结果已保存：{RESULT_PATH}')
else:
    print('GPU 实验默认关闭；完成 Profile 预检后设置 RUN_MODE="real_gpu"。')

```

#### 5.3 Read the results

Read the results for the same `RUN_LABEL`, first verify that no parameter update occurs on overflow and that the scale backs off, then compare the time and peak memory of normal AMP against FP32.

```python
if RUN_MODE == 'real_gpu':
    result_path = RESULTS_DIR / f'{SEMANTIC_ID.lower()}_{RUN_LABEL}.json'
    if not Path(result_path).exists():
        raise FileNotFoundError(f'未找到当前 RUN_LABEL 的结果；请先成功运行 5.2：{result_path}')
    record = json.loads(Path(result_path).read_text(encoding='utf-8'))
    base, candidate, overflow = (record['metrics'][name] for name in ('baseline', 'candidate', 'overflow'))
    def format_latency(value):
        return '未完成' if value is None else f'{value:.2f} ms'
    print(f"FP32: median={format_latency(base['step_median_ms'])}, p95={format_latency(base['step_p95_ms'])}, {base['peak_allocated_mb']:.1f} MB, update={base['step_applied']}")
    print(f"AMP:  median={format_latency(candidate['step_median_ms'])}, p95={format_latency(candidate['step_p95_ms'])}, {candidate['peak_allocated_mb']:.1f} MB, update={candidate['step_applied']}, backoff={candidate['scale_backoff_steps']}")
    print(f"overflow: step={overflow['step_applied']}, scale={overflow['scale_before']}→{overflow['scale_after']}")
    print(f"probe={candidate['probe_parameter']} | delta={candidate['parameter_delta_max']:.3e}")
    print(f"decision={record['decision']} | evidence={record['evidence_level']}")
else:
    print('dry_run：没有读取 GPU 结果。')

```

#### 5.4 Interpret the evidence and make a decision

First confirm that both FP32 and AMP complete a finite-gradient update, then check whether the injected overflow triggers a skip and a scale backoff. Only after the update gate passes are time and peak memory comparable.

`default14` on the RTX 5070 Ti shows that FP16 AMP reduces the allocator peak by about 10.7% across 20 effective re-measurements, while the median is essentially on par with FP32; this section therefore accepts it as a memory candidate and does not interpret the result as a stable speedup.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and convention | `failure`, `profile_id`, `workload` | `default14`; Qwen2.5-0.5B; sequence 128; 20 re-measurements | Compare only after fixing the commit, input, and candidate |
| Mechanism and path | `dtype`, `scale_backoff_steps`, `scale_before/after` | FP16 backs off 6 times, stable after 65536 → 1024 | Backoff steps are not included in the performance statistics |
| Correctness | `grad_is_finite`, `step_applied`, `parameter_delta_max` | FP32/AMP both finite and updated; the injected overflow skips | Update gate and scale backoff pass |
| Resources and performance | `step_median_ms`, `step_p95_ms`, `peak_allocated_mb` | median 96.50 → 94.21 ms; memory 4841 → 4322 MB | Memory drops by about 10.7%; time is essentially unchanged, so no stable speedup is claimed |
| Evidence and decision | `evidence_level`, `decision` | `real_model_mechanism_benchmark`; `accept` | Accepted as a memory candidate; proceed to the training project re-measurement |

## Related Reading

- [PyTorch Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html)
- [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)
- [Mixed Precision Training](https://arxiv.org/abs/1710.03740)