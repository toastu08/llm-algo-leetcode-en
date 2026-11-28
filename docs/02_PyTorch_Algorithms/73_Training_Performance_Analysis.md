# 73. Training Performance Analysis | 训练性能分析

**Difficulty:** Hard | **Environment:** Code and template validation can be completed on CPU; real run data can be added when a GPU is available | **Tags:** `memory optimization`, `training profiling`, `performance analysis` | **Audience:** project decision-making practitioners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/73_Training_Performance_Analysis.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The earlier training and memory content described how parameters, gradients, activations, and optimizer state affect training cost. Starting from one complete training step, this section shows how to organize these memory objects with timing, throughput, and related information into a training cost record, and then determine where the main cost comes from.

After completing it, you should be able to read a training cost report, distinguish the static memory ledger from runtime observations, and propose the next analysis direction.

**Keywords:** `training`, `profiling`, `memory`, `step time`

---

## Prerequisite Reading

**Introduction:** First review how the training loop and the optimizer together complete one parameter update, then move on to recording the time, throughput, and memory cost of one training step in this section.
- [13 SFT Training Loop](./13_SFT_Training_Loop.md)
- [Part 00 · 11 Optimizers and Loss](../00_Prerequisites/11_PyTorch_Optimizers_and_Loss.md)
- [Part 01 · 13 Profiling and Bottleneck Analysis](../01_Hardware_Math_and_Systems/13_Profiling_and_Bottleneck_Analysis.md)

---
### Step 1: Build baseline evidence from a fixed training task

Training performance analysis starts from a fixed model, data batch, and update configuration, while establishing both a memory-object ledger and a complete-training-step baseline. The ledger explains which objects make up capacity; the timing and throughput records describe the runtime phenomena; the stage trace is used to locate where the waiting happens. Together, the three form baseline evidence that can be handed to candidate experiments.

| Input asset | Analysis action | Evidence output | Later use |
|:---|:---|:---|:---|
| Fixed training task | Check the model, data, precision, batch, sequence length, and update configuration | A reproducible workload identity | Ensure the candidate and baseline can be paired |
| Memory objects | Count parameters, gradients, optimizer state, activations, and temporary workspace | Object ledger and lifecycle | Explain where peak capacity comes from |
| Complete training step | Measure input preparation, forward pass, backward pass, and parameter update | Step time, throughput, loss, and peak memory | Establish the performance baseline |
| Stage activity | Record stage times and necessary traces | Main waiting stage and candidate bottleneck hypotheses | Specify the next single-variable experiment |

![Training memory objects, influencing factors, and ledger fields](../public/02_PyTorch_Algorithms/73_memory_ledger_map.svg)

### Step 2: Define the training step and measurement boundary

A training step can be understood as "preparing one batch and completing one parameter update". To compare the cost of two training runs, both measurements must start at the same position and end at the same position. The table below explains what happens in each stage and whether it is counted in one complete training step.

| Training stage | What happens in this step | Counted in a complete step | Main observation |
|:---|:---|:---:|:---|
| Input preparation | Prepare the batch and place the data on the compute device | Yes | Input preparation and transfer time |
| Gradient clearing | Clear gradients left over from the previous round | Yes | Cost of maintaining gradient state |
| Forward pass and loss computation | Compute the model output and loss from the batch | Yes | Activation size and forward time |
| Gradient computation | Obtain the gradient of each parameter from the loss | Yes | Gradients, recomputation, and backward time |
| Parameter update | Use the gradients to update parameters and training state | Yes | Update time and optimizer state |


![73 training step measurement boundary](../public/02_PyTorch_Algorithms/73_training_step_boundary.svg)
### Step 3: Turn measurement results into verifiable bottleneck hypotheses

A baseline report cannot give only one training-step time. First check whether the run succeeded and whether repeated measurements are stable, then connect the time hotspots, capacity peaks, and object ledger to form a hypothesis that a single-variable candidate experiment can falsify. When the evidence is insufficient, keep the state as pending further measurement; do not directly specify an optimization plan based on a single hotspot.

| Observation | Supporting evidence | Verifiable hypothesis | Action handed to the next stage |
|:---|:---|:---|:---|
| The backward pass takes the most time | Stage trace, operator activity, and precision path | Backward computation or saved tensors are on the critical path | Compare checkpoint, precision, or operator candidates |
| The peak is close to the capacity limit | Peak moment, object ledger, and allocation timeline | Activations or training state cause capacity pressure | Compare recomputation, offload, or state-compression candidates |
| The device is idle and input waiting is obvious | Input preparation time and host-to-device transfer activity | The input pipeline limits the training step | Compare input candidates after fixing the model |
| Repeated runs fluctuate too much | Multiple training-step samples and failure records | The current evidence is insufficient to determine the bottleneck | First fix the measurement conditions and measure again |
### Step 4: Form the training baseline and bottleneck hypothesis

Timing and the training-state ledger are given tools. Complete 3 project-level tasks: first verify whether the baseline report can be used for attribution, then combine repeated measurements, stage times, and the object ledger into evidence, and finally propose a bottleneck hypothesis that the next single-variable experiment can test. The CPU example verifies the evidence flow and does not produce GPU peak conclusions; real metrics are collected in Step 5.

| Task and purpose | Known conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Verify the baseline contract | Fixed task identity, run status, and repeated samples | Stop attribution when identity is missing, the run failed, or samples are insufficient | Both complete and missing reports have assertions |
| TODO 2: Build baseline evidence | Repeated samples, stage times, capacity, and object ledger | Output fluctuation, dominant stage, and capacity pressure | Time hotspots and capacity hotspots are each visible |
| TODO 3: Propose a bottleneck hypothesis | Baseline evidence and decision thresholds | Output the hypothesis, the basis, and the next single-variable experiment | Unstable evidence first requires re-measurement |

```python
import math
import statistics
import time
import torch

```


```python
# Complete the training performance statistics and basic memory ledger functions
# Goal: complete measure -> compare -> decide, and count the actual bytes of training-state tensors

def measure_train_step(train_step_fn, warmup=2, iters=8, batch_size=1):
    """Measure a CPU training step; do not read or simulate GPU peak memory.

    The input is the training function and the measurement configuration; return
    step_time_ms, samples_per_s, and peak_mem_mb. peak_mem_mb is fixed at 0.0;
    the real GPU peak is measured separately in Step 5.
    """
    if warmup < 0 or iters <= 0 or batch_size <= 0:
        raise ValueError('warmup / iters / batch_size 配置不合法')
    for _ in range(warmup):
        train_step_fn()

    start = time.perf_counter()
    for _ in range(iters):
        train_step_fn()
    end = time.perf_counter()
    elapsed = (end - start) / iters

    peak_mem_mb = 0.0

    return {
        'step_time_ms': round(elapsed * 1000, 2),
        'samples_per_s': round(batch_size * iters / (end - start), 3),
        'peak_mem_mb': round(peak_mem_mb, 2),
    }

def summarize_training_result(base_metrics, tuned_metrics):
    """Compute the time, memory, and throughput deltas of baseline / tuned in a consistent direction."""
    time_delta = base_metrics['step_time_ms'] - tuned_metrics['step_time_ms']
    mem_delta = base_metrics['peak_mem_mb'] - tuned_metrics['peak_mem_mb']
    throughput_delta = tuned_metrics['samples_per_s'] - base_metrics['samples_per_s']
    return {
        'step_time_delta_ms': round(time_delta, 2),
        'peak_mem_delta_mb': round(mem_delta, 2),
        'time_improved': time_delta > 0,
        'memory_improved': mem_delta > 0,
        'throughput_delta': round(throughput_delta, 2),
        'throughput_improved': throughput_delta > 0,
    }

def recommend_training_decision(summary, min_time_delta_ms=10.0, min_memory_delta_mb=512.0):
    """Given implementation: output the training project conclusion from the speed and memory gains."""
    strong_time_gain = summary['step_time_delta_ms'] >= min_time_delta_ms
    strong_memory_gain = summary['peak_mem_delta_mb'] >= min_memory_delta_mb
    if strong_time_gain and strong_memory_gain:
        return {'decision': 'accept', 'reason': '训练速度和显存收益都达标。'}
    if summary['time_improved'] or summary['memory_improved']:
        return {'decision': 'tune', 'reason': '至少有一项收益，但仍需继续验证。'}
    return {'decision': 'reject', 'reason': '速度和显存都没有形成有效收益。'}

def summarize_training_memory_ledger(model, optimizer):
    """Count the actual tensor bytes of parameters, gradients, and optimizer state.

    activations, temporary workspace, and CUDA allocator reserved are not computed
    in this function.
    """
    # Given implementation: count the actual bytes of parameters, gradients, and optimizer state.
    def tensor_bytes(tensor):
        return tensor.numel() * tensor.element_size()

    parameter_bytes = sum(tensor_bytes(parameter) for parameter in model.parameters())
    gradient_bytes = sum(tensor_bytes(parameter.grad) for parameter in model.parameters() if parameter.grad is not None)
    optimizer_state_bytes = sum(tensor_bytes(value) for state in optimizer.state.values() for value in state.values() if torch.is_tensor(value))
    first_parameter = next(model.parameters(), None)
    return {
        'parameter_bytes': parameter_bytes,
        'gradient_bytes': gradient_bytes,
        'optimizer_state_bytes': optimizer_state_bytes,
        'parameter_dtype': str(first_parameter.dtype) if first_parameter is not None else None,
    }

def validate_training_baseline(report, minimum_samples=3):
    """Confirm that the training baseline has the identity, status, and repeated samples required for attribution."""
    issues = []
    if not isinstance(report.get('workload_id'), str) or not report.get('workload_id'):
        issues.append('workload_id_missing')
    if report.get('status') != 'ok':
        issues.append('baseline_failed')
    samples = report.get('samples')
    if not isinstance(samples, list) or len(samples) < minimum_samples:
        issues.append('insufficient_samples')
        samples = samples if isinstance(samples, list) else []
    required = ('step_time_ms', 'samples_per_s', 'peak_memory_mb', 'stages_ms')
    for index, sample in enumerate(samples):
        # ==========================================
        # TODO 1: Check the required fields of each sample
        # sample_is_complete = ???  # bool; the sample is a dict and contains all fields in required
        # ==========================================
        raise NotImplementedError('TODO 1：请核对样本字段')
        if not sample_is_complete:
            issues.append(f'sample_{index}:incomplete')
    return {'is_valid': not issues, 'issues': issues, 'sample_count': len(samples)}

def build_training_baseline_evidence(report, memory_ledger, capacity_mb):
    """Combine repeated samples, stage times, and the object ledger into baseline evidence."""
    step_times = [sample['step_time_ms'] for sample in samples]
    step_median = statistics.median(step_times)
    step_cv = statistics.pstdev(step_times) / statistics.fmean(step_times)
    stage_names = samples[0]['stages_ms'].keys()
    # ==========================================
    # TODO 2: Summarize stage times and identify the dominant stage
    # stage_medians = ???  # dict[str, float]; the median of each stage over repeated samples
    # dominant_stage = ???  # str; the name of the stage with the highest median
    # ==========================================
    raise NotImplementedError('TODO 2：请汇总阶段证据')
    peak_memory_mb = statistics.median(sample['peak_memory_mb'] for sample in samples)
    return {
        'workload_id': report['workload_id'], 'step_time_median_ms': step_median,
        'step_time_cv': step_cv, 'stable': step_cv <= 0.10,
        'stage_medians_ms': stage_medians, 'dominant_stage': dominant_stage,
        'dominant_stage_share': stage_medians[dominant_stage] / sum(stage_medians.values()),
        'peak_memory_mb': peak_memory_mb, 'capacity_ratio': peak_memory_mb / capacity_mb,
        'memory_ledger': memory_ledger,
    }

def classify_training_bottleneck(evidence, capacity_alert_ratio=0.90, hotspot_share=0.40):
    """Propose the next verifiable experiment from the baseline evidence."""
    if not evidence.get('stable', False):
        return {'status': 'rerun_required', 'hypothesis': 'measurement_unstable', 'evidence': ['step_time_cv'], 'next_experiment': 'repeat_training_baseline'}
    # ==========================================
    # TODO 3: Determine whether capacity has become a bottleneck
    # capacity_is_high = ???  # bool; True when capacity usage reaches capacity_alert_ratio
    # ==========================================
    raise NotImplementedError('TODO 3：请判断容量压力')
    if capacity_is_high:
        return {'status': 'ready', 'hypothesis': 'training_capacity_pressure', 'evidence': ['peak_memory_mb', 'capacity_ratio', 'memory_ledger'], 'next_experiment': '76_activation_checkpoint_offload'}
    if evidence['dominant_stage_share'] >= hotspot_share:
        stage = evidence['dominant_stage']
        return {'status': 'ready', 'hypothesis': f'{stage}_critical_path', 'evidence': ['stage_medians_ms', 'dominant_stage_share'], 'next_experiment': f'test_{stage}_candidate'}
    return {'status': 'needs_more_evidence', 'hypothesis': 'no_dominant_bottleneck', 'evidence': ['stage_medians_ms'], 'next_experiment': 'collect_trace'}

```


```python
# Test your implementation
def test_training_project_template():
    """Verify the core boundaries of training timing, the state ledger, and baseline attribution."""
    try:
        torch.manual_seed(42)
        counter = {'n': 0}
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4))
        # AdamW creates state after the first optimizer.step(), which makes the optimizer state ledger easier to check.
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        inputs = torch.randn(2, 8)
        targets = torch.randn(2, 4)

        def train_step():
            counter['n'] += 1
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(inputs), targets)
            loss.backward()
            optimizer.step()
            return loss.detach()

        timing_calls = {'n': 0}
        def count_step():
            timing_calls['n'] += 1
        warmup_result = measure_train_step(count_step, warmup=2, iters=3)
        assert timing_calls['n'] == 5, 'warmup 应执行但不能混入正式迭代次数'
        assert warmup_result['samples_per_s'] > 0.0

        before = [parameter.detach().clone() for parameter in model.parameters()]
        result = measure_train_step(train_step, warmup=0, iters=2)
        assert counter['n'] == 2, "measure_train_step 没有正确执行训练迭代次数！"
        assert {'step_time_ms', 'samples_per_s', 'peak_mem_mb'} <= result.keys(), "训练统计字段不完整！"
        assert result['samples_per_s'] > 0.0, "samples_per_s 应为正数！"
        assert result['step_time_ms'] >= 0.0, "step_time_ms 应为非负数！"
        assert result['peak_mem_mb'] == 0.0, "CPU 测量不能虚构 GPU 峰值显存！"
        assert all(parameter.grad is not None for parameter in model.parameters()), "训练 step 必须完成 backward 并产生梯度！"
        assert all(torch.isfinite(parameter).all() for parameter in model.parameters()), "参数出现 NaN 或 Inf！"
        assert any(not torch.equal(previous, parameter) for previous, parameter in zip(before, model.parameters())), "optimizer.step 必须更新至少一个参数！"
        ledger = summarize_training_memory_ledger(model, optimizer)
        expected_parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
        assert ledger['parameter_bytes'] == expected_parameter_bytes, "参数字节数账本不正确！"
        assert ledger['gradient_bytes'] > 0, "完成 backward 后应能统计梯度字节数！"
        assert ledger['optimizer_state_bytes'] > 0, "完成 AdamW step 后应能统计 optimizer state 字节数！"
        assert ledger['parameter_dtype'] == 'torch.float32', "参数 dtype 记录不正确！"
        for invalid in ({'warmup': -1, 'iters': 2}, {'warmup': 0, 'iters': 0}):
            try:
                measure_train_step(train_step, **invalid)
            except ValueError:
                pass
            else:
                raise AssertionError('非法 warmup / iters 应明确拒绝！')

        baseline = {'step_time_ms': 120.0, 'peak_mem_mb': 8192.0, 'samples_per_s': 8.0}
        tuned = {'step_time_ms': 98.0, 'peak_mem_mb': 6144.0, 'samples_per_s': 10.0}
        summary = summarize_training_result(baseline, tuned)
        assert summary['step_time_delta_ms'] == 22.0, "step_time_delta_ms 计算不正确！"
        assert summary['peak_mem_delta_mb'] == 2048.0, "peak_mem_delta_mb 计算不正确！"
        assert summary['time_improved'] is True, "time_improved 判断不正确！"
        assert summary['memory_improved'] is True, "memory_improved 判断不正确！"
        assert summary['throughput_delta'] == 2.0, "throughput_delta 计算不正确！"
        assert summary['throughput_improved'] is True, "throughput_improved 判断不正确！"
        decision = recommend_training_decision(summary, min_time_delta_ms=10.0, min_memory_delta_mb=512.0)
        assert decision['decision'] == 'accept', "速度和显存收益都达标时应建议 accept！"

        weak_summary = {'step_time_delta_ms': 6.0, 'peak_mem_delta_mb': 256.0, 'time_improved': True, 'memory_improved': True}
        assert recommend_training_decision(weak_summary, min_time_delta_ms=10.0, min_memory_delta_mb=512.0)['decision'] == 'tune', "收益不够稳时应建议 tune！"

        bad_summary = {'step_time_delta_ms': -4.0, 'peak_mem_delta_mb': 0.0, 'time_improved': False, 'memory_improved': False}
        assert recommend_training_decision(bad_summary, min_time_delta_ms=10.0, min_memory_delta_mb=512.0)['decision'] == 'reject', "没有形成有效收益时应建议 reject！"

        baseline_report = {
            'workload_id': 'train-b2-s1024', 'status': 'ok',
            'samples': [
                {'step_time_ms': 100.0, 'samples_per_s': 20.0, 'peak_memory_mb': 9200.0, 'stages_ms': {'input': 10.0, 'forward': 25.0, 'backward': 50.0, 'update': 15.0}},
                {'step_time_ms': 102.0, 'samples_per_s': 19.6, 'peak_memory_mb': 9250.0, 'stages_ms': {'input': 11.0, 'forward': 25.0, 'backward': 51.0, 'update': 15.0}},
                {'step_time_ms': 98.0, 'samples_per_s': 20.4, 'peak_memory_mb': 9180.0, 'stages_ms': {'input': 9.0, 'forward': 24.0, 'backward': 50.0, 'update': 15.0}},
            ],
        }
        contract = validate_training_baseline(baseline_report)
        assert contract['is_valid'] is True
        assert validate_training_baseline({**baseline_report, 'workload_id': ''})['is_valid'] is False
        evidence = build_training_baseline_evidence(baseline_report, ledger, capacity_mb=10000.0)
        assert evidence['stable'] is True and evidence['dominant_stage'] == 'backward'
        assert evidence['capacity_ratio'] > 0.90
        hypothesis = classify_training_bottleneck(evidence)
        assert hypothesis['hypothesis'] == 'training_capacity_pressure'
        assert hypothesis['next_experiment'] == '76_activation_checkpoint_offload'
        noisy = {**evidence, 'stable': False}
        assert classify_training_bottleneck(noisy)['status'] == 'rerun_required'
        print("✅ 训练性能分析项目模板代码通过基础校验。")

    except NotImplementedError:
        print("请先完成 TODO 代码！")
        raise
    except (AttributeError, NameError, TypeError, ValueError, AssertionError, RuntimeError) as e:
        if isinstance(e, AttributeError):
            print("代码未完成，无法找到必要的属性")
        elif isinstance(e, NameError):
            print("代码可能未完成，导致了变量未定义")
        elif isinstance(e, TypeError):
            print("代码可能未完成，导致了操作错误")
        elif isinstance(e, ValueError):
            print("代码可能未完成，导致了数值错误")
        elif isinstance(e, AssertionError):
            print(f"❌ 测试失败: {e}")
        elif isinstance(e, RuntimeError):
            print("代码可能未完成，导致了运行时错误")
        else:
            print("代码可能未完成，导致了断言失败")
        raise NotImplementedError("请先完成 TODO 代码！") from e
    except Exception as e:
        print(f"❌ 发生未知异常: {e}")
        raise


def _baseline_report_fixture():
    """Construct three complete and stable training baseline samples."""
    return {
        'workload_id': 'train-b2-s1024', 'status': 'ok',
        'samples': [
            {'step_time_ms': 100.0, 'samples_per_s': 20.0, 'peak_memory_mb': 9200.0, 'stages_ms': {'input': 10.0, 'forward': 25.0, 'backward': 50.0, 'update': 15.0}},
            {'step_time_ms': 102.0, 'samples_per_s': 19.6, 'peak_memory_mb': 9250.0, 'stages_ms': {'input': 11.0, 'forward': 25.0, 'backward': 51.0, 'update': 15.0}},
            {'step_time_ms': 98.0, 'samples_per_s': 20.4, 'peak_memory_mb': 9180.0, 'stages_ms': {'input': 9.0, 'forward': 24.0, 'backward': 50.0, 'update': 15.0}},
        ],
    }

def test_baseline_contract_rejects_incomplete_reports():
    """A complete report passes; attribution is rejected when identity, status, repeat count, or sample fields are missing."""
    report = _baseline_report_fixture()
    assert validate_training_baseline(report)['is_valid'] is True
    assert not validate_training_baseline({**report, 'workload_id': ''})['is_valid']
    assert not validate_training_baseline({**report, 'status': 'failed'})['is_valid']
    assert not validate_training_baseline({**report, 'samples': report['samples'][:2]})['is_valid']
    incomplete = _baseline_report_fixture()
    incomplete['samples'][0].pop('stages_ms')
    assert 'sample_0:incomplete' in validate_training_baseline(incomplete)['issues']

def test_baseline_evidence_summarizes_stability_and_hotspot():
    """Repeated measurements give stability, stage medians, the dominant stage, and capacity usage."""
    evidence = build_training_baseline_evidence(
        _baseline_report_fixture(),
        {'parameter_bytes': 100, 'gradient_bytes': 100, 'optimizer_state_bytes': 200},
        capacity_mb=10000.0,
    )
    assert evidence['stable'] is True
    assert evidence['stage_medians_ms']['backward'] == 50.0
    assert evidence['dominant_stage'] == 'backward'
    assert evidence['capacity_ratio'] > 0.90

def test_bottleneck_hypothesis_prioritizes_remeasurement_and_capacity():
    """Re-measure first when unstable; when stable but memory is close to the limit, move to the capacity experiment."""
    evidence = build_training_baseline_evidence(
        _baseline_report_fixture(),
        {'parameter_bytes': 100, 'gradient_bytes': 100, 'optimizer_state_bytes': 200},
        capacity_mb=10000.0,
    )
    assert classify_training_bottleneck({**evidence, 'stable': False})['next_experiment'] == 'repeat_training_baseline'
    capacity = classify_training_bottleneck(evidence)
    assert capacity['hypothesis'] == 'training_capacity_pressure'
    assert capacity['next_experiment'] == '76_activation_checkpoint_offload'
    time_bound = classify_training_bottleneck({**evidence, 'capacity_ratio': 0.5, 'dominant_stage_share': 0.6})
    assert time_bound['next_experiment'] == 'test_backward_candidate'

test_training_project_template()
test_baseline_contract_rejects_incomplete_reports()
test_baseline_evidence_summarizes_stability_and_hotspot()
test_bottleneck_hypothesis_prioritizes_remeasurement_and_capacity()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code and pass the tests yourself first.<br>
> If you are running in Colab and get stuck without any idea, you can scroll down to look at the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---


## Reference Code and Analysis

### Code


```python
import time
import torch

def measure_train_step(train_step_fn, warmup=2, iters=8, batch_size=1):
    """Measure the average time of a CPU training step; do not collect or simulate GPU memory.

    Run warmup first, then use the formal iterations to compute the average step
    time and samples/s; peak_mem_mb is fixed at 0.0, and real GPU memory is
    measured separately by the later GPU experiment.
    """
    if warmup < 0 or iters <= 0 or batch_size <= 0:
        raise ValueError('warmup / iters / batch_size 配置不合法')
    for _ in range(warmup):
        train_step_fn()

    # TODO 1 hint: wrap only the formal iterations; start / end are the total-time boundaries, and elapsed is the average step time.
    start = time.perf_counter()  # TODO 1 corresponding blank: start the formal timing
    for _ in range(iters):
        train_step_fn()
    end = time.perf_counter()  # TODO 1 corresponding blank: end the formal timing
    elapsed = (end - start) / iters  # TODO 1 corresponding blank: compute the average step time

    peak_mem_mb = 0.0

    return {
        'step_time_ms': round(elapsed * 1000, 2),
        'samples_per_s': round(batch_size * iters / (end - start), 3),
        'peak_mem_mb': round(peak_mem_mb, 2),
    }

def summarize_training_result(base_metrics, tuned_metrics):
    """Compute the time, memory, and throughput deltas of baseline / tuned in a consistent direction.

    A positive value means tuned improves on baseline: time and memory use
    baseline - tuned, while throughput uses tuned - baseline.
    """
    # TODO 2 hint: time_delta / mem_delta use baseline - tuned; throughput_delta subtracts in the opposite order.
    time_delta = base_metrics['step_time_ms'] - tuned_metrics['step_time_ms']  # TODO 2 corresponding blank: time delta
    mem_delta = base_metrics['peak_mem_mb'] - tuned_metrics['peak_mem_mb']  # TODO 2 corresponding blank: memory delta
    throughput_delta = tuned_metrics['samples_per_s'] - base_metrics['samples_per_s']  # TODO 2 corresponding blank: throughput delta
    return {
        'step_time_delta_ms': round(time_delta, 2),
        'peak_mem_delta_mb': round(mem_delta, 2),
        'time_improved': time_delta > 0,
        'memory_improved': mem_delta > 0,
        'throughput_delta': round(throughput_delta, 2),
        'throughput_improved': throughput_delta > 0,
    }

# Given implementation: output the training project conclusion
def recommend_training_decision(summary, min_time_delta_ms=10.0, min_memory_delta_mb=512.0):
    """Output a lightweight accept / tune / reject recommendation from the configured thresholds."""
    strong_time_gain = summary['step_time_delta_ms'] >= min_time_delta_ms
    strong_memory_gain = summary['peak_mem_delta_mb'] >= min_memory_delta_mb
    if strong_time_gain and strong_memory_gain:
        decision = 'accept'
        reason = '训练速度和显存收益都达标，值得继续保留当前优化。'
    elif summary['time_improved'] or summary['memory_improved']:
        decision = 'tune'
        reason = '至少有一项收益成立，但还没形成稳定项目结论，先继续微调。'
    else:
        decision = 'reject'
        reason = '速度和显存都没有形成有效收益，当前改动不值得保留。'
    return {'decision': decision, 'reason': reason}

# Given implementation: count the training-state ledger; optimizer state appears only after optimizer.step()
def summarize_training_memory_ledger(model, optimizer):
    """Return the actual byte counts of parameters, gradients, and optimizer state.

    activations, temporary workspace, and CUDA allocator reserved are not computed
    in this function.
    """
    def tensor_bytes(tensor):
        return tensor.numel() * tensor.element_size()

    parameter_bytes = sum(tensor_bytes(parameter) for parameter in model.parameters())
    gradient_bytes = sum(
        tensor_bytes(parameter.grad)
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    optimizer_state_bytes = sum(
        tensor_bytes(value)
        for state in optimizer.state.values()
        for value in state.values()
        if torch.is_tensor(value)
    )
    first_parameter = next(model.parameters(), None)
    return {
        'parameter_bytes': parameter_bytes,
        'gradient_bytes': gradient_bytes,
        'optimizer_state_bytes': optimizer_state_bytes,
        'parameter_dtype': str(first_parameter.dtype) if first_parameter is not None else None,
    }

def validate_training_baseline(report, minimum_samples=3):
    issues = []
    if not isinstance(report.get('workload_id'), str) or not report.get('workload_id'):
        issues.append('workload_id_missing')
    if report.get('status') != 'ok':
        issues.append('baseline_failed')
    samples = report.get('samples')
    if not isinstance(samples, list) or len(samples) < minimum_samples:
        issues.append('insufficient_samples')
        samples = samples if isinstance(samples, list) else []
    required = ('step_time_ms', 'samples_per_s', 'peak_memory_mb', 'stages_ms')
    for index, sample in enumerate(samples):
        # TODO 1: Check the required fields of each sample
        sample_is_complete = isinstance(sample, dict) and all(key in sample for key in required)
        if not sample_is_complete:
            issues.append(f'sample_{index}:incomplete')
    return {'is_valid': not issues, 'issues': issues, 'sample_count': len(samples)}

def build_training_baseline_evidence(report, memory_ledger, capacity_mb):
    samples = report['samples']
    step_times = [sample['step_time_ms'] for sample in samples]
    step_median = statistics.median(step_times)
    step_cv = statistics.pstdev(step_times) / statistics.fmean(step_times)
    stage_names = samples[0]['stages_ms'].keys()
    # TODO 2: Summarize stage times and identify the dominant stage
    stage_medians = {name: statistics.median(sample['stages_ms'][name] for sample in samples) for name in stage_names}
    dominant_stage = max(stage_medians, key=stage_medians.get)
    peak_memory_mb = statistics.median(sample['peak_memory_mb'] for sample in samples)
    return {
        'workload_id': report['workload_id'], 'step_time_median_ms': step_median,
        'step_time_cv': step_cv, 'stable': step_cv <= 0.10,
        'stage_medians_ms': stage_medians, 'dominant_stage': dominant_stage,
        'dominant_stage_share': stage_medians[dominant_stage] / sum(stage_medians.values()),
        'peak_memory_mb': peak_memory_mb, 'capacity_ratio': peak_memory_mb / capacity_mb,
        'memory_ledger': memory_ledger,
    }

def classify_training_bottleneck(evidence, capacity_alert_ratio=0.90, hotspot_share=0.40):
    if not evidence.get('stable', False):
        return {'status': 'rerun_required', 'hypothesis': 'measurement_unstable', 'evidence': ['step_time_cv'], 'next_experiment': 'repeat_training_baseline'}
    # TODO 3: Determine whether capacity has become a bottleneck
    capacity_is_high = evidence['capacity_ratio'] >= capacity_alert_ratio
    if capacity_is_high:
        return {'status': 'ready', 'hypothesis': 'training_capacity_pressure', 'evidence': ['peak_memory_mb', 'capacity_ratio', 'memory_ledger'], 'next_experiment': '76_activation_checkpoint_offload'}
    if evidence['dominant_stage_share'] >= hotspot_share:
        stage = evidence['dominant_stage']
        return {'status': 'ready', 'hypothesis': f'{stage}_critical_path', 'evidence': ['stage_medians_ms', 'dominant_stage_share'], 'next_experiment': f'test_{stage}_candidate'}
    return {'status': 'needs_more_evidence', 'hypothesis': 'no_dominant_bottleneck', 'evidence': ['stage_medians_ms'], 'next_experiment': 'collect_trace'}


```

### Analysis

Whether the baseline is stable and whether the time hotspot and capacity pressure have corresponding evidence determine whether the bottleneck hypothesis can enter the next single-variable experiment.

**TODO 1: Verify the baseline contract**
Fix the workload identity, the success status, and the number of repeated samples; stop attribution when the identity is missing, the run fails, or samples are insufficient. The test uses a complete report and a missing-identity report to verify the admission conditions.

**TODO 2: Build baseline evidence**
Use the median and coefficient of variation of repeated samples to judge timing stability, locate the time hotspot with stage times, and judge capacity pressure together with peak capacity and the object ledger. The tests cover the time hotspot and the capacity alert separately.

**TODO 3: Propose a bottleneck hypothesis**
When the evidence is unstable, measure again first; when capacity is close to the limit, compare checkpointing or offload strategies; otherwise, design a single-variable experiment around the dominant stage. The test verifies that capacity pressure and measurement instability lead to different next actions.

### Step 5 (project experiment): Measure the training baseline

Under the same model, inputs, and training steps, run FP32 and BF16 three times each, and compare single-step time, throughput, and peak memory. The run order is `prepare → measure → close`.

| Check item | CPU exercise | GPU measurement and results |
|:---|:---|:---|
| Report usability | Check the task identity, repeated samples, and failed inputs | 5.5 checks the model and workload, the repeat count, and finite values |
| Training and resources | A small network completes the backward pass and parameter update, and training-state bytes are counted | Fix the model and measure full-step time, throughput, and peak memory for FP32 and automatic mixed precision |
| Follow-up experiments | Use the given stage times to propose a verifiable hypothesis | Form the comparison baseline for 76; actual stage times are supplemented by the profiling experiment in 74 |

#### 5.1 Configuration for this run

Runtime environment: `PERF-CUDA-MECHANISM`, single-GPU memory at least 8 GiB; see [Performance Analysis Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart) for environment creation and verification.

Only fill in the label and run stage for this run. Keep `prepare` when opening for the first time; for a new measurement, use the same unique label to run `measure` and then `close` in order.


```python
# After modifying these two values, run 5.1 to 5.6 in order.
RUN_LABEL = 'replace_with_unique_label'  # Change to a unique label for formal measurement; measure and close use the same value.
RUN_STAGE = 'prepare'  # Options: prepare / measure / close; prepare only reads and checks.

```

#### 5.2 Fixed experiment configuration and environment preflight

Check the project path, PyTorch, CUDA, and model files, and load the fixed training configuration. `prepare` does not load the model.


```python
"""Check the runtime environment and load the fixed experiment configuration."""
from pathlib import Path
import os
import sys

PROJECT_ID = '73'
SEMANTIC_ID = 'PERF-TRAINING-BASELINE'
SCHEMA_VERSION = 'training-performance-project/v1'
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
MODEL_SOURCE = 'local'
MODEL_CACHE_DIR = 'model_cache'
WORKLOAD = 'pressure'
WORKLOADS = {'pressure': {'batch_size': 1, 'seq_len': 768, 'warmup': 2, 'iters': 5}}
REPEATS = 3
LEARNING_RATE = 1e-5
SEED = 42
REAL_RUN_MODE = 'paired'
APPROVED_RESULT_RELATIVE_PATH = Path('benchmarks/results/73_real_gpu_training_rtx5070ti_training_baseline_v1.json')
APPROVED_DECISION_RELATIVE_PATH = Path('benchmarks/results/73_training_baseline_decision_rtx5070ti_training_baseline_v1.json')

if RUN_STAGE not in {'prepare', 'measure', 'close'}:
    raise ValueError("RUN_STAGE 只能是 'prepare'、'measure' 或 'close'。")
if RUN_STAGE != 'prepare' and RUN_LABEL == 'replace_with_unique_label':
    raise ValueError('执行测量或生成决策前，请设置唯一 RUN_LABEL。')

start_dir = Path(os.environ.get('LLM_ALGO_PROJECT_ROOT', Path.cwd())).expanduser().resolve()
PROJECT_ROOT = next(
    (candidate for candidate in (start_dir, *start_dir.parents)
     if (candidate / 'tools/project_runtime.py').is_file()),
    None,
)
if PROJECT_ROOT is None and (Path('/content/llm-algo-leetcode') / 'tools/project_runtime.py').is_file():
    PROJECT_ROOT = Path('/content/llm-algo-leetcode')
if PROJECT_ROOT is None:
    raise RuntimeError('找不到项目根目录，请设置 LLM_ALGO_PROJECT_ROOT。')
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
except ImportError as exc:
    raise RuntimeError('当前环境缺少 PyTorch，请先按性能实验 Quickstart 准备环境。') from exc

print({'project_root': str(PROJECT_ROOT), 'torch': torch.__version__,
       'cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available()})
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print({'gpu': props.name, 'memory_gib': round(props.total_memory / 2**30, 2)})

```

#### 5.3 Comparison contract and result paths

Confirm that FP32 and BF16 use the same model, inputs, training steps, and repeat count, and change only the compute precision.


```python
"""Derive the workload and result paths for this run."""
workload_config = dict(WORKLOADS[WORKLOAD])
BATCH_SIZE = workload_config['batch_size']
SEQ_LEN = workload_config['seq_len']
WARMUP = workload_config['warmup']
ITERS = workload_config['iters']
OUTPUT_RELATIVE_PATH = Path(f'benchmarks/results/{PROJECT_ID}_real_gpu_training_{RUN_LABEL}.json')
DECISION_OUTPUT_RELATIVE_PATH = Path(f'benchmarks/results/{PROJECT_ID}_training_baseline_decision_{RUN_LABEL}.json')
READ_RESULT_RELATIVE_PATH = APPROVED_RESULT_RELATIVE_PATH if RUN_STAGE == 'prepare' else OUTPUT_RELATIVE_PATH
EXPERIMENT_IDENTITY = {
    'model_id': MODEL_ID, 'workload': WORKLOAD, 'batch_size': BATCH_SIZE,
    'seq_len': SEQ_LEN, 'repeats': REPEATS, 'seed': SEED,
    'run_label': RUN_LABEL, 'run_stage': RUN_STAGE,
    'read_result': str(READ_RESULT_RELATIVE_PATH),
}
print(EXPERIMENT_IDENTITY)

```

#### 5.4 Collect training measurements

`measure` runs FP32 and BF16 three times each and saves the raw results; other stages skip the GPU.


```python
"""Run the FP32 / AMP comparison under a fixed workload, aggregate metrics, and save a JSON report."""
import json
import os
import sys
import time
from pathlib import Path

# First add the repository containing the notebook to sys.path, then import the project tools; supports local, Colab, and ModelScope.
PROJECT_ROOT = Path(os.environ.get('LLM_ALGO_PROJECT_ROOT', Path.cwd())).expanduser().resolve()
if not (PROJECT_ROOT / 'tools/project_runtime.py').is_file():
    colab_root = Path('/content/llm-algo-leetcode')
    if (colab_root / 'tools/project_runtime.py').is_file():
        PROJECT_ROOT = colab_root
    else:
        for candidate in (PROJECT_ROOT, *PROJECT_ROOT.parents):
            if (candidate / 'tools/project_runtime.py').is_file():
                PROJECT_ROOT = candidate
                break
        else:
            raise RuntimeError('找不到项目根目录；请设置 LLM_ALGO_PROJECT_ROOT。')
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from tools.project_runtime import ensure_output_path, resolve_project_root, environment_preflight, runtime_snapshot, save_json_record_once, standard_experiment_config, standard_training_metrics, validate_training_config
from tools.training_memory_runtime import measure_training_run

PROJECT_ROOT = resolve_project_root(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_PATH = PROJECT_ROOT / OUTPUT_RELATIVE_PATH
print(f'项目根目录: {PROJECT_ROOT}')
print(f'结果保存路径: {OUTPUT_PATH}')

def summarize_training_result(base_metrics, tuned_metrics):
    time_delta = base_metrics['step_time_ms'] - tuned_metrics['step_time_ms']
    mem_delta = base_metrics['peak_mem_mb'] - tuned_metrics['peak_mem_mb']
    throughput_delta = tuned_metrics['samples_per_s'] - base_metrics['samples_per_s']
    return {
        'step_time_delta_ms': round(time_delta, 2),
        'peak_mem_delta_mb': round(mem_delta, 2),
        'time_improved': time_delta > 0,
        'memory_improved': mem_delta > 0,
        'throughput_delta': round(throughput_delta, 2),
        'throughput_improved': throughput_delta > 0,
    }


if 'recommend_training_decision' not in globals():
    def recommend_training_decision(summary, min_time_delta_ms=10.0, min_memory_delta_mb=512.0):
        time_gain = summary['step_time_delta_ms'] >= min_time_delta_ms
        memory_gain = summary['peak_mem_delta_mb'] >= min_memory_delta_mb
        if time_gain and memory_gain:
            return {'decision': 'accept', 'reason': '训练速度和显存收益都达到门槛。'}
        if summary['time_improved'] or summary['memory_improved']:
            return {'decision': 'tune', 'reason': '至少有一项收益，但仍需继续验证。'}
        return {'decision': 'reject', 'reason': '速度和显存都没有形成有效收益。'}

if RUN_STAGE == 'measure':
    OUTPUT_PATH = ensure_output_path(PROJECT_ROOT, OUTPUT_RELATIVE_PATH)
    if OUTPUT_PATH.exists():
        raise FileExistsError(f'结果已存在，请更换 RUN_LABEL：{OUTPUT_PATH}')
    # Stage 1: check the workload, dependencies, and CUDA; do not load the model if the check fails.
    import torch
    from tools.model_runtime import resolve_model
    from transformers import AutoConfig, AutoModelForCausalLM

    if WORKLOAD not in WORKLOADS:
        raise ValueError(f'未知 workload: {WORKLOAD}，可选值：{sorted(WORKLOADS)}')
    workload_config = WORKLOADS[WORKLOAD]
    BATCH_SIZE = workload_config['batch_size']
    SEQ_LEN = workload_config['seq_len']
    WARMUP = workload_config['warmup']
    ITERS = workload_config['iters']
    if REPEATS < 1:
        raise ValueError('REPEATS 必须至少为 1。')
    validate_training_config({'batch_size': BATCH_SIZE, 'seq_len': SEQ_LEN, 'warmup': WARMUP, 'iters': ITERS, 'seed': SEED, 'learning_rate': LEARNING_RATE})
    preflight = environment_preflight(torch, required_packages=('transformers',), require_gpu=True, output_path=OUTPUT_PATH)
    print({'environment_preflight': preflight})
    if not preflight['ready']:
        raise RuntimeError('环境预检未通过，请先按 next_actions 修复；没有加载模型。')
    print({'runtime': runtime_snapshot(torch)})
    if not torch.cuda.is_available():
        raise RuntimeError('measure 阶段需要 CUDA，请先完成 GPU 环境预检。')

    # Stage 2: prepare fixed inputs, choose a verifiable AMP dtype, and record the runtime environment.
    device = torch.device('cuda')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model_path = resolve_model(MODEL_ID, source=MODEL_SOURCE, cache_dir=MODEL_CACHE_DIR)
    print(f'模型路径: {model_path}')
    model_config = AutoConfig.from_pretrained(model_path)
    input_generator = torch.Generator(device='cpu').manual_seed(SEED)
    shared_input_ids_cpu = torch.randint(
        0, model_config.vocab_size, (BATCH_SIZE, SEQ_LEN),
        generator=input_generator,
    )
    capability = torch.cuda.get_device_capability()
    native_bf16 = capability[0] >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    common = {
        'model_id': MODEL_ID, 'batch_size': BATCH_SIZE, 'seq_len': SEQ_LEN,
        'dtype': 'float32', 'optimizer': 'AdamW', 'workload': WORKLOAD,
        'warmup': WARMUP, 'iters': ITERS, 'amp_dtype': str(amp_dtype),
        'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
        'device': torch.cuda.get_device_name(0),
        'compute_capability': list(capability), 'native_bf16': native_bf16,
    }

    def run_train_mode(use_amp, repeat_index=0):
        """Run warmup and formal training-step measurement on an independent model instance."""
        torch.manual_seed(SEED + repeat_index)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
        model.config.use_cache = False
        model.to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        input_ids = shared_input_ids_cpu.to(device)
        labels = input_ids.clone()

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                loss = model(input_ids=input_ids, labels=labels).loss
            loss.backward()
            optimizer.step()
            return float(loss.detach().item())

        result = measure_training_run(
            train_step, torch_module=torch, batch_size=BATCH_SIZE,
            warmup=WARMUP, iters=ITERS,
        )
        del optimizer, model, input_ids, labels
        torch.cuda.empty_cache()
        return result

    def aggregate_runs(runs):
        """Compute the mean of multiple GPU runs and keep the single-run results for review."""
        return {
            key: round(sum(item[key] for item in runs) / len(runs), 3)
            for key in ('step_time_ms', 'samples_per_s', 'loss', 'peak_mem_mb', 'peak_reserved_mb')
        }

    # Stage 3: run the baseline and the AMP candidate separately, reinitializing the model each time.
    if REAL_RUN_MODE == 'bf16_probe':
        tuned_runs = [run_train_mode(use_amp=True, repeat_index=i) for i in range(REPEATS)]
        tuned = aggregate_runs(tuned_runs)
        result = {
            'task': 'task3_training_memory_optimization',
            'environment_preflight': preflight,
            'stage': 'bf16_capacity_probe',
            'config': {**common, 'mode': REAL_RUN_MODE, 'seed': SEED, 'repeats': REPEATS},
            'candidate': {**tuned, 'runs': tuned_runs},
            'measurement_status': 'capacity_probe_only',
            'evidence_level': 'fixed_workload_capacity_probe',
        }
    else:
        baseline_runs = [run_train_mode(use_amp=False, repeat_index=i) for i in range(REPEATS)]
        tuned_runs = [run_train_mode(use_amp=True, repeat_index=i) for i in range(REPEATS)]
        baseline = aggregate_runs(baseline_runs)
        tuned = aggregate_runs(tuned_runs)
        summary = summarize_training_result(baseline, tuned)
        time_delta = baseline['step_time_ms'] - tuned['step_time_ms']
        memory_delta = baseline['peak_mem_mb'] - tuned['peak_mem_mb']
        summary.update({
            'time_improvement_pct': round(time_delta / baseline['step_time_ms'] * 100, 2),
            'memory_improvement_pct': round(memory_delta / baseline['peak_mem_mb'] * 100, 2),
            'meaningful_memory_improved': memory_delta >= 512.0,
        })
        result = {
            'task': 'task3_training_memory_optimization',
            'environment_preflight': preflight,
            'stage': 'measurement_baseline',
            'next_stage': '76_activation_checkpoint_offload_benchmark',
            'config': {**common, 'mode': REAL_RUN_MODE, 'seed': SEED, 'repeats': REPEATS},
            'baseline': {**baseline, 'runs': baseline_runs},
            'tuned': {**tuned, 'runs': tuned_runs},
            'summary': summary,
            'loss_delta_tuned_minus_baseline': round(tuned['loss'] - baseline['loss'], 6),
            'evidence_level': 'fixed_workload_performance_smoke',
        }
    # Stage 4: add the unified report fields and write the single-run results and averages to JSON.
    result.update({'schema_version': SCHEMA_VERSION, 'semantic_id': SEMANTIC_ID, 'run_mode': 'real_gpu', 'run_label': RUN_LABEL})
    result['experiment'] = standard_experiment_config(result['config'])
    if 'baseline' in result:
        result['standard_metrics'] = {name: standard_training_metrics(result[name]) for name in ('baseline', 'tuned')}
    elif 'candidate' in result:
        result['standard_metrics'] = {'candidate': standard_training_metrics(result['candidate'])}
    output_path = Path(OUTPUT_PATH)
    save_json_record_once(output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
else:
    print(f'跳过训练测量：当前 RUN_STAGE={RUN_STAGE!r}。')

```

#### 5.5 Check the measurement results

Read the saved results, and check the experiment configuration, the repeat count, and the two groups of metrics. This unit does not retrain.


```python
import hashlib
result_path = PROJECT_ROOT / READ_RESULT_RELATIVE_PATH
if not result_path.is_file():
    raise FileNotFoundError(f'找不到训练 baseline：{result_path}')
report = json.loads(result_path.read_text(encoding='utf-8'))
is_paired = report.get('config', {}).get('mode') == 'paired'
evidence_review = {
    'path': str(result_path.relative_to(PROJECT_ROOT)),
    'sha256': hashlib.sha256(result_path.read_bytes()).hexdigest(),
    'schema_version': report.get('schema_version'), 'semantic_id': report.get('semantic_id'),
    'run_label': report.get('run_label'), 'config': report.get('config'),
    'baseline': report.get('baseline'), 'candidate': report.get('tuned', report.get('candidate')),
    'summary': report.get('summary'), 'evidence_level': report.get('evidence_level'),
}
def validate_measured_training_report(report):
    """Check the identity, samples, and values of the full-step measurement; do not infer stage hotspots or quality equivalence."""
    import math
    issues = []
    config = report.get('config') or {}
    repeats = config.get('repeats')
    if type(repeats) is not int or repeats < 3:
        issues.append('repeats_must_be_at_least_three')
    expected = {
        'model_id': MODEL_ID, 'workload': WORKLOAD,
        'batch_size': BATCH_SIZE, 'seq_len': SEQ_LEN,
        'warmup': WARMUP, 'iters': ITERS, 'seed': SEED,
        'optimizer': 'AdamW', 'dtype': 'float32',
    }
    for key, value in expected.items():
        if config.get(key) != value:
            issues.append(f'config_mismatch:{key}')
    mode = config.get('mode')
    if mode not in {'paired', 'bf16_probe'}:
        issues.append('unknown_measurement_mode')
    positive = ('step_time_ms', 'samples_per_s', 'peak_mem_mb', 'peak_reserved_mb')
    for name in (('baseline', 'tuned') if mode == 'paired' else ('candidate',)):
        group = report.get(name)
        if not isinstance(group, dict):
            issues.append(f'{name}:missing')
            continue
        runs = group.get('runs')
        if not isinstance(runs, list) or type(repeats) is not int or len(runs) != repeats:
            issues.append(f'{name}:repeat_count_mismatch')
        for index, row in enumerate([group] + (runs if isinstance(runs, list) else [])):
            if not isinstance(row, dict):
                issues.append(f'{name}:{index}:invalid_row')
                continue
            if row.get('status', 'ok') != 'ok':
                issues.append(f'{name}:{index}:failed')
            for key in (*positive, 'loss'):
                value = row.get(key)
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or (key in positive and value <= 0)):
                    issues.append(f'{name}:{index}:invalid_{key}')
    return issues

measurement_issues = validate_measured_training_report(report)
evidence_review['issues'] = measurement_issues
evidence_review['ready_for_decision'] = (
    evidence_review['schema_version'] == SCHEMA_VERSION
    and evidence_review['semantic_id'] == SEMANTIC_ID
    and not measurement_issues
    and report.get('run_label') == ('rtx5070ti_training_baseline_v1' if RUN_STAGE == 'prepare' else RUN_LABEL)
)
print(evidence_review)

```

#### 5.6 Form the training baseline conclusion

`close` saves the decision record and checks the label, schema, conclusion, source file, and SHA256.

| Result | Condition | Next step |
| --- | --- | --- |
| `accept` | Both single-step time and memory gains reach the thresholds | Hand the result to 76 |
| `tune` | Only one item improves | Keep the measurement and continue comparing memory strategies |
| `reject` | Neither item improves | Keep the FP32 baseline |
| `measure` | The complete FP32/BF16 comparison is missing | Complete the measurement |

**Current registered results**

| Field | Registered content |
| --- | --- |
| Project and label | Section 73 training performance baseline; `rtx5070ti_training_baseline_v1` |
| Run conditions | RTX 5070 Ti Laptop GPU; fixed complete training workload |
| Raw evidence | Formal results store repeated measurements, runtime, and memory records |
| Formal evidence | [Training baseline](../../benchmarks/results/73_real_gpu_training_rtx5070ti_training_baseline_v1.json) |
| Manifest and handoff | No independent handoff; sections 74, 75, and 76 reference the same workload identity |
| Conclusion | `tune`: a real single-GPU baseline has been formed; memory and profiling candidates can continue to be compared |

```python
if RUN_STAGE == 'close':
    if not evidence_review['ready_for_decision']:
        raise RuntimeError(f'训练结果核对未通过：{evidence_review}')
    training_decision = (
        recommend_training_decision(report['summary'])
        if report.get('config', {}).get('mode') == 'paired'
        else {'decision': 'measure', 'reason': 'bf16_probe_without_fp32_control'}
    )
    decision_asset = {
        'schema_version': 'training-baseline-decision/v1', 'semantic_id': SEMANTIC_ID,
        'run_label': RUN_LABEL,
        'source_evidence': {'path': evidence_review['path'], 'sha256': evidence_review['sha256']},
        'decision': training_decision,
        'handoff': {'consumer': '76_activation_checkpoint_offload',
                    'workload': report.get('config', {}).get('workload')},
    }
    decision_output_path = PROJECT_ROOT / DECISION_OUTPUT_RELATIVE_PATH
    if decision_output_path.exists():
        existing = json.loads(decision_output_path.read_text(encoding='utf-8'))
        if existing != decision_asset:
            raise RuntimeError('同名决策与当前结果不一致，请更换 RUN_LABEL。')
        print({'status': 'already_complete', 'path': str(decision_output_path)})
    else:
        save_json_record_once(decision_output_path, decision_asset)
        print({'status': 'completed', 'path': str(decision_output_path), 'decision': training_decision})
    registered_decision = json.loads(decision_output_path.read_text(encoding='utf-8'))
    registered_evidence_path = PROJECT_ROOT / registered_decision['source_evidence']['path']
    registration_receipt = {
        'run_label_matches': registered_decision.get('run_label') == RUN_LABEL,
        'schema_matches': registered_decision.get('schema_version') == 'training-baseline-decision/v1',
        'decision_recorded': isinstance(registered_decision.get('decision', {}).get('decision'), str),
        'registered_files_exist': decision_output_path.is_file() and registered_evidence_path.is_file(),
        'source_hash_matches': hashlib.sha256(registered_evidence_path.read_bytes()).hexdigest() == registered_decision['source_evidence']['sha256'],
    }
    if not all(registration_receipt.values()):
        raise RuntimeError(f'训练基线登记核对失败：{registration_receipt}')
    print({'registration_receipt': registration_receipt, 'decision_path': str(decision_output_path.relative_to(PROJECT_ROOT))})
    registered_decision = json.loads(decision_output_path.read_text(encoding='utf-8'))
    registered_evidence_path = PROJECT_ROOT / registered_decision['source_evidence']['path']
    registration_receipt = {
        'run_label_matches': registered_decision.get('run_label') == RUN_LABEL,
        'schema_matches': registered_decision.get('schema_version') == 'training-baseline-decision/v1',
        'decision_recorded': isinstance(registered_decision.get('decision', {}).get('decision'), str),
        'registered_files_exist': decision_output_path.is_file() and registered_evidence_path.is_file(),
        'source_hash_matches': hashlib.sha256(registered_evidence_path.read_bytes()).hexdigest() == registered_decision['source_evidence']['sha256'],
    }
    if not all(registration_receipt.values()):
        raise RuntimeError(f'训练基线登记核对失败：{registration_receipt}')
    print({'registration_receipt': registration_receipt, 'decision_path': str(decision_output_path.relative_to(PROJECT_ROOT))})
else:
    print(f'跳过决策写入：当前 RUN_STAGE={RUN_STAGE!r}。')

```

---
## Related Reading

- [PyTorch Profiler official documentation](https://pytorch.org/docs/stable/profiler.html)
- [PyTorch CUDA memory management](https://pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management)
- [PyTorch Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html)
- [76 Activation / Checkpoint / Offload comparison project](./76_Activation_Checkpoint_Offload_Benchmark.md)
- [74 Profiling-driven end-to-end optimization](./74_Profiling_Driven_End_to_End_Optimization.md)