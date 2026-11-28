# 79. Distributed Parallel Benchmark | 训练状态并行基准

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `distributed`, `benchmark comparison` | **Audience:** project decision-making practitioners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

This section compares DDP, FSDP, and ZeRO along the training-state thread: how parameters, gradients, and optimizer state reside on each rank, and whether the memory saved by state sharding is worth the added communication and reassembly cost. You will first build a per-rank state ledger, then use memory, throughput, and communication gates to screen candidates, and finally form a re-measurable training-parallelism decision.

**Keywords:** `distributed training`, `benchmark`, `parallelism`

---

## Prerequisite Reading

**Guide:** This project starts from training-state residency as its judgment point. First understand what ZeRO/FSDP shards and the underlying communication, then compare memory and scaling efficiency in real training.
- [27. ZeRO Optimizer Sim](./27_ZeRO_Optimizer_Sim.md)
- [46. Communication Profiling with NCCL](./46_Communication_Profiling_with_NCCL.md)
- [P1: 05. Communication Topologies](../01_Hardware_Math_and_Systems/05_Communication_Topologies.md)


---
### Step 1: From replicated state to sharded state

Data parallelism first replicates the model and training state. DDP keeps full parameters, gradients, and optimizer state; ZeRO/FSDP progressively shards optimizer state, gradients, and parameters. As world size grows, resident state shrinks, but temporary parameter aggregation, communication buffers, and activations still contribute to the peak.

| Strategy | Parameters | Gradients | Optimizer state | Key communication |
| --- | --- | --- | --- | --- |
| DDP | Replicated | Replicated | Replicated | Gradient all-reduce |
| ZeRO-1 | Replicated | Replicated | Sharded | Gradient reduction and parameter synchronization |
| ZeRO-2 | Replicated | Sharded | Sharded | Reduce-scatter and parameter synchronization |
| ZeRO-3 / FSDP full shard | Sharded | Sharded | Sharded | Parameter all-gather, gradient reduction, and reshard |

### Step 2: Identify peaks and communication along the training lifecycle

State sharding changes more than the static byte count. Parameter aggregation before forward, gradient reduction during backward, sharded updates in the optimizer step, and checkpoint reassembly create temporary peaks and synchronization points at different times.

| Lifecycle position | Main state | Cost to observe |
| --- | --- | --- |
| Load and initialization | Parameters, host buffers | Startup peak, rank 0 amplification |
| forward / backward | Activations, aggregated parameters, gradient buckets | Peak memory, all-gather / reduce-scatter |
| optimizer step | Parameters, gradients, optimizer state | Step time, throughput, synchronization wait |
| checkpoint | full / local / sharded state dict | Save peak, artifact size, restore compatibility |

### Step 3: Screen training-state strategies with gates

A candidate must first satisfy the per-rank memory limit and correctness requirements, then be compared on throughput and communication share. The strategy with the lowest memory is not necessarily the best: higher-stage state sharding may trade frequent aggregation for capacity, so keep `peak_memory_mb`, `throughput`, `step_time_ms`, `communication_ratio`, and failure.

### Step 4: Implement the state ledger, admission, and selection

The problem area splits the project into three mechanism responsibilities: compute the per-rank resident training state at different stages; mark whether a candidate is admitted according to the memory, throughput, and communication gates; and among eligible candidates, prefer the strategy with higher throughput and a lower communication share.

| Function | Mechanism responsibility | Focus of testing |
| --- | --- | --- |
| `training_state_ledger` | Compute the per-rank resident volume of parameters, gradients, and optimizer state by strategy | world size, unknown strategy, shard order |
| `evaluate_candidate` | Apply the memory, throughput, communication, and failure gates | Boundary values, failed runs, multiple unmet reasons |
| `select_training_state_strategy` | Form a strategy conclusion from eligible candidates | No candidates, throughput ordering, communication tie-break |


```python
from copy import deepcopy

```


```python
def training_state_ledger(parameter_mb, gradient_mb, optimizer_mb, world_size, strategy):
    """Compute the per-rank resident state ledger under the specified training-state strategy."""
    if world_size < 1:
        raise ValueError('world_size 必须至少为 1')

    shard_factors = {
        'ddp': (1, 1, 1),
        'zero1': (1, 1, world_size),
        'zero2': (1, world_size, world_size),
        'zero3': (world_size, world_size, world_size),
        'fsdp_full_shard': (world_size, world_size, world_size),
    }
    if strategy not in shard_factors:
        raise ValueError(f'未知训练状态策略：{strategy}')

    # TODO 1: Training-state sharding mechanism - separately compute the per-rank resident volume of parameters, gradients, and optimizer state.
    # parameter_factor, gradient_factor, optimizer_factor = ???
    # parameter_per_rank_mb = ???
    # gradient_per_rank_mb = ???
    # optimizer_per_rank_mb = ???
    resident_state_mb = parameter_per_rank_mb + gradient_per_rank_mb + optimizer_per_rank_mb
    return {
        'strategy': strategy,
        'parameter_per_rank_mb': parameter_per_rank_mb,
        'gradient_per_rank_mb': gradient_per_rank_mb,
        'optimizer_per_rank_mb': optimizer_per_rank_mb,
        'resident_state_mb': resident_state_mb,
    }


def evaluate_candidate(metrics, memory_limit_mb, min_throughput, max_communication_ratio):
    """Judge whether a candidate can enter the decision according to capacity, throughput, communication, and run status."""
    result = deepcopy(metrics)
    # TODO 2: Candidate admission mechanism - check failure, memory, throughput, and communication share item by item.
    # failures = ???
    result['eligible'] = not failures
    result['gate_failures'] = failures
    return result


def select_training_state_strategy(candidates):
    """Select a training-state strategy among the candidates that pass the admission gates."""
    eligible = [item for item in candidates if item['eligible']]
    if not eligible:
        return {'decision': 'reject', 'strategy': None, 'reason': '没有候选通过容量、吞吐与通信门槛'}

    # TODO 3: Strategy selection mechanism - prioritize throughput, then communication share, then peak memory.
    # selected = ???
    return {
        'decision': 'accept',
        'strategy': selected['strategy'],
        'reason': '候选通过准入门槛，并在吞吐、通信占比和峰值显存排序中最优',
    }

```

### Tests


```python
def test_training_state_ledger():
    ddp = training_state_ledger(400, 400, 800, world_size=4, strategy='ddp')
    zero2 = training_state_ledger(400, 400, 800, world_size=4, strategy='zero2')
    zero3 = training_state_ledger(400, 400, 800, world_size=4, strategy='zero3')
    assert ddp['resident_state_mb'] == 1600
    assert zero2['resident_state_mb'] == 700
    assert zero3['resident_state_mb'] == 400
    assert ddp['resident_state_mb'] > zero2['resident_state_mb'] > zero3['resident_state_mb']
    for kwargs in (
        {'world_size': 0, 'strategy': 'ddp'},
        {'world_size': 4, 'strategy': 'pipeline'},
    ):
        try:
            training_state_ledger(400, 400, 800, **kwargs)
            raise AssertionError('非法 world size 或未知策略必须被拒绝')
        except ValueError:
            pass


def test_candidate_gate():
    metrics = {'strategy': 'zero2', 'peak_memory_mb': 9000, 'throughput': 110, 'communication_ratio': 0.22, 'failure': None}
    accepted = evaluate_candidate(metrics, memory_limit_mb=10000, min_throughput=100, max_communication_ratio=0.25)
    rejected = evaluate_candidate(metrics, memory_limit_mb=8000, min_throughput=120, max_communication_ratio=0.20)
    assert accepted['eligible'] is True
    assert rejected['eligible'] is False
    assert set(rejected['gate_failures']) == {'memory', 'throughput', 'communication'}
    runtime_failed = evaluate_candidate({**metrics, 'failure': 'oom'}, 10000, 100, 0.25)
    assert runtime_failed['eligible'] is False
    assert runtime_failed['gate_failures'] == ['runtime']


def test_strategy_selection():
    candidates = [
        {'strategy': 'ddp', 'eligible': False, 'throughput': 130, 'communication_ratio': 0.12, 'peak_memory_mb': 15000},
        {'strategy': 'zero2', 'eligible': True, 'throughput': 112, 'communication_ratio': 0.20, 'peak_memory_mb': 9000},
        {'strategy': 'zero3', 'eligible': True, 'throughput': 105, 'communication_ratio': 0.31, 'peak_memory_mb': 7000},
    ]
    decision = select_training_state_strategy(candidates)
    assert decision['strategy'] == 'zero2'
    assert select_training_state_strategy([])['decision'] == 'reject'


def run_training_state_tests():
    try:
        test_training_state_ledger()
        test_candidate_gate()
        test_strategy_selection()
        print("✅ 训练状态账本、候选准入与策略选择通过基础校验。")
    except NotImplementedError:
        print("请先完成 TODO 代码！")
        raise
    except (AttributeError, NameError, TypeError, ValueError) as e:
        print("代码可能未完成，导致变量未定义")
        raise NotImplementedError("请先完成 TODO 代码！") from e
    except AssertionError as e:
        print(f"❌ 测试失败: {e}")
        raise NotImplementedError("请先完成 TODO 代码！") from e


run_training_state_tests()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code and pass the tests yourself first.<br>
> If you are running in Colab and get stuck without any ideas, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code


```python
def training_state_ledger(parameter_mb, gradient_mb, optimizer_mb, world_size, strategy):
    """Compute the per-rank resident state ledger under the specified training-state strategy."""
    if world_size < 1:
        raise ValueError('world_size 必须至少为 1')
    shard_factors = {
        'ddp': (1, 1, 1),
        'zero1': (1, 1, world_size),
        'zero2': (1, world_size, world_size),
        'zero3': (world_size, world_size, world_size),
        'fsdp_full_shard': (world_size, world_size, world_size),
    }
    if strategy not in shard_factors:
        raise ValueError(f'未知训练状态策略：{strategy}')
    # TODO 1: Training-state sharding mechanism.
    parameter_factor, gradient_factor, optimizer_factor = shard_factors[strategy]
    parameter_per_rank_mb = parameter_mb / parameter_factor
    gradient_per_rank_mb = gradient_mb / gradient_factor
    optimizer_per_rank_mb = optimizer_mb / optimizer_factor
    resident_state_mb = parameter_per_rank_mb + gradient_per_rank_mb + optimizer_per_rank_mb
    return {
        'strategy': strategy,
        'parameter_per_rank_mb': parameter_per_rank_mb,
        'gradient_per_rank_mb': gradient_per_rank_mb,
        'optimizer_per_rank_mb': optimizer_per_rank_mb,
        'resident_state_mb': resident_state_mb,
    }


def evaluate_candidate(metrics, memory_limit_mb, min_throughput, max_communication_ratio):
    """Judge whether a candidate can enter the decision according to capacity, throughput, communication, and run status."""
    result = deepcopy(metrics)
    # TODO 2: Candidate admission mechanism.
    failures = []
    if metrics.get('failure'):
        failures.append('runtime')
    if metrics['peak_memory_mb'] > memory_limit_mb:
        failures.append('memory')
    if metrics['throughput'] < min_throughput:
        failures.append('throughput')
    if metrics['communication_ratio'] > max_communication_ratio:
        failures.append('communication')
    result['eligible'] = not failures
    result['gate_failures'] = failures
    return result


def select_training_state_strategy(candidates):
    """Select a training-state strategy among the candidates that pass the admission gates."""
    eligible = [item for item in candidates if item['eligible']]
    if not eligible:
        return {'decision': 'reject', 'strategy': None, 'reason': '没有候选通过容量、吞吐与通信门槛'}
    # TODO 3: Strategy selection mechanism.
    selected = sorted(
        eligible,
        key=lambda item: (-item['throughput'], item['communication_ratio'], item['peak_memory_mb']),
    )[0]
    return {
        'decision': 'accept',
        'strategy': selected['strategy'],
        'reason': '候选通过准入门槛，并在吞吐、通信占比和峰值显存排序中最优',
    }

```

### Step 5 (Optional): GPU / multi-GPU parallel benchmark

#### 5.1 Environment and fixed workload

This project fixes the model structure, global batch, micro-batch, sequence length, dtype, GPU count, and repeat count, and then compares DDP with the different training-state sharding stages. The strategies and JSON paths for G0, G1, and G2 are declared together in 5.3.

| Category | Fixed and recorded fields | Purpose |
| --- | --- | --- |
| Runtime environment | GPU count, PyTorch / CUDA, NCCL, interconnect topology | Explain communication and per-rank memory |
| workload | Model width / layers, global / micro batch, sequence length, dtype, warmup, repeats | Make strategy results comparable |
| Comparison | G0 baseline, G1 single-strategy candidate, G2 optional extension | Explain the change from each strategy group |
| Output | `RESULT_DIR`, per-group JSON, `summary.json` | Preserve re-measurement, failure, and decision |

```python
# 5.1: Disabled by default; compare only the DDP and FSDP/ZeRO training-state strategies.
RUN_GPU_EXPERIMENT = False
WORLD_SIZE = 2
MODEL_WIDTH = 1024
MODEL_LAYERS = 8
MICRO_BATCH = 1
GRADIENT_ACCUMULATION = 2
SEQ_LEN = 256
DTYPE = 'bf16'
WARMUP = 2
REPEATS = 5
RESULT_DIR = 'benchmarks/results/79_distributed_parallel'
ZERO_STRATEGIES = ['ddp', 'zero1', 'zero2', 'zero3']
SUMMARY_PATH = f'{RESULT_DIR}/summary.json'
print({'run': RUN_GPU_EXPERIMENT, 'world_size': WORLD_SIZE, 'strategies': ZERO_STRATEGIES, 'summary': SUMMARY_PATH})

```

#### 5.2 Multi-GPU environment preflight

Before enabling the experiment, check CUDA, the number of visible GPUs, NCCL, and `torchrun`. The preflight result helps you confirm that subsequent records come from a multi-GPU environment that can be started.

```python
# 5.2: Disabled by default; when enabled, check the conditions required to run the multi-GPU experiment.
GPU_READY = False
if RUN_GPU_EXPERIMENT:
    import shutil
    import torch
    GPU_READY = torch.cuda.is_available() and torch.cuda.device_count() >= WORLD_SIZE and shutil.which('torchrun') is not None
    print({'cuda': torch.cuda.is_available(), 'visible_gpus': torch.cuda.device_count(), 'world_size': WORLD_SIZE, 'torchrun': bool(shutil.which('torchrun')), 'ready': GPU_READY})
else:
    print({'run': False, 'required_gpus': WORLD_SIZE, 'ready': GPU_READY})

```

#### 5.3 Configure experiment groups and JSON paths

G0 is the DDP replication baseline, G1 compares optimizer and gradient sharding, and G2 compares the ZeRO-3/FSDP path where parameters are also sharded. Each strategy keeps its own source JSON, which the project then aggregates into `summary.json`.

```python
# 5.3: Experiment groups and expected sources; actual execution is in 5.4.
EXPERIMENT_GROUPS = {
    'G0': {'purpose': 'ddp_baseline', 'sources': ['zero_ddp.json']},
    'G1': {'purpose': 'optimizer_and_gradient_sharding', 'sources': ['zero_zero1.json', 'zero_zero2.json']},
    'G2': {'purpose': 'full_state_sharding', 'sources': ['zero_zero3.json']},
}
print({'groups': EXPERIMENT_GROUPS, 'result_dir': RESULT_DIR})

```

#### 5.4 Execute and save JSON

Run DDP and each ZeRO stage in turn, save the per-rank memory, step time, throughput, and communication evidence under the same workload, and then aggregate the source JSON.

```python
# 5.4: Run the mechanism experiment and aggregate evidence; disabled by default.
import subprocess
from pathlib import Path

if RUN_GPU_EXPERIMENT and GPU_READY:
    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    result_paths = []
    for strategy in ZERO_STRATEGIES:
        output = Path(RESULT_DIR) / f'zero_{strategy}.json'
        command = ['torchrun', '--standalone', f'--nproc_per_node={WORLD_SIZE}', 'tools/run_zero_stage_benchmark.py', '--strategy', strategy, '--output', str(output), '--width', str(MODEL_WIDTH), '--layers', str(MODEL_LAYERS), '--micro-batch', str(MICRO_BATCH), '--gradient-accumulation', str(GRADIENT_ACCUMULATION), '--seq-len', str(SEQ_LEN), '--warmup', str(WARMUP), '--repeats', str(REPEATS), '--dtype', DTYPE]
        print(' '.join(command))
        subprocess.run(command, check=False)
        result_paths.append(str(output))
    summary_command = ['python', 'tools/aggregate_distributed_evidence.py', '--project', '79', '--output', SUMMARY_PATH] + sum((['--input', path] for path in result_paths), [])
    subprocess.run(summary_command, check=True)
elif RUN_GPU_EXPERIMENT:
    print('多卡预检未通过；请先检查 5.2 的 CUDA、GPU 数和 torchrun 输出。')
else:
    print('GPU benchmark 默认关闭。')

```

#### 5.5 Read results and record evidence

After reading the project summary, first confirm the run status and unified workload of each source, then put the strategy benefit and communication cost into the same record.

```python
# 5.5: Read the project summary. The evidence level of each source is kept in sources.
import json
from pathlib import Path

if Path(SUMMARY_PATH).exists():
    result = json.loads(Path(SUMMARY_PATH).read_text())
    required = {'strategy', 'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
    missing = required - set(result)
    if missing:
        raise ValueError(f'结果 JSON 缺少项目证据字段：{sorted(missing)}')
    print({'decision': result['decision'], 'failure': result['failure'], 'sources': [(item['path'], item['evidence_level'], item['decision']) for item in result.get('sources', [])]})
else:
    print(f'尚无项目汇总结果：{SUMMARY_PATH}')

```

#### 5.6 Interpret results and form a decision

| Read item | Judgment and next step |
| --- | --- |
| Run status | When `failure` is non-empty, first record the startup, OOM, or communication problem, then adjust the experiment conditions |
| Comparable basis | Compare `workload / hardware / strategy` and confirm that the strategy change comes from the intended experiment group |
| Core metrics | Look jointly at per-rank peak memory, slowest-rank step time, throughput, and communication time |
| Project decision | `accept` when the benefit matches the training pressure; `tune` when sharding or batch adjustment is needed; `reject` when the run fails or the benefit is insufficient |
### Analysis

**1. TODO 1: Training-state ledger**

DDP replicates all three kinds of training state; ZeRO-1 shards optimizer state first, ZeRO-2 then shards gradients, and ZeRO-3/FSDP full shard continues to shard parameters. The ledger describes resident state and does not mistakenly count temporary parameter aggregation, activations, or communication buffers as having disappeared.

**2. TODO 2: Candidate admission**

A candidate must pass the run-status, per-rank memory, minimum-throughput, and maximum-communication-share gates at the same time. Keeping all failure reasons makes it possible to distinguish OOM, insufficient throughput, and exposed communication instead of returning only a boolean.

**3. TODO 3: Strategy selection**

First exclude strategies that fail the gates, then sort by throughput, communication share, and peak memory. This order expresses the current project preference; when the business goal changes, change the sorting rule explicitly rather than modifying the measurement results.

## Related Reading

The following materials are arranged as "parallel training mechanism → communication implementation → multi-GPU project validation" to connect this section's memory, throughput, and communication evidence to a real multi-GPU environment.

- [Megatron-LM paper: Efficient Large-Scale Transformer Training](https://arxiv.org/abs/1909.08053)
- [ZeRO paper: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [PyTorch Distributed official documentation](https://pytorch.org/docs/stable/distributed.html)
- [NCCL official repository](https://github.com/NVIDIA/nccl)
- [80 MoE Expert Parallel Benchmark](./80_MoE_Expert_Parallel_Benchmark.md)
- [81 Distributed Inference Project](./81_Distributed_Inference_Project.md)
- [74 Profiling-Driven End-to-End Optimization](./74_Profiling_Driven_End_to_End_Optimization.md)
