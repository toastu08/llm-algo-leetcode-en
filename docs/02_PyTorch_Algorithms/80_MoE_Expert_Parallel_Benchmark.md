# 80. MoE Expert Parallel Benchmark | MoE 专家并行基准
**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `MoE`, `benchmark comparison` | **Audience:** project decision-making practitioners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

This section is the MoE benchmark for communication and parallelism, and it also provides system-specific evidence for Task 4 of the model architecture evolution. It compares three kinds of expert routing: local routing, balanced cross-rank routing, and skewed cross-rank routing. After fixing the number of experts, the token workload, and the router rules, it observes how throughput, all-to-all communication volume, expert load distribution, overflow, and training stability jointly affect the expert parallel choice.

**Keywords:** `MoE`, `expert parallel`, `communication`, `imbalance`, `delivery`

---
## Prerequisite Reading

**Introduction:** First understand MoE routing, load balancing, and the expert parallel dataflow, then compare the three routing forms: local, balanced cross-rank, and skewed cross-rank.
- [06. MoE Router](./06_MoE_Router.md)
- [07. MoE Load Balancing Loss](./07_MoE_Load_Balancing_Loss.md)
- [47. MoE Expert Parallel](./47_MoE_Expert_Parallel.md)
- [46. Communication Profiling with NCCL](./46_Communication_Profiling_with_NCCL.md)

---
### Step 1: From router selection to cross-rank expert execution

06 and 07 answer respectively which expert a token selects and why the model cannot keep favoring a few experts for a long time; when the selected experts are located on different ranks, the tokens must first be dispatched, complete expert computation, and then be combined back to the original order. This section compares three routing forms - local hits, balanced cross-rank, and skewed cross-rank - and observes how the same workload produces different system results.

| Routing form | Where tokens mainly go | First risk to appear | Evidence to record |
|---|---|---|---|
| local | Experts on the same rank | Insufficient local capacity | overflow, expert load, throughput |
| cross-rank balanced | Multiple ranks receive tokens evenly | Fixed all-to-all overhead | dispatch / combine bytes, slowest rank latency |
| cross-rank skewed | A few remote experts receive many tokens | Hotspots, long tails, and overflow stack up | Maximum load, overflow, P95 step time |

### Step 2: How capacity and overflow change the effective work

Each expert can accept only a limited number of tokens in one step. Once the number of times the router selects an expert exceeds its capacity, the extra tokens are dropped, rolled back, or processed later; therefore "more even routing" is not only a training loss objective, it also changes the number of tokens that are actually completed.

| Quantity | Computation protocol | What it explains |
|---|---|---|
| assigned tokens | Number of tokens routed to that expert | The actual allocation of routing |
| capacity | Upper limit of a single expert in the current step | The work that can be executed normally |
| overflow | `max(assigned - capacity, 0)` | Tokens not normally processed by the current expert |
| effective tokens | Sum of `assigned - overflow` | The token count usable for effective throughput |

### Step 3: Put communication, load, and throughput into the same comparison

Cross-rank routing brings two state movements, dispatch and combine. Balanced routing may add fixed communication but avoids a single-expert hotspot; skewed routing, even with a similar average communication volume, may slow the step because of the slowest rank latency and overflow. The comparison should read effective token throughput, communication time, maximum load, and stability together.

The raw throughput of skewed routing may be higher, but overflow reduces the tokens actually completed. The project comparison should use effective throughput and keep the slowest rank, dispatch / combine, and stability, so that speed obtained by dropping work is not misjudged as a benefit.
#### How the project evidence connects

This page turns the observations of the mechanism pages into project evidence: 06 provides the full probability and Top-K allocation, 07 provides the load-balancing training signal, and 46/47 provide the measurement methods of communication and dispatch. The project baseline comes from local routing under the same EP workload, not from the training-state parallel project.

| Input page | Quantity brought into this project | How it is used in 80 |
|---|---|---|
| 06 Router | full probability, Top-K allocation | Explain why tokens go to certain experts |
| 07 Load balancing | average preference, allocation ratio | Judge whether congestion originates from routing skew |
| 46 / 47 | communication time, dispatch / combine | Judge the cost of cross-rank routing |
| local EP baseline | local tokens, capacity, and throughput | Keep the same workload as balanced/skewed cross-rank routing |

### Step 4: CPU code exercise - summarize multiple strategies and make a project judgment

The problem area takes the run records of local, balanced cross-rank, and skewed cross-rank routing as input: it first summarizes workload, capacity, and overflow, then compares communication and effective throughput against the baseline, and finally gives `accept / tune / reject`. The tests cover three mutually constraining conditions: benefit, overflow, and stability.

| TODO | Mechanism responsibility | Test observation |
|---|---|---|
| TODO 1 | Summarize tokens, communication, and overflow | Effective work and the candidate with the highest throughput |
| TODO 2 | Compute changes in throughput, communication, load, and overflow | Whether the benefit is offset by system costs |
| TODO 3 | Make a decision by capacity, stability, and benefit | `accept / tune / reject` and the next step |


```python
from typing import Dict, List

```


```python
# 3 core TODOs: run summary, baseline comparison, project judgment
# Goal: organize capacity, overflow, communication, and effective throughput into a MoE benchmark report

def summarize_moe_parallel_runs(runs: list[dict[str, float]]) -> dict[str, object]:
    """TODO 1: summarize the effective work and system cost of multiple routing forms."""
    # total_effective_tokens = ???
    # mean_comm_ms = ???
    # max_overflow = ???
    # best_effective_throughput_run = ???
    raise NotImplementedError("请先完成 TODO 代码！")

def compare_moe_parallel_to_baseline(baseline: dict[str, float], candidate: dict[str, float]) -> dict[str, float]:
    """TODO 2: compute the benefit and cost of the candidate relative to the baseline."""
    # effective_throughput_gain = ???
    # comm_delta_ms = ???
    # overflow_delta = ???
    # imbalance_delta = ???
    raise NotImplementedError("请先完成 TODO 代码！")

def recommend_moe_parallel_run(
    baseline: dict[str, float],
    candidate: dict[str, float],
    max_imbalance: float,
    min_stability: float,
    max_overflow: float = 0.0,
    max_comm_increase_ms: float = 12.0,
) -> dict[str, object]:
    """TODO 3: form a project decision by effective throughput, capacity, communication, and stability."""
    # capacity_ok = ???
    # communication_ok = ???
    # decision = ???
    raise NotImplementedError("请先完成 TODO 代码！")

```


```python
# Test your implementation
def test_moe_parallel_benchmark_template():
    baseline = {'name': 'local', 'comm_ms': 40, 'imbalance': 0.25, 'effective_throughput': 100, 'stability': 0.82, 'overflow': 0, 'effective_tokens': 1000}
    candidate = {'name': 'cross_rank_balanced', 'comm_ms': 48, 'imbalance': 0.12, 'effective_throughput': 128, 'stability': 0.80, 'overflow': 0, 'effective_tokens': 1000}
    skewed = {'name': 'cross_rank_skewed', 'comm_ms': 47, 'imbalance': 0.72, 'effective_throughput': 132, 'stability': 0.80, 'overflow': 280, 'effective_tokens': 720}
    summary = summarize_moe_parallel_runs([baseline, candidate, skewed])
    assert summary['run_count'] == 3
    assert summary['best_effective_throughput_run'] == 'cross_rank_skewed'
    assert summary['total_effective_tokens'] == 2720
    assert summary['max_overflow'] == 280
    comparison = compare_moe_parallel_to_baseline(baseline, candidate)
    assert comparison['comm_delta_ms'] == 8
    assert comparison['imbalance_delta'] == -0.13
    assert comparison['effective_throughput_gain'] == 28
    assert comparison['overflow_delta'] == 0
    assert comparison['stability_delta'] == -0.02
    decision = recommend_moe_parallel_run(baseline, candidate, max_imbalance=0.15, min_stability=0.78)
    assert decision['decision'] == 'accept'
    assert decision['next_action'] == 'promote_to_cluster_eval'
    skewed_decision = recommend_moe_parallel_run(baseline, skewed, max_imbalance=0.15, min_stability=0.78)
    assert skewed_decision['decision'] == 'tune'


test_moe_parallel_benchmark_template()
print('测试通过：MoE 专家并行基准模板可以工作。')

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> First try to complete the code yourself and get the tests to pass.<br>
> If you are running in Colab and get stuck without any idea how to proceed, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
def summarize_moe_parallel_runs(runs: list[dict[str, float]]) -> dict[str, object]:
    """TODO 1: summarize the effective work and system cost of multiple routing forms."""
    if not runs:
        return {'run_count': 0, 'total_effective_tokens': 0, 'mean_comm_ms': 0.0, 'max_overflow': 0.0, 'best_effective_throughput_run': None}
    best = max(runs, key=lambda item: item.get('effective_throughput', item.get('throughput', 0.0)))
    return {
        'run_count': len(runs),
        'total_effective_tokens': sum(item.get('effective_tokens', item.get('tokens', 0.0)) for item in runs),
        'mean_comm_ms': sum(item.get('comm_ms', 0.0) for item in runs) / len(runs),
        'max_overflow': max(item.get('overflow', 0.0) for item in runs),
        'best_effective_throughput_run': best.get('name', 'run'),
    }


def compare_moe_parallel_to_baseline(baseline: dict[str, float], candidate: dict[str, float]) -> dict[str, float]:
    return {
        'comm_delta_ms': candidate.get('comm_ms', 0.0) - baseline.get('comm_ms', 0.0),
        'imbalance_delta': round(candidate.get('imbalance', 0.0) - baseline.get('imbalance', 0.0), 4),
        'effective_throughput_gain': candidate.get('effective_throughput', candidate.get('throughput', 0.0)) - baseline.get('effective_throughput', baseline.get('throughput', 0.0)),
        'overflow_delta': candidate.get('overflow', 0.0) - baseline.get('overflow', 0.0),
        'stability_delta': round(candidate.get('stability', 0.0) - baseline.get('stability', 0.0), 4),
    }


def recommend_moe_parallel_run(
    baseline: dict[str, float],
    candidate: dict[str, float],
    max_imbalance: float,
    min_stability: float,
    max_overflow: float = 0.0,
    max_comm_increase_ms: float = 12.0,
) -> dict[str, object]:
    comparison = compare_moe_parallel_to_baseline(baseline, candidate)
    if (
        comparison['effective_throughput_gain'] > 0
        and candidate.get('imbalance', 10**9) <= max_imbalance
        and candidate.get('stability', -10**9) >= min_stability
        and candidate.get('overflow', 10**9) <= max_overflow
        and comparison['comm_delta_ms'] <= max_comm_increase_ms
    ):
        return {'decision': 'accept', 'reason': '吞吐收益、负载均衡和稳定性都达标', 'next_action': 'promote_to_cluster_eval'}
    if comparison['effective_throughput_gain'] > 0 and candidate.get('stability', -10**9) >= min_stability:
        return {'decision': 'tune', 'reason': '有效吞吐有收益，但容量、负载或通信代价仍需调整', 'next_action': 'refine_router_capacity_or_placement'}
    return {'decision': 'reject', 'reason': '收益不足或训练稳定性不达标', 'next_action': 'fallback_to_parallel_baseline'}

```

### Step 5 (Optional): GPU / multi-GPU expert parallel mechanism benchmark

#### 5.1 Environment, inputs, and fixed conditions

Fix the token count, hidden size, rank-local expert computation, dtype, GPU count, warmup, and repeats. The benchmark actually executes all-to-all dispatch, local expert GEMM, and the reverse all-to-all combine, and compares uniform and skewed routing.

| Fixed object | Recorded in this section | Role |
| --- | --- | --- |
| workload | token count, hidden size, dtype | Ensure both routings receive the same work |
| distributed environment | world size, GPU, NCCL, PyTorch | Explain the communication path and rank differences |
| execution | rank-local expert, warmup, repeats | Make the slowest rank time re-measurable |
| output | source JSON, summary JSON | Keep failure, evidence level, and project decision |

```python
# 5.1: disabled by default; a real EP mechanism benchmark needs at least two CUDA GPUs.
RUN_GPU_EXPERIMENT = False
WORLD_SIZE = 2
EXPERTS_PER_RANK = 1  # Each rank holds one local expert; the project backend can scale to multiple experts.
TOKENS_PER_RANK = 256
HIDDEN_SIZE = 1024
DTYPE = 'bf16'
WARMUP = 2
REPEATS = 5
RESULT_DIR = 'benchmarks/results/80_moe_dispatch'
ROUTE_MODES = ['balanced', 'skewed']  # Only the routing load distribution changes.
SUMMARY_PATH = f'{RESULT_DIR}/summary.json'
print({'run': RUN_GPU_EXPERIMENT, 'world_size': WORLD_SIZE, 'experts_per_rank': EXPERTS_PER_RANK, 'route_modes': ROUTE_MODES, 'summary': SUMMARY_PATH})

```

#### 5.2 Multi-GPU environment pre-check

Check CUDA, the number of visible GPUs, and `torchrun`, then start the all-to-all routing experiment.

```python
# 5.2: disabled by default; check multi-GPU conditions when enabled.
GPU_READY = False
if RUN_GPU_EXPERIMENT:
    import shutil, torch
    GPU_READY = torch.cuda.is_available() and torch.cuda.device_count() >= WORLD_SIZE and shutil.which('torchrun') is not None
    print({'visible_gpus': torch.cuda.device_count(), 'world_size': WORLD_SIZE, 'ready': GPU_READY})
else:
    print({'run': False, 'required_gpus': WORLD_SIZE})

```

#### 5.3 Configure the experiment groups and JSON paths

G0 and G1 run the same EP path and change only whether tokens are concentrated on a hotspot rank. `G2` is the result slot for a real MoE backend, used to fill in capacity, overflow, and quality evidence.

```python
# 5.3: the JSON of each group is written to RESULT_DIR by 5.4; G2 is reserved for a real MoE backend.
EXPERIMENT_GROUPS = {'G0': 'balanced', 'G1': 'skewed', 'G2': 'real_moe_backend'}
print(EXPERIMENT_GROUPS)

```

#### 5.4 Execute and save the JSON

Run the complete EP mechanism benchmark with the uniform and skewed routing groups, and aggregate the source JSON.

```python
# 5.4: run the uniform and skewed EP comparison and aggregate the results; disabled by default.
import subprocess
from pathlib import Path

if RUN_GPU_EXPERIMENT and GPU_READY:
    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    result_paths = []
    for route_mode in ROUTE_MODES:
        output = Path(RESULT_DIR) / f'{route_mode}.json'
        command = ['torchrun', '--standalone', f'--nproc_per_node={WORLD_SIZE}', 'tools/run_parallel_mechanism_benchmark.py', '--mode', 'ep_dispatch', '--routing', route_mode, '--output', str(output), '--tokens-per-rank', str(TOKENS_PER_RANK), '--hidden-dim', str(HIDDEN_SIZE), '--warmup', str(WARMUP), '--repeats', str(REPEATS), '--dtype', 'bfloat16' if DTYPE == 'bf16' else 'float32']
        print(' '.join(command))
        subprocess.run(command, check=False)
        result_paths.append(str(output))
    summary_command = ['python', 'tools/aggregate_distributed_evidence.py', '--project', '80', '--output', SUMMARY_PATH] + sum((['--input', path] for path in result_paths), [])
    subprocess.run(summary_command, check=True)
elif RUN_GPU_EXPERIMENT:
    print('多卡预检未通过；请先检查 5.2 输出。')
else:
    print('GPU benchmark 默认关闭。')

```

#### 5.5 Read the results and record the evidence

Read the summary JSON, first confirm that the uniform and skewed groups share the same token workload, then jointly compare the load distribution, slowest rank time, communication bytes, and memory; real backend results separately supplement capacity, overflow, and quality.

```python
# 5.5: read the summary result; it keeps the metrics and evidence level of both real EP mechanism benchmark groups.
import json
from pathlib import Path

if Path(SUMMARY_PATH).exists():
    result = json.loads(Path(SUMMARY_PATH).read_text())
    required = {'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
    missing = required - set(result)
    if missing:
        raise ValueError(f'结果 JSON 缺少项目证据字段：{sorted(missing)}')
    print({'decision': result['decision'], 'failure': result['failure'], 'sources': [(item['path'], item['metrics'], item['evidence_level']) for item in result.get('sources', [])]})
else:
    print(f'尚无 dispatch benchmark 结果：{SUMMARY_PATH}')

```

#### 5.6 Interpret the results and form a decision

| Read item | Judgment and next step |
| --- | --- |
| Run status | When `failure` is non-empty, first record the startup, OOM, or all-to-all problem, then adjust the run conditions |
| Comparable protocol | Check the token workload, world size, rank-local expert, dtype, and route mode |
| Mechanism benchmark | Jointly compare the received token distribution, load skew, slowest rank time, dispatch bytes, and peak memory |
| Backend re-measurement | Fill in expert load, capacity, overflow, quality, stability, and end-to-end effective throughput |
| Project decision | The mechanism benchmark first judges the load and communication costs; the real backend then decides `accept / tune / reject` by capacity, overflow, quality, and end-to-end benefit |
### Analysis

This page is now organized around the minimal MoE expert parallel project loop of `measure -> compare -> decide`, rather than comparing throughput and communication cost in isolation.

#### TODO 1

- Implementation: summarize effective tokens, average communication time, and maximum overflow, then find the run with the highest effective throughput.
- Key point: `best_effective_throughput_run` only helps locate the candidate most worth revisiting; it is not the final project conclusion.
- Project significance: only after the workload summary is leveled can the benefits and costs be compared under the same expert parallel setting.

#### TODO 2

- Implementation: uniformly compute `effective_throughput_gain`, `comm_delta_ms`, `imbalance_delta`, `overflow_delta`, and `stability_delta`.
- Key point: higher effective throughput and stability are better, while lower communication cost, load imbalance, and overflow are better, so the metric directions must be unified.
- Project significance: this step turns MoE expert parallel from a "trick demonstration" into a benchmark comparison of "whether throughput, communication, and stability hold together".

#### TODO 3

- Implementation: first reuse the baseline comparison results, then output `accept / tune / reject` by throughput benefit, the imbalance bound, and stability.
- Key point: `tune` mainly corresponds to the case where a throughput benefit has appeared but the router, capacity factor, or communication topology has not yet stabilized together.
- Project significance: the final question of a MoE expert parallel project is "whether this parallel scheme is worth extending to a real cluster", not a single throughput number.

## Related Reading

The following material is arranged as "MoE routing mechanism → expert parallel implementation → communication evidence" to connect this section's load balancing, all-to-all, and throughput trade-offs to real systems.

- [Switch Transformers paper: sparse expert routing](https://arxiv.org/abs/2101.03961)
- [DeepSpeed-MoE paper: Scaling Inference with MoE](https://arxiv.org/abs/2201.05596)
- [MegaBlocks official repository](https://github.com/databricks/megablocks)
- [DeepSpeed official repository](https://github.com/microsoft/DeepSpeed)
- [79 Distributed Parallel Benchmark](./79_Distributed_Parallel_Benchmark.md)
- [81 Distributed Inference Project](./81_Distributed_Inference_Project.md)
- [74 Profiling-Driven End-to-End Optimization](./74_Profiling_Driven_End_to_End_Optimization.md)
