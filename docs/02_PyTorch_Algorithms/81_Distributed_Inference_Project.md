# 81. Distributed Inference Project | 分布式推理逻辑验证
**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `distributed inference`, `inference serving` | **Audience:** project decision-making practitioners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---
## Section Guide

This section uses the same set of requests to compare three serving forms: full-replica routing, model-parallel instances, and Prefill / Decode disaggregation. First separate the request stages, queues, and handoff cost on the CPU, then take the most valuable candidate to a multi-GPU backend, forming a continuous project from service selection to deployment evidence.

**Keywords:** `distributed inference`, `routing`, `load balance`, `communication cost`, `migration decision`

---
## Prerequisite Reading

**Guide:** First establish a single-GPU inference baseline, then understand request scheduling, model-internal partitioning, and replica routing. This project puts these mechanisms under the same request workload to judge whether migrating to a distributed deployment is worthwhile.
- [66. Inference Performance Comparison](./66_Inference_Performance_Comparison.md)
- [70. Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)
- [49. Parallelism Strategy Selection](./49_Parallelism_Strategy_Selection.md)
- [PAR-REPLICA. Serving Replica Routing](./PAR-REPLICA_Serving_Replica_Routing.md)


---
### Step 1: Choose a distributed serving form from the request stages

A request first processes the prompt in the Prefill stage, then generates token by token in the Decode stage. The most direct way to scale is to add full replicas and route requests to less busy replicas; when long prompts and long decodes contend for the same set of GPUs, Prefill and Decode can also be placed on different workers. The latter design must hand the KV state from the Prefill worker to the Decode worker, and the benefit depends on whether the stage compute difference is larger than the handoff, queueing, and coordination cost.

| Serving form | Object being divided | Main benefit | Cost to observe first |
|:---|:---|:---|:---|
| Full-replica routing | The whole request | Higher concurrency, lower queueing | Replica load imbalance, model replica capacity |
| TP / PP serving instance | Single model execution | Run a large model across GPUs | collective / stage transfer, tail latency |
| Prefill / Decode disaggregation | The two stages of a request | Isolate different compute characteristics | KV handoff bytes, network wait, state consistency |
### Step 2: Define a comparable request workload

Each request records at least prompt tokens, generation tokens, and arrival order. When comparing PD disaggregation, also fix the bytes per token of the KV representation and the number of Prefill / Decode workers; when comparing replica routing, fix the replica count, routing policy, and concurrency cap. Only then can you tell whether a time change comes from the serving form rather than a change in request length or input distribution.

| Field | Purpose | Must be consistent for which strategies |
|:---|:---|:---|
| `prompt_tokens` / `generate_tokens` | Determine Prefill and Decode workload | All comparisons |
| Arrival order and concurrency | Determine queue wait and routing pressure | Replica routing, PD disaggregation |
| `kv_bytes_per_token` | Estimate PD handoff transfer volume | PD disaggregation |
| TP / PP / replicas | Describe the partitioning and replica shape of the serving instance | Distributed candidate |
| backend, dtype, model revision | Keep runtime and model artifact comparable | Real GPU benchmark |
### Step 3: Use stage metrics to judge where the benefit comes from

Replica scaling first looks at queue wait, load, and makespan; PD disaggregation must additionally look at TTFT, TPOT, and KV handoff separately. Merging communication cost into total latency hides the problem: TTFT improves but handoff is too slow, or throughput rises while tail latency increases; these are signals that need continued tuning rather than direct acceptance.

| Metric | Main question answered | Applicable strategies |
|:---|:---|:---|
| TTFT / Prefill time | Whether the prompt reaches the first token faster | All, especially PD disaggregation |
| TPOT / Decode time | Whether the generation stage is slowed by compute or KV memory access | All, especially the Decode worker |
| queue wait / makespan | Whether routing and replicas really raise concurrency | Replica routing, PD disaggregation |
| handoff bytes / handoff time | Whether KV state transfer is exposed on the critical path | PD disaggregation |
| request / token throughput, P95/P99 | Whether the system scales service capacity stably | Real GPU benchmark |
### Step 4: CPU simulation - compare routing, parallelism, and PD handoff

The problem area splits request time into Prefill, Decode, the TP/PP communication proxy, and PD handoff, then uses the same request set to compare full-replica routing, model-parallel instances, and PD disaggregation. The CPU ledger does not predict real GPU time; it helps you identify which candidate group the next real benchmark should measure.

| Function | Mechanism responsibility | Intermediate evidence retained |
|:---|:---|:---|
| `estimate_request_cost` | Estimate Prefill, Decode, and the TP/PP communication proxy separately | TTFT / TPOT proxy, communication time |
| `simulate_distributed_inference` | Assign requests by strategy and accumulate worker load | assignments, queue proxy, makespan |
| `recommend_distributed_inference_run` | Judge latency, load, communication, and throughput together | accept / tune / reject and the next experiment |
#### How mechanism evidence enters the distributed inference project

| Upstream evidence | What it contributes to 81 |
| --- | --- |
| 66 inference baseline | Fixed model, requests, and single-instance latency basis |
| 70 Serving scheduling | queue wait, concurrency, and tail-latency evidence |
| 49 Parallelism strategy selection | TP / PP instance shape and communication constraints |
| PAR-REPLICA replica routing | Request assignment, load, and cache locality |
| 81 project exit | Compare replicas, model-parallel instances, and PD disaggregation and form a migration decision |
Minimal project page artifacts:

| Module | Must record | Purpose |
|:---|:---|:---|
| baseline | workload, single-replica time, route policy | Keep the migration comparison valid |
| candidate | TP/PP logical degree, replica count, communication cost | Explain where the distributed benefit comes from |
| Comparison | makespan, throughput, imbalance, comm cost | Judge whether migration is worthwhile |
| Decision | accept / tune / reject | Output the logic-validation conclusion |

```python
from typing import Dict, List

```


```python
# 3 core TODOs: stage cost ledger, distributed routing simulation, migration decision
# Goal: compare replica routing and communication cost under the same workload; the real PD handoff time is validated in GPU backend results.

def estimate_request_cost(request: Dict[str, int], config: Dict[str, float]) -> Dict[str, float]:
    """Estimate the Prefill, Decode, and communication proxy cost of a single request."""
    # TODO 1: Stage cost ledger.
    # Variable hint: prompt_tokens = request['prompt_tokens']; generate_tokens = request['generate_tokens'].
    # Compute prefill_ms, decode_ms, the TP communication proxy, and the PP stage penalty, then combine them into total_ms.
    raise NotImplementedError("请先完成 TODO 代码！")

def simulate_distributed_inference(
    requests: List[Dict[str, int]], num_replicas: int, config: Dict[str, float]
) -> Dict[str, object]:
    """Aggregate worker load, queueing, and communication cost under least-loaded routing."""
    # TODO 2: Request routing and system ledger.
    # Variable hint: replica_loads = [0.0 for _ in range(num_replicas)]; chosen_replica = min(...).
    # Keep assignments, makespan, queue/communication cost, and the throughput proxy.
    raise NotImplementedError("请先完成 TODO 代码！")

def recommend_distributed_inference_run(
    baseline: Dict[str, float], candidate: Dict[str, float], max_imbalance_ratio: float, max_comm_ratio: float
) -> Dict[str, object]:
    """Form the next experiment decision according to latency, load, and communication cost."""
    # TODO 3: Strategy decision.
    # Variable hint: candidate_makespan, comm_ratio, imbalance_ratio, decision.
    raise NotImplementedError("请先完成 TODO 代码！")

```


```python
# Test your implementation
def test_distributed_inference_project():
    requests = [
        {'prompt_tokens': 128, 'generate_tokens': 64},
        {'prompt_tokens': 64, 'generate_tokens': 32},
    ]
    config = {
        'prefill_ms_per_token': 0.01,
        'decode_ms_per_token': 0.02,
        'comm_ms_per_token': 0.03,
        'pipeline_penalty_ms': 0.25,
        'tp_degree': 2,
        'pp_stages': 1,
    }

    cost = estimate_request_cost(requests[0], config)
    assert round(cost['prefill_ms'], 2) == 1.28
    assert round(cost['decode_ms'], 2) == 1.28
    assert round(cost['comm_ms'], 2) == 0.06
    assert round(cost['total_ms'], 2) == 2.62

    pd_config = {**config, 'serving_mode': 'pd_disaggregated', 'kv_bytes_per_token': 16, 'handoff_base_ms': 0.2, 'handoff_bytes_per_ms': 1024}
    pd_cost = estimate_request_cost(requests[0], pd_config)
    assert pd_cost['handoff_bytes'] == 2048
    assert round(pd_cost['handoff_ms'], 2) == 2.2
    assert round(pd_cost['total_ms'], 2) == 4.82

    summary = simulate_distributed_inference(requests, num_replicas=2, config=config)
    assert summary['routing_strategy'] == 'least_loaded'
    assert summary['assignments'] == [0, 1]
    assert round(summary['single_replica_time_ms'], 2) == 3.93
    assert round(summary['makespan_ms'], 2) == 2.62
    assert round(summary['throughput_req_per_ms'], 4) == 0.7634
    assert round(summary['imbalance_ratio'], 4) == 0.6667
    assert round(summary['comm_cost_ms'], 2) == 0.09

    pd_summary = simulate_distributed_inference(requests, num_replicas=2, config=pd_config)
    assert pd_summary['serving_mode'] == 'pd_disaggregated'
    assert pd_summary['handoff_total_bytes'] == 3072
    assert pd_summary['handoff_total_ms'] > 0

    decision = recommend_distributed_inference_run(
        {'single_replica_time_ms': 3.93},
        summary,
        max_imbalance_ratio=0.8,
        max_comm_ratio=0.05,
    )
    assert decision['decision'] == 'accept'
    assert decision['next_action'] == 'promote_to_real_cluster_check'

    weak_candidate = {
        'single_replica_time_ms': 3.93,
        'makespan_ms': 3.10,
        'imbalance_ratio': 0.9,
        'comm_cost_ms': 0.09,
    }
    weak_decision = recommend_distributed_inference_run(
        {'single_replica_time_ms': 3.93},
        weak_candidate,
        max_imbalance_ratio=0.8,
        max_comm_ratio=0.05,
    )
    assert weak_decision['decision'] == 'tune'

    bad_candidate = {
        'single_replica_time_ms': 3.93,
        'makespan_ms': 4.30,
        'imbalance_ratio': 1.2,
        'comm_cost_ms': 0.40,
    }
    bad_decision = recommend_distributed_inference_run(
        {'single_replica_time_ms': 3.93},
        bad_candidate,
        max_imbalance_ratio=0.8,
        max_comm_ratio=0.05,
    )
    assert bad_decision['decision'] == 'reject'


test_distributed_inference_project()
print('测试通过：分布式推理逻辑验证模板可以工作。')
```

🛑 **STOP HERE** 🛑

Please try to complete the code and pass the tests yourself first. If you are running in Colab and have no ideas yet, continue to the reference answer below.
## Reference Code and Analysis

```python
from typing import Dict, List


def estimate_request_cost(request: Dict[str, int], config: Dict[str, float]) -> Dict[str, float]:
    prompt_tokens = request['prompt_tokens']
    generate_tokens = request['generate_tokens']
    prefill_ms = prompt_tokens * config['prefill_ms_per_token']
    decode_ms = generate_tokens * config['decode_ms_per_token']
    comm_ms = max(config['tp_degree'] - 1, 0) * config['comm_ms_per_token'] * (
        prompt_tokens / 128.0 + generate_tokens / 64.0
    )
    pipeline_ms = max(config['pp_stages'] - 1, 0) * config['pipeline_penalty_ms']
    handoff_bytes = prompt_tokens * config.get('kv_bytes_per_token', 0.0)
    handoff_ms = 0.0
    if config.get('serving_mode', 'replica') == 'pd_disaggregated':
        handoff_ms = config.get('handoff_base_ms', 0.0) + handoff_bytes / config.get('handoff_bytes_per_ms', 1.0)
    total_ms = prefill_ms + decode_ms + comm_ms + pipeline_ms + handoff_ms
    return {
        'prefill_ms': round(prefill_ms, 4),
        'decode_ms': round(decode_ms, 4),
        'comm_ms': round(comm_ms, 4),
        'handoff_bytes': round(handoff_bytes, 4),
        'handoff_ms': round(handoff_ms, 4),
        'total_ms': round(total_ms, 4),
    }


def simulate_distributed_inference(
    requests: List[Dict[str, int]], num_replicas: int, config: Dict[str, float]
) -> Dict[str, object]:
    replica_loads = [0.0 for _ in range(num_replicas)]
    assignments = []
    single_replica_time_ms = 0.0
    comm_cost_ms = 0.0
    handoff_total_ms = 0.0
    handoff_total_bytes = 0.0
    queue_wait_total_ms = 0.0

    for request in requests:
        cost = estimate_request_cost(request, config)
        single_replica_time_ms += cost['total_ms']
        comm_cost_ms += cost['comm_ms']
        handoff_total_ms += cost['handoff_ms']
        handoff_total_bytes += cost['handoff_bytes']
        chosen_replica = min(range(num_replicas), key=lambda idx: replica_loads[idx])
        assignments.append(chosen_replica)
        queue_wait_total_ms += replica_loads[chosen_replica]
        replica_loads[chosen_replica] += cost['total_ms']

    makespan_ms = max(replica_loads) if replica_loads else 0.0
    throughput_req_per_ms = len(requests) / makespan_ms if makespan_ms else 0.0
    min_load = min(replica_loads) if replica_loads else 0.0
    avg_load = sum(replica_loads) / len(replica_loads) if replica_loads else 0.0
    imbalance_ratio = (makespan_ms - min_load) / avg_load if avg_load else 0.0

    return {
        'routing_strategy': 'least_loaded',
        'serving_mode': config.get('serving_mode', 'replica'),
        'assignments': assignments,
        'single_replica_time_ms': round(single_replica_time_ms, 4),
        'makespan_ms': round(makespan_ms, 4),
        'throughput_req_per_ms': round(throughput_req_per_ms, 4),
        'imbalance_ratio': round(imbalance_ratio, 4),
        'comm_cost_ms': round(comm_cost_ms, 4),
        'handoff_total_ms': round(handoff_total_ms, 4),
        'handoff_total_bytes': round(handoff_total_bytes, 4),
        'queue_wait_total_ms': round(queue_wait_total_ms, 4),
    }


def recommend_distributed_inference_run(
    baseline: Dict[str, float], candidate: Dict[str, float], max_imbalance_ratio: float, max_comm_ratio: float
) -> Dict[str, object]:
    baseline_time = baseline.get('single_replica_time_ms', 0.0)
    candidate_makespan = candidate.get('makespan_ms', 0.0)
    comm_ratio = candidate.get('comm_cost_ms', 0.0) / baseline_time if baseline_time else 0.0

    if (
        candidate_makespan < baseline_time
        and candidate.get('imbalance_ratio', 1.0) <= max_imbalance_ratio
        and comm_ratio <= max_comm_ratio
    ):
        return {
            'decision': 'accept',
            'reason': '逻辑时延下降，且负载与通信代价都在可控范围内',
            'next_action': 'promote_to_real_cluster_check',
        }
    if candidate_makespan < baseline_time:
        return {
            'decision': 'tune',
            'reason': '已有逻辑收益，但负载均衡或通信比例还不够稳',
            'next_action': 'refine_routing_or_parallel_degree',
        }
    return {
        'decision': 'reject',
        'reason': 'candidate 没有形成可信的分布式推理收益',
        'next_action': 'fallback_to_single_replica_audit',
    }
```

### Step 5 (Optional): GPU / multi-replica inference benchmark

#### 5.1 Environment, inputs, and fixed conditions

Fix the model, tokenizer, request set, generation length, dtype, GPU count, backend, and routing policy. G0 uses a single-replica baseline; G1 compares multi-replica routing; G2 compares PD disaggregation. Each serving form saves its own JSON, so configuration differences are not hidden inside the same result.

| Fixed object | What this section records | Role |
| --- | --- | --- |
| model contract | model / tokenizer revision, dtype, artifact | Avoid drift in the model and encoded inputs |
| request workload | prompt / output tokens, concurrency, warmup, repeats | Keep the three serving forms comparable |
| distributed layout | replicas, TP/PP, GPUs, and backend | Explain whether the benefit comes from routing or model partitioning |
| output | Per-group JSON, failure, evidence level, decision | Support independent re-measurement and project decisions |

```python
# 5.1: Disabled by default. Each serving form saves its own JSON so that replica and PD results are not mixed together.
RUN_GPU_EXPERIMENT = False
WORLD_SIZE = 2
REPLICAS = 2
TP_DEGREE = 1
PP_STAGES = 1
# 5.3: Choose an installed serving backend and provide a launch command for each experiment group.
BACKEND_ADAPTER = 'vllm'  # Can be changed to 'sglang'; the command syntax follows the adapter.
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
CONCURRENCY = 1
PROMPT_TOKENS = 512
MAX_TOKENS = 64
KV_BYTES_PER_TOKEN = 16384
RESULT_DIR = 'benchmarks/results/81_distributed_inference'
# Fill in the launch and load-test commands of the current backend for G0/G1/G2; each group must write a JSON file with the same name.
EXPERIMENTS = [
    {'name': 'g0_single_replica', 'mode': 'replica', 'replicas': 1, 'tp': 1, 'pp': 1, 'command': []},
    {'name': 'g1_multi_replica', 'mode': 'replica', 'replicas': REPLICAS, 'tp': TP_DEGREE, 'pp': PP_STAGES, 'command': []},
    {'name': 'g2_pd_disaggregated', 'mode': 'pd_disaggregated', 'replicas': REPLICAS, 'tp': TP_DEGREE, 'pp': PP_STAGES, 'command': []},
]
print({'run': RUN_GPU_EXPERIMENT, 'world_size': WORLD_SIZE, 'backend_adapter': BACKEND_ADAPTER, 'experiments': [item['name'] for item in EXPERIMENTS]})

```

#### 5.2 Backend and communication preflight

Check CUDA, visible GPUs, `torchrun`, and the chosen adapter; for PD experiments, also confirm that the Prefill / Decode service endpoints are reachable.

```python
# 5.2: Disabled by default; when enabled, check the multi-GPU and adapter prerequisites for a real service benchmark.
GPU_READY = False
if RUN_GPU_EXPERIMENT:
    import shutil, torch
    GPU_READY = torch.cuda.is_available() and torch.cuda.device_count() >= WORLD_SIZE and shutil.which('torchrun') is not None
    print({'adapter': BACKEND_ADAPTER, 'visible_gpus': torch.cuda.device_count(), 'world_size': WORLD_SIZE, 'ready': GPU_READY})
else:
    print({'run': False, 'adapter': BACKEND_ADAPTER})

```

#### 5.3 Configure G0 / G1 / G2

Fill the launch and load-test commands of the current adapter into each group's `command`; the command must write results to the corresponding JSON path.

```python
# 5.3: Stay disabled by default while the command is empty; enable RUN_GPU_EXPERIMENT after filling in commands.
for experiment in EXPERIMENTS:
    result_path = f"{RESULT_DIR}/{experiment['name']}.json"
    print({'group': experiment['name'], 'mode': experiment['mode'], 'result_path': result_path, 'command_configured': bool(experiment['command'])})

```

#### 5.4 Execute and save JSON

Run the configured real service experiments in the order G0, G1, G2; communication and KV handoff are read directly from the backend results.

```python
# 5.4: Run the configured backend commands by serving form; disabled by default.
import subprocess
from pathlib import Path

if RUN_GPU_EXPERIMENT:
    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    for experiment in EXPERIMENTS:
        if not experiment['command']:
            raise ValueError(f"请为 {experiment['name']} 填写 backend benchmark command，并写入 {RESULT_DIR}/{experiment['name']}.json")
        subprocess.run(experiment['command'], check=True)
        result_path = Path(RESULT_DIR) / f"{experiment['name']}.json"
        if not result_path.exists():
            raise FileNotFoundError(f'真实 benchmark 未写入结果文件：{result_path}')
if not RUN_GPU_EXPERIMENT:
    print('GPU 实验默认关闭；先完成后端启动与通信预检，再采集端到端结果。')

```

#### 5.5 Read results and record evidence

Read each group's JSON and put service latency, queueing, KV handoff, and success rate into the same comparison record.

```python
# 5.5: Accept only real backend results that contain service, queueing, and KV handoff evidence.
import json
from pathlib import Path

required_metric_fields = {'ttft_ms', 'tpot_ms', 'e2e_ms', 'throughput_tokens_per_s', 'p95_ms', 'p99_ms', 'queue_wait_ms', 'kv_handoff_bytes', 'kv_handoff_ms', 'peak_memory_mb', 'success_rate'}
for experiment in EXPERIMENTS:
    result_path = Path(RESULT_DIR) / f"{experiment['name']}.json"
    if not result_path.exists():
        print(f'尚无真实 backend 结果：{result_path}')
        continue
    result = json.loads(result_path.read_text())
    required = {'backend', 'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
    missing = required - set(result)
    if missing:
        raise ValueError(f'{result_path} 缺少项目证据字段：{sorted(missing)}')
    metric_missing = required_metric_fields - set(result['metrics'])
    if metric_missing:
        raise ValueError(f'{result_path} 缺少服务指标：{sorted(metric_missing)}')
    print({'name': experiment['name'], 'metrics': result['metrics'], 'failure': result['failure'], 'decision': result['decision']})

```

#### 5.6 Interpret results and form a decision

| Read item | Judgment and next step |
| --- | --- |
| Run status | When `failure` is non-empty, first record the backend, port, model, or multi-GPU startup information |
| Comparable basis | Check the model revision, token workload, concurrency, dtype, replicas, TP/PP, and backend adapter |
| Core metrics | Look jointly at TTFT, TPOT, E2E, P95/P99, queue wait, KV handoff, throughput, memory, and success rate |
| Project decision | `accept` when the benefit of replicas, model parallelism, or PD disaggregation matches the service goals; `tune` when routing, parallelism, or handoff can still be adjusted; `reject` when failures or tail/transfer cost swallow the benefit |
### Analysis

This page is now organized as the minimal distributed inference migration loop of `estimate -> simulate -> decide`, rather than only a single-GPU logic simulation.

#### TODO 1

- Implementation: first estimate prefill, decode, TP communication, and the PP pipeline penalty separately, then combine them into the total time of a single request.
- Key point: the communication cost and pipeline penalty here are not an exact runtime but a logical estimate that helps judge whether migration may be swallowed by system cost.
- Project meaning: break the request cost apart first, so that later you can explain whether the benefit of distributed inference really comes from parallel speedup or is only an estimation illusion.

#### TODO 2

- Implementation: simulate request assignment under least-loaded routing and aggregate the single-replica total time, makespan, throughput, and imbalance.
- Key point: `single_replica_time_ms` is the baseline of running this batch of requests sequentially on one machine, while `makespan_ms` is the real system completion time after migration.
- Project meaning: this step turns distributed inference from "whether it can be partitioned" into a migration comparison of "whether load, throughput, and communication can hold together".

#### TODO 3

- Implementation: first compare the speedup between the baseline and makespan, then output `accept / tune / reject` according to the imbalance ratio and comm ratio.
- Key point: `tune` mainly corresponds to a migration benefit that already exists, but the routing policy, parallel partitioning degree, or replica configuration has not yet settled together.
- Project meaning: the distributed inference project finally has to answer "whether it is worth migrating to a real cluster", rather than only looking at whether a single logic simulation has a speedup.

## Related Reading

The following materials are arranged as "distributed inference architecture → inference system implementation → multi-GPU evidence" to connect this section's routing, makespan, and communication cost to a real deployment.

- [Megatron-LM paper: Foundations of Large-Scale Transformer Parallel Training and Inference](https://arxiv.org/abs/1909.08053)
- [vLLM official repository](https://github.com/vllm-project/vllm)
- [SGLang official repository](https://github.com/sgl-project/sglang)
- [PyTorch Distributed official documentation](https://pytorch.org/docs/stable/distributed.html)
- [79 Distributed Parallel Benchmark](./79_Distributed_Parallel_Benchmark.md)
- [80 MoE Expert Parallel Benchmark](./80_MoE_Expert_Parallel_Benchmark.md)
- [74 Profiling-Driven End-to-End Optimization](./74_Profiling_Driven_End_to_End_Optimization.md)
