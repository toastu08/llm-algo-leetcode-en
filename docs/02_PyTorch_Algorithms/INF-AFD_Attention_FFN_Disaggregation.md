# INF-AFD. Attention FFN Disaggregation | Attention–FFN 解耦

**Difficulty:** Hard | **Environment:** CPU-first, GPU/backend optional | **Tags:** `inference optimization`, `MoE`, `AFD`, `Serving` | **Audience:** learners of distributed inference and MoE serving

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-AFD_Attention_FFN_Disaggregation.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

In an MoE layer, Attention and FFN / experts share the same layer order, yet they bear different system pressures: Attention holds request state and the KV Cache, while the expert side handles dynamic routing, computation, and All-to-All. AFD deploys the two roles on different worker groups so that they can scale independently; the cost is that every layer must maintain cross-role payloads, request identity, and synchronization relationships.

This section first establishes the roles, data flow, and timeline, then uses a CPU ledger to verify topology, payload, and exposed time. Real gains must be verified in a supported AFD plugin, model wrapper, and multi-GPU environment.

## Prerequisite Reading

- [06. MoE Router](./06_MoE_Router.md): understand how tokens choose experts.
- [46. MoE Expert Parallel](./46_MoE_Expert_Parallel.md): understand dispatch, combine, and All-to-All.
- [INF-SERVING-OVERLAP](./INF-SERVING-OVERLAP_Serving_Overlap_and_State_Handoff.md): understand the difference between total transfer time and exposed time.

### Step 1: Why split Attention and FFN

The Attention side must maintain request scheduling, KV state, and generation order, and its capacity varies with concurrency, context, and cache pressure; the capacity of the FFN / expert side depends mainly on the number of routed tokens, expert load, and compute throughput. Fixing both sides on the same set of ranks forces two different bottlenecks to use the same scaling ratio.

| Role | State or computation held | Main capacity pressure | Typical scaling dimension |
|---|---|---|---|
| Attention | Q/K/V, KV Cache, request metadata, sampling | sequence, concurrency, cache capacity | DP / TP / CP, KV capacity |
| FFN / Experts | Router, Expert MLP, dispatch / combine | routed tokens, expert skew, compute | EP, expert replicas, FFN worker count |
| Connector | activation, routing metadata, FFN output | payload, link, synchronization frequency | sync / async, communication backend |

![Execution roles after Attention–FFN disaggregation](../public/02_PyTorch_Algorithms/inf_afd_architecture.svg)

### Step 2: Cross-role transfer and the execution timeline

Every split layer must send the hidden state after Attention to the FFN side, and then send the FFN output back to the Attention side to continue the residual path. If the Router sits on the Attention side, the top-k expert ids and weights must be attached as well. AFD does not reduce model computation; it changes resource utilization and exposed waiting through a different topology and overlap opportunities.

| Path | Execution relationship | Main advantage | Main risk |
|---|---|---|---|
| Synchronous AFD | A sends → F computes → A waits for the return | Clear ordering, suitable as a correctness baseline | Communication and FFN time are directly exposed |
| Asynchronous AFD | A/F phases of different uBatches overlap | Opportunity to hide transfer or expert computation | Scheduling, buffers, ordering, and graph compatibility are more complex |
| No split | Attention and FFN share workers | No cross-role connector | The two resource classes cannot scale independently |

![Execution timelines of synchronous and asynchronous AFD](../public/02_PyTorch_Algorithms/inf_afd_execution_timeline.svg)

### Step 3: Which gates an AFD candidate must pass

AFD is first of all a deployment candidate, not an optimization to enable by default whenever MoE is present. The model wrapper, the Attention/FFN split point, the Router side, the connector, the rank topology, graph mode, quantization, and output correctness must form one capability matrix; if any condition does not hold, throughput results must not be used to mask semantic or compatibility failures.

| Gate | Question that must be confirmed | Action after failure |
|---|---|---|
| Model | Does the checkpoint architecture have an AFD wrapper | Fall back to ordinary MoE serving |
| Topology | Are the A/F ranks valid and the resources sufficient | Adjust the role ratio or reject the candidate |
| Connector | Do the hardware and communication backend support it | Change the connector; do not extrapolate across environments |
| Execution mode | Are prefill/decode, eager/graph, and uBatch compatible | Use a verified path or disable the corresponding capability |
| Precision | Is the output error between baseline and AFD within the threshold | Reject; do not enter performance ranking |
| Performance | Is the transfer effectively overlapped, and are the experts still skewed | Tune the role ratio, EP, or overlap |

### Step 4: Implement the AFD topology, payload, and exposed-time ledger

This problem uses role topology, hidden state shape, and phase times to reproduce an AFD candidate. Input validation, the report structure, and pressure parameters are already given; you will complete the bidirectional payload, the topology capability check, effective overlap, and rank allocation. The tests cover byte monotonicity, illegal combinations, time bounds, and rank conservation respectively.

| TODO / function | Mechanism completed by the learner | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `estimate_afd_payload_bytes` | Compute the cross-role payload | Account for bidirectional activation and optional routing metadata; use bytes consistently | Payload components and total |
| TODO 2 · `validate_afd_topology` | Check the Attention / FFN topology capability | Roles, ranks, execution mode, and async conditions must be consistent | Feasible topologies and per-item failure reasons |
| TODO 3 · `estimate_afd_time_ms` | Compute exposed time | Effective overlap must not exceed the budget or the overlapable interval | Time lower bound, upper bound, and edge cases |
| TODO 4 · `allocate_afd_ranks` | Allocate role ranks by pressure | Reserve at least one rank for each of the two roles; the total stays unchanged | Different pressure ratios and illegal world sizes |

```python
from dataclasses import dataclass
from typing import Dict, List

```


```python
@dataclass(frozen=True)
class AFDTopology:
    """Describe the execution topology of the two worker classes, Attention and FFN."""

    world_size: int
    attention_ranks: int
    ffn_ranks: int
    mode: str = 'sync'
    stage: str = 'decode'
    graph_enabled: bool = False


def estimate_afd_payload_bytes(
    tokens: int,
    hidden_size: int,
    split_layers: int,
    dtype_bytes: int,
    *,
    top_k: int = 0,
    router_on_attention: bool = False,
) -> Dict[str, int]:
    """Estimate the payload transferred across the A/F role boundary in one forward pass."""
    if min(tokens, hidden_size, split_layers, dtype_bytes) <= 0 or top_k < 0:
        raise ValueError('shape and dtype values must be positive; top_k cannot be negative')
    one_way_activation = tokens * hidden_size * dtype_bytes * split_layers
    # ==========================================
    # TODO 1 (cross-role payload): compute the bidirectional activation and the optional routing metadata.
    # Note: the bidirectional activation includes the A→F hidden state and the F→A FFN output;
    # when the Router is on the A side, each top-k entry is estimated as an int32 expert id + dtype weight for now.
    # ==========================================
    # activation_bytes = ???  # Bidirectional activation bytes across all split layers.
    # routing_bytes = ???  # Routing metadata bytes added when the Router is on the Attention side.
    return {
        'activation_bytes': activation_bytes,
        'routing_bytes': routing_bytes,
        'total_bytes': activation_bytes + routing_bytes,
    }


def validate_afd_topology(topology: AFDTopology) -> List[str]:
    """Return the topology and execution-mode problems that block a candidate from entering the real experiment."""
    failures: List[str] = []
    # TODO 2 (capability check): judge the roles, ranks, mode, and async execution conditions.
    # roles_positive = ???  # Both the Attention and FFN sides have at least one rank.
    # ranks_match = ???  # The total ranks of the two sides equal world_size.
    # mode_supported = ???  # mode can only be sync or async.
    # async_contract_supported = ???  # async is true only for the agreed stage when graph is not enabled.
    if not roles_positive:
        failures.append('both roles need positive ranks')
    if not ranks_match:
        failures.append('role ranks must equal world_size')
    if not mode_supported:
        failures.append('unsupported mode')
    if topology.mode == 'async' and not async_contract_supported:
        failures.append('async execution contract is not satisfied')
    return failures


def estimate_afd_time_ms(
    attention_ms: float,
    transfer_to_ffn_ms: float,
    ffn_ms: float,
    transfer_to_attention_ms: float,
    overlap_budget_ms: float,
) -> Dict[str, float]:
    """Compare the fully serial time with the exposed time after subtracting effective overlap."""
    values = [attention_ms, transfer_to_ffn_ms, ffn_ms, transfer_to_attention_ms, overlap_budget_ms]
    if any(value < 0 for value in values):
        raise ValueError('time values cannot be negative')
    serial_ms = sum(values[:4])
    overlapable_ms = transfer_to_ffn_ms + ffn_ms + transfer_to_attention_ms
    # ==========================================
    # TODO 3 (exposed time): effective overlap must not exceed the budget or the overlapable interval.
    # The returned exposed_ms must not be smaller than the dependency time of Attention itself.
    # ==========================================
    # effective_overlap_ms = ???  # Effective time not exceeding the budget and the overlapable interval.
    # exposed_ms = ???  # Critical-path time after subtracting effective overlap from the total serial time.
    return {
        'serial_ms': round(serial_ms, 4),
        'effective_overlap_ms': round(effective_overlap_ms, 4),
        'exposed_ms': round(exposed_ms, 4),
    }


def allocate_afd_ranks(world_size: int, attention_pressure: float, ffn_pressure: float) -> AFDTopology:
    """Allocate ranks to the A/F roles according to the two pressures, ensuring both sides can run."""
    if world_size < 2 or attention_pressure <= 0 or ffn_pressure <= 0:
        raise ValueError('AFD needs at least two ranks and positive pressure values')
    # ==========================================
    # TODO 4 (independent scaling): allocate Attention ranks in proportion to pressure.
    # Note: keep at least one rank on each side, and their sum must equal world_size.
    # ==========================================
    # attention_ranks = ???  # Allocate by pressure and clip to [1, world_size - 1].
    # ffn_ranks = ???  # Remaining ranks, keeping the total conserved.
    return AFDTopology(world_size, attention_ranks, ffn_ranks)

```

### Tests

The tests check the payload ledger, the capability gates, exposed time, and role allocation respectively. On failure, locate the corresponding mechanism first; do not bypass a constraint by changing the output format.


```python
def test_payload_accounting():
    """Verify the byte ledger of the bidirectional activation and routing metadata."""
    base = estimate_afd_payload_bytes(8, 16, 2, 2)
    routed = estimate_afd_payload_bytes(8, 16, 2, 2, top_k=2, router_on_attention=True)
    assert base['activation_bytes'] == 2 * 8 * 16 * 2 * 2
    assert base['routing_bytes'] == 0
    assert routed['total_bytes'] > base['total_bytes']


def test_topology_gate():
    """Verify rank conservation and the async stage / graph restrictions."""
    assert validate_afd_topology(AFDTopology(8, 4, 4)) == []
    assert validate_afd_topology(AFDTopology(8, 4, 3))
    assert validate_afd_topology(AFDTopology(8, 4, 4, mode='async', stage='decode'))
    assert validate_afd_topology(AFDTopology(8, 4, 4, mode='async', stage='prefill', graph_enabled=True))


def test_exposed_time_bounds():
    """Verify that overlap only reduces the overlapable interval and cannot eliminate the Attention dependency."""
    no_overlap = estimate_afd_time_ms(4, 1, 6, 1, 0)
    overlapped = estimate_afd_time_ms(4, 1, 6, 1, 5)
    saturated = estimate_afd_time_ms(4, 1, 6, 1, 99)
    assert no_overlap['exposed_ms'] == 12
    assert overlapped['exposed_ms'] == 7
    assert saturated['exposed_ms'] == 4


def test_rank_allocation():
    """Verify that role allocation responds to pressure changes while preserving rank conservation."""
    balanced = allocate_afd_ranks(8, 1, 1)
    attention_heavy = allocate_afd_ranks(8, 3, 1)
    assert balanced.attention_ranks + balanced.ffn_ranks == 8
    assert attention_heavy.attention_ranks > balanced.attention_ranks
    assert min(attention_heavy.attention_ranks, attention_heavy.ffn_ranks) >= 1


def test_afd_mechanisms():
    """Run all four groups of AFD mechanism tests."""
    try:
        test_payload_accounting()
        test_topology_gate()
        test_exposed_time_bounds()
        test_rank_allocation()
        print('✅ AFD 机制测试通过：载荷、拓扑、暴露时间与角色分配均符合预期。')
    except (NameError, UnboundLocalError) as exc:
        raise NotImplementedError('请根据变量级提示完成 TODO。') from exc


test_afd_mechanisms()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code and get the tests passing on your own first.<br>
> If you get stuck, scroll down to the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
@dataclass(frozen=True)
class AFDTopology:
    """Describe the execution topology of the two worker classes, Attention and FFN."""

    world_size: int
    attention_ranks: int
    ffn_ranks: int
    mode: str = 'sync'
    stage: str = 'decode'
    graph_enabled: bool = False


# TODO 1: Compute the cross-role payload.
def estimate_afd_payload_bytes(tokens, hidden_size, split_layers, dtype_bytes, *, top_k=0, router_on_attention=False):
    if min(tokens, hidden_size, split_layers, dtype_bytes) <= 0 or top_k < 0:
        raise ValueError('shape and dtype values must be positive; top_k cannot be negative')
    one_way_activation = tokens * hidden_size * dtype_bytes * split_layers
    activation_bytes = 2 * one_way_activation
    routing_bytes = tokens * top_k * (4 + dtype_bytes) * split_layers if router_on_attention else 0
    return {'activation_bytes': activation_bytes, 'routing_bytes': routing_bytes, 'total_bytes': activation_bytes + routing_bytes}


# TODO 2: Check the Attention / FFN topology capability.
def validate_afd_topology(topology):
    failures = []
    roles_positive = topology.attention_ranks > 0 and topology.ffn_ranks > 0
    ranks_match = topology.attention_ranks + topology.ffn_ranks == topology.world_size
    mode_supported = topology.mode in {'sync', 'async'}
    async_contract_supported = topology.stage == 'prefill' and not topology.graph_enabled
    if not roles_positive:
        failures.append('both roles need positive ranks')
    if not ranks_match:
        failures.append('role ranks must equal world_size')
    if not mode_supported:
        failures.append('unsupported mode')
    if topology.mode == 'async' and not async_contract_supported:
        failures.append('async execution contract is not satisfied')
    return failures


# TODO 3: Compute exposed time.
def estimate_afd_time_ms(attention_ms, transfer_to_ffn_ms, ffn_ms, transfer_to_attention_ms, overlap_budget_ms):
    values = [attention_ms, transfer_to_ffn_ms, ffn_ms, transfer_to_attention_ms, overlap_budget_ms]
    if any(value < 0 for value in values):
        raise ValueError('time values cannot be negative')
    serial_ms = sum(values[:4])
    overlapable_ms = transfer_to_ffn_ms + ffn_ms + transfer_to_attention_ms
    effective_overlap_ms = min(overlap_budget_ms, overlapable_ms)
    exposed_ms = serial_ms - effective_overlap_ms
    return {'serial_ms': round(serial_ms, 4), 'effective_overlap_ms': round(effective_overlap_ms, 4), 'exposed_ms': round(exposed_ms, 4)}


# TODO 4: Allocate role ranks by pressure.
def allocate_afd_ranks(world_size, attention_pressure, ffn_pressure):
    if world_size < 2 or attention_pressure <= 0 or ffn_pressure <= 0:
        raise ValueError('AFD needs at least two ranks and positive pressure values')
    raw_attention = round(world_size * attention_pressure / (attention_pressure + ffn_pressure))
    attention_ranks = min(world_size - 1, max(1, raw_attention))
    ffn_ranks = world_size - attention_ranks
    return AFDTopology(world_size, attention_ranks, ffn_ranks)

```

### Analysis

**TODO 1: Payload ledger**
- The base payload contains the A→F hidden state and the F→A FFN output, so the activation is twice the one-way payload.
- The top-k ids and weights are attached only when the Router is on the Attention side; this estimate is used to compare candidates and does not replace the real serialized byte count of the connector.

**TODO 2: Capability gates**
- Both the A/F sides must have a positive number of ranks, and the total number of role ranks must equal the world size.
- The stage, graph, and connector restrictions must come from the current capability matrix; the async rule in the test is an explicit experiment contract, not a permanent API promise.

**TODO 3: Exposed time**
- Effective overlap is bounded jointly by the budget and the overlapable interval.
- Even if the transfer and FFN are fully covered by other work, the Attention dependency of the current request still forms the time lower bound.

**TODO 4: Role allocation**
- Produce a first version of the rank plan in proportion to pressure, then re-measure with real utilization, queueing, and expert load.
- The rank plan is not a performance conclusion; it is only a candidate for entering the backend experiment.

### Step 5: Optional multi-GPU/backend experiment

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether splitting A/F can hide communication and improve serving metrics under the same hardware budget | Payload, topology, exposed time, and rank conservation | Actual plugin hit, output correctness, transfer/exposed time, TTFT, TPOT, and throughput |

#### 5.1 Environment and fixed workload

Use the `INF-VLLM-011-CU128` serving Profile, and additionally fix a compatible AFD plugin, MoE checkpoint, and connector. The experiment needs at least two independent role groups; for the first setup see the [inference optimization experiment Quickstart](../topic_discussion/inference_optimization/quickstart.md), and for the experiment identity and current evidence see the [inference optimization experiment asset table](../topic_discussion/inference_optimization/experiment_assets.md). Switch to `real_gpu` only after the health checks, model revision, and output-correctness preflight of both endpoints pass.

| Configuration layer | Fixed convention of this experiment | Modification rule |
| --- | --- | --- |
| Runtime environment | Same total GPU budget; two endpoints, ordinary MoE and AFD | Do not merge old results after the plugin, connector, or GPU count changes |
| Model / input | Same checkpoint revision, request set, dtype, and output constraints | The model must be supported by the current plugin capability matrix |
| Paired variable | Ordinary MoE → AFD sync/async | Change only the A/F split and the corresponding execution mode |
| Measurement | Output correctness, transfer/exposed time, TTFT, TPOT, throughput | Reject the performance comparison directly when the path is unconfirmed or the outputs differ |
| Result | baseline/candidate JSON and a unique run label | A formal re-measurement must not overwrite historical results |


```python
RUN_MODE = 'dry_run'  # Default dry_run: only register the plan; set to real_gpu to access the two ready endpoints.
RUN_LABEL = 'default'  # Default value default; for a formal re-measurement use a unique label to avoid overwriting old results.
PROFILE_ID = 'INF-VLLM-011-CU128'  # Default Serving Profile; a compatible AFD plugin still has to be installed and pinned separately.
AFD_MODEL_ID = ''  # Default empty: execution is disabled; enter a checkpoint@revision explicitly supported by the plugin.
AFD_BASELINE_URL = 'http://127.0.0.1:8000'  # Default ordinary MoE vLLM endpoint.
AFD_CANDIDATE_URL = 'http://127.0.0.1:8100'  # Default AFD candidate endpoint.
AFD_WORKLOAD = 'benchmarks/workloads/fixed.jsonl'  # Default fixed request set; results are not directly mergeable after a change.
AFD_NUM_PROMPTS = 16  # Default 16 requests; increasing it lengthens the run and raises queueing pressure.
AFD_MAX_TOKENS = 64  # Default at most 64 tokens generated per request.
AFD_CONCURRENCY = 4  # Default concurrency 4; adjusting it requires recording queueing and tail latency as well.
AFD_RESULT_DIR = 'benchmarks/results/inf_afd'  # Default repository-relative result directory.

```

#### 5.2 Execute and save JSON

Run the ordinary MoE and AFD endpoints in sequence with the same request order. The execution unit consumes only the 5.1 configuration and writes failures, service metrics, and normalized results into separate JSON files.


```python
if RUN_MODE == 'real_gpu':
    if not AFD_MODEL_ID:
        raise ValueError('必须填写 AFD plugin 当前支持的模型及 revision。')
    from pathlib import Path
    from tools.inference_project_runtime import locate_repo_root, run_backend_benchmark

    root = locate_repo_root()
    result_dir = root / AFD_RESULT_DIR
    result_dir.mkdir(parents=True, exist_ok=True)
    common = dict(
        project='INF-AFD', model=AFD_MODEL_ID, workload=AFD_WORKLOAD,
        num_prompts=AFD_NUM_PROMPTS, max_tokens=AFD_MAX_TOKENS,
        concurrency=AFD_CONCURRENCY, warmup=1, repeats=1, backend='vllm',
    )
    baseline = run_backend_benchmark(
        base_url=AFD_BASELINE_URL, label='moe_baseline',
        output=result_dir / f'{RUN_LABEL}_baseline.json', cache_policy='backend_default', **common,
    )
    candidate = run_backend_benchmark(
        base_url=AFD_CANDIDATE_URL, label='afd_candidate',
        output=result_dir / f'{RUN_LABEL}_afd_candidate.json', cache_policy='backend_default', **common,
    )
    print({'baseline': baseline['metrics'], 'candidate': candidate['metrics']})
else:
    print('AFD backend 实验未启动：先完成 plugin 能力矩阵、服务健康检查和正确性验证。')

```

#### 5.3 Read the results

Read only the two results saved by 5.2, and first display the run status, failures, workload, core metrics, evidence level, and decision. The plugin revision, model wrapper, A/F ranks, connector, stage, graph, and quantization state must exist in the formal results or the companion manifest; when the fields are incomplete, do not compare performance.


```python
import json
from pathlib import Path

result_dir = Path(AFD_RESULT_DIR)
summaries = []
for role, name in (
    ('baseline', f'{RUN_LABEL}_baseline.json'),
    ('candidate', f'{RUN_LABEL}_afd_candidate.json'),
):
    path = result_dir / name
    if not path.exists():
        summaries.append({'role': role, 'status': 'not_run', 'path': str(path)})
        continue
    report = json.loads(path.read_text(encoding='utf-8'))
    required = {'workload', 'metrics', 'normalized_result'}
    missing = sorted(required - set(report))
    summaries.append({
        'role': role,
        'status': 'invalid' if missing else 'completed',
        'failure': report.get('failure'),
        'workload': report.get('workload'),
        'metrics': report.get('metrics'),
        'evidence_level': report.get('evidence_level'),
        'decision': report.get('decision'),
        'missing_fields': missing,
        'path': str(path),
    })

summaries

```

#### 5.4 Interpret the results and make a decision

First check whether both result groups succeeded and used the same model, input, dtype, and total GPU budget, then confirm that the AFD plugin, connector, and role topology were actually hit. Compare exposed transfer, TTFT, TPOT, and throughput only after output correctness passes.

There is currently no registered real multi-GPU snapshot for this page, so the conclusion remains "to be verified". The next step is to generate results under a unique label with a fixed plugin and checkpoint, and decide whether to keep, tune, or reject based on correctness and exposed time.

| Observation | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and convention | `failure`, workload, model, total GPU | To be verified | If the two groups use different conventions, re-run first and do not enter the performance comparison |
| Mechanism and path | plugin, wrapper, A/F ranks, connector, stage | To be verified | Reject the candidate when the AFD path is not hit |
| Correctness | output error, completion status | To be verified | Stop when the threshold is exceeded; do not use throughput to mask a semantic failure |
| Resources and performance | transfer/exposed time, TTFT, TPOT, throughput | To be verified | Observe whether communication is really hidden and whether the bottleneck moves |
| Evidence and decision | `evidence_level`, `decision`, next step | `tune` | Enter the real multi-GPU paired re-measurement after fixing the environment |

## Related Reading

- [vLLM AFD Plugin](https://github.com/vllm-project/afd-plugin)
- [MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://arxiv.org/abs/2504.02263)
- [39: Heterogeneous PD and Serving Tiers](./39_Hetero_PD_and_Serving_Tiers.md)
- [48: Communication Hotspot Attribution and Mitigation](./48_Communication_Hotspots_and_Mitigation.md)
