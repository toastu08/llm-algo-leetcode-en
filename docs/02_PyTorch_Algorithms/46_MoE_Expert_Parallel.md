# 46. MoE Expert Parallel | MoE 专家并行

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `MoE`, `Expert Parallel`, `All-to-All` | **Audience:** Learners of parallel communication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/46_MoE_Expert_Parallel.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

MoE is not simply "making the parameters more numerous"; what is really hard is that after tokens are routed to different experts, the experts are usually distributed across different devices, so both training and inference introduce extra communication, load imbalance, and capacity overflow. In other words, once MoE reaches the multi-device stage, what it faces is no longer just a model-structure problem but a typical parallelism and communication problem.

The router decides which experts each token enters, and the load-balancing mechanism constrains expert selection from being skewed over the long term. This section continues to track what happens to the routing results once they enter a multi-device system: how tokens are dispatched, which tokens cross ranks, how hotspots cause capacity overflow, and why expert outputs must be combined back in the original token order.

This section compares different expert placements and routing distributions: with the same number of tokens, uniform, local-hit, and cross-device skewed routing produce different overflow, communication bytes, and long-tail risks.

**Keywords:** `expert parallel`, `dispatch`, `all-to-all`

---

## Prerequisite Reading

**Introduction:** Before entering this section, first be able to explain how the Router selects experts and how load balancing constrains the selection, then observe how dispatch and all-to-all communication arise once experts are spread across devices.

- [06. MoE Router](./06_MoE_Router.md)
- [07. MoE Load Balancing Loss](./07_MoE_Load_Balancing_Loss.md)
---
### Step 1: From MoE routing to Expert Parallel

The sparse activation of MoE makes each token compute only a few experts. Expert Parallel then distributes the experts across different ranks: if an expert selected by the router is not on the source rank of the token, the token representation must first be sent there; after the expert finishes computing, the results still have to be combined back in the original token order.

This chain introduces three kinds of variables at the same time: **the routing distribution** determines the expert load, **capacity** determines whether overflow occurs, and **expert placement** determines how many tokens need cross-device all-to-all. Together they determine whether sparse computation really brings a system benefit.

![MoE expert parallelism overview](../public/02_PyTorch_Algorithms/46_expert_parallel_overview.svg)

### Step 2: Routing, capacity, and token dispatch

The `routes` of each token give the top-k expert candidates. The system first counts `expert_loads`, then allocates to each expert the number of routes it can accept according to `capacity_factor`; the part exceeding capacity becomes `overflow`. The accepted routes are split into same-rank and cross-rank categories according to the rank that owns the expert, and only the latter actually need dispatch.

Therefore, the representation size of all routes and the actual cross-rank network transfer must be recorded separately: the former is the logical workload, while only the latter depends on expert placement. In the figure, dispatch and combine are the outbound and return legs of the same round of routing; if a certain expert receives noticeably more tokens, it amplifies both the compute wait and the communication tail of that rank.

![Data flow of MoE dispatch and combine](../public/02_PyTorch_Algorithms/46_dispatch_combine_flow.svg)

### Step 3: Compare routing distributions and expert placement

When comparing expert parallel schemes, three kinds of results must be kept separate: the routing distribution determines how much work each expert bears, the capacity limit determines how many routes can enter expert computation, and expert placement determines how many of the accepted routes need cross-rank transfer. All three together affect the effective token throughput and the slowest rank time.

| Change | What changes first | Quantities to observe together |
|---|---|---|
| Larger top-k | Total routes and expert computation increase | overflow, dispatch bytes, effective token throughput |
| Routing skew | Popular experts and their ranks become the long tail | balance ratio, overflow, longest rank load |
| Larger capacity factor | Fewer tokens are rejected | Reserved space, padding, and wasted computation |
| More localized expert placement | Cross-rank dispatch decreases | Local hit rate, cross-device bytes, and whether the load becomes skewed instead |

### Step 4: CPU mechanism implementation — compare routing, capacity, and expert placement

The problem area first derives expert loads, capacity, and overflow from the routes, then maps experts to logical ranks and distinguishes local from cross-rank tokens. Finally, based on the load, overflow, and cross-rank ratio, it gives `accept / tune / reject`.

| Task and purpose | Known conditions | Completion criteria | Test verification |
| --- | --- | --- | --- |
| TODO 1: Compute capacity and overflow, and judge whether the capacity can hold the current routes | `summarize_expert_parallel` already provides the expert loads and the average load | Obtain the per-expert capacity and the total overflow; empty routes return zero | Uniform, skewed, empty routes, and invalid configuration |
| TODO 2: Judge routing locality, and distinguish local computation from cross-rank dispatch | `summarize_dispatch_locality` already provides the token source and the expert owner | The sum of local and cross-rank routes stays unchanged | Local hit rate and cross-device bytes |
| TODO 3: Combine capacity, load, and communication risk to form a decision | The overflow ratio, load ratio, cross-rank ratio, and thresholds are provided | Return `accept / tune / reject` | Accept, tune, reject, and a high cross-rank ratio |


```python
from collections import Counter
from dataclasses import dataclass
import math
import torch

```


```python
@dataclass
class MoEParallelSummary:
    total_tokens: int
    total_routes: int
    expert_loads: list
    capacity: int
    overflow: int
    logical_route_bytes: int
    balance_ratio: float

@dataclass
class DispatchLocalitySummary:
    total_routes: int
    local_routes: int
    cross_rank_routes: int
    cross_rank_dispatch_bytes: int
    cross_rank_roundtrip_bytes: int
    local_hit_ratio: float


def summarize_expert_parallel(routes, num_experts, hidden_size, bytes_per_elem=2, capacity_factor=1.0):
    """Summarize the expert loads, capacity, overflow, and logical route bytes."""
    if num_experts <= 0 or hidden_size <= 0 or bytes_per_elem <= 0 or capacity_factor <= 0:
        raise ValueError('专家数、hidden_size、元素字节和 capacity_factor 必须为正数')

    counts = Counter()
    total_tokens = len(routes)
    total_routes = 0
    for token_routes in routes:
        for expert_id in token_routes:
            if expert_id < 0 or expert_id >= num_experts:
                raise ValueError('expert id 超出有效范围')
            counts[expert_id] += 1
            total_routes += 1

    expert_loads = [counts.get(expert_id, 0) for expert_id in range(num_experts)]
    average_load = total_routes / num_experts
    # ==========================================
    # TODO 1 (capacity and overflow): derive the capacity limit from the average load and capacity_factor.
    # capacity = ???  # upper limit of routes a single expert can accept, 0 when there are no routes.
    # overflow = ???  # sum of the routes exceeding capacity across all experts.
    # ==========================================
    raise NotImplementedError
    logical_route_bytes = total_routes * hidden_size * bytes_per_elem
    balance_ratio = max(expert_loads) / average_load if average_load else 0.0

    return MoEParallelSummary(
        total_tokens=total_tokens,
        total_routes=total_routes,
        expert_loads=expert_loads,
        capacity=capacity,
        overflow=overflow,
        logical_route_bytes=logical_route_bytes,
        balance_ratio=round(balance_ratio, 3),
    )


def summarize_dispatch_locality(routes, token_source_ranks, expert_owner_ranks, hidden_size, bytes_per_elem=2):
    """Count the local and cross-rank dispatch after expert placement.

    ``token_source_ranks[i]`` is the source rank of the i-th token;
    ``expert_owner_ranks[e]`` is the rank where expert e resides.
    """
    if len(routes) != len(token_source_ranks):
        raise ValueError('每个 token 都需要一个来源 rank')
    if hidden_size <= 0 or bytes_per_elem <= 0:
        raise ValueError('hidden_size 与 bytes_per_elem 必须为正数')
    local_routes = 0
    cross_rank_routes = 0
    for token_idx, token_routes in enumerate(routes):
        source_rank = token_source_ranks[token_idx]
        for expert_id in token_routes:
            if expert_id not in expert_owner_ranks:
                raise ValueError('expert owner 缺少路由到的专家')
            owner_rank = expert_owner_ranks[expert_id]
            # ==========================================
            # TODO 2 (routing locality): decide whether this route needs to cross ranks.
            # is_local = ???  # the source rank equals the expert owner rank.
            # local_routes = ???  # accumulate the number of local routes.
            # cross_rank_routes = ???  # accumulate the number of cross-rank routes.
            # ==========================================
            raise NotImplementedError

    total_routes = local_routes + cross_rank_routes
    return DispatchLocalitySummary(
        total_routes=total_routes,
        local_routes=local_routes,
        cross_rank_routes=cross_rank_routes,
        cross_rank_dispatch_bytes=cross_rank_routes * hidden_size * bytes_per_elem,
        cross_rank_roundtrip_bytes=cross_rank_routes * hidden_size * bytes_per_elem * 2,
        local_hit_ratio=local_routes / total_routes if total_routes else 0.0,
    )


def recommend_moe_parallel_plan(
    summary: MoEParallelSummary,
    locality=None,
    max_accept_balance=1.2,
    max_accept_cross_rank=0.5,
    max_tune_overflow_ratio=0.25,
    max_tune_balance=1.8,
    max_tune_cross_rank=0.9,
) -> str:
    """Return accept / tune / reject based on capacity, load, and the cross-rank ratio."""
    if summary.total_routes == 0:
        return 'reject'
    overflow_ratio = summary.overflow / summary.total_routes
    cross_rank_ratio = (
        locality.cross_rank_routes / locality.total_routes
        if locality is not None and locality.total_routes
        else 0.0
    )
    # ==========================================
    # TODO 3 (joint decision): use explicit thresholds to decide the accept and tune ranges.
    # accept_ready = ???  # no overflow, and the load ratio and cross-rank ratio do not exceed the accept thresholds.
    # tune_ready = ???  # none of the three risks exceeds the tune thresholds.
    # ==========================================
    raise NotImplementedError
    if accept_ready:
        return 'accept'
    if tune_ready:
        return 'tune'
    return 'reject'


def combine_expert_outputs(token_indices, expert_outputs, routing_weights, num_tokens):
    """Combine the weighted outputs of the experts back in the original token order.

    This is the step corresponding to the reverse of dispatch: the top-k expert outputs of the same token are first multiplied by the routing weights,
    and then accumulated into the same token position. The skeleton is provided here so that attention can stay on the three parallel-ledger TODOs.
    """
    if token_indices.ndim != 1 or routing_weights.ndim != 1:
        raise ValueError('token_indices 与 routing_weights 必须是一维')
    if expert_outputs.ndim != 2 or len(token_indices) != len(expert_outputs) or len(token_indices) != len(routing_weights):
        raise ValueError('专家输出、token 索引与路由权重长度必须一致')
    combined = torch.zeros(num_tokens, expert_outputs.size(-1), dtype=expert_outputs.dtype, device=expert_outputs.device)
    combined.index_add_(0, token_indices, expert_outputs * routing_weights.unsqueeze(-1))
    return combined

```

### Test

Run the test below to check whether your parallel load statistics, capacity judgment, and cost estimate are correct.

```python
def test_moe_load_capacity_contract():
    """Uniform routing should produce a capacity and load ledger without overflow."""
    summary = summarize_expert_parallel([[0, 1], [1, 2], [0, 2]], 3, 4)
    assert summary.total_tokens == 3
    assert summary.total_routes == 6
    assert summary.expert_loads == [2, 2, 2]
    assert summary.capacity == 2
    assert summary.overflow == 0
    assert summary.logical_route_bytes == 48
    assert summary.balance_ratio == 1.0

def test_moe_empty_and_invalid_contract():
    """Empty routes return a zero ledger, and an invalid expert id or configuration must fail."""
    empty = summarize_expert_parallel([], 2, 8)
    assert empty.total_routes == 0
    assert empty.capacity == 0
    assert empty.overflow == 0
    for args in [([[2]], 2, 8), ([[0]], 0, 8), ([[0]], 2, 0)]:
        try:
            summarize_expert_parallel(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f'非法配置应抛出 ValueError: {args}')

def test_moe_dispatch_locality_contract():
    """Expert placement should distinguish local hits from token dispatch that must cross ranks."""
    routes = [[0], [1], [0, 1]]
    locality = summarize_dispatch_locality(
        routes=routes,
        token_source_ranks=[0, 1, 0],
        expert_owner_ranks={0: 0, 1: 1},
        hidden_size=8,
    )
    assert locality.total_routes == 4
    assert locality.local_routes == 3
    assert locality.cross_rank_routes == 1
    assert locality.cross_rank_dispatch_bytes == 16
    assert locality.cross_rank_roundtrip_bytes == 32
    assert locality.local_hit_ratio == 0.75

def test_moe_decision_contract():
    """Capacity, load, and the cross-rank ratio should jointly change the parallel decision."""
    balanced = summarize_expert_parallel([[0], [1]], 2, 8)
    tuned = summarize_expert_parallel([[0], [0], [0], [1]], 2, 8)
    rejected = summarize_expert_parallel([[0]] * 10 + [[1]], 2, 8)
    high_cross_rank = DispatchLocalitySummary(10, 2, 8, 128, 256, 0.2)
    assert recommend_moe_parallel_plan(balanced) == 'accept'
    assert recommend_moe_parallel_plan(balanced, high_cross_rank) == 'tune'
    assert recommend_moe_parallel_plan(tuned) == 'tune'
    assert recommend_moe_parallel_plan(rejected) == 'reject'

def test_moe_combine_contract():
    """The top-k expert outputs should be written back by token id and routing weight."""
    combined = combine_expert_outputs(
        token_indices=torch.tensor([0, 0, 1]),
        expert_outputs=torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0]]),
        routing_weights=torch.tensor([0.25, 0.75, 1.0]),
        num_tokens=2,
    )
    assert torch.allclose(combined, torch.tensor([[2.5, 0.0], [0.0, 2.0]]))

test_moe_load_capacity_contract()
test_moe_empty_and_invalid_contract()
test_moe_dispatch_locality_contract()
test_moe_decision_contract()
test_moe_combine_contract()
print('moe expert parallel passed')

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> First try to complete the code yourself and get the tests to pass.<br>
> If you are running in Colab and get stuck without any idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
from collections import Counter
from dataclasses import dataclass
import math
import torch

@dataclass
class MoEParallelSummary:
    total_tokens: int
    total_routes: int
    expert_loads: list
    capacity: int
    overflow: int
    logical_route_bytes: int
    balance_ratio: float

@dataclass
class DispatchLocalitySummary:
    total_routes: int
    local_routes: int
    cross_rank_routes: int
    cross_rank_dispatch_bytes: int
    cross_rank_roundtrip_bytes: int
    local_hit_ratio: float


def summarize_expert_parallel(routes, num_experts, hidden_size, bytes_per_elem=2, capacity_factor=1.0):
    """Summarize the expert loads, capacity, overflow, and logical route bytes."""
    if num_experts <= 0 or hidden_size <= 0 or bytes_per_elem <= 0 or capacity_factor <= 0:
        raise ValueError('专家数、hidden_size、元素字节和 capacity_factor 必须为正数')

    counts = Counter()
    total_tokens = len(routes)
    total_routes = 0
    for token_routes in routes:
        for expert_id in token_routes:
            if expert_id < 0 or expert_id >= num_experts:
                raise ValueError('expert id 超出有效范围')
            counts[expert_id] += 1
            total_routes += 1

    expert_loads = [counts.get(expert_id, 0) for expert_id in range(num_experts)]
    average_load = total_routes / num_experts
    # TODO 1 (capacity and overflow): derive the capacity limit from the average load and capacity_factor.
    capacity = math.ceil(average_load * capacity_factor) if total_routes else 0
    overflow = sum(max(load - capacity, 0) for load in expert_loads)
    logical_route_bytes = total_routes * hidden_size * bytes_per_elem
    balance_ratio = max(expert_loads) / average_load if average_load else 0.0

    return MoEParallelSummary(
        total_tokens=total_tokens,
        total_routes=total_routes,
        expert_loads=expert_loads,
        capacity=capacity,
        overflow=overflow,
        logical_route_bytes=logical_route_bytes,
        balance_ratio=round(balance_ratio, 3),
    )


def summarize_dispatch_locality(routes, token_source_ranks, expert_owner_ranks, hidden_size, bytes_per_elem=2):
    """Count which token routes stay local after expert placement and which need cross-rank dispatch."""
    if len(routes) != len(token_source_ranks):
        raise ValueError('每个 token 都需要一个来源 rank')
    if hidden_size <= 0 or bytes_per_elem <= 0:
        raise ValueError('hidden_size 与 bytes_per_elem 必须为正数')
    local_routes = 0
    cross_rank_routes = 0
    for token_idx, token_routes in enumerate(routes):
        source_rank = token_source_ranks[token_idx]
        for expert_id in token_routes:
            if expert_id not in expert_owner_ranks:
                raise ValueError('expert owner 缺少路由到的专家')
            owner_rank = expert_owner_ranks[expert_id]
            # TODO 2 (routing locality): decide whether this route needs to cross ranks.
            is_local = source_rank == owner_rank
            local_routes += int(is_local)
            cross_rank_routes += int(not is_local)

    total_routes = local_routes + cross_rank_routes
    cross_rank_dispatch_bytes = cross_rank_routes * hidden_size * bytes_per_elem
    return DispatchLocalitySummary(
        total_routes=total_routes,
        local_routes=local_routes,
        cross_rank_routes=cross_rank_routes,
        cross_rank_dispatch_bytes=cross_rank_dispatch_bytes,
        cross_rank_roundtrip_bytes=cross_rank_dispatch_bytes * 2,
        local_hit_ratio=local_routes / total_routes if total_routes else 0.0,
    )


def recommend_moe_parallel_plan(
    summary: MoEParallelSummary,
    locality=None,
    max_accept_balance=1.2,
    max_accept_cross_rank=0.5,
    max_tune_overflow_ratio=0.25,
    max_tune_balance=1.8,
    max_tune_cross_rank=0.9,
) -> str:
    """Return accept / tune / reject based on capacity, load, and the cross-rank ratio."""
    if summary.total_routes == 0:
        return 'reject'
    overflow_ratio = summary.overflow / summary.total_routes
    cross_rank_ratio = (
        locality.cross_rank_routes / locality.total_routes
        if locality is not None and locality.total_routes
        else 0.0
    )
    # TODO 3 (joint decision): use explicit thresholds to decide the accept and tune ranges.
    accept_ready = (
        summary.overflow == 0
        and summary.balance_ratio <= max_accept_balance
        and cross_rank_ratio <= max_accept_cross_rank
    )
    tune_ready = (
        overflow_ratio <= max_tune_overflow_ratio
        and summary.balance_ratio <= max_tune_balance
        and cross_rank_ratio <= max_tune_cross_rank
    )
    if accept_ready:
        return 'accept'
    if tune_ready:
        return 'tune'
    return 'reject'


def combine_expert_outputs(token_indices, expert_outputs, routing_weights, num_tokens):
    """Combine the weighted outputs of the experts back in the original token order."""
    if token_indices.ndim != 1 or routing_weights.ndim != 1:
        raise ValueError('token_indices 与 routing_weights 必须是一维')
    if expert_outputs.ndim != 2 or len(token_indices) != len(expert_outputs) or len(token_indices) != len(routing_weights):
        raise ValueError('专家输出、token 索引与路由权重长度必须一致')
    combined = torch.zeros(num_tokens, expert_outputs.size(-1), dtype=expert_outputs.dtype, device=expert_outputs.device)
    combined.index_add_(0, token_indices, expert_outputs * routing_weights.unsqueeze(-1))
    return combined

```

### Analysis

**TODO 1: Summarize the Expert Parallel routing ledger**

First validate the expert ids, then derive each expert's load from `routes`. The answer uses the average load and `capacity_factor` to obtain the per-expert capacity, then summarizes the overflow and the logical route bytes; the uniform-routing, empty-routing, and invalid-input tests verify the normal, boundary, and failure paths respectively.

**TODO 2: Distinguish local and cross-rank dispatch**

When the source rank equals the expert owner, accumulate a local route; otherwise accumulate a cross-rank route; combine forms the return leg, so the round-trip bytes are twice the outbound bytes. The locality test checks route conservation, the local hit rate, and the byte ledger at the same time.

**TODO 3: Form a joint decision on capacity, load, and communication**

The answer first computes the overflow ratio and the cross-rank ratio, then applies the accept threshold and the tune threshold respectively. The tests cover acceptance without risk, tuning under mild overflow, tuning under an excessively high cross-rank ratio, and rejection under a severe hotspot; the independent test of `combine_expert_outputs` verifies that the top-k outputs are restored by token id and routing weight.
### Step 5 (optional): GPU Expert Parallel mechanism benchmark

The following fixes the token count, hidden size, top-k, capacity factor, and expert placement, executes dispatch → local expert computation → combine in a real NCCL environment, and compares local-heavy, balanced, and skewed routing.

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| How routing load and expert placement change the end-to-end steps of EP | expert load, capacity, overflow, local hit, and cross-device byte ledgers | Compare cross-rank bytes, slowest rank time, overflow, and peak memory under the three routing types |
#### 5.1 Environment and fixed workload

Use at least two GPUs; the following configuration fixes expert placement and the payload of cross-rank dispatch.

| Category | Fields fixed and recorded | Purpose |
| --- | --- | --- |
| Runtime environment | Number of GPUs, PyTorch / CUDA, NCCL, world size | Confirm that all-to-all can start |
| workload | Token count, hidden size, top-k, expert placement, dtype, warmup, repeats | Fix the dispatch scale |
| Control | local-heavy / balanced / skewed routing | Observe locality, balanced communication, and hotspot overflow separately |
| Output | `RESULT_DIR`, `RUN_LABEL` | Save three sets of benchmark JSON and failure separately |


```python
# 5.1: Configure the real Expert Parallel mechanism experiment; not executed by default.
RUN_MODE = 'dry_run'  # Default dry_run; torchrun starts only after switching to real_gpu.
RUN_LABEL = 'default'  # Each formal re-measurement uses a unique label to avoid overwriting historical results.
ENVIRONMENT_PROFILE = 'PAR-CUDA-MECHANISM'  # At least two GPUs, and the Profile pre-check must pass.
WORKLOAD_ID = 'parallel-expert-dispatch'  # Stable workload identity shared by the three routing types.
WORLD_SIZE = 2  # Number of processes and GPUs participating in the NCCL all-to-all.
NUM_EXPERTS = 4  # Fixed number of logical experts.
TOP_K = 2  # Number of experts each token is routed to.
CAPACITY_FACTOR = 1.25  # Amplification factor of the per-expert capacity relative to the average route load.
TOKENS_PER_RANK = 256  # Number of tokens input by each rank.
HIDDEN_SIZE = 1024  # Hidden dimension transferred by each route.
DTYPE = 'bf16'  # Data type of the mechanism benchmark; switch to fp32 when BF16 is unsupported.
RUNNER_DTYPE = 'bfloat16' if DTYPE == 'bf16' else 'float32'
ROUTING_SCENARIOS = ['local_heavy', 'balanced', 'skewed']  # Observe locality, balance, and hotspot separately.
WARMUP = 5  # Number of warm-up rounds before timing.
REPEATS = 20  # Number of repeated rounds for formal timing.
RESULT_DIR = f'benchmarks/results/46_expert_parallel/{RUN_LABEL}'
print({'run_mode': RUN_MODE, 'profile': ENVIRONMENT_PROFILE, 'routing': ROUTING_SCENARIOS, 'world_size': WORLD_SIZE, 'result_dir': RESULT_DIR})

```

#### 5.2 Execute and save the JSON

Once enabled, run the real dispatch, expert matrix computation, and combine for each of the three routing types. Besides the communication payload, also record capacity, overflow, slowest rank time, received token distribution, load skew, and memory.


```python
# 5.2: Run the real EP dispatch—compute—combine benchmark; disabled by default.
if RUN_MODE == 'real_gpu':
    import subprocess
    from pathlib import Path
    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    for routing in ROUTING_SCENARIOS:
        result_path = str(Path(RESULT_DIR) / f'{routing}.json')
        command = [
            'torchrun', '--standalone', '--nproc_per_node', str(WORLD_SIZE),
            'tools/run_parallel_mechanism_benchmark.py', '--mode', 'ep_dispatch',
            '--tokens-per-rank', str(TOKENS_PER_RANK), '--hidden-dim', str(HIDDEN_SIZE),
            '--num-experts', str(NUM_EXPERTS), '--top-k', str(TOP_K),
            '--capacity-factor', str(CAPACITY_FACTOR),
            '--routing', routing, '--dtype', RUNNER_DTYPE,
            '--run-label', RUN_LABEL, '--workload-id', WORKLOAD_ID,
            '--warmup', str(WARMUP), '--repeats', str(REPEATS), '--output', result_path,
        ]
        subprocess.run(command, check=True)
else:
    print('GPU Expert Parallel benchmark 默认关闭；将 RUN_MODE 改为 real_gpu 后执行。')

```

#### 5.3 Read and validate the results

Read the local-heavy / balanced / skewed results under the same label, and check the common result fields.


```python
# 5.3: Read the three sets of real EP mechanism results.
import json
from pathlib import Path
results = {}
required = {'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
for routing in ROUTING_SCENARIOS:
    path = Path(RESULT_DIR) / f'{routing}.json'
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    missing = required - set(result)
    if missing:
        raise ValueError(f'{routing} 结果 JSON 缺少字段：{sorted(missing)}')
    results[routing] = result
print(results if results else f'尚无 Expert Parallel benchmark 结果：{RESULT_DIR}')

```

#### 5.4 Interpret the results and form a decision

The three sets change only the routing distribution. First exclude failed runs, then compare cross-rank bytes, overflow, slowest rank time, received token distribution, and memory.

| Observation | Conclusion | Follow-up action |
| --- | --- | --- |
| `failure` is non-empty | The environment or the collective did not form valid evidence | Re-run after fixing the multi-process / NCCL setup |
| Cross-rank bytes of local-heavy decrease | Expert placement improves communication locality | Check whether it introduces a new expert load skew |
| overflow, slowest rank time, or load dispersion of skewed increases | The routing hotspot enters the critical path | Adjust capacity, router, or expert placement |
| The fields of all three sets are complete and repeated results are stable | EP mechanism-level evidence is obtained | Re-measure real model throughput and the long tail on the project page |
## Related Reading

After completing the expert load, capacity, overflow, and all-to-all ledgers, you can continue with MoE papers, distributed implementations, and real benchmarks.

- [Switch Transformers original paper](https://arxiv.org/abs/2101.03961)
- [Megatron-LM official repository](https://github.com/NVIDIA/Megatron-LM)
- [79. Distributed Parallel Benchmark](./79_Distributed_Parallel_Benchmark.md)
- [80. MoE Expert Parallel Benchmark](./80_MoE_Expert_Parallel_Benchmark.md)
- [81. Distributed Inference Project](./81_Distributed_Inference_Project.md)
