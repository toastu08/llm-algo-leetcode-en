# PT-RL-SYSTEM. Rollout Training and Reward System | 采样、训练与奖励系统

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `post-training`, `RL system`, `resource scheduling` | **Audience:** learners who understand policy updates and need to check trajectory versions and system state

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PT-RL-SYSTEM_Rollout_Training_and_Reward_System.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Online post-training connects trajectory generation, reference-policy computation, reward or verification, parameter updates, and weight distribution into a loop. One role running fast does not mean the system is stable: candidate expansion ratio, batch aggregation, queue growth, state residency, and synchronization failures all change end-to-end capacity.

System comparison first converts the throughput of trajectory generation, reward, and the learner into the same work unit, then checks the state residency, shared-link occupancy, version confirmation, and recovery conditions of each resource pool. A passing ledger means the candidate can enter a real multi-worker experiment; it does not mean a throughput gain has been obtained.

**Keywords:** trajectory generator, learner, colocation, disaggregated deployment, pipeline bottleneck
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [problems and tests in Step 4](#mechanism-practice).

- **GPU measurement:** use [`PT-VERL-CUDA`](../topic_discussion/post_training_optimization/quickstart.md#pt-verl-cuda-quickstart), and run the single-GPU synchronous system experiment from [Step 5](#gpu-experiment).

---
## Prerequisite Reading

**Introduction:** first understand trajectory identity and policy synchronization, then place the algorithm roles into a multi-stage system.

- [Part 02 · PT-ROLLOUT-LIFECYCLE Rollout and Policy Freshness](./PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.md)
- [Part 02 · 16 PPO resources and state](./16_RLHF_PPO_Memory.md)
## Step 1: How much work one prompt produces across the roles

Roles can share a GPU or be split across different resource pools. Before choosing a topology, clarify the state, inputs and outputs, and stage multiplier each role holds. For example, one prompt may generate `G` candidate trajectories, the reward stage processes `G` answers, and the learner waits for several prompts and their candidates to aggregate into one update; these objects cannot all be loosely recorded as one “sample”.

Therefore the system ledger first selects a unified work unit, such as “per prompt group” or “per trajectory”, and then converts the throughput of each stage into the same unit. For example, when each prompt generates 4 trajectories, a rewarder processing 80 trajectories per second is only equivalent to 20 prompt groups per second; if the prompt-group arrival rate is 24 groups per second, the reward queue will still keep growing. The table lists the state and multiplier of each logical role, and the figure continues to show how trajectories, rewards, reference probabilities, and new weights flow; logical roles do not constrain the physical deployment.

| Role | Main resident state | Input and output | Quantity relation |
| --- | --- | --- | --- |
| Trajectory generator | Current policy, KV Cache, sampling state | Prompt → answer, behavior log-probabilities, and policy version | Generates `G` candidates per prompt |
| Reward / verifier | Reward model or rule version | Trajectory → reward, verification state | Usually processed per trajectory |
| Reference policy service | Frozen reference policy | Trajectory → reference log-probabilities | Processed per trajectory as the algorithm requires |
| Learner | Policy, optimizer, gradients, and training state | Qualified batch → new checkpoint | Updates after aggregating multiple prompt groups |
| Artifact coordinator | Version, queue, hash, and recovery state | New artifact → distribution confirmation and active version | Triggers one synchronization per update |

![Post-training system roles and data flow](../public/02_PyTorch_Algorithms/pt_rl_system_topology.svg)
## Step 2: What state and transfer colocated and disaggregated deployments each add

Colocation reduces cross-pool edges but makes the policy, reference model, reward model, and optimizer state compete for the same resource pool; disaggregation allows roles to scale independently but adds trajectory, log-probability, and weight transfer. A hybrid topology is meaningful only after clarifying which high-frequency edges need colocation and which heavy states must be split.

| Candidate | State residency | Added transfer and synchronization | Failure and scheduling cost | Verify first |
| --- | --- | --- | --- | --- |
| Colocated | Multiple model types and training state share a resource pool | Few cross-pool transfers, but stage-to-stage state handoff is still needed | Memory contention, stage switching, and an enlarged failure domain | Per-stage peak memory, switch idle time |
| Disaggregated | Each role resides independently and can scale separately | Trajectories, log-probabilities, rewards, and weights cross pools | Queue backlog, version lag, and cross-pool recovery | Payload rate, confirmation latency, and backlog per edge |
| Hybrid | High-frequency interacting roles are colocated, heavy states are split | Keep only selected cross-pool edges | Complex configuration, with local contention and transfer coexisting | State copies, critical cross-pool edges, and failure switching |
## Step 3: How to screen topologies with unified throughput, transfer occupancy, and hard gates

First, based on the stage multipliers, convert the raw throughput of the sampling, reward, and learning stages into a unified work unit. Let $q_j$ be the raw object throughput of stage $j$, $m_j$ the number of objects each unified work unit needs to process, and $\lambda$ the unified work-unit arrival rate. The stage-equivalent throughput $c_j$, pipeline capacity $C_{pipe}$, and queue margin $s_j$ are:

$$
c_j=\frac{q_j}{m_j}, \qquad C_{pipe}=\min_j c_j, \qquad s_j=c_j-\lambda.
$$

For example, when the unit is a prompt group, the throughput of per-trajectory stages must be divided by the number of candidates per group $G$, while the learning stage is converted by the number of prompt groups consumed per update. $s_j<0$ means the arrival rate exceeds the stage capacity; $s_j=0$ means only ideal flow balance, with no margin to absorb random fluctuations, and cannot prove that a stochastic queue is stable.

For a cross-pool edge $e$, let $z_e$ be the number of bytes per object, $m_e$ the number of objects per work unit, $\lambda_e$ the work-unit frequency of that edge, $B_e$ the effective bandwidth, and $o_e\in[0,1]$ the overlappable fraction. The transfer payload, bandwidth occupancy, and exposed occupancy are:

$$
b_e=z_e m_e\lambda_e, \qquad u_e=\frac{b_e}{B_e}, \qquad x_e=u_e(1-o_e).
$$

Edges sharing the same interconnect domain $f$ contend for bandwidth, so the exposed occupancy within a domain must be summed; different interconnect domains can run in parallel, and the critical interconnect budget takes the maximum of the aggregated values across domains:

$$
X_f=\sum_{e\in f}x_e, \qquad X_{critical}=\max_f X_f.
$$

$X_{critical}$ is still a proxy for the transfer exposure budget after subtracting the overlappable part, and cannot be taken directly as the end-to-end critical-path time.

A candidate deployment first forms three ledgers—resource-pool memory, stage throughput, and cross-pool transfer—and then applies two layers of judgment: memory overrun, unconfirmed version, or a missing recovery path are hard failures; queue growth or excessive transfer exposure indicates a need for tuning. All ledgers passing only means the deployment is worth entering a real multi-worker experiment; it does not mean a throughput gain has been obtained.

![Admission and bottleneck judgment of a candidate topology](../public/02_PyTorch_Algorithms/pt_rl_system_decision.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement the system ledger and candidate admission

The problem area converts stage rates into a unified work unit and keeps the queue margin of each stage; it then builds a per-edge cross-pool transfer ledger and aggregates it by interconnect domain; finally it records hard failures and tuning pressure with structured reasons. The skeleton keeps the input and report shapes, and the learner completes the calculations that change the capacity, transfer, and admission conclusions.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Locate the pipeline bottleneck<br>`pipeline_capacity` | Convert stage-equivalent throughput, and report capacity, bottleneck, margin, and backlog stages | Stage sets match; rates and multipliers are positive; arrival rate is non-negative | Multiplier normalization, tied bottlenecks, stable and backlog stages, and invalid stage mappings |
| TODO 2: Build the cross-pool transfer ledger<br>`transfer_ledger` | Compute per-edge payload and exposed occupancy, then aggregate by shared interconnect domain | Same-pool edge transfer is zero; the same domain adds; independent domains take the maximum; overlap fraction is within 0–1 | Same-pool exclusion, shared-domain accumulation, independent-domain parallelism, critical interconnect domain, and invalid overlap fractions |
| TODO 3: Perform topology admission<br>`evaluate_topology` | Summarize the trigger reasons for memory, version, recovery, queue, and communication | Hard failures take priority over tuning; reasons at the same level cannot be swallowed by the first branch | Acceptance, queue and link tuning, and combined hard failures of memory, synchronization, and recovery |

```python
from typing import Dict, List

```


```python
def pipeline_capacity(stage_rates, arrival_rate, items_per_work_unit):
    """Normalize stage rates to the same work unit and keep the bottleneck and backlog evidence."""
    # ==========================================
    # TODO 1: Compute effective_rates, capacity, queue_margins, bottlenecks, and unstable_stages.
    # One capacity may correspond to multiple bottlenecks; stages with a negative margin must all be kept.
    # ==========================================
    raise NotImplementedError("TODO 1：计算流水线容量与队列余量")

def transfer_ledger(edges, placement):
    """Build a per-edge ledger and aggregate exposed occupancy by shared interconnect domain."""
    # ==========================================
    # TODO 2: Record zero payload for same-pool edges; compute traffic, transfer, and exposed for cross-pool edges.
    # Exposed values in the same fabric are added; critical_fabrics keeps all interconnect domains corresponding to the maximum value.
    # ==========================================
    raise NotImplementedError("TODO 2：建立跨池传输账本")

def evaluate_topology(capacity_report, memory_by_pool, memory_limits, transfer_report, version_sync_ok, recovery_ok, max_exposed_s_per_s=0.1):
    """Return all trigger reasons with the priority reject > tune > accept."""
    # ==========================================
    # TODO 3: Summarize hard_failures and tuning_pressures, then decide decision.
    # The report also keeps over-limit resource pools, backlog stages, and overloaded interconnect domains.
    # ==========================================
    raise NotImplementedError("TODO 3：执行系统拓扑准入")
```

## Tests

The tests verify bottleneck attribution, cross-pool payload, and system admission respectively.

```python
def test_capacity():
    """Multiplier normalization, tied bottlenecks, and backlog stages must be visible at the same time."""
    result = pipeline_capacity(
        {'rollout': 240, 'reward': 160, 'learner': 80}, arrival_rate=70,
        items_per_work_unit={'rollout': 3, 'reward': 2, 'learner': 1},
    )
    assert result['effective_rates'] == {'rollout': 80.0, 'reward': 80.0, 'learner': 80.0}
    assert result['bottlenecks'] == ['learner', 'reward', 'rollout']
    assert result['unstable_stages'] == [] and result['queue_stable'] is True
    balanced = pipeline_capacity({'reward': 80}, 80, {'reward': 1})
    assert balanced['queue_margins'] == {'reward': 0.0} and balanced['queue_stable'] is True
    unstable = pipeline_capacity({'rollout': 120, 'reward': 80}, 90, {'rollout': 1, 'reward': 1})
    assert unstable['unstable_stages'] == ['reward']
    try:
        pipeline_capacity({'rollout': 120}, 20, {'reward': 1})
        raise AssertionError('阶段集合不一致时应失败')
    except ValueError:
        pass
    try:
        pipeline_capacity({'rollout': float('nan')}, 20, {'rollout': 1})
        raise AssertionError('非有限阶段速率应失败')
    except ValueError:
        pass

def test_transfer():
    """Same-pool edges are excluded, shared domains are summed, and independent domains only take part in the maximum comparison."""
    edges = [
        {'source': 'rollout', 'target': 'reward', 'bytes_per_item': 100, 'items_per_work_unit': 2, 'work_units_per_second': 5, 'bandwidth_bytes_per_s': 1000, 'overlap_fraction': 0.5, 'fabric_id': 'pcie-0'},
        {'source': 'learner', 'target': 'rollout', 'bytes_per_item': 1000, 'items_per_work_unit': 1, 'work_units_per_second': 1, 'bandwidth_bytes_per_s': 2000, 'overlap_fraction': 0.0, 'fabric_id': 'pcie-1'},
        {'source': 'reward', 'target': 'learner', 'bytes_per_item': 500, 'items_per_work_unit': 1, 'work_units_per_second': 1, 'bandwidth_bytes_per_s': 2000, 'overlap_fraction': 0.0, 'fabric_id': 'pcie-1'},
        {'source': 'verifier', 'target': 'learner', 'bytes_per_item': 1000, 'items_per_work_unit': 1, 'work_units_per_second': 1, 'bandwidth_bytes_per_s': 2000, 'overlap_fraction': 0.5, 'fabric_id': 'pcie-2'},
    ]
    placement = {'rollout': 'A', 'reward': 'A', 'learner': 'B', 'verifier': 'C'}
    report = transfer_ledger(edges, placement)
    assert report['cross_pool_bytes_per_s'] == 2500
    assert report['fabric_exposed_seconds_per_s'] == {'pcie-1': 0.75, 'pcie-2': 0.25}
    assert report['critical_exposed_seconds_per_s'] == 0.75
    assert report['critical_fabrics'] == ['pcie-1']
    bad_edge = [dict(edges[1], overlap_fraction=1.2)]
    try:
        transfer_ledger(bad_edge, placement)
        raise AssertionError('非法重叠比例应失败')
    except ValueError:
        pass
    inconsistent_fabric = [edges[1], dict(edges[2], bandwidth_bytes_per_s=4000)]
    try:
        transfer_ledger(inconsistent_fabric, placement)
        raise AssertionError('同一互连域使用不同带宽口径时应失败')
    except ValueError:
        pass
    tied = transfer_ledger([edges[1], dict(edges[3], overlap_fraction=0.0)], placement)
    assert tied['critical_fabrics'] == ['pcie-1', 'pcie-2']

def test_gate():
    """Rejection takes priority over tuning, and all trigger reasons at the same level are kept."""
    multipliers = {'rollout': 1, 'reward': 1}
    stable = pipeline_capacity({'rollout': 120, 'reward': 80}, 70, multipliers)
    balanced = pipeline_capacity({'reward': 80}, 80, {'reward': 1})
    assert balanced['queue_margins'] == {'reward': 0.0} and balanced['queue_stable'] is True
    unstable = pipeline_capacity({'rollout': 120, 'reward': 80}, 90, multipliers)
    low_transfer = {'fabric_exposed_seconds_per_s': {'pcie-0': 0.05}, 'critical_exposed_seconds_per_s': 0.05}
    high_transfer = {'fabric_exposed_seconds_per_s': {'pcie-0': 0.20}, 'critical_exposed_seconds_per_s': 0.20}
    accepted = evaluate_topology(stable, {'A': 30}, {'A': 40}, low_transfer, True, True)
    assert accepted['decision'] == 'accept' and accepted['reasons'] == []
    tuned = evaluate_topology(unstable, {'A': 30}, {'A': 40}, high_transfer, True, True)
    assert tuned['decision'] == 'tune'
    assert tuned['reasons'] == ['unstable_queue', 'exposed_transfer']
    assert tuned['unstable_stages'] == ['reward'] and tuned['overloaded_fabrics'] == ['pcie-0']
    rejected = evaluate_topology(stable, {'A': 50}, {'A': 40}, high_transfer, False, False)
    assert rejected['decision'] == 'reject'
    assert rejected['reasons'] == ['memory_limit', 'version_sync', 'recovery_not_ready']
    try:
        evaluate_topology(stable, {'A': float('nan')}, {'A': 40}, low_transfer, True, True)
        raise AssertionError('非有限显存账本应失败')
    except ValueError:
        pass

test_capacity(); test_transfer(); test_gate()
print('✅ 后训练系统机制测试通过')
```

---

🛑 **STOP HERE** 🛑

> Complete the problem area and run the tests first, then view the reference implementation.

---
## Reference Code and Analysis

```python
def pipeline_capacity(stage_rates, arrival_rate, items_per_work_unit):
    import math

    rates = [float(rate) for rate in stage_rates.values()]
    multipliers = [float(value) for value in items_per_work_unit.values()]
    arrival_rate = float(arrival_rate)
    if not stage_rates or any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError('stage rate 必须为正有限数')
    if not math.isfinite(arrival_rate) or arrival_rate < 0:
        raise ValueError('arrival_rate 必须是非负有限数')
    if set(stage_rates) != set(items_per_work_unit) or any(not math.isfinite(value) or value <= 0 for value in multipliers):
        raise ValueError('每个阶段都必须提供正有限工作单位倍率')
    effective_rates = {name: float(rate) / float(items_per_work_unit[name]) for name, rate in stage_rates.items()}
    capacity = min(effective_rates.values())
    bottlenecks = sorted(name for name, rate in effective_rates.items() if math.isclose(rate, capacity, rel_tol=1e-9, abs_tol=1e-12))
    queue_margins = {name: rate - arrival_rate for name, rate in effective_rates.items()}
    unstable_stages = sorted(name for name, margin in queue_margins.items() if margin < 0)
    return {'capacity': capacity, 'effective_rates': effective_rates, 'bottlenecks': bottlenecks, 'queue_margins': queue_margins,
            'unstable_stages': unstable_stages, 'queue_stable': not unstable_stages}

def transfer_ledger(edges, placement):
    import math

    rows, total_bytes, fabric_exposed, fabric_bandwidths = [], 0.0, {}, {}
    for edge in edges:
        source, target = edge['source'], edge['target']
        if source not in placement or target not in placement:
            raise ValueError('每条边的两端都必须登记资源池')
        cross_pool = placement[source] != placement[target]
        overlap = float(edge.get('overlap_fraction', 0.0))
        bandwidth = float(edge['bandwidth_bytes_per_s'])
        if not math.isfinite(overlap) or not math.isfinite(bandwidth) or not 0.0 <= overlap <= 1.0 or bandwidth <= 0:
            raise ValueError('重叠比例须属于 0–1，带宽必须为正有限数')
        bytes_per_item = float(edge['bytes_per_item'])
        items_per_work_unit = float(edge['items_per_work_unit'])
        work_units_per_second = float(edge['work_units_per_second'])
        values = (bytes_per_item, items_per_work_unit, work_units_per_second)
        if any(not math.isfinite(value) for value in values) or bytes_per_item < 0 or items_per_work_unit <= 0 or work_units_per_second < 0:
            raise ValueError('对象字节数和到达率必须有限且非负，工作单位倍率必须为正')
        traffic = bytes_per_item * items_per_work_unit * work_units_per_second if cross_pool else 0.0
        transfer = traffic / bandwidth
        exposed = transfer * (1.0 - overlap)
        total_bytes += traffic
        if cross_pool:
            fabric_id = str(edge.get('fabric_id', '')).strip()
            if not fabric_id:
                raise ValueError('跨池边必须登记 fabric_id')
            previous_bandwidth = fabric_bandwidths.setdefault(fabric_id, bandwidth)
            if not math.isclose(previous_bandwidth, bandwidth, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError('同一 fabric_id 必须使用同一有效带宽口径')
            fabric_exposed[fabric_id] = fabric_exposed.get(fabric_id, 0.0) + exposed
        rows.append(edge | {'cross_pool': cross_pool, 'traffic_bytes_per_s': traffic,
                            'transfer_seconds_per_s': transfer, 'exposed_seconds_per_s': exposed})
    critical_exposed = max(fabric_exposed.values(), default=0.0)
    critical_fabrics = sorted(name for name, value in fabric_exposed.items() if value == critical_exposed) if fabric_exposed else []
    return {'cross_pool_bytes_per_s': total_bytes, 'fabric_exposed_seconds_per_s': fabric_exposed,
            'critical_exposed_seconds_per_s': critical_exposed, 'critical_fabrics': critical_fabrics, 'rows': rows}

def evaluate_topology(capacity_report, memory_by_pool, memory_limits, transfer_report, version_sync_ok, recovery_ok, max_exposed_s_per_s=0.1):
    import math

    max_exposed_s_per_s = float(max_exposed_s_per_s)
    memory_values = [float(value) for value in memory_by_pool.values()] + [float(value) for value in memory_limits.values()]
    transfer_values = [float(value) for value in transfer_report.get('fabric_exposed_seconds_per_s', {}).values()]
    if not math.isfinite(max_exposed_s_per_s) or max_exposed_s_per_s < 0:
        raise ValueError('传输暴露预算必须是非负有限数')
    if any(not math.isfinite(value) or value < 0 for value in memory_values + transfer_values):
        raise ValueError('显存与传输账本必须是非负有限数')
    over_limit_pools = sorted(pool for pool, used in memory_by_pool.items()
                              if pool not in memory_limits or used > memory_limits[pool])
    hard_failures = []
    if over_limit_pools:
        hard_failures.append('memory_limit')
    if not version_sync_ok:
        hard_failures.append('version_sync')
    if not recovery_ok:
        hard_failures.append('recovery_not_ready')

    unstable_stages = sorted(capacity_report.get('unstable_stages', []))
    overloaded_fabrics = sorted(
        name for name, value in transfer_report.get('fabric_exposed_seconds_per_s', {}).items()
        if value > max_exposed_s_per_s
    )
    tuning_pressures = []
    if unstable_stages or not capacity_report['queue_stable']:
        tuning_pressures.append('unstable_queue')
    if overloaded_fabrics or transfer_report['critical_exposed_seconds_per_s'] > max_exposed_s_per_s:
        tuning_pressures.append('exposed_transfer')

    decision = 'reject' if hard_failures else ('tune' if tuning_pressures else 'accept')
    reasons = hard_failures if hard_failures else tuning_pressures
    return {'decision': decision, 'reasons': reasons, 'over_limit_pools': over_limit_pools,
            'unstable_stages': unstable_stages, 'overloaded_fabrics': overloaded_fabrics}
```

### Analysis

#### TODO 1: Compute the pipeline capacity and queue margins

- **Mechanism:** Use the number of objects per work unit to normalize each stage's throughput to the same work unit, and then the slowest stage determines the pipeline capacity.
- **Invariant:** The arrival rate must use the same unit as the stage capacity; an equivalent throughput below the arrival rate at any stage causes a backlog; `queue_stable` in the code means only that the deterministic flow has not exceeded capacity.
- **Test evidence:** The tests cover multiplier normalization, tied bottlenecks, backlog stages, and inconsistent stage mappings.

#### TODO 2: Build the cross-pool transfer ledger

- **Mechanism:** Build a transfer ledger only for cross-resource-pool edges, and aggregate the exposure occupancy after subtracting the overlap by shared interconnect domain.
- **Invariant:** Edges in the same interconnect domain contend for bandwidth and must be summed; independent interconnect domains can run in parallel, and the critical value takes the busiest interconnect domain rather than the sum of all edges.
- **Test evidence:** The tests check same-pool edge exclusion, shared-domain accumulation, independent-domain parallelism, the critical interconnect domain, and invalid overlap fractions.

#### TODO 3: Perform topology admission

- **Mechanism:** Summarize the hard failures of per-pool memory, version confirmation, and recovery capability, then record the tuning pressure of queues and interconnect domains.
- **Invariant:** `reject` takes priority over `tune`; multiple trigger reasons at the same level must all be kept.
- **Test evidence:** The tests cover acceptance, simultaneous queue and link tuning, and simultaneous memory, synchronization, and recovery failures.

<a id="gpu-experiment"></a>

## Step 5: Compare colocated stage time and engine state residency

The CPU exercise converts each role's workload and checks capacity, resource pools, and links; the single-GPU verl experiment records actual stage events and state residency. The release/retain comparison keeps the inputs and update method the same, and focuses on the resource handoff among generation-engine sleep, weight recovery, KV recovery, and the learner.

| Learning question | CPU exercise check | Real evidence needed on GPU |
|:---|:---|:---|
| How much time each stage actually takes | Unify work units by stage multiplier | Generation, probability computation, update, synchronization, and state-switch events; initialization recorded separately |
| Which states compete for the same resource pool | Residency ledger and memory budget checks | Map events to resource samples and distinguish engine release/retain; the whole-card peak difference is not the KV size |
| Which results can be used for later topology experiments | Cross-pool payload, link occupancy, and queue margin | Single-GPU stage and state evidence; cross-pool bandwidth and queue stability require separate multi-worker measurement |

### 5.1 Environment and fixed workload

Use the existing [`PT-VERL-CUDA`](../topic_discussion/post_training_optimization/quickstart.md#pt-verl-cuda-quickstart). It shares the run label with the trajectory-lifecycle page; after explicitly filling in the historical v2 label, you can run 5.1 and 5.3 to read existing results only. If it has not been run yet, preflight with `dry_run` first, then change to `real_gpu` to run 5.1–5.3. This round confirms only pairs whose initial parameters match, and adds no new training or performance search. If only a missing model cache is reported and other environment checks have passed, you can change to `real_gpu` to prepare the fixed revision automatically; training starts only after the CPU checks pass.

| Configuration | Fixed content and operation |
|:---|:---|
| Learner configuration | Set only the mode, the shared label, and the existing verl directory; the result path is derived automatically |
| Model and update | Qwen2.5-0.5B-Instruct, LoRA rank 16; verl built-in supervised loss, one update, the same as the trajectory page |
| Paired variable | Change only `free_cache_engine`; before training, the retain group must match the initial LoRA hash of the release group, and the remaining configuration and thresholds stay unchanged |
| Collection scope | Events use a single-machine monotonic clock; every 0.25 seconds it attempts to sample whole-card and whole-machine occupancy, and a peak missed in a short stage is recorded as null |
| Result target | Check real generation, scoring, update, synchronization, and state recovery; saving memory or raising throughput is not a precondition for passing |


```python
from pathlib import Path
from tools.project_runtime import resolve_project_root

RUN_MODE = "dry_run"  # Default dry_run: preflight only; real execution is allowed only after explicitly changing to real_gpu.
RUN_LABEL = "default"  # Default is default; a formal re-measurement uses a unique label shared by both pages and keeps old results.
VERL_ROOT = Path.home() / "verl-v0.9.1"  # Installed PT-VERL-CUDA; does not create a new environment.

PROJECT_ROOT = resolve_project_root()
RESULT_PATH = PROJECT_ROOT / "benchmarks/results/pt_verl_closure" / f"{RUN_LABEL}.json"
if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError(f"未知运行模式：{RUN_MODE}")
print({"run_mode": RUN_MODE, "run_label": RUN_LABEL, "result_path": str(RESULT_PATH)})

```

### 5.2 Execute the release and retain comparison

The two groups each initialize a verl actor and generation engine, and complete one controlled update and synchronization. Record the actual recovery calls and state labels, and align the control-side stage events with resource samples by the monotonic clock; the actor memory at boundary moments and the whole-card peak from continuous sampling are stored separately.

| Comparison | Fixed or changed | Evidence that must be kept |
|:---|:---|:---|
| Engine release | Enable release/recovery | Sleep stage, weight transfer and recovery calls, stage time, and resource records |
| Engine retain | Disable only release/recovery | Stage and resource records for the same input and update method |
| Pairing check | Same configuration except this switch, same frozen trajectory source | Configuration and source consistency, item-by-item judgment; do not interpret the whole-card peak difference directly as the KV size |


```python
import json
import subprocess
import sys
from tools.verl_mechanism_closure import SCHEMA

if RESULT_PATH.is_file():
    saved = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    if saved.get("schema_version") != SCHEMA or saved.get("run_label") != RUN_LABEL:
        raise RuntimeError("已有文件的格式或运行标签不匹配，请检查结果路径。")
    print(f"读取已有共同结果，不重复运行：{RESULT_PATH}；继续 5.3。")
else:
    command = [sys.executable, "-m", "tools.verl_mechanism_closure",
               "--mode", "preflight" if RUN_MODE == "dry_run" else "run",
               "--verl-root", str(VERL_ROOT), "--run-label", RUN_LABEL,
               "--output", str(RESULT_PATH)]
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode not in ({0, 4} if RUN_MODE == "dry_run" else {0}):
        print(f"结果目录：{RESULT_PATH.parent}；同标签 *_release.log / *_retain.log 保留错误详情。")
        raise RuntimeError("预检或实际执行未完成，请先查看上方具体检查与候选日志，不要直接重复运行。")
    if completed.returncode == 4:
        print("环境检查通过，仅缺模型缓存；改为 real_gpu 后会先准备固定 commit，CPU 核对通过才启动 GPU。")
    elif RUN_MODE == "dry_run":
        print("预检通过后，将 5.1 的 RUN_MODE 改为 real_gpu，再运行 5.1 → 5.2 → 5.3。")

```

### 5.3 Read stage and state results

Read this page's judgments from the shared result: whether both groups completed the update and synchronization, whether actual stage and recovery events were kept, and the sampling coverage. A per-stage peak of null means no usable sample in that stage and is not recorded as zero; this round does not report a steady-state speedup ratio.


```python
import json
from tools.verl_mechanism_closure import read_summary

if RESULT_PATH.is_file():
    saved = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    if saved.get("run_label") != RUN_LABEL:
        raise RuntimeError("结果标签与 5.1 不一致。")
    print(json.dumps(read_summary(RESULT_PATH, "system"), ensure_ascii=False, indent=2))
else:
    print("当前标签尚无 GPU 结果。dry_run 不生成实验结论；实际运行完成后再执行 5.3。")

```

### 5.4 Interpret stage and engine state evidence

[Controlled update v2](../../benchmarks/results/pt_verl_closure/rtx5070ti_verl_mechanism_closure_v2.json) has identical initial parameters in the two groups and identical post-update parameter hashes, and the update and synchronization, stage events, recovery calls, configuration pairing, and resource sampling checks all pass. The stage and engine-state validation on this single local GPU is complete; the whole-card sampling peak during the supervised update stage is 6392 MiB for the release group and 10489 MiB for the retain group.

The release group's whole-run peak is 10086 MiB, which occurs in the initial synchronization stage; the whole-run peak cannot replace the occupancy during the update stage. When no resource is sampled in a short stage, null is kept; whole-card and whole-machine sampling includes other applications, a single pair does not prove a steady-state speedup, and the memory difference is not equal to the pure KV Cache size. The current experiment can be closed out, and [v1](../../benchmarks/results/pt_verl_closure/rtx5070ti_verl_mechanism_closure_v1.json) is kept as a historical record that did not pass strict pairing, with no need for additional performance search.

| Observation item | Field read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Pairing and synchronization | `system_decision.checks` | Initial parameters, configuration, trajectory source, and the two groups' post-update synchronization all pass | Only the engine release/retain configuration is changed; keep this round's single-GPU mechanism conclusion |
| State switching | `worker_events`, resource-side file `events` | The release group records weights/KV recovery; the retain group makes no recovery call, matching the configuration | Map real recovery calls to the sleep stage and weight transfer; do not substitute the configuration name for execution evidence |
| Update-stage resources | `system_decision.measurements.*.phases` | Release 6392 MiB, 1.367 s; retain 10489 MiB, 1.345 s | The two groups have 5/6 sampling points during the update respectively; keep the observations and do not declare a speedup based on one run |
| Whole-run resources | `sampled_gpu_peak_mb` | Release 10086 MiB, retain 10489 MiB | The release group's peak comes from the initial synchronization and is interpreted separately from the update-stage peak |
| Short-stage coverage | `phases.*.sample_count`, `sampled_gpu_peak_mb` | The release group has no resource sampling points in the rollout scoring stages before and after the update | Peaks are recorded as null; stage events are still kept and are not treated as zero memory |

## Related Reading

- [Part 02 · 85 GRPO Groupwise Alignment Project](./85_GRPO_Groupwise_Alignment_Project.md)
- [Part 02 · 86 Online Post-Training Lifecycle and Adoption Decisions](./86_DPO_Online_Benchmark.md)
- [verl](https://github.com/volcengine/verl)
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)
- [TRL](https://github.com/huggingface/trl)
