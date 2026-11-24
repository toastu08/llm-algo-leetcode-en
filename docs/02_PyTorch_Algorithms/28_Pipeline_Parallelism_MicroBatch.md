# 28. Pipeline Parallelism MicroBatch | Pipeline 并行微批次

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `Pipeline Parallelism`, `MicroBatch` | **Audience:** learners of parallel communication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/28_Pipeline_Parallelism_MicroBatch.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

When the full model cannot fit on a single GPU, consecutive model layers can be assigned to multiple stages so that different devices each handle the computation of a different segment. The real difficulty is this: if every batch has to travel through the stages from the first to the last in order, the stages will wait on each other frequently, and device utilization will be dragged down by pipeline bubbles.

This section starts from a fill-drain timeline that can be drawn clearly and observes how micro-batches let multiple stages work in an interleaved way; the training path then compares the forward-backward dependencies of fill-drain and 1F1B, while the inference path observes how forward requests are passed across stages and why bubbles still appear. After finishing, you should be able to explain why more micro-batches are not always better, and why stage partitioning, load balancing, and the communication path must be considered together.

**Keywords:** `Pipeline Parallelism`, `Micro-batch`, `stage`, `bubble ratio`, `load balancing`

---

## Prerequisite Reading

**Introduction:** Before entering this section, first be able to choose a parallelism approach based on the connections between model layers and devices, then observe how micro-batches let different stages execute in an interleaved way.
- [P1: 26. Parallel Strategy Decision Framework](../01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.md)
- [P1: 05. Communication Topologies](../01_Hardware_Math_and_Systems/05_Communication_Topologies.md)

---
### Step 1: Understand stage, micro-batch, and cross-stage dependencies

Pipeline parallelism first divides the model layers into multiple stages, then splits a large batch into $m$ micro-batches. The forward pass of one micro-batch must advance along `stage 0 → stage 1 → …`; the backward pass returns in the opposite direction. Only after the current stage hands the forward result to the downstream stage does it have a chance to receive the next micro-batch or process the backward pass that has already returned.

When observing the timeline, each cell can be read as "which micro-batch's forward or backward pass a certain stage processes at a certain time step". At the beginning, the later stages have not yet received data; at the end, the earlier stages no longer have new work. The regions not occupied by computation are the pipeline bubbles.

The activations left after the forward pass can only be released once the backward pass of the corresponding micro-batch finishes, so the schedule determines not only the idle slots but also how many activations each stage keeps alive at the same time.

Inference pipelines use the same layer partitioning and stage boundaries, but have no training backward pass. They can split a request batch into inference micro-batches, or let multiple requests flow through the stages continuously; each boundary still has to pass activations, and slow stages, short batches, and gaps between requests still produce bubbles. The inference micro-batch here is a Pipeline execution unit and is not the same as the micro-batch in gradient accumulation.

| Scenario | Passed between stages | Main dependency | Main cost |
|---|---|---|---|
| Training Pipeline | activations and backward gradients | Backward can only start after forward, and the dependencies of the round must complete before the update | Bubbles, activation residency, gradient communication |
| Inference Pipeline | activations, token state, or request batches | The downstream stage can only continue after the upstream stage finishes | Bubbles, inter-stage transfer, single-request latency |

![Pipeline parallelism and micro-batch overview](../public/02_PyTorch_Algorithms/28_pipeline_overview.svg)

### Step 2: Compare the training schedule and the inference pipeline

**fill-drain (GPipe style)** completes the forward pass of all micro-batches first, then starts the backward pass together; it is intuitive to implement, but the early stages keep a relatively large number of activations alive at the same time. **1F1B** prioritizes scheduling backward passes once dependencies are satisfied, interleaving forward and backward passes and thus releasing activations earlier. Both go through fill and drain, and the difference is mainly reflected in the activation lifetime and the way the timeline is interleaved.

For a **simplified forward timeline** with balanced stages, let $p$ be the number of stages and $m$ the number of micro-batches; the slots not occupied by computation during the fill and drain phases are the bubbles:

$\text{Bubble Ratio} = \frac{p \times (m + p - 1) - m \times p}{p \times (m + p - 1)} = \frac{p - 1}{m + p - 1}$.

When $m$ is much larger than $p$, the ratio is approximately $(p-1)/m$. It is used to understand the ideal lower bound of fill-drain and is not directly equal to the fill-drain or 1F1B step time of full training; a real schedule also has to check forward-backward dependencies, stage imbalance, and boundary communication.

For forward-only inference, the same formula can still describe the fill and drain of a batch of micro-batches; but online serving must also distinguish single-request latency from cross-request throughput. Continuously arriving requests can amortize part of the drain bubbles, but they introduce queuing, dynamic batching, and inter-stage handoff. Request selection belongs to Serving scheduling; this section only analyzes stage execution after the given requests enter the Pipeline.

![Time axis of micro-batches crossing stages in a simplified pipeline](../public/02_PyTorch_Algorithms/28_pipeline_bubble.svg)

### Step 3: Trade off between bubbles, activations, and load balancing

The ideal bubble ratio only describes the empty slots on a balanced timeline. When actually choosing a schedule, you also have to look at activation retention, the computation time of each stage, and boundary communication: a smaller bubble does not automatically mean higher end-to-end throughput.

| Change | Bubbles and device utilization | Memory and scheduling cost | Next-step judgment |
|---|---|---|---|
| Increase micro-batches | The fill and drain share usually drops | More activation fragments and scheduling events | First check single-GPU memory and the activation lifetime |
| Change fill-drain to 1F1B | Empty slots do not necessarily decrease significantly | Activations are released earlier by the backward pass | Check peak activations and backward dependencies |
| Increase the number of stages | Layers per GPU decrease, but fill is slower | Stage-boundary communication and bubbles may increase | Check whether the layer split is balanced |
| Uneven stage durations | Fast stages wait for slow stages | Throughput is limited by the slowest stage | Re-split the layers or adjust the micro-batches |
| Communication falls on the critical path | The ideal formula underestimates real waiting | step time rises | Record computation, communication, and waiting time separately |
| Inference requests keep arriving | Part of the drain bubbles can be amortized | Queuing, dynamic batching, and state handoff increase | Observe single-request latency and cross-request throughput together |

### Step 4: CPU implementation — verify forward-backward dependencies and scheduling trade-offs

This exercise first constructs a simplified forward timeline, then schedules the forward and backward dependencies of each `(stage, micro-batch)` into a `fill_drain` or simplified `1f1b` timeline. The skeleton already provides the dependency sets and event container; you will complete the timeline, event selection, and activation lifetime statistics.

The test section separately checks timeline coverage, the slot relationship of bubbles, forward-backward dependencies, and the difference in activation residency between the two strategies.

| Task and purpose | Known conditions | Completion criteria | Test verification |
| --- | --- | --- | --- |
| TODO 1: Construct the fill-drain timeline. See clearly how micro-batches advance stage by stage. | `p`, `m`, time steps, and stage indices | Each `(stage, micro_batch)` appears exactly once and maintains diagonal-style progression | Timeline length, coordinate range, progression order, and coverage count |
| TODO 2: Compute the bubble. Treat idleness as slots not occupied by active events. | `timeline`, `active_slots`, `total_slots` | The bubble is within 0–1; adding micro-batches should not enlarge the bubble of an ideal pipeline | Slot conservation and micro-batch comparison |
| TODO 3: Select forward and backward events. Compare the scheduling priority of fill-drain and 1F1B. | `ready_forward`, `ready_backward`, `policy`, `completed` | At most one event per stage per step; all events satisfy forward-backward dependencies | Dependency order, event uniqueness, and policy differences |
| TODO 4: Count the activation lifetime. Explain why scheduling affects training memory. | forward / backward completion sets, `peak_live_activations` | An activation stays alive after the forward pass completes until the corresponding backward pass completes | Peak activations compared with fill-drain / 1F1B |


```python
import torch
```


```python

def build_pipeline_timeline(p: int, m: int) -> list[list[tuple[int, int]]]:
    """
    Construct a simplified pipeline timeline while preserving the stage/micro-batch occupancy contract.

    `timeline[t]` records the active `(stage, micro_batch)` at the t-th time step.
    Each micro-batch should pass through all `p` stages exactly once, and the total active slots are `p * m`.

    Args:
        p: Number of Pipeline stages, must be a positive integer.
        m: Number of micro-batches, must be a positive integer.
    """
    p, m = int(p), int(m)
    if p <= 0 or m <= 0:
        raise ValueError('p 和 m 必须为正整数')
    total_steps = p + m - 1
    timeline = []
    # ==========================================
    # TODO 1 (forward progression): determine the micro-batch corresponding to the current stage at time step t.
    # micro_idx = ???  # Index of the micro-batch that the current stage is a candidate to process.
    # is_active = ???  # Whether the candidate index falls within the valid micro-batch range.
    # ==========================================
    for t in range(total_steps):
        active = []
        for stage in range(p):
            raise NotImplementedError
            if is_active:
                active.append((stage, micro_idx))
        timeline.append(active)
    return timeline


def compute_bubble_ratio(p: int, m: int) -> float:
    """
    Compute the pipeline parallelism bubble ratio from the timeline.

    First count the actually active slots from the timeline, then use the number of slots
    when all stages are fully loaded at all time steps as the denominator, so that the
    bubble ratio is not written as an isolated formula that depends only on `p` and `m`.
    
    Args:
        p: Number of Pipeline stages (number of GPUs)
        m: Number of micro-batches
        
    Returns:
        float: Bubble proportion [0, 1]
    """
    # The input contract is checked uniformly by build_pipeline_timeline.
    # ==========================================
    # TODO 2 (bubble ratio): compare the occupied slots with all available slots of the timeline.
    # active_slots = ???  # Number of stage slots that actually execute computation in the timeline.
    # total_slots = ???  # Number of slots all stages can provide across all time steps.
    # bubble_ratio = ???  # Proportion of slots not occupied by computation.
    # ==========================================
    timeline = build_pipeline_timeline(p, m)
    raise NotImplementedError
    return bubble_ratio


def select_pipeline_event(policy, forward_remaining, ready_forward, ready_backward):
    """Select at most one event from the events already ready at the current stage."""
    # ==========================================
    # TODO 3 (event priority): select the next piece of work for the current stage according to the scheduling policy.
    # ==========================================
    if policy == 'fill_drain':
        # candidates = ???  # Select one kind of ready event depending on whether the forward phase has ended.
        raise NotImplementedError
    else:
        # candidates = ???  # Prioritize releasing activations while keeping a forward fallback.
        raise NotImplementedError
    # selected_event = ???  # The first candidate event; None when there are no candidates.
    raise NotImplementedError
    return selected_event


def build_training_schedule(p: int, m: int, policy: str) -> list[list[tuple[str, int, int]]]:
    """
    Construct a simplified pipeline timeline containing forward ``'F'`` and backward ``'B'`` events.

    ``fill_drain`` starts the backward pass only after all forward passes finish; ``1f1b``
    prioritizes the backward pass when a backward event is ready. Each stage executes at most one event at the same time step.
    """
    if policy not in {'fill_drain', '1f1b'}:
        raise ValueError('policy 必须是 fill_drain 或 1f1b')
    build_pipeline_timeline(p, m)  # Validate the p/m input contract uniformly.
    all_forward = {('F', stage, micro) for stage in range(p) for micro in range(m)}
    all_backward = {('B', stage, micro) for stage in range(p) for micro in range(m)}
    completed, timeline = set(), []

    while len(completed) < len(all_forward) + len(all_backward):
        step_events = []
        forward_remaining = bool(all_forward - completed)
        for stage in range(p):
            ready_forward = [
                ('F', stage, micro) for micro in range(m)
                if ('F', stage, micro) not in completed
                and (stage == 0 or ('F', stage - 1, micro) in completed)
            ]
            ready_backward = [
                ('B', stage, micro) for micro in range(m)
                if ('B', stage, micro) not in completed
                and ('F', stage, micro) in completed
                and (stage == p - 1 or ('B', stage + 1, micro) in completed)
            ]
            selected_event = select_pipeline_event(
                policy, forward_remaining, ready_forward, ready_backward
            )
            if selected_event is not None:
                step_events.append(selected_event)
        if not step_events:
            raise RuntimeError('调度没有可执行事件，前反向依赖可能错误')
        completed.update(step_events)
        timeline.append(step_events)
    return timeline


def summarize_pipeline_schedule(p: int, m: int, policy: str) -> dict:
    """Count the bubbles in the policy timeline and the peak activation residency of each stage."""
    timeline = build_training_schedule(p, m, policy)
    completed_forward = set()
    completed_backward = set()
    peak_live_activations = [0 for _ in range(p)]
    active_slots = 0

    # ==========================================
    # TODO 4 (activation lifetime): count the state that has been produced by the forward pass but not yet released by the backward pass.
    # ==========================================
    for step_events in timeline:
        # active_slots = ???  # Add the number of events actually executed at the current time step.
        raise NotImplementedError
        for direction, stage, micro in step_events:
            # completed_events = ???  # Select the corresponding completion set by event direction.
            raise NotImplementedError
            completed_events.add((stage, micro))
        for stage in range(p):
            # live_count = ???  # Number of micro-batches whose forward pass has completed but whose backward pass has not.
            raise NotImplementedError
            peak_live_activations[stage] = max(peak_live_activations[stage], live_count)

    total_slots = len(timeline) * p
    return {
        'policy': policy,
        'time_steps': len(timeline),
        'bubble_ratio': 1 - active_slots / total_slots,
        'peak_live_activations': peak_live_activations,
    }


```


```python
def test_pipeline_bubble():
    """Verify the quantitative relationship between timeline active slots and the bubble ratio."""
    try:
        # Use fixed p/m to check whether the implementation matches the exact formula derived from the timeline.
        ratio = compute_bubble_ratio(p=8, m=32)
        expected = (8 - 1) / (32 + 8 - 1)
        assert abs(ratio - expected) < 1e-12, f"Bubble Ratio 应为 {expected}，实际为 {ratio}"
        
        print("✅ 时间轴与 bubble ratio 一致；增加 micro-batch 通常降低理想气泡，但还需检查激活与调度开销。")
    except NotImplementedError:
        print("请先完成 TODO 部分的代码！")
        raise
    except (AttributeError, NameError, TypeError, ValueError, AssertionError, RuntimeError) as e:
        if isinstance(e, AttributeError):
            print("代码未完成，无法找到必要的属性")
        elif isinstance(e, NameError):
            print("代码可能未完成，导致了变量未定义")
        elif isinstance(e, TypeError):
            print("代码可能未完成，导致了类型错误")
        elif isinstance(e, ValueError):
            print("代码可能未完成，导致了张量维度错误")
        elif isinstance(e, AssertionError):
            print("代码可能未完成，导致了断言失败")
        else:
            print("代码可能未完成，导致了运行时错误")
        raise NotImplementedError("请先完成 TODO 部分的代码！") from e
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        raise

def test_pipeline_timeline_structure():
    """Verify the timeline length, coordinate range, and coverage count of each stage/micro-batch."""
    timeline = build_pipeline_timeline(p=3, m=5)
    assert len(timeline) == 7
    assert all(0 <= stage < 3 and 0 <= micro < 5 for step in timeline for stage, micro in step)
    pairs = [pair for step in timeline for pair in step]
    assert len(pairs) == len(set(pairs)) == 15
    assert all(sum(micro == i for stage, micro in pairs) == 3 for i in range(5))
    assert all(sum(stage == i for stage, micro in pairs) == 5 for i in range(3))

def test_pipeline_active_slots():
    """Verify that the total active slots equal the Cartesian product of micro-batches and stages."""
    timeline = build_pipeline_timeline(p=3, m=5)
    assert sum(len(step) for step in timeline) == 15

def test_pipeline_progression_order():
    """Verify that each micro-batch advances in stage order, crossing only one stage at a time."""
    timeline = build_pipeline_timeline(p=4, m=3)
    positions = {}
    for t, step in enumerate(timeline):
        for stage, micro in step:
            assert (stage, micro) not in positions
            assert t == stage + micro
            positions[(stage, micro)] = t
    for micro in range(3):
        assert [positions[(stage, micro)] for stage in range(4)] == [micro + stage for stage in range(4)]

def test_pipeline_bubble_boundary():
    """Verify that adding micro-batches does not enlarge the bubble ratio of an ideal pipeline."""
    assert compute_bubble_ratio(3, 8) <= compute_bubble_ratio(3, 4)

def test_pipeline_input_contract():
    """Verify that invalid stage or micro-batch configurations do not silently produce wrong results."""
    for p, m in [(0, 4), (3, 0), (-1, 4)]:
        try:
            build_pipeline_timeline(p, m)
            raise AssertionError("非法配置应抛出 ValueError")
        except ValueError:
            pass
        try:
            compute_bubble_ratio(p, m)
            raise AssertionError("非法配置应抛出 ValueError")
        except ValueError:
            pass

def test_training_schedule_dependencies():
    """Forward and backward events must be unique and strictly satisfy the cross-stage dependency order."""
    for policy in ['fill_drain', '1f1b']:
        timeline = build_training_schedule(p=3, m=4, policy=policy)
        positions = {event: t for t, step in enumerate(timeline) for event in step}
        assert len(positions) == 2 * 3 * 4
        for stage in range(3):
            for micro in range(4):
                assert positions[('F', stage, micro)] < positions[('B', stage, micro)]
                if stage > 0:
                    assert positions[('F', stage - 1, micro)] < positions[('F', stage, micro)]
                if stage < 2:
                    assert positions[('B', stage + 1, micro)] < positions[('B', stage, micro)]

def test_schedule_activation_tradeoff():
    """The simplified 1F1B should not increase peak activation residency and should retain the complete training events."""
    fill_drain = summarize_pipeline_schedule(p=3, m=6, policy='fill_drain')
    one_f_one_b = summarize_pipeline_schedule(p=3, m=6, policy='1f1b')
    assert all(value > 0 for value in fill_drain['peak_live_activations'])
    assert max(one_f_one_b['peak_live_activations']) <= max(fill_drain['peak_live_activations'])

def run_pipeline_test():
    """Run the structure, slot, boundary, and input-contract tests together."""
    try:
        test_pipeline_timeline_structure()
        test_pipeline_active_slots()
        test_pipeline_progression_order()
        test_pipeline_bubble_boundary()
        test_pipeline_input_contract()
        test_training_schedule_dependencies()
        test_schedule_activation_tradeoff()
        test_pipeline_bubble()
    except NotImplementedError:
        print("请先完成 TODO 部分的代码！")
        raise
    except Exception as e:
        print(f"❌ Pipeline 机制测试失败: {e}")
        raise

run_pipeline_test()


```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you are running in Colab and encounter difficulties, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code

```python
def build_pipeline_timeline(p: int, m: int) -> list[list[tuple[int, int]]]:
    if p <= 0 or m <= 0:
        raise ValueError("p 和 m 必须为正数")
    # TODO 1: Construct the Pipeline timeline
    timeline = []
    total_steps = p + m - 1
    for t in range(total_steps):
        active = []
        for stage in range(p):
            micro_idx = t - stage
            is_active = 0 <= micro_idx < m
            if is_active:
                active.append((stage, micro_idx))
        timeline.append(active)
    return timeline


def compute_bubble_ratio(p: int, m: int) -> float:
    if p <= 0 or m <= 0:
        raise ValueError("p 和 m 必须为正数")
    # TODO 2: Count active slots from the timeline and compute the Bubble Ratio
    timeline = build_pipeline_timeline(p, m)
    active_slots = sum(len(step) for step in timeline)
    total_slots = len(timeline) * p
    bubble_ratio = 1 - active_slots / total_slots
    return bubble_ratio


def select_pipeline_event(policy, forward_remaining, ready_forward, ready_backward):
    """Select one ready event according to fill-drain or simplified 1F1B priority."""
    # TODO 3: fill-drain executes in phases; 1F1B prioritizes releasing ready activations.
    if policy == 'fill_drain':
        candidates = ready_forward if forward_remaining else ready_backward
    else:
        candidates = ready_backward or ready_forward
    selected_event = candidates[0] if candidates else None
    return selected_event


def build_training_schedule(p: int, m: int, policy: str) -> list[list[tuple[str, int, int]]]:
    """Construct the forward-backward event timeline for fill-drain or simplified 1F1B."""
    if policy not in {'fill_drain', '1f1b'}:
        raise ValueError('policy 必须是 fill_drain 或 1f1b')
    build_pipeline_timeline(p, m)
    all_forward = {('F', stage, micro) for stage in range(p) for micro in range(m)}
    all_backward = {('B', stage, micro) for stage in range(p) for micro in range(m)}
    completed, timeline = set(), []

    while len(completed) < len(all_forward) + len(all_backward):
        step_events = []
        forward_remaining = bool(all_forward - completed)
        for stage in range(p):
            ready_forward = [
                ('F', stage, micro) for micro in range(m)
                if ('F', stage, micro) not in completed
                and (stage == 0 or ('F', stage - 1, micro) in completed)
            ]
            ready_backward = [
                ('B', stage, micro) for micro in range(m)
                if ('B', stage, micro) not in completed
                and ('F', stage, micro) in completed
                and (stage == p - 1 or ('B', stage + 1, micro) in completed)
            ]
            selected_event = select_pipeline_event(
                policy, forward_remaining, ready_forward, ready_backward
            )
            if selected_event is not None:
                step_events.append(selected_event)
        if not step_events:
            raise RuntimeError('调度没有可执行事件，前反向依赖可能错误')
        completed.update(step_events)
        timeline.append(step_events)
    return timeline


def summarize_pipeline_schedule(p: int, m: int, policy: str) -> dict:
    """Count the bubbles and peak activation residency in the schedule timeline."""
    timeline = build_training_schedule(p, m, policy)
    completed_forward = set()
    completed_backward = set()
    peak_live_activations = [0 for _ in range(p)]
    active_slots = 0

    # TODO 4: The forward pass creates activations; they are released only after the corresponding backward pass completes.
    for step_events in timeline:
        active_slots += len(step_events)
        for direction, stage, micro in step_events:
            completed_events = completed_forward if direction == 'F' else completed_backward
            completed_events.add((stage, micro))
        for stage in range(p):
            live_count = sum(
                (stage, micro) in completed_forward and (stage, micro) not in completed_backward
                for micro in range(m)
            )
            peak_live_activations[stage] = max(peak_live_activations[stage], live_count)

    total_slots = len(timeline) * p
    return {
        'policy': policy,
        'time_steps': len(timeline),
        'bubble_ratio': 1 - active_slots / total_slots,
        'peak_live_activations': peak_live_activations,
    }


```

### Analysis

**TODO 1: Construct the forward timeline**
- `timeline[t]` records which stages are processing which micro-batches at each time step.
- `micro_idx = t - stage` reflects the diagonal-style forward occupancy relationship during the fill-drain phase.
- As long as `0 <= micro_idx < m`, the stage is active at this time step.

**TODO 2: Count the forward Bubble Ratio**
- `active_slots` counts all active stage/micro-batch combinations in the timeline.
- `total_slots = len(timeline) * p` denotes the total number of slots if every time step were fully loaded.
- `bubble = 1 - active_slots / total_slots` is the bubble proportion.

**TODO 3: Select executable events**
- A forward event depends on the forward pass of the upstream stage; a backward event depends on the forward pass of the current stage and the backward pass of the downstream stage.
- `fill_drain` drains all forward passes first; the simplified `1f1b` prioritizes ready backward passes so that the corresponding activations are released as early as possible.

**TODO 4: Count activation residency**
- The activation of a `(stage, micro_batch)` starts living after the forward pass completes and is released after the backward pass of that stage completes.
- Therefore, the timeline can not only compute bubbles but also compare the peak activation residency of different strategies.

### Step 5 (Optional): GPU Pipeline parallelism re-measurement

First use the CPU timeline to understand how micro-batches reduce stage idleness, then observe the actual execution record of the Pipeline under a fixed workload. A single stage uses one GPU, and a two-stage Pipeline uses two GPUs; combining the memory of each rank, the slowest stage time, and the number of GPUs used, decide whether the next round should prioritize adjusting the stage split or the micro-batches.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| How micro-batch scheduling affects idle slots and activation residency | fill-drain / 1F1B dependencies, bubbles, and activation lifetime | Record the per-rank peak memory, slowest rank step time, and GPU count for one stage and two stages, and decide how to adjust the stage split or the micro-batches |

#### 5.1 Environment and fixed workload

For installation and the dual-GPU preflight, see the communication topic Quickstart. The single stage and the two stages use the same model, micro-batch, and accumulated micro-batches, changing only the stage partitioning.

| Category | Field fixed and recorded | Purpose |
| --- | --- | --- |
| Runtime environment | Number of GPUs, DeepSpeed, PyTorch / CUDA, NCCL | Confirm that the Pipeline path can run |
| workload | Synthetic model, dtype, micro-batch, accumulated micro-batches, sequence length, warmup, repeats | Fix the effective batch and input scale |
| Comparison | Single-stage baseline, two-stage Pipeline | Compare the memory and time of segmented execution |
| Output | `RESULT_DIR`, JSON of each run, switch off by default | Keep re-runs and failures |

```python
RUN_MODE = 'dry_run'  # Default dry_run; change to real_gpu after the dual-GPU Profile preflight passes.
RUN_LABEL = 'default'  # Default default; formal re-runs use a unique label and keep historical JSON.
ENVIRONMENT_PROFILE = 'PAR-CUDA-MECHANISM'  # Dedicated environment used by DeepSpeed Pipeline.
MODEL_WIDTH = 1024  # Hidden dimension of the synthetic Transformer stage.
MODEL_LAYERS = 8  # Total number of layers, which must be divisible by the candidate stage counts.
MICRO_BATCH = 1  # Number of samples entering the Pipeline each time.
MICRO_BATCHES = 4  # Number of micro-batches entering in sequence within one training step.
SEQ_LEN = 256  # Token length of each sample.
DTYPE = 'bf16'  # Data type of parameters and computation.
WARMUP = 2  # Number of warmup steps, not included in the statistics.
REPEATS = 5  # Number of formal training steps.
RESULT_DIR = f'benchmarks/results/28_pipeline/{RUN_LABEL}'  # The label isolates historical results.
PIPELINE_RUNS = [
    {'name': 'single_stage_baseline', 'world_size': 1, 'pipeline_stages': 1},
    {'name': 'two_stage_pipeline', 'world_size': 2, 'pipeline_stages': 2},
]
print({'run_mode': RUN_MODE, 'profile': ENVIRONMENT_PROFILE, 'model_width': MODEL_WIDTH, 'layers': MODEL_LAYERS, 'micro_batch': MICRO_BATCH, 'micro_batches': MICRO_BATCHES, 'runs': PIPELINE_RUNS})

```

#### 5.2 Execute and save JSON

Use `tools/run_pipeline_benchmark.py` to save a separate JSON for each stage partitioning. The script uses DeepSpeed `PipelineModule` and CUDA/NCCL; when the environment is missing, the result JSON keeps the failure, making it easy to distinguish "not executed" from "unavailable".

```python
# 5.2: Run the real DeepSpeed Pipeline benchmark.
from pathlib import Path
import subprocess

if RUN_MODE == 'real_gpu':
    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    for run in PIPELINE_RUNS:
        result_path = Path(RESULT_DIR) / f"{run['name']}.json"
        command = [
            'torchrun', '--standalone', f"--nproc_per_node={run['world_size']}",
            'tools/run_pipeline_benchmark.py',
            '--pipeline-stages', str(run['pipeline_stages']),
            '--micro-batches', str(MICRO_BATCHES),
            '--width', str(MODEL_WIDTH), '--layers', str(MODEL_LAYERS),
            '--micro-batch', str(MICRO_BATCH), '--seq-len', str(SEQ_LEN),
            '--warmup', str(WARMUP), '--repeats', str(REPEATS),
            '--dtype', DTYPE, '--output', str(result_path),
        ]
        print(' '.join(command))
        subprocess.run(command, check=False)  # A failure should also be kept in the corresponding JSON.
else:
    print('dry_run：完成配置检查后，将 RUN_MODE 改为 real_gpu 再执行 5.2。')

```

#### 5.3 Read the results

Read the JSON saved by each run and check the common evidence fields. Metric interpretation and next-step decisions are concentrated in 5.4.

```python
# 5.3: Read each set of real benchmark JSON and verify the unified evidence fields.
import json
from pathlib import Path

required = {'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
for run in PIPELINE_RUNS:
    result_path = Path(RESULT_DIR) / f"{run['name']}.json"
    if not result_path.exists():
        print(f'尚无真实 Pipeline 结果：{result_path}')
        continue
    result = json.loads(result_path.read_text())
    missing = required - set(result)
    if missing:
        raise ValueError(f'{result_path} 缺少字段：{sorted(missing)}')
    print({'name': run['name'], 'metrics': result['metrics'], 'failure': result['failure'], 'decision': result['decision']})

```

#### 5.4 Interpret the evidence and form a decision

The single stage and the two stages use different numbers of GPUs, so this section first verifies capacity, stage time, and the Pipeline execution mechanism, and does not directly write the total throughput difference as scaling efficiency. When the two stages still have obvious bubbles, the stage balance or the number of micro-batches should be adjusted first.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and comparability | `failure`, model shape, micro-batch, dtype | Filled in after the run | Re-run if the inputs are inconsistent |
| Capacity | Per-rank peak memory, world size | Filled in after the run | Confirm whether the layer split resolves the single-GPU capacity constraint |
| Scheduling | Slowest stage / rank time, bubble or throughput proxy | Filled in after the run | Determine whether stage imbalance and the micro-batches need adjustment |
| Evidence output | `evidence_level`, `decision` | Filled in after the run | Enter the combined-parallelism project with the same GPU budget only after the mechanism passes |
## Related Reading

Pipeline parallelism can be taken further from the GPipe and Megatron-LM implementations into real training scheduling, then compared with ZeRO and Tensor Parallelism.

- [The original GPipe paper](https://arxiv.org/abs/1811.06965)
- [Megatron-LM open-source repository](https://github.com/NVIDIA/Megatron-LM)
- [27. ZeRO Optimizer Simulation](../02_PyTorch_Algorithms/27_ZeRO_Optimizer_Sim.md)
- [29. Tensor Parallelism Simulation](../02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim.md)
- [P1: CUDA Streams and Asynchronous Execution](../01_Hardware_Math_and_Systems/17_CUDA_Stream_and_Asynchrony.md)
