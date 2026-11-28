# ARCH-HYBRID-MEMORY. Attention SSM Hybrid | Attention、SSM 与混合记忆架构

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `model architecture`, `SSM`, `hybrid memory`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Attention can revisit token-level history per query, while recurrent models compress the past into a fixed-shape state. The two are respectively good at flexible retrieval and low-cost sequential updates, and they respectively bear the cost of state growth and information compression. A hybrid architecture is not simply alternating the two kinds of layers; it explicitly specifies which layers keep explicit history access and which layers are responsible for recurrent updates.

Building on the linear Attention in 45, this section further distinguishes the selective state update of SSM/Mamba, and uses a layer schedule and a state ledger to check the memory responsibilities of a hybrid architecture.

## Prerequisite Reading

- [45 Linear Attention and Recurrent State](./45_Linear_Attention_and_Recurrent_State.md)
- [05 Decoder Block](./05_LLaMA3_Block_Tutorial.md)

### Step 1: Three kinds of memory interfaces

Full attention keeps historical K/V that can be accessed per token; linear attention summarizes history into feature statistics; a state space model updates its internal state through state transitions and input-dependent control. All three process sequences, but the recoverable historical information and the state growth law differ.

| Memory interface | What is kept | How state changes with length | Main capabilities and costs |
|---|---|---|---|
| Full attention | Token-level K/V | Grows linearly | Specific history can be revisited, and the cache and bandwidth keep growing |
| Linear attention | Cumulative statistics after the feature map | Fixed shape | Low update cost, but the similarity form and the recoverable information are limited |
| SSM / Mamba | Recurrent state and selective control | Fixed shape | Suited to scanning and streaming updates; not equivalent to Q/K retrieval |

![Memory interfaces of Attention, linear state, and SSM](../public/02_PyTorch_Algorithms/arch_hybrid_memory_overview.svg)

### Step 2: Layer division of labor in a hybrid architecture

A hybrid model usually keeps attention in some layers to support global or exact history access; the remaining layers use a recurrent state to lower the cost of long sequences. The layer ratio is only a configuration result; one must also check the layer positions, the state transfer method, and the history access capability required by the task.

| Layer role | Main responsibility | What to check |
|---|---|---|
| Attention layer | Content addressing, long-range retrieval, token-level re-reading | K/V representation, access range, and cache cost |
| Recurrent layer / state space layer | Low-cost state update and local sequence modeling | State dimension, selective update, and information forgetting |
| Inter-layer interface and residual | Transfer the hidden state between different layer types | Hidden dimension, data type, and residual scale |

![Layer schedule of the hybrid memory architecture](../public/02_PyTorch_Algorithms/arch_hybrid_layer_schedule.svg)

### Step 3: State cost, retrieval requirements, and evidence

A fixed-size state does not equal fixed quality, and full attention does not mean every task needs it. An architecture judgment should record the sequence length, the number of explicit attention layers, the recurrent state dimension, and whether the task requires exact history retrieval. Cross-model comparison must also control data, scale, and training budget; the whole difference cannot be attributed to the ratio of the two layer types.

| Question | CPU mechanism ledger | Follow-up real evidence |
|---|---|---|
| How does state grow | K/V state bytes and recurrent state bytes | Actual resident memory and bandwidth |
| Which layers keep explicit access | Layer schedule | Model configuration and source |
| Whether exact history can be revisited | Whether an attention path exists | Long-range retrieval and target task quality |
| Whether hybrid is more efficient | Theoretical state and layer ratio | Latency and quality under a fixed model family and training conditions |

### Step 4: Implement the layer schedule, the state ledger, and the access condition

This problem uses a layer schedule to express the division of labor between attention and recurrent layers, then computes the theoretical ledger of explicit K/V and the recurrent state. The input checks and report structure are given; the learner only completes the layer schedule, the state cost, and the exact-history access admission condition.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Generate the hybrid layer schedule<br>`build_hybrid_schedule` | Generate the attention / state space layer schedule | The layer count must be positive; `None` means pure recurrent; periodic positions use attention | Pure attention, pure recurrent, hybrid schedule, and invalid layer count |
| TODO 2: Compute the hybrid memory state ledger<br>`memory_state_ledger` | Compute the explicit K/V and recurrent state ledger | Attention layer state grows with length; recurrent layers keep a fixed-dimension state | Layer count, K/V bytes, recurrent state bytes, and total |
| TODO 3: Determine the exact-history access condition<br>`exact_history_gate` | Determine whether the current layer schedule meets the task requirement | At least one attention layer must be kept when exact history is needed; streaming tasks are not forced | Three input classes: hybrid, pure recurrent, and no exact-history requirement |

```python
from typing import Dict, List, Optional

```


```python
def build_hybrid_schedule(num_layers: int, attention_every: Optional[int]) -> List[str]:
    """Generate the Attention / SSM layer schedule."""
    if not isinstance(num_layers, int):
        raise TypeError("num_layers must be an integer")
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if attention_every is not None and (not isinstance(attention_every, int) or attention_every <= 0):
        raise ValueError("attention_every must be a positive integer or None")
    # ==========================================
    # TODO 1: Generate the hybrid layer schedule
    # ==========================================
    # schedule = ???  # Generate the `attention` / `ssm` schedule by layer index.
    raise NotImplementedError("TODO 1：请生成混合层计划")
    return schedule


def memory_state_ledger(
    schedule: List[str],
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    recurrent_state_dim: int,
    dtype_bytes: int = 2,
) -> Dict[str, int]:
    """Compute the theoretical bytes of the explicit KV and recurrent state for a single sample."""
    if not schedule or any(layer not in {"attention", "ssm"} for layer in schedule):
        raise ValueError("schedule must contain attention or ssm")
    values = (seq_len, num_kv_heads, head_dim, recurrent_state_dim, dtype_bytes)
    if any(not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("all dimensions must be positive integers")
    attention_layers = schedule.count("attention")
    ssm_layers = schedule.count("ssm")
    # ==========================================
    # TODO 2: Compute the hybrid memory state ledger
    # ==========================================
    # kv_bytes = ???  # Theoretical bytes of the explicit K/V history.
    # recurrent_bytes = ???  # Theoretical bytes of the fixed recurrent state.
    raise NotImplementedError("TODO 2：请计算混合记忆状态账本")
    return {
        "attention_layers": attention_layers,
        "ssm_layers": ssm_layers,
        "kv_bytes": kv_bytes,
        "recurrent_bytes": recurrent_bytes,
        "total_bytes": kv_bytes + recurrent_bytes,
    }


def exact_history_gate(schedule: List[str], requires_exact_history: bool) -> Dict[str, object]:
    """Determine, based on the task requirement, whether the current schedule keeps an explicit history read path."""
    if not schedule or any(layer not in {"attention", "ssm"} for layer in schedule):
        raise ValueError("schedule must contain attention or ssm")
    has_attention = "attention" in schedule
    # ==========================================
    # TODO 3: Determine the exact-history access condition
    # ==========================================
    # eligible = ???  # Whether the current layer schedule meets the history access requirement of the task.
    raise NotImplementedError("TODO 3：请判断精确历史访问条件")
    reason = "attention_path_available" if has_attention else (
        "exact_history_requires_attention" if requires_exact_history else "streaming_state_is_sufficient"
    )
    return {"eligible": eligible, "has_attention": has_attention, "reason": reason}

```


```python
# Test design: separately verify the layer schedule, the state growth law, and the exact-history access gate.
def test_hybrid_schedule_contract():
    """Verify pure recurrent, periodic Attention, and an invalid layer count."""
    assert build_hybrid_schedule(6, 2) == ["attention", "ssm", "attention", "ssm", "attention", "ssm"]
    assert build_hybrid_schedule(3, 1) == ["attention", "attention", "attention"]
    assert build_hybrid_schedule(3, None) == ["ssm", "ssm", "ssm"]
    try:
        build_hybrid_schedule(0, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("num_layers=0 必须拒绝")


def test_memory_state_ledger():
    """Verify the byte ledger of explicit KV and the fixed recurrent state."""
    schedule = build_hybrid_schedule(4, 2)
    report = memory_state_ledger(schedule, seq_len=8, num_kv_heads=2, head_dim=4, recurrent_state_dim=16)
    assert report["attention_layers"] == 2
    assert report["ssm_layers"] == 2
    assert report["kv_bytes"] == 512
    assert report["recurrent_bytes"] == 64
    assert report["total_bytes"] == 576


def test_exact_history_gate():
    """Verify the admission relation between exact history access and the layer schedule."""
    mixed = ["attention", "ssm"]
    recurrent_only = ["ssm", "ssm"]
    assert exact_history_gate(mixed, True)["eligible"] is True
    assert exact_history_gate(recurrent_only, True)["eligible"] is False
    assert exact_history_gate(recurrent_only, False)["eligible"] is True


def run_arch_hybrid_tests():
    """Run all mechanism tests in this section."""
    test_hybrid_schedule_contract()
    test_memory_state_ledger()
    test_exact_history_gate()
    print("✅ 混合记忆：层级计划、状态账本与历史访问 gate 测试通过")


run_arch_hybrid_tests()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and pass the tests first.<br>
> If you get stuck, scroll down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
from typing import Dict, List, Optional


def build_hybrid_schedule(num_layers: int, attention_every: Optional[int]) -> List[str]:
    """Generate the Attention / SSM layer schedule."""
    if not isinstance(num_layers, int):
        raise TypeError("num_layers must be an integer")
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if attention_every is not None and (not isinstance(attention_every, int) or attention_every <= 0):
        raise ValueError("attention_every must be a positive integer or None")
    # TODO 1: Generate the hybrid layer schedule
    schedule = ["ssm"] * num_layers if attention_every is None else [
        "attention" if index % attention_every == 0 else "ssm" for index in range(num_layers)
    ]
    return schedule


def memory_state_ledger(
    schedule: List[str],
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    recurrent_state_dim: int,
    dtype_bytes: int = 2,
) -> Dict[str, int]:
    """Compute the theoretical bytes of the explicit KV and recurrent state for a single sample."""
    if not schedule or any(layer not in {"attention", "ssm"} for layer in schedule):
        raise ValueError("schedule must contain attention or ssm")
    values = (seq_len, num_kv_heads, head_dim, recurrent_state_dim, dtype_bytes)
    if any(not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("all dimensions must be positive integers")
    attention_layers = schedule.count("attention")
    ssm_layers = schedule.count("ssm")
    # TODO 2: Compute the hybrid memory state ledger
    kv_bytes = attention_layers * seq_len * num_kv_heads * head_dim * 2 * dtype_bytes
    recurrent_bytes = ssm_layers * recurrent_state_dim * dtype_bytes
    return {
        "attention_layers": attention_layers,
        "ssm_layers": ssm_layers,
        "kv_bytes": kv_bytes,
        "recurrent_bytes": recurrent_bytes,
        "total_bytes": kv_bytes + recurrent_bytes,
    }


def exact_history_gate(schedule: List[str], requires_exact_history: bool) -> Dict[str, object]:
    """Determine, based on the task requirement, whether the current schedule keeps an explicit history read path."""
    if not schedule or any(layer not in {"attention", "ssm"} for layer in schedule):
        raise ValueError("schedule must contain attention or ssm")
    has_attention = "attention" in schedule
    # TODO 3: Determine the exact-history access condition
    eligible = has_attention or not requires_exact_history
    reason = "attention_path_available" if has_attention else (
        "exact_history_requires_attention" if requires_exact_history else "streaming_state_is_sufficient"
    )
    return {"eligible": eligible, "has_attention": has_attention, "reason": reason}

```

### Analysis

#### TODO 1: Generate the hybrid layer schedule

- Judgment basis: a pure recurrent candidate keeps no attention layer; a periodic hybrid candidate keeps attention at layer 0 and at subsequent periodic positions.
- Implementation and evidence: generate the schedule by layer index; the tests cover pure attention, pure recurrent, periodic hybrid, and an invalid layer count.

#### TODO 2: Compute the hybrid memory state ledger

- Judgment basis: the K/V state of attention layers grows with the sequence length, while recurrent layers keep only a fixed-dimension state.
- Implementation and evidence: compute the bytes of the two state types separately and then sum them; the tests fix the layer count, the sequence length, and the expected total.

#### TODO 3: Determine the exact-history access condition

- Judgment basis: when exact history re-reading is required, the layer schedule must keep at least one attention path; streaming tasks do not require this condition.
- Implementation and evidence: combine "whether there is an attention layer" and "whether exact history is required"; the tests cover hybrid, pure recurrent, and streaming tasks.

### Step 5: GPU mechanism experiment — state growth and the length ladder

The CPU ledger shows that explicit K/V grows with length while the recurrent state stays fixed; the GPU experiment compares full attention, pure recurrent, and the hybrid layer schedule under the same layer count, representation width, and data type.

| Learning question | Confirmed on the CPU | What the GPU confirms and how it is used later |
| --- | --- | --- |
| How does the hybrid layer schedule change state growth and execution cost? | Verify the layer schedule, the state ledger, and the exact-history admission condition | Compare the state volume, per-step time, and peak memory on the length ladder; the results can support re-measurement of long-sequence quality on real models |

#### 5.1 Environment and fixed workload

This section uses the `ARCH-CUDA-MECHANISM` Profile. For environment creation and the pre-check, see the [architecture experiment Quickstart](../topic_discussion/llm_architecture_evolution/quickstart.md); for candidates, result paths, and current evidence status, see the [architecture experiment asset table](../topic_discussion/llm_architecture_evolution/experiment_assets.md). The three candidates fix the total layer count, the state width, and the measurement method, and change only the allocation of attention layers and recurrent layers.

| Configuration layer | Must be stated | Modification rule |
| --- | --- | --- |
| Experiment identity | `arch-hybrid-memory-growth-v1`; default result label `default` | Formal re-measurement uses a unique label; increment the workload version after changing a candidate or the measurement protocol |
| Runtime environment | `ARCH-CUDA-MECHANISM`; a single CUDA GPU | Stay in `dry_run` when the Profile pre-check fails |
| Length ladder | `512, 2048, 8192` | Observe the length growth law of the three memory interfaces |
| Layer pairing | Total layer count `4`; the hybrid candidate keeps one attention layer every `4` layers | After changing the layer ratio, the result must be registered separately |
| Representation width | Number of attention heads `8`; per-head dimension `64` | The three candidates must keep the same width |
| Measurement method | BF16, warmup=10, repeats=100; CUDA Event timing | After changing the precision or the repeat count, do not merge directly with old results |
| Result asset | `benchmarks/results/arch_hybrid_memory_growth_<RUN_LABEL>.json` | Keep old results; do not overwrite registered evidence |


```python
# ======== Learner configuration: change the run mode and result label first ========
RUN_MODE = 'dry_run'  # Default dry_run; legal values are dry_run / real_gpu; enable the GPU only after the Profile pre-check passes.
RUN_LABEL = 'default'  # Default default; formal re-measurement uses a unique label to avoid overwriting old results.

# ======== Workload: keep the defaults on the first run ========
SEQUENCE_LENGTHS = [512, 2048, 8192]  # Default: three length steps; explicit history grows with length.
NUM_LAYERS = 4  # Default: 4; the three candidates keep the same total layer count.
ATTENTION_EVERY = 4  # Default: 4; the hybrid candidate keeps one Attention layer every four layers.
NUM_HEADS = 8  # Default: 8; determines the width of the history state and the recurrent state.
HEAD_DIM = 64  # Default: 64; increasing it raises the state and compute cost of all three candidates at the same time.
DTYPE = 'bfloat16'  # Default: bfloat16; the three candidates must use the same dtype.
WARMUP = 10  # Default: 10; number of warm-up rounds excluded from the result.
REPEATS = 100  # Default: 100; number of repeat rounds for CUDA Event timing.

# ======== Fixed experiment identity and relative result path: do not modify ========
PROFILE_ID = 'ARCH-CUDA-MECHANISM'  # Fixed environment identity; the Profile pre-check with the same name must pass first.
SEMANTIC_ID = 'ARCH-HYBRID-MEMORY-MECHANISM'  # Fixed mechanism identity; does not change with re-measurement.
WORKLOAD_ID = 'arch-hybrid-memory-growth-v1'  # Fixed candidates, state width, and measurement protocol.
RESULT_RELATIVE_PATH = f'benchmarks/results/arch_hybrid_memory_growth_{RUN_LABEL}.json'  # Repository-relative result path.
print({'run_mode': RUN_MODE, 'profile': PROFILE_ID, 'workload': WORKLOAD_ID, 'lengths': SEQUENCE_LENGTHS, 'layers': NUM_LAYERS, 'attention_every': ATTENTION_EVERY, 'result': RESULT_RELATIVE_PATH})

```

#### 5.2 Execute and save JSON


```python
from tools.project_runtime import resolve_project_root

REPO_ROOT = resolve_project_root()
RUNNER_PATH = REPO_ROOT / 'tools' / 'run_architecture_mechanism_benchmark.py'
RESULT_PATH = REPO_ROOT / RESULT_RELATIVE_PATH

if RUN_MODE == 'real_gpu':
    expected_identity = ('ARCH-HYBRID-MEMORY-MECHANISM', 'arch-hybrid-memory-growth-v1', 'ARCH-CUDA-MECHANISM')
    actual_identity = (SEMANTIC_ID, WORKLOAD_ID, PROFILE_ID)
    expected_result_name = f'arch_hybrid_memory_growth_{RUN_LABEL}.json'
    if actual_identity != expected_identity or RESULT_PATH.name != expected_result_name:
        raise RuntimeError('混合记忆实验身份不一致；请先重新运行本 Notebook 的 5.1 配置单元。')
    import subprocess, sys
    command = [
        sys.executable, str(RUNNER_PATH),
        '--mode', 'memory_growth', '--output', str(RESULT_PATH),
        '--semantic-id', SEMANTIC_ID, '--workload-id', WORKLOAD_ID,
        '--run-label', RUN_LABEL, '--profile-id', PROFILE_ID,
        '--sequence-lengths', ','.join(map(str, SEQUENCE_LENGTHS)),
        '--num-layers', str(NUM_LAYERS), '--attention-every', str(ATTENTION_EVERY),
        '--query-heads', str(NUM_HEADS), '--head-dim', str(HEAD_DIM), '--dtype', DTYPE,
        '--warmup', str(WARMUP), '--repeats', str(REPEATS),
    ]
    subprocess.run(command, check=True)
else:
    print('保持 dry_run；按 Quickstart 完成 Profile 预检后再设置 RUN_MODE=real_gpu。')

```

#### 5.3 Read the results

This cell only reads the result JSON and displays the state bytes, per-step time, peak memory, and finiteness check of full attention, pure recurrent, and the hybrid layer schedule across all length steps.


```python
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULT_RELATIVE_PATH
if result_path.exists():
    result = json.loads(result_path.read_text(encoding='utf-8'))
    required = {'schema_version', 'identity', 'workload', 'hardware', 'baseline', 'candidates', 'metrics', 'evidence_level', 'failure', 'decision'}
    missing = required - set(result)
    if missing:
        raise ValueError(f'结果 JSON 缺少字段：{sorted(missing)}')
    print({'identity': result['identity'], 'baseline': result['baseline'], 'candidates': result['candidates'], 'evidence_level': result['evidence_level'], 'decision': result['decision']})
    for row in result['metrics'].get('rows', []):
        print(row)
else:
    print(f'尚无混合记忆结果：{result_path}；如需读取历史结果，请先在 5.1 设置对应 RUN_LABEL。')

```

#### 5.4 Result interpretation and next-step decision

Read the results in the order "identity and failure → state growth → execution cost → adoption decision". `rtx5070ti_hybrid_v1` verified the state growth mechanism under a controlled layer schedule; it does not represent a real Mamba/SSM compute kernel, model quality, or production throughput.

| Observation | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Experiment identity and failure | `identity`, `failure` | Identity, finiteness, and state growth checks pass | Continue interpreting mechanism metrics |
| State growth | `state_bytes` | Full attention grows from 4 MiB to 64 MiB; pure recurrent stays fixed at 0.25 MiB; the hybrid candidate grows from 1.19 MiB to 16.19 MiB | Accept the mechanism conclusion that "attention layers grow with length while recurrent layers keep a fixed state" |
| Time and peak | `mean_ms`, `peak_allocated_bytes` | At 8192 tokens, the hybrid candidate has about 74.7% less state, and the proxy per-step time is about 32.8% of full attention | Keep as local mechanism evidence; do not extrapolate to real-model speedup |
| Decision | `decision`, `evidence_level` | `accept_hybrid_state_growth_mechanism` | Accept the state growth mechanism; long-sequence quality and production gains require re-measurement on real models |

## Related Reading

- [Mamba](https://arxiv.org/abs/2312.00752): selective state space model.
- [Transformers are SSMs](https://arxiv.org/abs/2405.21060): the structural connection between Attention and state space models.
- [10 Linear Attention, SSM, and Hybrid Memory](../topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.md)
- [77 Long-Sequence Memory Architecture Benchmark](./77_Long_Sequence_Memory_Architecture_Benchmark.md)
