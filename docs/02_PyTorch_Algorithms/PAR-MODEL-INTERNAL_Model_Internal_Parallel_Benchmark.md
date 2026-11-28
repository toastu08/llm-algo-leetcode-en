# PAR-MODEL-INTERNAL. Model Internal Parallel Benchmark | 模型内部并行基准

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `PP`, `TP`, `CP`, `Device Mesh`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PAR-MODEL-INTERNAL_Model_Internal_Parallel_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

This project compares the three model-internal partitioning axes: Pipeline, Tensor, and Context Parallel. The learner first decomposes the world size into a Device Mesh, then checks whether the layer, tensor, and sequence layouts are compatible, and finally screens combination strategies with capacity, communication, bubble, and throughput gates.

## Prerequisite Reading

First understand the three objects being partitioned, then enter the combination project:

- [28 Pipeline Parallel](./28_Pipeline_Parallelism_MicroBatch.md)
- [29 Tensor Parallel](./29_Tensor_Parallelism_Sim.md)
- [PAR-CONTEXT Context / Sequence Parallel](./PAR-CONTEXT_Context_and_Sequence_Parallelism.md)
- [49 Parallelism Strategy Selection](./49_Parallelism_Strategy_Selection.md)

### Step 1: Build the Device Mesh from the partitioning axes

PP partitions consecutive layers, TP partitions the matrices and Heads within a layer, and CP partitions the sequence. A combination strategy must satisfy `pp × tp × cp = world size`; each mesh dimension corresponds to an independent process group, and collectives on different axes must not be mixed into one group.

| Partitioning axis | Object partitioned | Main added cost |
| --- | --- | --- |
| PP | Layers and stages | activation P2P, bubble, uneven stages |
| TP | Matrices, feature dimension, and Heads | Frequent All-Reduce / Gather / Scatter |
| CP | sequence / context | K/V or intermediate-state exchange, long-sequence communication |

### Step 2: Check layout compatibility

The number of layers should map to PP stages, the Attention Heads / KV Heads should map to TP ranks, and sequence blocks should map to CP ranks. Divisibility is only the minimum condition; load balance, padding, and communication groups still change the actual efficiency.

### Step 3: Compare combinations by capacity and critical path

A combination strategy must first satisfy per-rank capacity, then compare bubble, exposed communication, and throughput. Adding a parallel dimension does not automatically bring benefits: TP/CP add intra-layer synchronization, PP adds pipeline idling, and the three may also contend for links on the same timeline.

### Step 4: Implement mesh validation, candidate admission, and selection

| TODO | Mechanism responsibility | Key validation |
| --- | --- | --- |
| TODO 1 | Validate the world size and the PP/TP/CP layout | mesh product, layer, Head, and sequence divisibility |
| TODO 2 | Apply the capacity, bubble, and communication gates | Multiple failure reasons, runtime failure |
| TODO 3 | Select a combination from eligible candidates | Throughput first, communication and memory as tie-breakers |


```python
from copy import deepcopy

```


```python
def validate_mesh_layout(config):
    """Validate the Device Mesh and model layout of PP, TP, and CP."""
    # TODO 1: Model-internal partitioning mechanism — check the mesh product and the divisibility of layers, Heads, and sequence.
    # errors = ???
    return {'valid': not errors, 'errors': errors}


def evaluate_internal_parallel_candidate(metrics, limits):
    """Decide whether a candidate is admitted by runtime state, capacity, bubble, and communication share."""
    result = deepcopy(metrics)
    # TODO 2: Candidate admission mechanism — retain all failure reasons, do not return only a boolean.
    # failures = ???
    result['eligible'] = not failures
    result['gate_failures'] = failures
    return result


def select_internal_parallel_candidate(candidates):
    """Select a candidate from the PP/TP/CP combinations that pass the gates."""
    eligible = [item for item in candidates if item['eligible']]
    if not eligible:
        return {'decision': 'reject', 'candidate': None}
    # TODO 3: Throughput first, then communication share and per-rank peak memory.
    # selected = ???
    return {'decision': 'accept', 'candidate': selected['name']}

```

### Tests


```python
def run_model_internal_parallel_tests():
    valid = {'world_size': 8, 'pp': 2, 'tp': 2, 'cp': 2, 'num_layers': 24, 'num_heads': 16, 'sequence_length': 4096}
    invalid = {**valid, 'world_size': 4, 'num_heads': 15}
    assert validate_mesh_layout(valid) == {'valid': True, 'errors': []}
    assert set(validate_mesh_layout(invalid)['errors']) == {'mesh_product', 'attention_heads'}
    limits = {'memory_mb': 12000, 'bubble_ratio': 0.2, 'communication_ratio': 0.3}
    tp = evaluate_internal_parallel_candidate({'name': 'tp2', 'peak_memory_mb': 11000, 'bubble_ratio': 0.0, 'communication_ratio': 0.22, 'throughput': 120, 'failure': None}, limits)
    hybrid = evaluate_internal_parallel_candidate({'name': 'pp2_tp2', 'peak_memory_mb': 9000, 'bubble_ratio': 0.25, 'communication_ratio': 0.28, 'throughput': 130, 'failure': None}, limits)
    assert tp['eligible'] is True
    assert hybrid['gate_failures'] == ['bubble']
    assert select_internal_parallel_candidate([tp, hybrid]) == {'decision': 'accept', 'candidate': 'tp2'}
    assert select_internal_parallel_candidate([])['decision'] == 'reject'
    print('✅ Device Mesh、候选准入与组合选择通过基础校验。')


run_model_internal_parallel_tests()

```

---

🛑 **STOP HERE** 🛑

> Try to complete the problem section and pass the tests first, then look at the reference code.

---

## Reference Code and Analysis

### Code


```python
def validate_mesh_layout(config):
    """Validate the Device Mesh and model layout of PP, TP, and CP."""
    errors = []
    if config['pp'] * config['tp'] * config['cp'] != config['world_size']:
        errors.append('mesh_product')
    if config['num_layers'] % config['pp'] != 0:
        errors.append('pipeline_layers')
    if config['num_heads'] % config['tp'] != 0:
        errors.append('attention_heads')
    if config['sequence_length'] % config['cp'] != 0:
        errors.append('context_blocks')
    return {'valid': not errors, 'errors': errors}


def evaluate_internal_parallel_candidate(metrics, limits):
    """Decide whether a candidate is admitted by runtime state, capacity, bubble, and communication share."""
    result = deepcopy(metrics)
    failures = []
    if metrics.get('failure'):
        failures.append('runtime')
    if metrics['peak_memory_mb'] > limits['memory_mb']:
        failures.append('memory')
    if metrics['bubble_ratio'] > limits['bubble_ratio']:
        failures.append('bubble')
    if metrics['communication_ratio'] > limits['communication_ratio']:
        failures.append('communication')
    result['eligible'] = not failures
    result['gate_failures'] = failures
    return result


def select_internal_parallel_candidate(candidates):
    """Select a candidate from the PP/TP/CP combinations that pass the gates."""
    eligible = [item for item in candidates if item['eligible']]
    if not eligible:
        return {'decision': 'reject', 'candidate': None}
    selected = sorted(eligible, key=lambda item: (-item['throughput'], item['communication_ratio'], item['peak_memory_mb']))[0]
    return {'decision': 'accept', 'candidate': selected['name']}

```

### Analysis

- **TODO 1** Record the Device Mesh product and the model layout constraints separately, making it easier to locate whether resource decomposition or structural mapping failed.
- **TODO 2** Pass the runtime, capacity, bubble, and communication gates first; high-throughput results that are not admitted cannot enter the final ranking.
- **TODO 3** The ranking rule expresses the goal of the current workload and cannot replace real multi-GPU timeline and correctness evidence.

### Step 5 (optional): Real multi-GPU combination validation

#### 5.1 Environment and fixed workload

Fix the model revision, tokenizer, global/micro batch, sequence length, dtype, world size, topology, warmup, and repeats. GPU validation will be completed in the final environment validation stage.

#### 5.2 Multi-GPU and backend pre-check

Check CUDA, NCCL, torchrun, the Device Mesh API, and the visible GPUs.

#### 5.3 Configure G0 / G1 / G2

G0 is single-axis TP or PP, G1 is another single-axis candidate, and G2 is a PP×TP or TP×CP combination; each group uses a separate JSON.

#### 5.4 Execute and save JSON

The execution commands are registered after confirmation in the real environment, and multi-process runs are not started automatically when the Notebook is opened.

#### 5.5 Read the results and record evidence

The result contains at least workload, hardware, mesh, metrics, artifact, failure, evidence_level, and decision.

#### 5.6 Interpret the results and form a decision

Jointly interpret per-rank memory, bubble, collective, exposed communication, throughput, correctness, and scaling efficiency.


```python
# Off by default; real multi-GPU validation is left to the unified GPU environment stage.
RUN_GPU_EXPERIMENT = False
WORLD_SIZE = 4
EXPERIMENTS = [
    {'name': 'G0_tp', 'mesh': {'pp': 1, 'tp': 4, 'cp': 1}, 'command': []},
    {'name': 'G1_pp', 'mesh': {'pp': 4, 'tp': 1, 'cp': 1}, 'command': []},
    {'name': 'G2_pp_tp', 'mesh': {'pp': 2, 'tp': 2, 'cp': 1}, 'command': []},
]
RESULT_DIR = 'benchmarks/results/par_model_internal'
print({'run': RUN_GPU_EXPERIMENT, 'world_size': WORLD_SIZE, 'groups': [item['name'] for item in EXPERIMENTS]})

```
