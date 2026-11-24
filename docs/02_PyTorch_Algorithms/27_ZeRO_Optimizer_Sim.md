# 27. ZeRO Optimizer Sim | ZeRO 优化器模拟

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `ZeRO`, `parameter sharding` | **Audience:** parallel communication learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/27_ZeRO_Optimizer_Sim.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Data parallelism can split a batch across multiple GPUs for computation, but it has an obvious waste: every GPU stores the complete parameters, complete gradients, and complete optimizer states. As the model grows large, what actually overwhelms memory is often not the forward pass itself, but the duplicate storage of these training states on every GPU.

ZeRO distributes the duplicated training states across different GPUs to maintain, and shards optimizer states, gradients, and parameters progressively by stage. It can be combined with Pipeline, Tensor, or Expert Parallelism. This section first compares the state ownership of Data Parallel, ZeRO-1, ZeRO-2, and ZeRO-3 using the same set of parameter IDs, and then tracks how local states participate in the parameter update along one ZeRO-1 update. After completing it, you should be able to explain what each stage saves and what additional communication is required.

**Keywords:** `ZeRO`, `optimizer state`, `gradient synchronization`

---

## Prerequisite Reading

**Introduction:** Before entering this section, first be able to distinguish parameters, gradients, and optimizer states, and to see from the memory ledger why they are stored repeatedly on every GPU.

- [P0: 11. PyTorch Optimizers and Loss](../00_Prerequisites/11_PyTorch_Optimizers_and_Loss.md)
- [P0: 18. Memory Profiling and Optimization](../00_Prerequisites/18_Memory_Profiling_and_Optimization.md)
- [P1: 20. NCCL and AllReduce Basics](../01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.md)


---
### Step 1: Understand ZeRO stages from duplicated training states

In Data Parallel, every GPU stores the complete parameters, gradients, and optimizer states; after gradient synchronization, every GPU still maintains the same training state in duplicate. ZeRO gradually turns these duplicate copies into shards: ZeRO-1 first shards the optimizer states, ZeRO-2 then shards the gradients, and ZeRO-3 finally shards the parameters as well.

For the same parameter, "who stores it, who updates it, and when it is temporarily aggregated" changes across stages. The main figure below first gives the overall picture of states going from replication to sharding; Step 2 then explains how these states flow along one update.

![ZeRO: changing training states from per-GPU replication to sharding](../public/02_PyTorch_Algorithms/27_zero_sharding.svg)

### Step 2: Trace states and communication along one update

One training update consists of the forward pass, the backward pass, gradient synchronization, and the parameter update. The difference among the three ZeRO stages is not in the mathematical gradient formula, but in which tensors keep a copy and which tensors are stored by the owner rank at each step.

- **ZeRO-1**: Every GPU can still see the complete parameters and gradients; optimizer states are stored and updated only on the owner rank.
- **ZeRO-2**: Gradients are also kept only on the owner rank, usually by using Reduce-Scatter to send the synchronized gradients directly to the corresponding owner.
- **ZeRO-3**: Parameters are likewise sharded by owner; the parameters needed by a layer are collected temporarily only before that layer participates in computation.

Therefore, the deeper the sharding, the less state there is per GPU, but the more frequent the parameter collection and release; this is also why ZeRO-3 is more sensitive to the interconnect and scheduling.

![State lifecycle in one ZeRO update](../public/02_PyTorch_Algorithms/27_zero_stages.svg)

### Step 3: Choose a ZeRO stage with the memory ledger

The following uses the same FP16 + Adam ledger to compare four state layouts. The choice does not depend only on "how much memory is saved": ZeRO-3 is needed only when the parameters themselves do not fit; if the only goal is to avoid replicating the Adam state, ZeRO-1 often has lower communication complexity.

Taking the model parameter count $\Phi$ as the unit, parameters occupy $2\Phi$ bytes, gradients occupy $2\Phi$ bytes, and Adam optimizer states occupy $12\Phi$ bytes. When $N=8$, ZeRO-1 reduces only the optimizer-state part to $1/8$; ZeRO-3 has the lowest per-GPU state but relies more on a high-speed interconnect and stable per-layer parameter aggregation. Step 4 turns this ledger into an inspectable parameter-owner layout.

| Strategy | Sharding target | Per-GPU state (approximate) | Main communication | Applicable signal |
|---|---|---:|---|---|
| Data Parallel | None | $16\Phi$ | All-Reduce gradients | Both the model and the training states fit |
| ZeRO-1 | Optimizer states | $2\Phi + 2\Phi + 12\Phi/N$ | Local gradient distribution and parameter synchronization | Optimizer states dominate memory |
| ZeRO-2 | Optimizer states + gradients | $2\Phi + 14\Phi/N$ | Gradient Reduce-Scatter | Gradients also become pressure |
| ZeRO-3 | Optimizer states + gradients + parameters | $16\Phi/N$ | Per-layer All-Gather, with more frequent communication | The parameters themselves no longer fit |

### Step 4: CPU implementation — compare ZeRO sharding layouts and local updates

This problem first builds the owner layouts of DP, ZeRO-1, ZeRO-2, and ZeRO-3 with parameter IDs, then uses two logical ranks to observe how ZeRO-1 keeps only local optimizer states. The skeleton already provides the parameters, shards, and gradient inputs; you will complete the state ownership, owner initialization, and local update.

The test area respectively checks whether the shards cover the parameters completely, whether optimizer states belong only to the owner, and whether the synchronized local gradients update only the corresponding parameters.

| Task and purpose | Known conditions | Completion criteria | Test verification |
| --- | --- | --- | --- |
| TODO 1: Establish the stage owners. See clearly which kind of training state each ZeRO stage shards additionally. | `num_params`, `num_ranks`, `stage`, and the `replicated / sharded` layouts | Parameters, gradients, and optimizer states are owned according to the DP / ZeRO-1 / 2 / 3 rules; the shards are complete and non-overlapping | Length and coverage of the three owner kinds at each stage |
| TODO 2: Assign parameter owners. Let each logical rank be responsible for only one segment of parameters. | `model_params`, `num_gpus`, `params_per_rank` | Each parameter belongs to exactly one `gpu_partitions[rank]` | Checks for parameter shard coverage and duplicate ownership |
| TODO 3: Initialize local optimizer states. Show that what ZeRO-1 saves is the optimizer state copies. | `gpu_partitions`, the parameter object `id`, and zero-initialized states | Each rank creates states only for its local parameters | Size of the state dictionary on each logical GPU |
| TODO 4: Perform the local update. Write the synchronized local gradients back to the corresponding owner. | `gradients_from_all_gpus`, `states`, `lr` | Update only the owner parameters and their states; the number of gradients must match the local parameters | Update magnitude, state values, and gradient-count boundaries |


```python
import torch
import torch.nn as nn
```


```python
class SimpleModel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # To demonstrate sharding, we use a linear layer with an even number of parameters
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)
        
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

def build_zero_stage_layout(num_params, num_ranks, stage):
    """
    Return the logical owner of parameters, gradients, and optimizer states in different ZeRO stages.

    stage can be 'dp', 'zero1', 'zero2', or 'zero3'. Each owner list stores
    parameter IDs; it describes state ownership and does not simulate real GPU tensors or collectives.
    """
    if num_params <= 0 or num_ranks <= 0 or num_params % num_ranks != 0:
        raise ValueError('参数数量与 rank 数必须为正，且参数数量能被 rank 数整除')
    if stage not in {'dp', 'zero1', 'zero2', 'zero3'}:
        raise ValueError('stage 必须是 dp、zero1、zero2 或 zero3')

    param_ids = list(range(num_params))
    replicated = {rank: param_ids[:] for rank in range(num_ranks)}
    shard_size = num_params // num_ranks
    sharded = {
        rank: param_ids[rank * shard_size:(rank + 1) * shard_size]
        for rank in range(num_ranks)
    }

    # ==========================================
    # TODO 1 (stage state ownership): Decide whether the three kinds of state are replicated or sharded in the current ZeRO stage.
    # parameter_owner = ???  # Parameter owner layout of the current stage.
    # gradient_owner = ???  # Gradient owner layout of the current stage.
    # optimizer_owner = ???  # Optimizer state owner layout of the current stage.
    # ==========================================
    raise NotImplementedError
    return {
        'parameters': parameter_owner,
        'gradients': gradient_owner,
        'optimizer_states': optimizer_owner,
    }

class ZeRO1_Optimizer_Sim:
    """
    Simulate ZeRO-1 optimizer state sharding across multiple logical ranks.

    Each parameter object belongs to only one rank; the local gradients this class receives have already been synchronized.
    """
    def __init__(self, model_params, lr=0.1, num_gpus=2):
        self.lr = lr
        self.num_gpus = num_gpus
        
        # Keep references to the parameter objects; this CPU simulation does not copy real GPU tensors.
        self.params = list(model_params)
        
        if self.num_gpus <= 0 or len(self.params) % self.num_gpus != 0:
            raise ValueError('num_gpus 必须为正，且参数对象数量必须能被它整除')
        params_per_rank = len(self.params) // self.num_gpus

        # ==========================================
        self.gpu_partitions = {}
        for rank in range(self.num_gpus):
            # ==========================================
            # TODO 2 (parameter owner): Take the contiguous parameter slice that the current rank is responsible for.
            # local_params = ???  # Length is params_per_rank, and the slices do not overlap across ranks.
            # ==========================================
            raise NotImplementedError
            self.gpu_partitions[rank] = local_params

        # ==========================================
        self.optimizer_states = {}
        for rank, local_params in self.gpu_partitions.items():
            # ==========================================
            # TODO 3 (local state): Create zero states only for the current rank's owner parameters.
            # local_states = ???  # Keys are parameter object ids, and values have the same shape as the corresponding parameters.
            # ==========================================
            raise NotImplementedError
            self.optimizer_states[rank] = local_states

        
    def step(self, gradients_from_all_gpus: dict):
        """
        local_gradients_by_rank is the synchronized local gradients.
        Structure: {rank: [gradients of the parameters this rank is responsible for]}.
        """
        # ==========================================
        for rank in range(self.num_gpus):
            params = self.gpu_partitions[rank]
            grads = gradients_from_all_gpus[rank]
            states = self.optimizer_states[rank]
            if len(params) != len(grads):
                raise ValueError('局部梯度数量必须与该 rank 的参数数量一致')
            for param, grad in zip(params, grads):
                state = states[id(param)]
                # ==========================================
                # TODO 4 (local update): Update the owner state and the corresponding parameter.
                # updated_state = ???  # Merge the current state with the synchronized local gradient.
                # updated_parameter = ???  # Obtain the updated parameter using lr and the new state.
                # ==========================================
                raise NotImplementedError
                states[id(param)] = updated_state
                param.data = updated_parameter
            
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

```


```python
# Test your implementation
def test_zero_stage_state_ownership():
    """Each ZeRO stage shards only the specified training states."""
    dp = build_zero_stage_layout(num_params=8, num_ranks=2, stage='dp')
    zero1 = build_zero_stage_layout(num_params=8, num_ranks=2, stage='zero1')
    zero2 = build_zero_stage_layout(num_params=8, num_ranks=2, stage='zero2')
    zero3 = build_zero_stage_layout(num_params=8, num_ranks=2, stage='zero3')

    assert all(len(items) == 8 for items in dp['optimizer_states'].values())
    assert all(len(items) == 8 for items in zero1['parameters'].values())
    assert all(len(items) == 8 for items in zero1['gradients'].values())
    assert all(len(items) == 4 for items in zero1['optimizer_states'].values())
    assert all(len(items) == 4 for items in zero2['gradients'].values())
    assert all(len(items) == 4 for items in zero3['parameters'].values())

def test_zero_stage_shards_cover_each_state_once():
    """A sharded state must be covered completely, and no ID may be owned twice."""
    for stage, field in [('zero1', 'optimizer_states'), ('zero2', 'gradients'), ('zero3', 'parameters')]:
        layout = build_zero_stage_layout(num_params=8, num_ranks=2, stage=stage)
        owned = [item for items in layout[field].values() for item in items]
        assert sorted(owned) == list(range(8))
        assert len(owned) == len(set(owned))

def test_zero1_partition_state():
    """Each rank holds optimizer states only for the parameters it is responsible for."""
    model = SimpleModel(dim=4)
    optimizer = ZeRO1_Optimizer_Sim(model.parameters(), num_gpus=2)
    assert all(len(states) == 1 for states in optimizer.optimizer_states.values())

def test_zero1_local_update_value():
    """Local gradients change only the parameters of the owning rank and are written back to the local states."""
    model = SimpleModel(dim=4)
    optimizer = ZeRO1_Optimizer_Sim(model.parameters(), lr=0.1, num_gpus=2)
    before = [p.detach().clone() for p in model.parameters()]
    grads = {0: [torch.ones_like(model.fc1.weight)], 1: [torch.ones_like(model.fc2.weight)]}
    optimizer.step(grads)
    deltas = [old - new for old, new in zip(before, model.parameters())]
    assert all(torch.allclose(delta, torch.full_like(delta, 0.1)) for delta in deltas)
    assert all(torch.allclose(state, torch.ones_like(state)) for states in optimizer.optimizer_states.values() for state in states.values())

def test_zero1_parameter_visibility():
    """Parameter shards must cover the parameters completely, and no parameter may belong to two ranks at the same time."""
    model = SimpleModel(dim=4)
    optimizer = ZeRO1_Optimizer_Sim(model.parameters(), num_gpus=2)
    owned = [id(param) for params in optimizer.gpu_partitions.values() for param in params]
    assert len(owned) == len(set(owned)) == len(list(model.parameters()))

def test_zero1_gradient_count_contract():
    """The number of local gradients must match the number of owner parameters of the current rank."""
    model = SimpleModel(dim=4)
    optimizer = ZeRO1_Optimizer_Sim(model.parameters(), num_gpus=2)
    invalid_grads = {0: [], 1: [torch.ones_like(model.fc2.weight)]}
    try:
        optimizer.step(invalid_grads)
    except ValueError:
        pass
    else:
        raise AssertionError('梯度数量不匹配时应抛出 ValueError')

test_zero_stage_state_ownership()
test_zero_stage_shards_cover_each_state_once()
test_zero1_partition_state()
test_zero1_local_update_value()
test_zero1_parameter_visibility()
test_zero1_gradient_count_contract()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you are running in Colab and run into difficulties without any idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
class SimpleModel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)
        
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

def build_zero_stage_layout(num_params, num_ranks, stage):
    """Return the logical training state owner for DP, ZeRO-1, ZeRO-2, and ZeRO-3."""
    if num_params <= 0 or num_ranks <= 0 or num_params % num_ranks != 0:
        raise ValueError('参数数量与 rank 数必须为正，且参数数量能被 rank 数整除')
    if stage not in {'dp', 'zero1', 'zero2', 'zero3'}:
        raise ValueError('stage 必须是 dp、zero1、zero2 或 zero3')

    param_ids = list(range(num_params))
    replicated = {rank: param_ids[:] for rank in range(num_ranks)}
    shard_size = num_params // num_ranks
    sharded = {
        rank: param_ids[rank * shard_size:(rank + 1) * shard_size]
        for rank in range(num_ranks)
    }

    # TODO 1 (stage state ownership): Each additional ZeRO stage shards one more kind of training state.
    parameter_owner = sharded if stage == 'zero3' else replicated
    gradient_owner = sharded if stage in {'zero2', 'zero3'} else replicated
    optimizer_owner = sharded if stage in {'zero1', 'zero2', 'zero3'} else replicated
    return {
        'parameters': parameter_owner,
        'gradients': gradient_owner,
        'optimizer_states': optimizer_owner,
    }

class ZeRO1_Optimizer_Sim:
    """
    Simulate ZeRO-1 optimizer state sharding across multiple logical ranks.
    """
    def __init__(self, model_params, lr=0.1, num_gpus=2):
        self.lr = lr
        self.num_gpus = num_gpus
        
        # Keep references to the parameter objects; this CPU simulation does not copy real GPU tensors.
        self.params = list(model_params)
        
        if self.num_gpus <= 0 or len(self.params) % self.num_gpus != 0:
            raise ValueError('num_gpus 必须为正，且参数对象数量必须能被它整除')
        params_per_rank = len(self.params) // self.num_gpus

        self.gpu_partitions = {}
        for rank in range(self.num_gpus):
            start = rank * params_per_rank
            end = start + params_per_rank
            # TODO 2 (parameter owner): Take the contiguous parameter slice that the current rank is responsible for.
            local_params = self.params[start:end]
            self.gpu_partitions[rank] = local_params
        
        self.optimizer_states = {}
        for rank, local_params in self.gpu_partitions.items():
            # TODO 3 (local state): Initialize optimizer states only for the owner parameters.
            local_states = {id(param): torch.zeros_like(param.data) for param in local_params}
            self.optimizer_states[rank] = local_states
        
    def step(self, gradients_from_all_gpus: dict):
        """
        gradients_from_all_gpus is the synchronized local gradients.
        """
        for rank in range(self.num_gpus):
            params = self.gpu_partitions[rank]
            grads = gradients_from_all_gpus[rank]
            states = self.optimizer_states[rank]
            if len(params) != len(grads):
                raise ValueError('局部梯度数量必须与该 rank 的参数数量一致')
            
            for param, grad in zip(params, grads):
                state = states[id(param)]
                # TODO 4 (local update): Each rank updates only the states and parameters it is responsible for.
                updated_state = state + grad  # Accumulated state for teaching purposes; not equivalent to Adam.
                updated_parameter = param.data - self.lr * updated_state
                states[id(param)] = updated_state
                param.data = updated_parameter
                
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

```

### Analysis

**TODO 1: Compare the staged state owners**
- Data Parallel does not shard any of the three kinds of state; ZeRO-1 shards only optimizer states; ZeRO-2 shards gradients as well; ZeRO-3 shards parameters as well.
- `replicated` and `sharded` are logical ownership ledgers: they do not execute collectives, but they can verify which kind of copy each stage actually reduces.

**TODO 2 and TODO 3: Establish ZeRO-1 parameter owners and local states**
- `params_per_rank` distributes the parameter objects evenly across logical ranks; each object must appear exactly once.
- Each rank creates state tensors only for the parameters it is responsible for; the id of a parameter object is used only to map the state back to that parameter object.

**TODO 4: Local state update**
- `gradients_from_all_gpus` is regarded as the synchronized local gradients handed to each rank.
- Each rank updates its own parameters and the accumulated state used for teaching; the shared Python references only let the tests read the complete parameters.

### Step 5 (optional): GPU ZeRO sharding re-measurement

First use the CPU experiment to understand how training states are sharded, then observe the actual memory and time cost of different ZeRO stages under the same workload.

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| How each ZeRO stage reduces training state copies | Owner, shard coverage, and local updates of parameters, gradients, and optimizer states | Record the peak memory and slowest rank step time of DDP and each ZeRO stage, for strategy decisions under a fixed workload |

#### 5.1 Environment and fixed workload

For installation and the dual-GPU pre-check, see the communication topic Quickstart. The following configuration makes DDP and each ZeRO stage use the same training convention.

| Category | Fixed and recorded fields | Purpose |
| --- | --- | --- |
| Runtime environment | Number of GPUs, DeepSpeed, PyTorch / CUDA, NCCL | Confirm that the multi-GPU sharding path runs |
| workload | Synthetic model, dtype, global / micro batch, sequence length, warmup, repeats | Keep the inputs identical across stages |
| Control | DDP baseline, ZeRO-1 / 2 / 3 | Compare only the state sharding strategies |
| Output | `RESULT_DIR`, one JSON per stage, switch disabled by default | Preserve re-measurement and failure |


```python
RUN_MODE = 'dry_run'  # Default dry_run; change to real_gpu after the dual-GPU Profile pre-check passes.
RUN_LABEL = 'default'  # Default default; use a unique label for formal re-measurement and keep the historical JSON.
ENVIRONMENT_PROFILE = 'PAR-CUDA-MECHANISM'  # Isolated multi-GPU environment used by DeepSpeed and NCCL.
WORLD_SIZE = 2  # DDP and the ZeRO candidates use the same number of ranks.
MODEL_KIND = 'synthetic_transformer_mlp'  # Fixed Transformer-shaped synthetic model that isolates the state sharding variable.
MODEL_WIDTH = 1024  # Hidden dimension; increasing it raises both state and compute cost.
MODEL_LAYERS = 4  # Number of layers; all candidates keep it identical.
DTYPE = 'bf16'  # Data type of parameters and computation.
GLOBAL_BATCH_SIZE = 4  # Effective batch summed over all ranks.
MICRO_BATCH_SIZE = 1  # Per-rank batch for a single forward pass.
SEQ_LEN = 512  # Token length of each sample.
WARMUP = 2  # Number of warmup steps, excluded from statistics.
REPEATS = 5  # Number of formal training steps, used to compare peak memory and slowest rank time.
RESULT_DIR = f'benchmarks/results/27_zero/{RUN_LABEL}'  # The run label isolates historical results.
STRATEGIES = ['ddp', 'zero1', 'zero2', 'zero3']
print({'run_mode': RUN_MODE, 'profile': ENVIRONMENT_PROFILE, 'strategies': STRATEGIES, 'world_size': WORLD_SIZE, 'model': MODEL_KIND, 'dtype': DTYPE, 'result_dir': RESULT_DIR})

```

#### 5.2 Execute and save JSON

Use DeepSpeed to run DDP, ZeRO-1, ZeRO-2, and ZeRO-3 separately on the same synthetic Transformer-shaped workload, and save one JSON per strategy. The results place the per-rank memory, slowest rank time, and run status brought by state sharding in the same piece of evidence.


```python
# 5.2: Run the real DeepSpeed stages in turn; disabled by default.
if RUN_MODE == 'real_gpu':
    import subprocess
    from pathlib import Path
    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    for strategy in STRATEGIES:
        output = str(Path(RESULT_DIR) / f'{strategy}.json')
        command = [
            'torchrun', '--standalone', '--nproc_per_node', str(WORLD_SIZE),
            'tools/run_zero_stage_benchmark.py', '--strategy', strategy, '--output', output,
            '--width', str(MODEL_WIDTH), '--layers', str(MODEL_LAYERS),
            '--micro-batch', str(MICRO_BATCH_SIZE), '--seq-len', str(SEQ_LEN),
            '--warmup', str(WARMUP), '--repeats', str(REPEATS), '--dtype', DTYPE,
        ]
        subprocess.run(command, check=False)  # A stage failure is written into its own JSON.
else:
    print('dry_run：完成配置检查后，将 RUN_MODE 改为 real_gpu 再执行 5.2。')

```

#### 5.3 Read the results

Read the real JSON of the four stages and check whether workload, hardware, metrics, evidence_level, failure, and decision are complete. Field interpretation and strategy selection are concentrated in 5.4.


```python
# 5.3: Aggregate the real results of each stage; do not output performance conclusions when there is no JSON.
import json
from pathlib import Path
results = {}
required = {'strategy', 'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
for strategy in STRATEGIES:
    path = Path(RESULT_DIR) / f'{strategy}.json'
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    missing = required - set(result)
    if missing:
        raise ValueError(f'{strategy} 结果 JSON 缺少字段：{sorted(missing)}')
    results[strategy] = result
print(results if results else f'尚无真实 ZeRO 结果：{RESULT_DIR}')

```

#### 5.4 Interpret the evidence and form a decision

The higher the ZeRO stage, the less resident state there usually is, but parameter collection, gradient reduction, and temporary buffers may increase. First exclude failures and incomparable results, then check the memory gain and the slowest rank step time together; do not choose a stage based only on theoretical state division.

| Observation | Fields read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and comparability | `failure`, `workload`, `hardware` | Fill in after the run | Rerun when incomparable; do not compare the metrics |
| State and peak | Per-rank state bytes, peak memory | Fill in after the run | Confirm whether sharding translates into an actual capacity gain |
| Time cost | Slowest rank step time, throughput proxy | Fill in after the run | Determine whether communication and temporary aggregation swallow the gain |
| Strategy conclusion | `evidence_level`, `decision` | Fill in after the run | Among the candidates that meet the capacity target, choose the one with the lowest time cost |

## Related Reading

The core of ZeRO is training state sharding; after reading this section, you can use the paper, the DeepSpeed implementation, and the parallel strategy pages to check the communication and memory trade-offs.

- [ZeRO original paper: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [DeepSpeed ZeRO official documentation](https://www.deepspeed.ai/tutorials/zero/)
- [28. Pipeline Parallelism with Micro-Batches](../02_PyTorch_Algorithms/28_Pipeline_Parallelism_MicroBatch.md)
- [29. Tensor Parallelism Simulation](../02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim.md)
- [P1: Parallel Strategy Decision Framework](../01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.md)
