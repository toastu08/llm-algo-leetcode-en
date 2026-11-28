# 03. State Sharding and ZeRO

## Learning Questions

Data parallelism replicates computation, and it also replicates parameters, gradients, and optimizer state. State sharding expands training capacity by reducing the resident copy on each rank, but the parameter gathering, gradient reduction, and checkpoint reassembly before and after computation introduce new communication and lifecycle constraints.

![Training state moving from full replication to ZeRO sharding](../../docs/public/topic_discussion/communication_parallelism/zero_sharding.svg)

## Core Mechanics

### What each ZeRO stage shards

The higher the ZeRO stage, the less training state stays resident on each rank; at the same time, the computation path must restore the state needed by the current layer more frequently. When comparing stages, use the same model, global batch, dtype, and checkpoint basis.

| Strategy | Parameters | Gradients | Optimizer state | Main added cost |
|:---|:---|:---|:---|:---|
| DDP | fully replicated per rank | fully replicated per rank | fully replicated per rank | gradient All-Reduce |
| ZeRO-1 | replicated | replicated | sharded | parameter synchronization after the update |
| ZeRO-2 | replicated | sharded | sharded | gradient Reduce-Scatter and parameter synchronization |
| ZeRO-3 / FSDP full shard | sharded | sharded | sharded | parameter All-Gather before computation, backward reduction, and reshard |

### The lifecycle determines the peak, not static division

You cannot simply use “total state bytes ÷ world size” to predict the real peak. Parameters may be temporarily aggregated before computation, activations and communication buffers also overlap the training state, and checkpoint saving may additionally require reassembling a full state dict.

| Lifecycle point | State to observe | Risk |
|:---|:---|:---|
| Initialization and loading | how parameters land on each rank, and whether rank 0 broadcasts them | startup peak and host-memory amplification |
| Before forward | All-Gather of the current unit's parameters | temporary full parameters overlap activations |
| After backward | gradient reduction and reshard | buckets, gradients, and communication buffers overlap |
| optimizer step | sharded state update | precision, offload, and update time |
| checkpoint | full / local / sharded state dict | save peak, restore compatibility, and artifact size |

## Selection Conditions and Verification Evidence

| Purpose | Entry point |
|:---|:---|
| Build a training-state ledger | [Part 01 · 06 Memory Calculation and ZeRO](../../01_Hardware_Math_and_Systems/06_VRAM_Calculation_and_ZeRO.ipynb) |
| Verify stage semantics | [Part 02 · 27 ZeRO Optimizer Simulation](../../02_PyTorch_Algorithms/27_ZeRO_Optimizer_Sim.ipynb) |
| Run a real model | Transformers + Accelerate, choosing the FSDP or DeepSpeed backend |
| Consolidate project evidence | [Part 02 · 79 Distributed Parallel Benchmark](../../02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.ipynb) |

## Related Reading

- [PyTorch FSDP](https://pytorch.org/docs/stable/fsdp.html)
- [Accelerate FSDP](https://huggingface.co/docs/accelerate/main/usage_guides/fsdp)
- [Accelerate DeepSpeed](https://huggingface.co/docs/accelerate/main/usage_guides/deepspeed)
