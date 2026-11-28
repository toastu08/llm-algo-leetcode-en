# 05. Activation Checkpointing and Offload

## Learning Questions

When the intermediate values still needed by the backward pass do not fit, you can save less and recompute later, or move them off the device first and bring them back when needed. Activation checkpointing and activation offload add computation or transfer respectively; the choice depends on which segment of saved volume forms the peak and whether the added time is acceptable.

## Core Mechanics

| Strategy | Lifecycle changed | Main resource dependency | Main cost |
|:---|:---|:---|:---|
| Activation checkpointing | the forward pass keeps only boundary states, and the backward pass recomputes intermediate activations | additional computation | increased backward pass time |
| Offload | state still has to be saved, but its residency moves to CPU or another storage tier | PCIe, NVLink, or memory bandwidth | move-out, move-in, and waiting time |

What is compared here are the two paths for saving activations for the backward pass; they do not directly change the logical size of parameters, gradients, or optimizer state. Parameters or optimizer state can also be offloaded, but that changes the device residency and the update data path of the corresponding state, and requires a separate ledger.

### Correctness Conditions for Activation Checkpointing

Let the activation residency saved by the baseline and Checkpoint paths be $M_{saved,base}$ and $M_{saved,ckpt}$ respectively; their difference

$$
\Delta M_{ckpt}=M_{saved,base}-M_{saved,ckpt}
$$

expresses the theoretical difference in saved volume, which is not necessarily equal to the reduction in the overall training peak. The corresponding added time is $\Delta T_{ckpt}=T_{ckpt}-T_{base}$, which mainly comes from backward recomputation and scheduling overhead. The recomputation path must be able to replay the original forward pass; when comparing the two paths, the outputs, input gradients, and parameter gradients must all be checked.

| Condition | Risk when not satisfied | Verification method |
|:---|:---|:---|
| Parameters and inputs match | recomputation produces different activations | fix the model state and inputs |
| Random state can be restored | stochastic layers such as Dropout produce different results | fix or save the RNG state |
| No uncontrolled side effects | recomputation changes counters, caches, or external state | keep the checkpoint function replayable |
| Segment boundaries are complete | a dependency crosses a boundary but is not passed correctly | compare the outputs and gradients of the segmented and baseline paths |

Finer segmentation changes the boundary saved volume, the range recomputed each time, and the instantaneous working set, and does not guarantee lower memory usage. Splitting one segment of computation into many checkpoints may leave more boundary inputs; wrapping the whole segment into one checkpoint may instead form a larger instantaneous occupancy during recomputation. Compare by the tensors actually retained and rebuilt; see the [PyTorch checkpoint notes](https://docs.pytorch.org/docs/stable/checkpoint).

### Capacity and Transfer Ledger for Offload

Let the amount of state actually moved out be $bytes$, and let the effective bandwidths for moving out and moving in be $B_{out}$ and $B_{in}$ respectively. Estimating the two directions serially, and ignoring fixed latency and extra allocation for now, the round-trip transfer time is:

$$
T_{roundtrip}\approx\frac{bytes}{B_{out}}+\frac{bytes}{B_{in}}.
$$

If the state volume is in bytes and the bandwidth is in bytes/second, the result is in seconds. For example, if 1 GiB is moved in each direction and the effective bandwidth is 10 GiB/s in both, the serial round trip is about 0.2 s. If, under legal dependencies, $T_{overlap}$ of the transfer is covered by other computation, the simplified exposed time is:

$$
T_{exposed}=\max(0,T_{roundtrip}-T_{overlap}).
$$

The state must be moved back before the corresponding backward read; if it is not completed in time, the device must wait. How much time can be covered should be observed together with real dependencies and resource contention; a segment of computation time must not be subtracted arbitrarily. See the [formula reference](./formula_reference.md) for the symbols shared by Checkpoint and Offload.

### Comparing Candidate Strategies

| Observed dominant pressure | Preferred candidate | Evidence to confirm |
|:---|:---|:---|
| Activations at the end of the forward pass dominate | activation checkpointing | peak reduction, gradient consistency, acceptable recomputation time |
| Movable state dominates and link bandwidth is sufficient | offload | reduced residency, move-back timing, and exposed waiting |
| Parameters, gradients, or optimizer state dominate | dtype, LoRA, or ZeRO | state byte count and sharding basis |
| Activations and persistent state jointly form the peak | combined strategies | the independent contribution of each strategy and combined re-measurement |

![Capacity–time trade-off of activation checkpointing and offload](../../docs/public/topic_discussion/backpropagation_training_mechanism/checkpointing_offload_comparison.svg)

## Verification and Next Steps

After choosing a candidate, first check the outputs and gradients, then compare the peak reduction with the added recomputation, transfer, and waiting under the same training workload. For adoption gates, continue to [06 Correctness and Performance Evidence](./06_correctness_and_performance_evidence.md); the actual experiment entry points are located by this page's Related Reading and the [experiment asset table](./experiment_assets.md).

## Related Reading

| Material | Purpose |
|:---|:---|
| [Part 02 · 19 Activation Checkpointing](../../02_PyTorch_Algorithms/19_Activation_Checkpointing.ipynb) | Check the correctness and peak cost of save–recompute. |
| [Part 02 · 42 Activation Offload](../../02_PyTorch_Algorithms/42_Activation_Offload.ipynb) | Check move-out, move-in, and exposed waiting. |
| [Part 02 · 76 Activation Checkpointing and Offload Comparison](../../02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.ipynb) | Compare strategies under a fixed training workload. |
| [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) | Understand the classic space–computation trade-off of activation checkpointing. |
| [ZeRO-Offload](https://arxiv.org/abs/2101.06840) | Understand how CPU offload enters training systems. |
| [torch.utils.checkpoint](https://docs.pytorch.org/docs/stable/checkpoint) | Check the PyTorch checkpoint interface and random-state notes. |
