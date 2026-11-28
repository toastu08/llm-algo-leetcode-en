# 04. Training-State Lifecycle and Peak Ledger

## Learning Questions

The parameter count has not changed, so why can the forward pass, backward pass, and optimizer update show different memory peaks? The size of a tensor only says how much it occupies; the moments when it is created and last used determine what it coexists with. Only by marking these intervals along one update can the objects that truly form the peak be found.

## Core Mechanics

The following distinguishes states by purpose, but different purposes do not guarantee independent storage: an activation may also be exactly the tensor saved by autograd, and views or aliases may also share underlying storage. When computing physical occupancy, deduplicate by independent storage rather than adding the “activations” and “saved tensors” columns directly. The [PyTorch autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd) give examples of different saved tensor objects sharing the original storage.

| State | When it is produced | Main consumers | Common release or update timing |
|:---|:---|:---|:---|
| Parameters | model initialization or checkpoint loading | forward pass, backward pass, optimizer | usually throughout training |
| Buffers | module initialization or the training process | forward pass, validation, saving | determined by the module lifecycle |
| Activations | forward pass | the corresponding local backward process | released after being consumed, or reduced through recomputation |
| Saved tensors | autograd nodes in the forward pass | the local backward process | released after the corresponding node completes the backward pass |
| Parameter gradients | backward pass | optimizer, gradient synchronization | zeroed, emptied, or entering the next accumulation window after the update |
| Optimizer state | the first update or state loading | optimizer update step | usually throughout training and continuously updated |
| Workspace | operator execution | the current kernel or library call | reusable after the operator ends, but affects the instantaneous peak |
| Communication buffers | synchronization or sharded communication | collective communication / point-to-point communication | released or reused after communication completes |

The static ledger answers “how large each kind of object is”; the lifecycle answers “whether they exist at the same time”. The training peak comes from the sum of objects still resident at the same moment, not the simple sum of all historical allocations.

### State Changes Within One Update

| Phase | Newly produced or enlarged state | State that must still be resident | Main peak risk |
|:---|:---|:---|:---|
| Start of the forward pass | input and first-layer activations | parameters, optimizer state | persistent state already occupies the baseline capacity |
| End of the forward pass | multi-layer activations, saved tensors, loss | parameters, optimizer state | stacked activations form the forward peak |
| Middle of the backward pass | parameter gradients gradually form | unconsumed saved tensors, parameters, optimizer state | activations and gradients overlap |
| End of the backward pass | complete parameter gradients | parameters, optimizer state | gradients and persistent state exist at the same time |
| Optimizer update | temporary update workspace | parameters, gradients, optimizer state | update temporaries may form a new peak |
| After cleanup | state that the next window must retain | parameters, optimizer state | zeroing gradients can retain the allocation; emptying and actual reclamation differ |

### Computing the Phase Peak from the Lifecycle

Let the size of the $i$-th deduplicated storage be $b_i$, and let $a_i(t)$ indicate whether it is resident in phase $t$, taking 1 if resident and 0 otherwise. The phase residency total and the theoretical peak are respectively:

$$
M_t=\sum_i a_i(t)b_i,
\qquad
M_{peak}=\max_t M_t.
$$

For example, construct a ledger in which resident parameters and optimizer state total 6 MiB: the end of the forward pass has another 6 MiB of saved volume, 12 MiB in total; the middle of the backward pass has 3 MiB of remaining saved volume and 2 MiB of formed gradients, 11 MiB in total; the update phase has 2 MiB of gradients and 5 MiB of temporary workspace, 13 MiB in total. The maximum appears in the update phase, not necessarily when activations and gradients overlap.

The allocator is responsible for requesting and reusing memory; allocated reflects its active allocations, and reserved additionally includes the free blocks it manages; total device occupancy may also include other allocation sources and processes. These count different objects from the theoretical ledger, so align the scope before checking. The first optimizer update may also create new state, so the steady-state ledger's “state is already resident” cannot be applied directly; see the [formula reference](./formula_reference.md) for the complete symbol conventions.

### Which Segment of the Lifecycle a Strategy Changes

| Strategy | Main change | Cost still to be borne |
|:---|:---|:---|
| Gradient accumulation | gradient residency time and optimizer update frequency | parameters still fully resident; the accumulation window extends the gradient lifecycle |
| Activation checkpointing | the saved range of activations and backward recomputation | parameters and optimizer state remain resident, and recomputation time is added |
| Offload | where state resides and transfer time | state still has to be saved, and transfer and synchronization waits are added |
| ZeRO | shard parameters, gradients, or optimizer state across participating processes by stage | global state still exists, and communication and restoration requirements are added |
| Mixed precision | byte width of some state and computation | master weight copies depend on the implementation; accumulation precision and finite values still need checking |

![Training-state lifecycle and peak overlap](../../docs/public/topic_discussion/backpropagation_training_mechanism/training_state_lifecycle.svg)

## Verification and Next Steps

In the ledger, first find the independent storage that forms the peak, then determine when it is last used. Next, compare recomputation and transfer in [05 Activation Checkpointing and Offload](./05_checkpointing_and_offload.md); when multi-GPU shares are involved, continue to [Part 01 · 06 VRAM and ZeRO](../../01_Hardware_Math_and_Systems/06_VRAM_Calculation_and_ZeRO.ipynb).

## Related Reading

| Material | Purpose |
|:---|:---|
| [Part 00 · 18 Memory Ledger and Runtime Evidence](../../00_Prerequisites/18_Memory_Profiling_and_Optimization.ipynb) | Review object lifecycle, the allocator, and the peak ledger. |
| [Part 01 · 06 VRAM Calculation and ZeRO](../../01_Hardware_Math_and_Systems/06_VRAM_Calculation_and_ZeRO.ipynb) | Extend the single-GPU ledger to state sharding. |
| [Part 02 · 10 Attention Backward and Custom Autograd](../../02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.ipynb) | Review the saved state of long-sequence Attention. |
| [Part 02 · 43 Unified Training Memory Ledger](../../02_PyTorch_Algorithms/43_Unified_Training_Memory_Ledger.ipynb) | Practice comparing phased residency and peak objects. |
