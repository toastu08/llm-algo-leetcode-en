# 07 Integration, Benchmarking and Adoption

## Learning Questions

An Attention kernel is faster when run on its own, yet shows almost no benefit after being moved into the decoder. The added layout copies may cancel out the speedup; even without extra copies, the originally small share of time taken by attention limits the improvement of the whole module.

Below, the weights are kept unchanged, only the Attention implementation is replaced, and it is put back into the decoder block (Block) — a model component composed of computations such as attention, projection, and residual. First understand the outputs, gradients, and compiled calls of the example in [Part 03 · 19 Operator Integration](../../03_Triton_Kernels/19_Triton_PyTorch_Op_Integration.ipynb), then use [Part 03 · 20 Block Integration](../../03_Triton_Kernels/20_Triton_Llama3_Block_Project.ipynb) to compare the full cost after replacing attention. The decision can be to keep, adjust, or revert; a local speedup is only a possible starting point.

## Shape Requirements for Connecting Projections and Residuals

Assume the reference attention receives tensors in the dimension order "batch, head, position, feature", while the new kernel requires a different layout. The call site must first adjust the dimensions; before the output is passed into the projection, the shape required by the projection must also be restored. If these two conversions are skipped when checking the kernel output in isolation, dimension errors at the integration point may be missed.

The full Block comparison uses the same inputs, weights, positional encoding, and mask. Only then can the difference be concentrated on the attention replacement and its adjacent conversions. The residual connection adds the sublayer input back to the output, so if the new implementation accidentally modifies the original input, the residual addition is also affected; a training call, in turn, must continue to check gradients, because a correct forward output does not define how backward propagation should be computed.

When integrating into training, a correct backward path must be provided for the current operator, and it must be verified how upstream gradients reach the inputs and parameters; integrating into a compiled graph also requires checking the compatibility of the operator interface with the compiled call. Checking the gradient of a simple operator together with the whole graph verifies only the integration behavior of that example. Attention forward, quantized multiply-add, or LoRA routing still require their own backward implementations and numerical checks before they can be used for training.

<a id="布局复制带来的额外耗时"></a>

## Extra Time Introduced by Layout Copies

A transposed view usually changes only the shape and strides; if the new kernel requires contiguous storage, an actual copy may be added before the call. This transfer, together with the cost of restoring the output layout, occurs within the full attention call. Measuring only the kernel body misses them.

Take a constructed example: the original Block takes 100 ms in total, of which the full reference attention call takes 10 ms and the remaining computation takes 90 ms. The new kernel body takes only 6 ms, but the extra layout conversion costs another 5 ms, so the new attention call totals 11 ms and the whole Block becomes 101 ms. The computation body is indeed faster, but the full call is slower; gradually widening the timing scope can locate where the 5 ms is added.

The figure below lays out the cost of the original Block and two candidates on the same scale: the other computation is unchanged, and the change comes from Attention and the added conversion. The third row reduces the conversion to 2 ms, making the total time 98 ms; all values are constructed for illustration.

![Other computation unchanged at 90 ms; Attention and conversion costs form full Blocks of 100, 101, and 98 ms](../../docs/public/topic_discussion/operator_optimization/operator_block_cost_comparison.svg)

| Comparison scope | Work included | What it explains |
|:---|:---|:---|
| Kernel body | Inputs with a prepared layout through to the attention output | Whether tiling and the computation itself are faster |
| Full attention call | Input conversion, kernel, output conversion | Whether interface adaptation cancels the local gain |
| Same-weight Block | Attention, projection, residual, and other original computation | How much component time the replacement saves |
| Multi-layer prefill | Per-layer computation and inter-layer data flow | Whether the local change survives at the target length |

## After Calling the New Interface, Is the Device Still Executing the New Kernel

Direct calls, compiled calls, and model components may go through different dispatch processes. For example, some inputs satisfy the new kernel's requirements while others trigger a fallback; the compiler may also keep the call or rewrite the surrounding operations into another set of computations. Therefore, the kernels in the device trace must be matched to the actual call before explaining where the time comes from.

If a fallback is found, first check the shape, layout, or precision conditions that trigger it, and compare that set of inputs according to how it actually executes. A function name or configuration switch alone cannot determine which implementation the device executed.

## The Kernel Is Faster, So Why Has the Whole Module Barely Changed

Continuing the example above, assume the layout conversion drops from 5 ms to 2 ms, so the full attention call becomes 8 ms. The remaining computation still takes 90 ms, the Block takes 98 ms in total, and the time drops by 2%. The 4 ms saved in the kernel body is partly cancelled by the interface conversion; the remaining gain, put back into the whole Block, is an even smaller proportion. Here the other computation and overlap relationships are assumed unchanged; the numbers illustrate the cost composition and are not measured results.

Having the two implementations use the same batch of inputs and the same set of weights and measuring them alternately over multiple rounds reduces the influence of input differences and device state changes. First compilation and preparation costs are accounted separately; after the prefill length changes, compare separately, to avoid a speedup on a long input masking a regression on short inputs. When comparing the same component across lengths, also keep the weights fixed; if the model is regenerated for each length, only the pairing within each group can be explained, and inter-group changes cannot all be attributed to length.

## Which Inputs Are Suitable for Keeping the New Implementation

A new implementation may have an advantage only on long sequences, or it may be faster while using more memory. Whether to adopt it depends jointly on the output error at that length, the full call time, and the resource budget: keep the new implementation when the gain is sufficient and the budget allows; keep the original path when short inputs regress; fix the computation or interface first when the output is wrong. If dispatch is by length, the judgment and the dispatch itself are also part of the full call, and inputs near the boundary must also be checked, to avoid verifying only shapes in the middle of a bucket.

For example, assume that before the comparison it was agreed that at the target shape the Block time must drop by at least 2%, peak memory must not exceed 8 GiB, and the output must meet a given tolerance. If paired measurements support an improvement from 100 ms to 98 ms, the peak is 7 GiB, and the values and the actual execution path have both been checked, the new implementation can be kept under this set of conditions. If only the 98 ms time is available, without peak memory or an actual call record, measure the missing items first; if the output already exceeds the tolerance, fix the computation first. Missing observations and known non-compliance cannot lead to the same conclusion.

## When Capacity or Cost Limits Change the Candidate

If the target expands from a forward component to training or multi-device tasks, it must also accommodate parameters, gradients, and optimizer states. ZeRO is a set of methods that shard these training states across participants, and different stages shard different objects; offload, in turn, moves some states to the host or storage. What they change is how state is stored and transferred, not the computation formula of the attention kernel.

Assume that 2 GiB of data is moved to the host and then must be transferred back to the GPU each time; estimated at an effective bandwidth of 16 GiB/s alone, this one-way transfer takes 125 ms, before accounting for reallocation and waiting. Therefore, a scheme that can run after reducing residency must still add the transfer to the full task time before it can be compared with a scheme that does not offload.

[Part 04 · 16 ZeRO Configuration](../../04_CUDA_and_System_Optimization/16_DeepSpeed_Zero_Config.ipynb) checks combinations of state sharding and offload conditions; a parseable configuration is only a prerequisite for running, and real state sharding still requires training validation. [Part 04 · 17 Offload Paths](../../04_CUDA_and_System_Optimization/17_Heterogeneous_Training_CPU_Offload_NVMe_Offload.ipynb) estimates transfer separately and compares residency with CPU round trips; entering NVMe also requires accounting for storage reads and writes. If both implementations can satisfy the target workload, first use [Part 04 · 18 Implementation Selection](../../04_CUDA_and_System_Optimization/18_CUDA_vs_Triton_vs_PyTorch.ipynb) to compare maintenance and applicable conditions, then use [Part 04 · 19 Cost Selection](../../04_CUDA_and_System_Optimization/19_TCO_and_Hardware_Selection.ipynb) to compare total cost of ownership (TCO). Cost comparison fixes the business volume, quality, latency, and observation period; theoretical compute and peak throughput cannot directly stand in for qualified business output.

After completing the same-weight Block comparison, when it is necessary to expand to a multi-layer prefill workload, proceed to [Part 05 · 05 Standalone Integrated Project](../../05_Integrated_Projects_and_Decisions/05_Operator_Optimization_Delivery/index.md), and recount the number of calls, input length, and inter-layer overhead. For the run entry points and results of the different exits, see the [Experiment Asset Table](./experiment_assets.md).
