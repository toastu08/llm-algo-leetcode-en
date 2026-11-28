# Operator Optimization Question Chain: From Attention Computation to Workload Re-measurement

Suppose a decoder slows down during prefill with long inputs, and the execution trace shows that Attention consumes a large share of the time. We then compare along the same question: whether the existing PyTorch path can be improved by compilation, whether attention tiling reduces intermediate reads and writes, and whether the gain from the replacement survives into the component and the target workload. This describes the judgment process; the actual conclusions come from measurements in the corresponding environment.

![Choosing a compilation or kernel candidate from the attention baseline, then moving to workload re-measurement](../../docs/public/topic_discussion/operator_optimization/operator_optimization_overview.svg)

## First Fix the Attention Computation Being Compared

Attention computes scores from queries (Q) and keys (K), then mixes the corresponding values (V). Keep the same set of Q/K/V, head count, sequence length, data type, and causal mask, verify candidate outputs against the PyTorch reference path, and record the backend actually invoked. The explicit matrix computation used for teaching makes the semantics easy to understand; the performance baseline, by contrast, uses an execution path that is available in the current environment and has an explicit configuration. Before comparing a tiling scheme, also cover the tail tile, different lengths, and numerical error. If indexing and boundary handling are unfamiliar, you can first complete [Part 03 · 01 Vector Addition](../../03_Triton_Kernels/01_Triton_Vector_Addition.ipynb) and then return to the attention computation.

A smaller computation first illustrates the timing boundaries: $z=\operatorname{SiLU}(x)\odot y$ applies the activation and then an elementwise multiply to $x,y$ of the same shape, and SiLU turns each value $t$ into $t/(1+e^{-t})$. The kernel itself starts from inputs whose layout is ready; the full call also includes adaptation cost; and the component further includes the upstream and downstream computation. An attention replacement likewise needs these timing scopes distinguished.

![Timing scopes of the kernel itself, the full call, and the component](../../docs/public/topic_discussion/operator_optimization/operator_comparison_scope.svg)

## First Assess What Compilation Can Change

Within the same component, projections, layout transformations, and elementwise computation may produce extra submissions and intermediate tensors. First compare op-by-op execution with the compiled candidate: check whether the graph is captured completely, which operations are fused, and which dependencies still require a write-back to be preserved; then time first compilation and steady-state execution separately. If attention is already executed by an efficient backend, fusing the surrounding operations does not mean the attention kernel changed; if the remaining time is concentrated inside attention, then move on to tiling and a custom kernel. For the basis of this judgment see [Graph Compilation, Fusion, and Execution Candidates](./02_graph_compilation_and_fusion.md).

Once the candidate is clear, verify that the input conditions, compilation artifacts, and device calls in the records correspond to the same comparison. The same function name may generate several specialized copies of code; attention inside a component may also dispatch to another backend. Only after this mapping is clear does the later fast/slow comparison have a definite object.

## Is Time Spent on Matrix Computation or Intermediate Reads and Writes

Explicit attention produces score or probability matrices that grow with the square of the sequence length. Only by tracking where these intermediate values are read from, where they are reused, and when they are written back can you explain which transfers a tiling scheme intends to save. Shared memory and registers take on storage duties, while Tensor Cores take on matrix computation; how the logical tiling ultimately maps onto them depends on the generated code and the device. When you find an incorrect stride, a repeated read, or a boundary anomaly, you can locate it with [Part 01 · 16 Thread Cooperation and Shared Memory](../../01_Hardware_Math_and_Systems/16_Warp_Block_SharedMemory_Basics.ipynb) and [Part 03 · 17 Memory Debugging](../../03_Triton_Kernels/17_Triton_Memory_Model_and_Debug.ipynb).

Two smaller examples can separately check addressing and reduction scope: a transpose changes the addressing stride, while tail-tile padding must not change the true count. The figure below uses a transposed view and the mean square of three elements to show where these two classes of error come from.

![Two independent examples of transpose stride and padded reduction](../../docs/public/topic_discussion/operator_optimization/operator_memory_flow.svg)

## Is Fusion Worth It to Eliminate the Write-Back

Putting attention's score computation, normalization, and output accumulation into the same kernel can shorten the lifetime of intermediate values. A simpler comparison is `z = SiLU(x) * y`: with separate execution, the activation result is first written back and then read by the multiply; after fusion, the result can be consumed directly in the local computation. If the intermediate result is also used by another branch, the data that branch needs must be preserved. Fusion may also enlarge local state and increase register usage, so check both the reads and writes saved and the added resource pressure.

![Separate versus fused path comparison: whether the intermediate activation needs a write-back](../../docs/public/topic_discussion/operator_optimization/operator_fusion_lifecycle.svg)

## How to Preserve Attention Results After Tiling

Start with matrix reuse: M and N are 2 and K is 4, with two K positions processed per round; the two rows of A and the two columns of B together form four outputs. The next round keeps accumulating into these four partial sums instead of clearing them and recomputing.

![The same A and B sub-tiles serve multiple outputs, preserving partial sums along the K dimension](../../docs/public/topic_discussion/operator_optimization/operator_gemm_tile_reuse.svg)

With a query tile fixed, reading K/V in batches requires continuously updating the per-row maximum, the exponential sum, and the output accumulator, and rescaling the old contributions when the maximum changes. Only this way can the corresponding attention output be obtained without storing the full score matrix. [Part 03 · 11 FlashAttention](../../03_Triton_Kernels/11_Triton_Flash_Attention.ipynb) is used to implement and verify this path. If you move further to per-token decoding, paged addressing and KV quantization change the read addresses and the numerical restoration respectively, and each needs its own state and error checks; see [Data Paths for Matrix Computation and Inference State](./04_attention_and_inference_data_paths.md) for details.

For example, the scores of four keys are 1, 2, 3, and 4, with two keys processed per tile. The second tile raises the row maximum from 2 to 4, so both the old exponential sum and the old weighted accumulator must be multiplied by $e^{-2}$ before adding the new tile's contribution. The value vectors $v_1$–$v_4$, exponential sum $\ell$, and weighted accumulator $a$ in the figure correspond to this constructed example.

![After the second tile changes the maximum, both numerator and denominator are rescaled](../../docs/public/topic_discussion/operator_optimization/operator_attention_block_state.svg)

## Which Layer Must Change for the Remaining Bottleneck

The same tiling may have different register requirements, shared memory usage, and instruction efficiency on different devices. If the bottleneck is still inside the kernel, use [Measurement Attribution and Tuning](./05_measurement_profiling_and_autotuning.md) to check thread cooperation, matrix instructions, and data reuse; if input transfers or a large number of small task submissions have become the critical path, then separately evaluate the dependency between transfer and computation and the reuse of operation submissions.

Buffer reuse must also wait for references and in-flight accesses to finish. When a tensor has been freed but the allocator still reserves device memory, distinguish reusable free blocks from data still in use; do not directly judge a device footprint that does not drop immediately as a leak. The figure below examines three objects—transfer, submission, and memory; for the concrete streams and events, graph replay, and device memory observation see [Transfer, Submission, and Device Memory Lifecycle](./06_cuda_execution_and_runtime_constraints.md).

![Batched transfers, repeated submissions, and buffer reuse correspond to different dependencies and completion conditions](../../docs/public/topic_discussion/operator_optimization/operator_execution_path.svg)

Draw the waiting onto a timeline: three independent batches of input, each transferring for 4 ms and computing for 6 ms. Serial execution totals 30 ms; when concurrency conditions hold, the B and C transfers can be covered by the previous batch's computation, giving an ideal double-buffered pipeline of 22 ms. In the figure, blue is transfer and orange is computation; the arrows indicate this batch's dependencies. These are constructed times.

![Serial and double-buffered pipeline on the same scale; buffer 0 is handed to C after A's computation finishes](../../docs/public/topic_discussion/operator_optimization/operator_transfer_pipeline_timeline.svg)

## How Configuration Search Tests the Bottleneck Hypothesis

When the sequence length and head dimension change, the suitable tiling, warp count, and pipeline stages may also change. For each group of shapes, first verify candidate correctness, then record the first-compilation and search cost and the steady-state time after warmup separately; [Part 03 · 09 Autotuning and Benchmark Measurement](../../03_Triton_Kernels/09_Triton_Autotune_and_Profiling.ipynb) provides configuration-search and timing exercises. Configuration search answers “which is faster among the given candidates,” while the performance trace explains why: for example, whether a larger tile degrades under resource pressure, or whether a kernel speedup is canceled by other stages. A valid but slower candidate can also help narrow the next round of search.

![Compilation and search cost on the first call versus repeated execution after a cache hit](../../docs/public/topic_discussion/operator_optimization/operator_autotune_evidence.svg)

Configuration search must also explain the resource trade-off. In the figure below, each cell represents a 4×4 output: 16×16 and 32×32 output tiles retain 256 and 1,024 logical partial sums respectively, and the bar length does not represent actual register allocation or time.

![Reuse opportunities and partial-sum burden after enlarging the output tile](../../docs/public/topic_discussion/operator_optimization/operator_tile_resource_tradeoff.svg)

## Does the Full Call Improve After Replacing It Back into the Component

To check the effect of a single-component replacement, you can replace Attention in [Part 03 · 20 Same-Weight Block Comparison](../../03_Triton_Kernels/20_Triton_Llama3_Block_Project.ipynb), re-verify the output, and measure component time separately. If the local kernel is faster but the Block gain is small, check its original share of total time and the layout conversions, calls, and synchronization overhead introduced by the replacement. Keep a record even when the candidate is slower, and use it to adjust or reject adoption.

This cancellation can be explained with constructed costs: the original Block takes 100 ms, of which Attention takes 10 ms and the remaining computation 90 ms. The candidate Attention drops to 6 ms, but the conversion adds 5 ms, so the full time becomes 101 ms instead; only after reducing the conversion to 2 ms does it reach 98 ms. The three rows in the figure use the same time scale.

![After a local saving of 4 ms, the added conversion decides whether the full Block is 101 or 98 ms](../../docs/public/topic_discussion/operator_optimization/operator_block_cost_comparison.svg)

At the same-weight Block level, you can decide whether to keep, adjust, or roll back based on the output, actual calls, full time, and resource budget. Even if the local computation is faster, interface cost may make the candidate unsuitable for the current component; a slower result likewise indicates where to change next. For the specific workload and registered results see [Experiment Assets Table](./experiment_assets.md).

When you need to extend to multi-layer prefill, you can choose [Part 05 · 05 Independent Integrated Project](../../05_Integrated_Projects_and_Decisions/05_Operator_Optimization_Delivery/index.md). It generates its own inputs and re-measures a two-layer decoder; the Block report is not used as input. The dashed lines below indicate that implementation code can be reused, not that existing local conclusions automatically apply to the new workload; training backward and online serving also each need their own verification.

![Evidence relationships among the local kernel, the same-weight component, and the independent workload](../../docs/public/topic_discussion/operator_optimization/operator_optimization_evidence_flow.svg)
