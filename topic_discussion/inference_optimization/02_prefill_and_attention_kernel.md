# 02 Model Forward and Execution

## Learning Questions

The first-token wait for a long input may come from attention, or from projections, the feed-forward network, or the submission of large numbers of small computations. Only by placing one forward pass back into the decoder layer is it possible to judge whether intermediate reads and writes should be reduced, the computation batch enlarged, or the execution path changed.

Along the input of the same layer, observe attention, the dense feed-forward computation, and the sparse expert computation separately; then distinguish the shapes of prefill and decode, as well as the changes brought by fusion and backend dispatch.

![In-layer data flow along with read/write, shape, and submission costs within one model forward pass](../../docs/public/topic_discussion/inference_optimization/prefill_attention_zh.svg)

## A Forward Pass Is Not Only Attention

Take a LLaMA-style Pre-Norm decoder layer as an example, where Pre-Norm means normalization is performed before the attention and feed-forward sublayer computation. The main state is first normalized, then passes through attention and a residual update, and afterward through another normalization, the feed-forward network (FFN), and a second residual update. Other models may place normalization elsewhere or organize residuals differently, and the layer structure must be split according to the actual model. Attention mixes information across positions, and the feed-forward network transforms the channels of each token; projections, normalization, and residual reads and writes also consume time. Counting only the Attention kernel cannot explain the whole layer.

The same set of weights processes multiple input positions during prefill and the new position of each active request during ordinary decode. Let $T$ be the total number of tokens in this round and $D$ the hidden width; the layer input is $X\in\mathbb R^{T\times D}$. Changes in the number of input rows change the projection and feed-forward matrix shapes at the same time; attention is also affected by history length and the KV representation. An implementation that is fast at prefill may therefore not suit small-batch decode.

For example, 512 input positions of a single request can form 512 rows of projection during prefill; after entering ordinary decode, each forward pass usually has only one new position for this request, yet must still read this layer's weights and the previous KV. The former has more rows sharing the weights, while the latter computes few rows each time and keeps growing its history reads. Understanding this difference before looking at chunking and fusion is what explains why reducing intermediate reads and writes or short-call overhead is clearly effective only for certain shapes. Computation volume and hardware intuition can be revisited in [Parameter Count and FLOPs](../../01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.ipynb) and [GPU Architecture and Memory](../../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb) respectively.

| In-layer object | Main work | Costs that must be separated |
| --- | --- | --- |
| Projection and attention | Generate Q/K/V, read context, and aggregate | Projection matrices, attention kernels, KV reads and writes |
| Dense feed-forward | Each token passes through gating and output projection | Matrix computation, intermediate activation reads and writes |
| MoE feed-forward | Routing, grouping, expert computation, and combining | Reordering of tokens, expert batches, output restoration |
| Normalization and residual | Reduction, scaling, and element-wise updates | Memory reads and writes, small-task submission, and fusion |

## Attention Chunking and Request Granularity Are Different Changes

Explicit attention writes the large score matrix back to GPU memory. FlashAttention computes scores block by block and updates online the maximum, normalization denominator, and output accumulator needed by Softmax, avoiding storage of the full score matrix. It changes how a single attention computation is performed; chunked prefill changes how many input tokens the server accepts at once, and the prefix cache skips identical inputs that have already been computed. The three act on the kernel, the scheduling granularity, and computation reuse respectively. When the update relation between blocks needs to be derived, go to [Part 02 · 20 FlashAttention Simulation](../../02_PyTorch_Algorithms/20_FlashAttention_Sim.ipynb), then return here to compare reads and writes with the full forward cost.

After a long input appears, first check whether prefill really occupies most of the time. If internal operator reads and writes dominate, compare the actual SDPA path; if existing decoding requests are blocked by the long input, observe the serving rounds; if the same prefix is processed repeatedly, observe the number of reused tokens. These three kinds of cause lead respectively to attention-kernel, stage-scheduling, and prefix-reuse analysis, rather than attributing a TTFT change directly to attention.

## How the Dense Feed-Forward Forms Three Projections

Take SwiGLU as an example; let the intermediate width be $F$, the gate and up-projection weights be $W_g,W_u\in\mathbb R^{D\times F}$, and the down-projection weight be $W_d\in\mathbb R^{F\times D}$. Ignoring bias, the feed-forward output for the same batch of inputs is:

$$
\operatorname{FFN}(X)=
\bigl[\operatorname{SiLU}(XW_g)\odot(XW_u)\bigr]W_d.
$$

Here $\odot$ is element-wise multiplication, and $\operatorname{SiLU}(z)=z\,\operatorname{sigmoid}(z)$; SwiGLU uses the activation result of one path to modulate the other projection, forming a gate. The first two projections produce two $T\times F$ intermediates, and the gate multiplication then forms the input to the down projection. Fusing the gate with the multiplication can eliminate some intermediate write-backs; whether the matrix projections can also be fused depends on the implementation and resource limits.

When $T$ is small, each computation is short and the number of calls is unchanged, so startup and host submission may take a large share; as $T$ grows, the effects of matrix efficiency and intermediate reads and writes also change. The comparison should count the complete feed-forward call, not just the activation function. Adjacent small computations such as normalization plus residual may also offer fusion opportunities, and the actual gain needs to be explained jointly by the generated path and component timings.

## MoE Splits One Batch of Rows into Multiple Expert Batches

MoE uses a small number of selected experts to process each token. With eight experts and two experts selected per token, one token has only two assignments, possibly corresponding to two single-row matrices; with sixteen tokens distributed evenly there are thirty-two assignments in total, and each expert processes four rows on average. The same total token count with different routing concentration still forms different numbers of active experts and matrix shapes.

The executor reorders inputs by expert, completes the computation, and then combines the results by original token position with weights. Reordering, expert computation, and combining all belong to the complete call cost; speed or total weight residency cannot be inferred from the activated parameter count alone. For grouping and weighted restoration under a fixed route, see [MoE Expert Execution](../../02_PyTorch_Algorithms/INF-MOE-EXECUTION_MoE_Inference_Dispatch_and_Expert_Execution.ipynb). Here the expert selection stays unchanged, and the serving scheduler must not arbitrarily modify model routing in order to balance load.

The figure below expands only this expert call segment: the original token identity and routing weights are preserved through grouping, and the output is restored along the inverse mapping. Together with the attention figure above, it explains the two kinds of in-layer computation.

![Expert grouping, computation, and weighted restoration under a fixed route](../../docs/public/02_PyTorch_Algorithms/inf_moe_execution_flow.svg)

## Fusion and Dispatch Decide What Actually Executes

The same mathematical expression may go through per-operator execution, compile-time fusion, or a dedicated kernel. SDPA is the scaled dot-product attention interface, and the actual backend depends on shape, data type, mask, and device; dense feed-forward and normalization also have their own capability conditions. Only by checking the kernel names, call counts, and intermediate tensor reads and writes in the execution trace is it possible to know which computations the interface call ultimately executed.

Take a fragment made of a residual connection, RMSNorm, and SwiGLU as an example, where RMSNorm normalizes by the root mean square of the features and then applies learnable scaling parameters. Compilation may reduce submission and intermediate reads and writes between these operators, and it also introduces a first-compilation cost. The [Execution Dispatch experiment](../../02_PyTorch_Algorithms/INF-EXECUTION-DISPATCH_Inference_Fusion_and_Backend_Dispatch.ipynb) measures first preparation and steady-state calls separately; steady state means repeated execution after preparation is complete, so short-lived tasks and high-reuse services may choose different paths.

Suppose a fragment takes 1 ms per-operator and 0.6 ms at steady state after compilation, but costs 200 ms more preparation time than the reference path; these are constructed values. When calling repeatedly $N$ times, the reference totals $N$ ms and the candidate totals $200+0.6N$ ms, so the preparation cost only starts to be offset beyond 500 calls. If the complete forward pass originally took 10 ms and only this 1 ms segment is optimized while other parts stay unchanged, the steady-state forward also only drops from 10 ms to 9.6 ms. The component's 40% reduction corresponds to 4% of the whole forward pass, and a request also has input processing, queueing, and return time, so the gain must be explained over the actual affected time range.

CUDA Graph addresses a different part of the cost: it records a segment of GPU work that satisfies the capture conditions and replays it later, reducing the CPU's per-call submission overhead. Compilation fusion can change the kernel count and intermediate tensor reads and writes, whereas Graph replay does not automatically fuse these kernels, and the two can be combined. If the device computation of the fragment above is already short but a clear submission gap remains between calls, compare per-call submission with Graph replay of the same computation; the replay gain cannot be attributed to matrix computation itself becoming faster.

Replay requires the execution structure and the referenced memory addresses to satisfy the capture constraints. When request length or batch changes, bucketing, padding, or maintaining multiple graphs may be needed, increasing preparation time and residency. First use a fixed shape to compare capture cost, steady-state completion time, and values after input updates, then return to the actual workload to check the applicable share; for the specific exercise see [Part 04 · 11 CUDA Graph and JIT Compilation](../../04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.ipynb).

After reducing the time of one forward pass, ordinary autoregressive generation still has to wait for the current token to be selected before the input of the next position can be determined. If the goal is to reduce the number of target-model call rounds needed to generate the whole answer, draft candidates and batched verification must be compared further; the added draft computation and verification overhead must also be counted in the request time.

| Observation | Next comparison | Key evidence |
| --- | --- | --- |
| Attention internal time and intermediate reads and writes are large | Explicit reference implementation and actual SDPA path | Numerical values, kernels, time, and peak |
| Gaps between short tasks such as normalization and gating are obvious | Per-operator and compile-time fusion | Graph breaks, startup and steady-state cost |
| MoE expert matrices are very small or there are many calls | Per-token and per-expert execution under a fixed route | Reordering and combining cost, load, and call shape |
| In-layer speedup does not improve the request | Return to the queue, cache, or stage quotas | Complete request time and serving rounds |

After confirming the kernels actually invoked and their time, compare the target workload according to [Benchmark and Decision](./07_benchmark_and_decision.md); when chunks or kernels need to be rewritten, go to [Operator Optimization](../operator_optimization/intro.md).

## Related Reading

- [FlashAttention paper](https://arxiv.org/abs/2205.14135)
- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention)
- [Data flow of the decoder layer](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb)
