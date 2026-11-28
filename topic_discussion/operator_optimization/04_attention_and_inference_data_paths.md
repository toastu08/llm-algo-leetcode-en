# 04 Matrix Computation and Inference Data Paths

## Learning Questions

Attention computation over long inputs produces a very large score matrix. If it is split into small blocks and the local scores are not kept after computation, how can you obtain a result that corresponds to the full-row Softmax?

Attention contains two matrix multiplications (GEMMs), and the Softmax in between divides the exponential of each score by the sum of exponentials over the whole row to obtain normalized weights. First look at how matrix sub-blocks are reused, then track the cross-block state using the same query and the positions of four keys: after the old scores are discarded, which quantities must still be kept? After understanding this computation, choose the corresponding read branch according to input length, head structure, or storage layout.

## How GEMM Sub-blocks Participate in Multiple Multiply-Adds

Let $A$ be an $M\times K$ matrix and $B$ a $K\times N$ matrix; the output $C=AB$ has $M$ rows and $N$ columns. Each output element must accumulate K products. When computing one output sub-block, the same row of A can be used by multiple output columns, and the same column of B can be used by multiple output rows; keeping these input sub-blocks on chip creates an opportunity to reduce repeated fetches. The accumulator holds the partial sum that is not yet complete; the same output block continues accumulating along the K dimension, and a new output block starts again from zero.

For example, a $2\times2$ output block contains four dot products. When processing one segment of input along the K dimension, the two rows of A serve the two output columns respectively, and the two columns of B serve the two output rows respectively. Enlarging the output block increases this reuse, and also increases the partial sums kept at the same time; for the specific tiling and tail accumulation, see [Part 03 · 05 GEMM](../../03_Triton_Kernels/05_Triton_GEMM_Tutorial.ipynb).

In the figure below, let M and N both be 2 and K be 4, and process two K positions per round. One row of A serves two output columns at the same time, and one column of B serves two output rows at the same time; the second round continues accumulating onto the original four partial sums.

![A and B sub-blocks reused for four outputs and accumulated along the K dimension into the same output block](../../docs/public/topic_discussion/operator_optimization/operator_gemm_tile_reuse.svg)

Inputs, accumulators, and outputs can use different types, for example low-precision inputs accumulated at higher precision and then converted for output. Tensor Cores are matrix computation units, and the calling path must also satisfy their shape, layout, and type conditions; CUDA's WMMA interface lets one warp collaboratively execute matrix operations, and an NVIDIA warp contains 32 threads. For the specific constraints, consult [Part 04 · 07 Matrix Instructions](../../04_CUDA_and_System_Optimization/07_Tensor_Core_MMA_Programming.ipynb), rather than guessing the execution method from the input precision alone.

Input sub-blocks must also be delivered to the computation site in time. [Part 04 · 06 Shared Memory GEMM](../../04_CUDA_and_System_Optimization/06_CUDA_Shared_Memory_Optimization.ipynb) has the threads in a block jointly load and consume the current sub-block; an asynchronous pipeline instead tries to load the next block while consuming the current one. The two sets of buffers hold the current and subsequent data respectively, waiting for the data to be ready before consumption and confirming that the old data has been fully read before reuse. Whether the two can overlap in time requires further observation of the actual wait intervals; for a thread-level asynchronous copy exercise, see [Part 04 · 09 Asynchronous Copy](../../04_CUDA_and_System_Optimization/09_CUDA_Async_Copy_Pipeline.ipynb).

Attention adds row normalization between the two matrix multiplications. It cannot simply compute each block independently and then concatenate them; different K/V blocks must share the same normalization reference. The following tracks the forward output; to connect it to training, the saved quantities, recomputation, and gradients required by the backward pass must be verified separately, see [Training body 02 · Transformer Local Backward](../backpropagation_training_mechanism/02_autograd_and_transformer_backward.md).

## How Tiling Avoids Storing the Full Score Matrix

Let the query matrix be $Q\in\mathbb{R}^{N_q\times d}$, the key matrix be $K\in\mathbb{R}^{N_k\times d}$, and the value matrix be $V\in\mathbb{R}^{N_k\times d_v}$. $N_q,N_k$ denote the numbers of queries and keys respectively, $d$ is the dot-product dimension, and $d_v$ is the output feature dimension. Normalizing each row over the valid key positions gives the output:

$$
O=\operatorname{softmax}\!\left(QK^\mathsf{T}/\sqrt{d}+M\right)V.
$$

Here $M$ denotes the mask: allowed positions add zero, excluded positions add negative infinity; each valid query has at least one allowed key, and $O$ is the attention output. Direct computation produces a score matrix containing $N_qN_k$ elements. Tiling instead computes only the scores between the current Q block and one K block at a time, then proceeds to the next K/V block.

<a id="跨块保留的最大值、指数和与输出累积量"></a>

## Row Maximum, Exponential Sum, and Output Accumulator Preserved Across Blocks

First consider only one query. Suppose the scaled scores of four valid keys are 1, 2, 3, and 4 in order, with corresponding value vectors $v_1,v_2,v_3,v_4$, each having $d_v$ components. Split the keys into a first and a second block, two each. After the first block is computed, the scores can be discarded, but the row maximum $m_1$, the sum of exponentials after subtracting that maximum $\ell_1$, and the weighted accumulation vector $a_1$ that has not yet been divided by the exponential sum must be kept:

$$
m_1=2,\qquad \ell_1=e^{-1}+1,\qquad a_1=e^{-1}v_1+v_2.
$$

The second block brings scores 3 and 4, and the full-row maximum becomes $m_2=4$. The exponentials of the first block were originally computed relative to the maximum 2 and must now be uniformly changed to be relative to 4, so the old contributions are all multiplied by $e^{2-4}=e^{-2}$ before adding the second block:

$$
\ell_2=e^{-2}\ell_1+e^{-1}+1,\qquad
a_2=e^{-2}a_1+e^{-1}v_3+v_4.
$$

After expansion, the coefficients of the four value vectors are $e^{-3},e^{-2},e^{-1},1$ respectively, consistent with the exponentials of the full-row scores after subtracting the maximum 4. Finally, the output for this query is $o=a_2/\ell_2$. If only the exponential sum is rescaled and the weighted accumulation is missed, the numerator and denominator use different scaling references, and the result changes accordingly. Repeating this computation row by row for a group of queries gives the attention output of the Q block; between the two blocks, only the maximum, the exponential sum, and the weighted accumulation need to be passed along, without keeping the full score matrix. [Part 02 · 20 FlashAttention Simulation](../../02_PyTorch_Algorithms/20_FlashAttention_Sim.ipynb) and [Part 03 · 11 FlashAttention](../../03_Triton_Kernels/11_Triton_Flash_Attention.ipynb) expand this recurrence and the kernel implementation, respectively.

![Rescaling the exponential sum and the weighted accumulation together between two attention blocks](../../docs/public/topic_discussion/operator_optimization/operator_attention_block_state.svg)

## Choosing a Read Branch by Input and Storage Conditions

The tiling above preserves the attention definition; what changes is how the scores and intermediate state are computed and stored. Put back into the model, the number of queries, the number of key-value (KV) heads, the historical addresses, and the numerical representation change the matrix shapes, the number of reads, and the recovery work respectively. Prefill and decode first help determine the working set, and then the head mapping, paging, or quantization branch is chosen according to the model; the weights and adapters handle parameter reads for the linear layers. When comparing implementations in each branch, fix the structure and valid positions of the chosen model.

### How Prefill and Decode Change the Main Working Set

Prefill usually processes multiple query positions at once; decode, which generates one token at a time, uses a new query to read the K/V of the existing context, so the number of queries is small while the context grows with generation. The former lets multiple queries reuse the K/V that has been read in, while the latter repeatedly reads a cache that grows with the context. Therefore, the same attention formula gives rise to different matrix shapes and memory-access requirements.

When decode reads the cache, it must also preserve the original position corresponding to each key; the transformation semantics can be reviewed in [Part 02 · 03 RoPE](../../02_PyTorch_Algorithms/03_RoPE_Tutorial.ipynb). Rotary position embedding (RoPE) rotates pairs of query and key features according to position; a newly generated query uses its own position, and the keys in the cache keep the rotation corresponding to their original positions. Taking the wrong position changes the dot-product scores, so a different result is computed even if the memory addresses happen to be correct. [Part 03 · 10 RoPE](../../03_Triton_Kernels/10_Triton_Fused_RoPE.ipynb) expands this process from indexing and elementwise rotation.

<a id="头共享和有效长度怎样约束-kv-读取"></a>

### How Head Sharing and Effective Length Constrain KV Reads

During decode, each query head must read the corresponding K/V; the definition of the head structure is in [Part 02 · 04 Attention](../../02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb). Grouped-query attention (GQA) lets multiple query heads share one set of K/V, thereby reducing the KV heads that must be stored. Let the number of query heads be $H_q$ and the number of KV heads be $H_{kv}$, requiring that $H_q$ is divisible by $H_{kv}$. Each KV head serves $G=H_q/H_{kv}$ query heads, and the zero-based query head $h_q$ corresponds to:

$$
h_{kv}=\left\lfloor h_q/G\right\rfloor.
$$

For example, when $H_q=8$ and $H_{kv}=2$, query heads 0–3 read KV head 0, and query heads 4–7 read KV head 1. What is shared is the K/V; the eight query heads still compute their own scores and outputs separately. What is implemented here is the head structure already given by the model; when comparing two GQA kernels, fix the same head counts, weights, and mapping, and do not conflate changing the model's head structure with replacing the kernel implementation as one and the same optimization.

Once the head numbering is determined, which positions are valid must also be determined. Suppose two requests in the same batch have lengths 3 and 5, and both are padded in storage to 5. The last two positions of the first request must be excluded before Softmax; if they are counted in the exponential sum and only the final output is masked, the weights of the first three positions have already been changed. [Part 03 · 12 Variable-Length GQA](../../03_Triton_Kernels/12_Triton_Variable_Length_GQA.ipynb) handles this length difference together with the query-head mapping in the same decode computation.

<a id="分页与量化分别改变什么"></a>

### What Paging and Quantization Each Change

Reading K/V by logical position above does not require them to be contiguous in physical storage; the paging mechanism is in [Part 02 · 22 Paged Cache](../../02_PyTorch_Algorithms/22_vLLM_PagedAttention.ipynb). Taking 4 tokens stored per page as an example, the zero-based position 6 is in logical page 1 at offset 2 within the page; if the block table maps logical page 1 to physical page 9, the data is fetched from offset 2 of physical page 9. Changing the physical page arrangement should still read the K/V of the same logical position.

Quantization further changes the values stored within a page; the representation and error can be reviewed in [Part 02 · 54 KV Quantization](../../02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb). When reading, the kernel fetches the low-bit values and the scaling information at the same time, recovers an approximate K/V, and then uses it in the computation. Thus, paging changes "where to fetch from", while quantization changes "how the fetched values are recovered"; the latter also introduces approximation error. Some formats also store a zero point, that is, the quantized code corresponding to the real value zero. When comparing cache capacity, this scaling, zero-point metadata, and layout padding must all be counted; the ratio of floating-point to quantized bit width cannot be used alone as the actual saving.

| Change | Relationship preserved | New object to verify |
|:---|:---|:---|
| Tiled computation | Attention definition on valid positions | Cross-block state, rescaling, and tail blocks |
| KV head sharing | Each query head still has an independent output | Mapping from query heads to KV heads |
| Paged storage | Logical token order and values | Block table, physical page, and in-page offset |
| KV quantization | Valid positions and access relationships | Quantized values, scaling information, error, and actual stored bytes |

Paging and quantization can also be combined: the block table first determines the physical page, and on read the quantized values and scaling information are located according to that page's data layout. If the scaling information is stored per token and per head, addressing must use both the correct in-page position and the KV head number; a correct page address with the wrong scaling still changes the output. To verify the two changes separately, use the address, value, and interface timing of [Part 03 · 13 PagedAttention](../../03_Triton_Kernels/13_Triton_PagedAttention.ipynb), or the output and byte comparison of [Part 03 · 16 Quantized KV Decode](../../03_Triton_Kernels/16_Triton_KV_Cache_Quantized_Decode.ipynb). To judge whether quantization is faster, quantization, recovery, and attention computation must also be timed together.

### Reading Weights and Adapters

Weight quantization handles linear-layer parameters, and KV quantization handles request context; the multiply-add representation is in [Part 02 · 25 W8A16](../../02_PyTorch_Algorithms/25_Quantization_W8A16.ipynb). Weights quantized per output channel must recover the scale according to the output channel; KV quantized per vector is recovered when reading the corresponding token and head, and the two use different scaling indices. If low-bit values are first recovered to floating point and then participate in multiply-add, what is saved is storage and read bytes, while dequantization work is added; the actual compute instruction cannot be inferred from the storage bit width.

[Low-rank adaptation (LoRA)](../../02_PyTorch_Algorithms/14_LoRA_Tutorial.ipynb) uses two smaller matrices to produce an output increment for a base linear layer; one set of companion parameters is called an adapter. Multi-LoRA lets the same batch of requests select different adapters, reading the companion low-rank matrices by index and then returning the corresponding increment to each input. If the wrong index is selected, the output shape may still be correct, but the values come from another set of parameters. The adapter index selects parameters, whereas the KV block table looks up context; the two kinds of indexing solve different problems.

For the weight path, [Part 03 · 14 W8A16](../../03_Triton_Kernels/14_Triton_Quantization.ipynb) compares the call cost of caching floating-point weights, explicit recovery, and the fused interface under 8-bit weights and 16-bit activations; [Part 03 · 15 Multi-LoRA](../../03_Triton_Kernels/15_Triton_Multi_LoRA.ipynb) expands the low-rank increment computation for the same batch of inputs. After completing the chosen branch, count reads, numerical recovery, and layout conversion in [Measurement and Performance Attribution](./05_measurement_profiling_and_autotuning.md). Attention replacement can be retested in [Part 03 · 20 Block Integration](../../03_Triton_Kernels/20_Triton_Llama3_Block_Project.ipynb); quantization and adapters, however, must retain their own interface and quality checks.
