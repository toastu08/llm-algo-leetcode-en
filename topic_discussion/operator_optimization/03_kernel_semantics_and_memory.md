# 03 Kernel Semantics and Memory Access

## Learning Questions

Two matrices may have the same shape and still fetch data from different addresses; after a row of data is padded, a mean may be computed incorrectly even without an out-of-bounds access. A kernel must both find the correct elements and let padded positions participate in or drop out of the computation according to the original mathematical definition.

First track coordinates and addresses with a transposed matrix, then track effective counts with the mean square of three elements. A reduction combines multiple values along one dimension into one or a few results, such as summing a row; which executors handle the same group of elements is the work-partitioning question to be resolved afterward.

![Strided addressing of a transposed view and the valid reduction after padding three elements](../../docs/public/topic_discussion/operator_optimization/operator_memory_flow.svg)

<a id="逻辑坐标怎样变成实际地址"></a>

## How Logical Coordinates Become Actual Addresses

Let the row and column indices of a two-dimensional tensor be $i,j$, and the two strides be $s_0,s_1$, with strides measured in elements. The address offset relative to the first element of this view is:

$$
\operatorname{offset}(i,j)=i\,s_0+j\,s_1.
$$

A contiguous $2\times3$ matrix usually has strides $(3,1)$; its transposed view has shape $3\times2$ and strides $(1,3)$. Continuing to address the transposed view as "row index times logical row width" maps the correct coordinates to the wrong elements. A kernel should therefore use strides explicitly, or restrict the input requirements to a contiguous layout; if you choose to copy into a contiguous tensor, the performance comparison must also include the copy cost.

These coordinates first describe the data to be processed and do not yet specify the thread partitioning. Triton uses a program instance (Program) to own a region of logical data, called a tile; the compiler then distributes the operations in the tile across threads. One Program can therefore process multiple elements, and the tile width is not equal to the number of threads. In CUDA, a thread block (Block) is the execution unit that organizes threads and their block-local shared resources, and must be distinguished from a data tile.

Once the addresses are correct, look at which locations the concurrently accessing threads fetch. On NVIDIA GPUs, 32 threads form a warp. Accesses within the same warp are usually serviced by coalescing the memory cells covered by the addresses, and these grouped accesses are called memory transactions; contiguous and suitably aligned addresses often require fewer transactions, while strided accesses may be spread over more transactions. Coalesced memory access concerns this group of addresses, whereas vectorization concerns reading multiple elements with a single instruction; neither is determined by the tensor shape alone. [Part 04 · 02 Coalesced Memory Access](../../04_CUDA_and_System_Optimization/02_CUDA_Global_Memory_Coalescing.ipynb) derives the coverage of contiguous, misaligned, and strided addresses, and the GPU exercise checks contiguous copies; transaction counts and access efficiency still require actual measurement.

## How a Mask Protects Both Memory Access and the Mathematical Range

Vector tail blocks must prevent invalid positions from being read and written back; a reduction must also ensure that padded values do not change the valid result. For example, if the real row is $[1,2,3]$ and the logical block width is 4, loading zero into the fourth column gives $[1,2,3,0]$. The sum of squares is still $1+4+9=14$, but the mean square should be $14/3$; dividing by the block width 4 incorrectly gives $3.5$. Protecting the access addresses and preserving the reduction definition are two steps that must both be completed.

A mask decides by position whether to access or to participate in the computation. Different reductions need different neutral values, that is, values that do not change the result when added: summation can be padded with zero, and maximum can exclude invalid entries or be padded with negative infinity. Softmax divides the exponential of each score by the sum of exponentials over the whole row, and invalid positions must be excluded before computing this denominator; masking only when writing the output back will not restore the already changed weights.

| Boundary object | Condition that must hold | Easily missed error |
|:---|:---|:---|
| Input and output addresses | Access only within real coordinates | Only reads are protected, and writes still go out of bounds |
| Reduction range | Padded entries do not affect the valid result | Padded positions enter the maximum, sum, or count |
| Accumulation type | Intermediate quantities meet the required precision | The input type is directly treated as the type for all accumulation |
| Output ownership | Writers and the merge method are explicit | Different programs overwrite the same output |

## Data Reuse and On-Chip Storage

Global memory holds inputs and outputs; caches can reuse recently accessed data; shared memory lets threads in the same thread block exchange data; registers hold the local values a thread is currently using. These storages differ in capacity and access method. Tensor Cores are matrix computation units, and using them still requires arranging how the inputs reach the computation site.

Taking matrix multiplication (GEMM) $C=AB$ as an example, one output tile can reuse the loaded A and B sub-blocks, so that the same input participates in multiple multiply-adds; enlarging the tile also increases the partial sums that must be kept. Elementwise fusion, by contrast, may let an intermediate value be consumed as soon as it is computed, avoiding a separate write-back. Both can reduce global memory reads and writes, but tiled reuse must hold more local data, while fusion may shorten the lifetime of intermediate values.

<a id="输出块怎样分给多个程序"></a>

## How Output Tiles Are Distributed Across Programs

Tiling determines how one output region is computed; task assignment determines which Program computes it. If a GEMM has 7 output tiles in total, you can launch 7 Programs, each handling one, or launch 3 Programs that loop: Program 0 handles 0, 3, 6; Program 1 handles 1, 4; and Program 2 handles 2, 5. Here K is the number of columns of A and rows of B, and also the length of the summation in the multiplication. Every output tile must accumulate along the full K dimension; when starting a new tile, the previous tile's partial sum must be cleared.

Both approaches can complete all outputs in a single kernel launch. A limited number of Programs changes the device-side task partitioning and access order, and also reduces the number of output tiles that can be processed at the same time; when there are few tasks it may even be identical to an ordinary grid. Whether it is faster must be measured under the same computation and configuration; you cannot infer a speedup directly from having fewer Programs.

## How Parallel Collaboration Preserves the Same Mathematical Result

If one program independently owns a complete output region, mainly verify coverage and boundaries; if multiple threads or programs jointly produce the result, you must also specify how partial results are merged, when they can be read, and when they can be overwritten. The load—read—overwrite order in shared memory requires corresponding synchronization. Atomic operations make a specific update to some shared location complete indivisibly, which can prevent concurrent updates from overwriting each other, but cannot replace the dependency design of the entire computation process.

For example, after one thread writes to shared memory, other threads must wait until the data is ready before reading; and before the next round overwrites the same buffer, they must also wait for this round's reads to finish. The former avoids reading stale values, and the latter avoids reading new values that were overwritten too early.

Taking the sum of one row as an example, each warp can first combine the values held by its own threads, and then block-level collaboration combines the partial sums of multiple warps; see [Part 04 · 03 Warp Collaboration](../../04_CUDA_and_System_Optimization/03_Warp_Level_Primitives.ipynb). Shared memory is also organized into storage groups (banks) that can be accessed in parallel; different words in one group of accesses that fall into the same bank may need to be serviced in separate passes, while multiple threads reading the same word may be serviced by broadcast. [Part 04 · 04 Bank Mapping](../../04_CUDA_and_System_Optimization/04_Bank_Conflict_Deep_Dive.ipynb) uses this to compare how address arrangements affect collaboration cost.

When moving from transpose into implementation, you can track the actual strides in [Part 03 · 02 2D Layouts](../../03_Triton_Kernels/02_Triton_Layouts_and_Memory_Access.ipynb); the mean square and the padded range can be expanded further in [Part 03 · 04 RMSNorm](../../03_Triton_Kernels/04_Triton_Fused_RMSNorm.ipynb). Activation fusion and row normalization are covered in [Part 03 · 03 SwiGLU](../../03_Triton_Kernels/03_Triton_Fused_SwiGLU.ipynb) and [Part 03 · 07 Softmax](../../03_Triton_Kernels/07_Triton_Fused_Softmax.ipynb), respectively.

Once the addresses, valid ranges, and collaboration order are determined, you can analyze the cost of the current call through [Measurement and Performance Attribution](./05_measurement_profiling_and_autotuning.md); the reuse of matrix sub-blocks and cross-block normalization are expanded further in [Matrix Computation and Inference Data Paths](./04_attention_and_inference_data_paths.md).
