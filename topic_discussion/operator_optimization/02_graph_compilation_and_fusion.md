# 02 Graph Compilation and Fusion

## Learning Questions

A computation that "first performs activation, then performs elementwise multiplication" is two steps in Python, but may be completed with only one kernel on the GPU. Understanding compilation optimization can start from the intermediate tensor between these two steps: why does it need to be written back, and under what circumstances can it be omitted?

Taking $u=\operatorname{SiLU}(x)$ and $z=u\odot y$ as an example, $x,y$ are inputs of the same shape, and $\odot$ denotes elementwise multiplication. SiLU turns each value $t$ into $t/(1+e^{-t})$, and the resulting intermediate value $u$ is then read by the multiplication. Whether it has other uses determines whether a separate write-back can be omitted after fusion.

![Write-back comparison of the activation intermediate value in the separate and fused paths](../../docs/public/topic_discussion/operator_optimization/operator_fusion_lifecycle.svg)

<a id="两次调用之间-中间张量经历了什么"></a>

## What Happens to the Intermediate Tensor Between Two Calls

In separate execution, the activation kernel reads $x$ and writes $u$; the multiplication kernel then reads $u,y$ and writes $z$. If all four tensors contain $N$ elements, the two calls together produce $5N$ element-level reads and writes. After fusion, the kernel can read $x,y$, obtain $u$ in local computation and multiply it immediately, and finally write only $z$, for a total of $3N$ reads and writes. What is calculated here is the logical read/write volume; actual memory transactions are also affected by caching and access patterns.

What is saved is exactly one write and one read of $u$. If another branch also uses $u$, the fused kernel must continue to write out the intermediate value for it, or have that branch recompute the activation. In this case, reducing one call does not necessarily save the same amount of transfer. The compiler identifies these additional users through the dependency graph, and then decides whether to keep, recompute, or omit the intermediate tensor.

## From the Dependency Graph of Activation and Multiplication to a GPU Kernel

The graph initially only needs to express "the activation produces $u$, and the multiplication uses $u,y$". These nodes state the meaning of the computation, but do not decide how many threads execute it, nor specify where the intermediate value is placed. Only after the compiler obtains the dependencies can it consider combining the two steps into one compute region.

Next, this region must be converted into operations that the backend can handle. For example, if the target representation does not directly support a certain high-level activation operation, the same computation must be expressed using operations it supports, and type and numerical requirements must be handled. Rewriting operations into a form allowed by the target representation is called legalization; progressively converting them into more specific operations and implementations is called lowering. The two may interleave in the actual compilation process.

The order in which operations execute and how data are divided involve scheduling; what is arranged here is computation and data access, not server-side request queuing. Taking Triton as an example, one program instance is responsible for a logical data region. If each instance processes 4 elements, an input of length 10 is divided into three segments, and the last segment has only 2 valid elements. The generated kernel computes the address of each segment, reads $x,y$, completes the activation and multiplication, and writes out the result; the tail segment masks out-of-bounds positions, and the intermediate value has the opportunity to remain in registers. This is a simplified arrangement used to explain tiling; the specific mapping is determined by the compiler and the target device.

Compiled versions usually have applicability conditions, such as shape, stride, type, or certain parameter values. A guard before execution checks these conditions; if the input changes and still satisfies the conditions, the version can be reused, and if it exceeds the conditions, recompilation may occur. A graph break is another kind of situation: the current computation cannot continue to be captured; modes that allow segmentation try to execute the compilable regions separately, while modes that require whole-graph capture may directly report an error. Therefore, when fusion does not occur, first look at where the computation is split; when fusion does occur, then analyze the cost of the generated kernel.

## Why Fusion May Still Be Slower

For simple activation and multiplication, fusion lets $u$ participate in the multiplication immediately after it is computed, shortening its lifetime; if more operations continue to be merged in, a single program may need to hold more inputs and partial results at the same time. Registers are on-chip storage where threads keep local values; as demand rises, the number of thread blocks that can reside simultaneously may decrease; values that do not fit may also be spilled to local memory, forming register spill accesses. At this point, although the explicit intermediate tensor is eliminated, the kernel itself may be slower.

| Further change | Work hoped to be saved | Work that may increase |
|:---|:---|:---|
| Merge activation and multiplication | Intermediate value write-back, read, and task launch | Changes in registers and parallelism |
| Combine stages that share inputs | Repeated reads | Longer lifetime and a larger working set |
| Unify layout | Transpose or copy | Whether other consumers need to convert again |
| Specialize by shape | Branch or boundary cost of the general path | Number of compilations, cache size, and coverage |

## The Comparison Target of a Hand-Written Kernel

If the activation and multiplication have already been merged after compilation, the hand-written kernel should be compared with this fused implementation, not only with the separate calls. If the main time is still inside the fused kernel, you can continue analyzing memory access and tiling; if the two steps are still separate, first check graph breaks, input conditions, or backend support to understand why fusion did not occur. Fusion may also change intermediate rounding and operation order; numerical checking uses a predetermined tolerance and does not assume bitwise identity.

Putting this example back into PyTorch, three paths can be compared: eager calls operators one by one; `torch.compile` receives this computation and the selected compilation backend generates an implementation; a hand-written Triton kernel explicitly describes the tiled computation. Inductor is the compilation backend used here, not a general term for all calls made by `torch.compile`. [Part 03 · 03 SwiGLU Three-Path Benchmark](../../03_Triton_Kernels/03_Triton_Fused_SwiGLU.ipynb) compares these three implementations under a common tolerance, recording preparation cost, per-round timing, and device activity separately; to trace the capture and rewriting process, you can first read [Part 01 · 09 Graph Compilation](../../01_Hardware_Math_and_Systems/09_AI_Compilers_and_Graph_Optimization.ipynb).

When the three paths handle a fixed shape, what is compared is the result and cost on that input. If the compilation path takes longer to prepare and repeated calls are faster, whether it is worthwhile also depends on the number of subsequent calls; the difference on the first call may also include initialization and cannot all be attributed to compilation. Whether the compiled version can be reused after the input changes goes back to checking the guard conditions.

Further use [Measurement and Performance Attribution](./05_measurement_profiling_and_autotuning.md) to analyze preparation and steady-state costs; when you need to change the addresses, tiling, or cooperation inside the kernel, then enter [Compute-Kernel Semantics and Memory Access](./03_kernel_semantics_and_memory.md).
