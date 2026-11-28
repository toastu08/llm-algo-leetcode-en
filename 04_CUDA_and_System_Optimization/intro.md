# Part 04: CUDA C++ and System Optimization

## Part Overview

For the same tensor computation, how threads divide the work and how data is reused determine how much work happens inside the kernel; how tasks are submitted and where state lives determine how long kernels and devices have to wait for each other. This part starts from these questions to enter CUDA C++, the runtime, and distributed training, then compares implementation approaches and hardware costs by workload.

When coming from Triton, just choose the control or explanation that the current case is missing: to look at thread addresses, go to 4.1; to work on cooperative reuse and on-device movement, go to 4.2; if the problem lies in transfer, submission, or memory lifetime, go to 4.3. 4.4 is the branch for communication and training state, and 4.5 carries the implementation and cost judgment; you are not required to complete all groups serially.

![Choosing an entry point by kernel, runtime, and distributed problem](../docs/public/04_CUDA_and_System_Optimization/part04_learning_routes.svg)

## Part Asset Overview

First choose a learning group by problem; see the group pages for the specific sections and reading conditions.

| Learning group | Main question | Relationship to other groups |
|:---|:---|:---|
| [4.1 Execution, memory access, and resources](./4_1.md) | How do thread addresses, warp cooperation, and per-block resources affect execution? | Provides the thread and shared-memory foundation for 4.2; the resource analysis can also be entered on its own |
| [4.2 Tiling and data reuse](./4_2.md) | How are input sub-blocks reused, and how are movement and computation interleaved? | Builds on the needed 4.1 concepts; distinguishes the CPU stage model from the on-device implementation |
| [4.3 Runtime and memory](./4_3.md) | How do you judge cross-stream dependencies, graph replay, and active/reserved memory? | Enter by transfer, submission, or memory problem; completing the matrix kernel first is not required |
| [4.4 Distributed training systems](./4_4.md) | What is exchanged between ranks, and what new waits do sharding and offloading add? | Can be entered through either the collective semantics path or the training-state path |
| [4.5 Implementation and hardware selection](./4_5.md) | With a complete invocation and the same workload volume, is the candidate worth adopting? | Revisit the relevant groups according to the current decision, and keep the conclusion that something is not adopted or needs further validation |

## Learning Path

### Recommended Order

- **CUDA kernels:** Start from the indexing, addresses, and cooperation in [4.1](./4_1.md) and move on to the tiling reuse in [4.2](./4_2.md); you do not have to finish the resource queries and all CPU models before you start writing a GEMM.
- **Runtime:** Go directly to [4.3](./4_3.md) by problem. When you need to distinguish threads from streams, revisit Part 01; when you need to analyze kernel resources, go to 4.1/4.2.
- **Distributed training:** Choose the collective communication or state sharding entry point from [4.4](./4_4.md). Judge the CPU byte and time models, the Gloo result semantics, and the multi-GPU measurements separately.
- **Implementation and cost:** Use [4.5](./4_5.md) to pin down the capacity, benefit, and cost conditions, then check the relevant implementations; constructed examples are used for derivation and do not replace run records on the candidate hardware.

When following the [operator optimization route](../topic_discussion/operator_optimization/intro.md), Task2 compares thread memory access and warp cooperation as needed, Task3 moves into tiled computation, matrix fragments, and on-device copies, Task4 uses resource and residency analysis to explain configuration trade-offs, and Task5 handles transfer, submission, and memory lifetime. Enter 4.4 only when communication or training state is involved; do not treat distributed training as a required step for single-GPU kernels.

### Prerequisites

- If you are unfamiliar with the difference between Grid, Block, Warp, and SM, first read [Part 01 · 15 CUDA Execution Model](../01_Hardware_Math_and_Systems/15_CUDA_Execution_Model.ipynb).
- If you cannot tell Triton logical tiles apart from physical threads, first read [Part 01 · 18 Triton Block Model](../01_Hardware_Math_and_Systems/18_Triton_Block_Model.ipynb).
- When you are about to compare the available paths across devices, first read [Part 01 · 03 GPU Architecture and Device Capability](../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb), and distinguish model, compute capability, and actual resources.

### Next Steps

- When you need a Triton implementation with the same computation semantics, revisit [Part 03](../03_Triton_Kernels/intro.md); when you need a parallel strategy, go to the [Communication and Parallelism route](../topic_discussion/communication_parallelism/intro.md).
- A local implementation must go back to the target component and workload for re-measurement. You can enter [Part 05 independent integrated projects](../05_Integrated_Projects_and_Decisions/intro.md) by task; the projects prepare their own inputs and re-measure, and reading the results of every page in this part is not required.

## Environment Notes

| Run target | Conditions and entry | Evidence you can obtain |
|:---|:---|:---|
| CPU derivation and configuration | [Base CPU environment](../docs/guide.md#base-cpu); the CPU parts of 03/04/08/12/14–17 and 05/11 | Index, resource, byte, time, or field relationships; the target device path is not executed |
| Native CUDA C++ | [Operator Optimization Quickstart](../topic_discussion/operator_optimization/quickstart.md#triton-environment); 01/02/05/06/07/09 also require a local Toolkit, `nvcc`, and a compatible host compiler | Real compilation, numeric results, or resource queries; performance is judged through a separate measurement entry point |
| Single-GPU runtime | [Performance mechanism environment](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart) or a compatible existing CUDA PyTorch environment; the GPU parts of 10/11/12/17 | Stream dependencies, graph replay, allocator lifetime, or residency/CPU round-trip comparisons; local CUDA C++ compilation is not required |
| Local collective communication | [Communication CPU environment](../topic_discussion/communication_parallelism/quickstart.md#par-cpu-quickstart); 13 uses Gloo with 2 or 3 processes | Collective results for each rank; does not prove the Ring algorithm or NCCL bandwidth |
| Multi-GPU performance | Prepare at least two GPUs and the target backend according to the [Communication and Parallelism Quickstart](../topic_discussion/communication_parallelism/quickstart.md) | Topology, communication, and completion time must be recorded separately; CPU models cannot substitute |
| Reading and CPU-based selection exercises | [4.5](./4_5.md) requires no GPU; 19 uses only the Python standard library | Screening, cost, and scenario judgments under constructed conditions; real adoption needs evidence matching the workload and billing scope |
