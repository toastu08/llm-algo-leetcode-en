# Part 03: Triton Kernel Development

## Part Overview

This part follows on from the PyTorch operators and model mechanisms of Part 02, focusing on Triton program mapping, kernel implementation, correctness, and microbenchmarks; Part 04 then expands to CUDA C++, Runtime, and system execution mechanisms. This is a layered connection of the learning content; it does not mean that every engineering optimization must be rewritten in the order PyTorch, Triton, CUDA.

## Part Asset Overview

This chapter is organized into five groups: first learn Triton programs and data layout, then build up common kernel and tuning capability; afterwards, choose the Attention or inference kernel branch according to your goal, and finally move on to debugging, framework integration, and Block validation. The specific pages and in-group order of each group are maintained by the corresponding group page.

| Learning group | Responsibility | Relationship to other groups |
|:---|:---|:---|
| [3.1](./3_1.md) | Establish the mapping between Triton programs, Blocks, and data layout | Common foundation for 3.2 and the later kernel branches |
| [3.2](./3_2.md) | Build common kernel capability with fusion, reduction, matrix computation, task assignment, and tuning | Implementation foundation for 3.3 and 3.4; persistence is the GEMM branch, and autotuning is a reusable method, not the endpoint after reading all operators |
| [3.3](./3_3.md) | Implement kernels related to Attention, variable-length sequences, and KV addressing | Topic branch for the Attention path |
| [3.4](./3_4.md) | Implement the inference-side weight, adapter, and KV state computation paths | Topic branch for inference scenarios, chosen by goal together with 3.3 |
| [3.5](./3_5.md) | Debug kernels, verify compilation artifacts against actual execution, then integrate with PyTorch or model components as needed | Exit point for compilation and integration validation; each page runs independently and does not need to be completed serially |

## Learning Path

Start with 3.1 to establish the basics of indexing, masks, and strides, then choose the computation structure your current goal needs from 3.2. Fusion, row reduction, and matrix multiplication are not prerequisites that every later route must complete; persistence, the backward pass, and tuning also enter according to the problem. 3.3 and 3.4 expand the Attention and inference-side kernels respectively, and 3.5 handles debugging, compilation, and integration.

### Recommended Order

- Getting started: complete [3.1](./3_1.md), then choose an elementwise fusion, row reduction, or matrix tiling case from [3.2](./3_2.md); if you want to practice common operators systematically, work through the basic cases in the order given on the group page.
- Attention direction: once you have the row reduction and matrix tiling basics, enter [3.3](./3_3.md); when you need the backward pass, persistence, or tuning, return to the corresponding 3.2 branch, and do not treat them as required pages for entering Attention.
- Inference kernel direction: choose the weight, adapter, or KV path according to [3.4](./3_4.md), then go back and fill in the required matrix accumulation, reduction, and quantization representation.
- Debugging and integration: after implementing the basic kernels, you can enter the debugging, compilation, or PyTorch integration parts of [3.5](./3_5.md) according to the problem; the component exercises already provide a shared Attention implementation, so you can directly verify the layout and invocation, then revisit the algorithms in 3.3 as needed.
- Complete study: first complete the basics and basic operators, then choose conditional extensions, Attention, and inference kernels, and finally do component re-measurement; this is the recommended reading order, not a file execution dependency.

### Next Steps

- Before entering Part 04, revisit the kernel and tuning basics in [3.2](./3_2.md) and the component-integration content in [3.5](./3_5.md) as needed; the main goal of Part 04 is CUDA/Runtime/system mechanisms, not a mandatory next step of the Triton course.

## Environment Notes

- **Real kernel execution:** requires an NVIDIA GPU and a PyTorch and Triton installation with CUDA available; for creation and pre-checks, see the [Operator Optimization Experiment Quickstart](../topic_discussion/operator_optimization/quickstart.md).
- **What the CPU is for:** it can read the mechanisms and run auxiliary logic that does not trigger Triton; it cannot be used to judge whether a GPU kernel is correct or faster. When no GPU is available, target kernel tests must be explicitly marked as not run.
