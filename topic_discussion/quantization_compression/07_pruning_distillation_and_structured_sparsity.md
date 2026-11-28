# 07. Pruning, Distillation, and Structured Sparsity

## Learning Questions

Quantization changes the numerical representation, but it is not the only model-compression method. Pruning changes whether parameters or connections are retained, structured sparsity changes the executable compute structure, and distillation trains a smaller student model through a teacher signal. The three classes of method can be compared with the same “object—training state—execution path—quality evidence” framework, and the verification path is then chosen according to the training budget, target hardware, and quality requirements.

![The quantization main line and compression extensions change different objects](../../docs/public/topic_discussion/quantization_compression/compression_extensions.svg)

## Core Mechanism

These methods can be combined, but their gains cannot be added directly. Sparse weights after quantization may have no corresponding compute kernel; a pruned structure may change quantization sensitivity; and a distilled small model also needs recalibration rather than inheriting the teacher model's quantization parameters.

| Method | Main object changed | Whether it usually needs training | Where the theoretical gain first appears | What it still needs to take real effect |
|:---|:---|:---|:---|:---|
| Quantization | The numerical representation of weights, activations, training state, or KV Cache | PTQ does not; QAT/QLoRA does | Bytes per element, bandwidth, and capacity | Loader, low-precision compute kernel, and execution backend support |
| Unstructured pruning | The mask over individual weights or connections | Usually needs recovery training | The number of non-zero parameters | Sparse storage and a matching sparse compute kernel; otherwise it may only add indexing overhead |
| Structured pruning | Head, channel, neuron, layer, or Block | Usually needs recovery training | Tensor shapes, parameter count, and FLOPs | The exported shapes must be accepted correctly by the framework and the compute kernel |
| Structured sparsity | Connections that satisfy hardware-friendly constraints such as N:M and block sparsity | Often combined with pruning/training | The sparse compute volume that hardware can recognize | The target GPU, library, and compute kernel support the same sparsity pattern |
| Distillation | The student model's function, representation, or output distribution | Needs teacher–student training | Student model scale and target capability | Teacher outputs, data, loss weights, and an independent evaluation protocol |

### Training State and Artifacts

A compression experiment must state which state participates in the update. Quantization PTQ mainly maintains calibration statistics and quantization metadata; pruning needs masks, a sparsity schedule, and recovery-training state; distillation also needs the teacher version, the student version, output-distribution / hidden-state alignment configuration, and the distillation loss. During recovery training, keep recording the optimizer, learning-rate scheduler, random number generator, training progress, and validation state; do not save only the final weights.

| Path | Dedicated state that must be saved | Main artifact |
|:---|:---|:---|
| PTQ / QAT | Calibration statistics, scale factors, zero points, granularity, sensitive layers, or high-precision fallback | Quantized weights and quantization configuration |
| Pruning / structured sparsity | Masks, target sparsity, schedule, structural changes, and the recovery model checkpoint | Sparse weights or the reconstructed model structure |
| Distillation | Teacher / student version identifiers, temperature, loss weights, data manifest | An independent student model and a training report |

## Selection Conditions and Validation Evidence

Choose the mechanism by objective first: when capacity or bandwidth is limited, check quantization first; when the model itself is too large and can be retrained, then consider structured pruning or distillation; only when the target hardware explicitly supports sparse compute kernels does structured sparsity have direct performance value. The unstructured sparsity ratio, parameter count, or theoretical FLOPs cannot on their own prove end-to-end speedup.

A candidate passes at least four classes of evidence: quality on a fixed evaluation set, the compression artifact and its loading contract, the actual execution path on the target execution backend, and memory and latency / throughput results under the same workload. Without a sparse compute kernel, a pruning result can only prove that parameters were set to zero; without independent student evaluation, the distillation loss can only prove that the training objective decreased.

Distillation still needs continued verification of teacher–student training and independent quality, sparse methods need to check the data layout and the compute kernel, and all candidates also have to complete resource attribution and device-compatibility verification. The corresponding entry points are [Post-Training Optimization](../post_training_optimization/intro.md), [Operator Optimization](../operator_optimization/intro.md), [Performance Optimization](../performance_optimization/intro.md), and [Deployment and Heterogeneous Systems](../deployment_heterogeneous/intro.md).
