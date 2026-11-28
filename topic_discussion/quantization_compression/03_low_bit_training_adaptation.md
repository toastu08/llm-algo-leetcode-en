# 03. Low-Bit Training Adaptation

## Learning Questions

This section answers: when pure PTQ is not enough, why routes such as QAT and LoRA / QLoRA that “train to adapt quantization” emerge.

The output of this section is a training adaptation decision: whether the quality loss is worth recovering through additional training, and whether training memory, time, and stability are included in the benefit calculation. What QLoRA produces is a training adapter and training evidence on a low-bit base, and it cannot directly prove inference quantization gains.

## Core Mechanism

Many quantization problems are not “cannot be compressed”, but “quality drops too much after compression”. Once at this stage, quantization affects training stability, trainable state, and adaptation efficiency at the same time.

Before entering training adaptation, first confirm:

- whether the root cause of the PTQ failure is that the error is too large, or that the target task itself still needs continued adaptation.
- whether you still have a budget for continued training or fine-tuning.
- whether you need full QAT, or a lighter low-bit adaptation route.

The core contradiction of low-bit training adaptation is: the system wants to push the model representation down, but the model itself needs to reabsorb this part of the error. As a result, quantization is no longer just a representation problem, but becomes a training-stability and fine-tuning-efficiency problem.

### Training State

Routes such as QLoRA usually load the base model in low-bit form, use the specified compute data type (compute dtype) during computation, and update only the LoRA adapter. What it reduces is the scale of trainable parameters, gradients, and optimizer state; this does not mean that the base weights, activations, and training temporary tensors all become low-bit. QLoRA and QAT are the training branches currently built; optimizer-state and gradient quantization still need separate validation of numerical stability, update precision, and communication gains.

The gains of QLoRA should be split into two parts, “training-state reduction” and “runtime compute cost”, and training memory or speed cannot be explained by model file size alone.

| State | Typical representation | Main source of memory | Boundary to confirm |
|:---|:---|:---|:---|
| Base weights | Low-bit storage such as INT4 / NF4 | Quantized weights, scale factors, and loading temporary space | Whether they are correctly loaded by the training library and support dequantization |
| Adapter parameters | FP16 / BF16 or FP32 | Adapter, gradients, optimizer state | Whether the number of trainable parameters and the optimizer state match |
| Forward and backward | Usually the compute data type | Activations, temporary tensors, and recomputation | Whether sequence length, batch, and activation checkpointing change the peak |

![Low-bit training state and artifact delivery](../../docs/public/topic_discussion/quantization_compression/low_bit_training_state.svg)

## Selection Conditions and Validation Evidence

### How Training Adaptation Delivers Subsequent Validation

The output of low-bit training adaptation is a training artifact and training evidence, which is not the same as having completed inference quantization. Full QAT has the highest training cost, and LoRA / QLoRA is an adaptation compromise under a low-bit base; whether to merge the adapter, convert the format, or enter deployment re-measurement should be decided by the actual usage goal:

| Stage | What to confirm | What is output to the next stage |
|:---|:---|:---|
| Adaptation training | Base version identifier, quantization config, compute data type, trainable parameters, and validation set | Training config, loss / quality results |
| Artifact preparation | Whether the adapter can be loaded independently, whether it needs to be merged | Adapter or merged-model list |
| Independent evaluation | Whether the training results reach the task quality and stability thresholds | Fixed evaluation results, failure samples, and scope of applicability |
| Inference handoff (on demand) | Whether to merge, requantize, or convert the target format | Locatable quantized artifact, conversion records, and loader conditions |

### Training Framework and Artifact Selection

Framework choice first depends on the learning objective and artifact requirements, not on the tool name itself. A framework can reduce the cost of the training entry point, but it cannot replace the format check and deployment benchmark of the quantized artifact. CPU or small-model experiments are used to verify parameter updates, quantization config, and gradient paths; only a real GPU verifies training peak, per-step time, and numerical stability. If the goal is to compress model residency, the next step is [04 Weight Quantization and PTQ Error Control](./04_weight_only_compression.md); if the bottleneck comes from activations, FP8 compute, or cache budget, proceed to [05 Runtime Quantization Path](./05_fp8_and_kv_cache_quantization.md).

| Goal | Recommended path and artifacts that must be delivered |
|:---|:---|
| Understand the training mechanism and control the config item by item | TRL / native Transformers + PEFT; keep the quantization config, trainable parameters, loss, and validation results |
| Quick single-GPU validation of QLoRA | Unsloth or an equivalent lightweight wrapper; keep the version, memory, per-step time, and adapter list |
| Config-driven repeated experiments | LLaMA-Factory / Axolotl; keep the YAML, data version, model checkpoint, and reproduction command |
| Entering the deployment chain | Convert the PEFT / Transformers artifact again; keep the adapter / merged model, conversion log, and target format |
