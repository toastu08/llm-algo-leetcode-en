# Backpropagation and Training Mechanics Topic Glossary

The whole tutorial follows the [Terminology and Bilingual Writing Conventions](../../docs/terminology.md). This table focuses on objects, update boundaries, and runtime evidence that are easily confused in training mechanics; look up formula symbols in the [Formula Index and Symbol Conventions](./formula_reference.md); code identifiers and result JSON keys are kept in English.

| Chinese primary term | English / abbreviation | Meaning in this topic | Easily confused concepts |
|:---|:---|:---|:---|
| 自动求导 | Autograd | Organizes local backward passes from the forward computation graph and accumulates gradients | Not the same as an optimizer update |
| 上游梯度 | upstream gradient | The loss gradient that the output of the current operator receives from subsequent paths | Not the local derivative of the current operator; the two form the input gradient through the VJP |
| 向量—雅可比积 | VJP | The upstream vector is multiplied by the local Jacobian to form the input gradient | A non-scalar output requires an upstream gradient when calling `backward` |
| 梯度汇合 | gradient accumulation at branches | When the same tensor or parameter is used by multiple paths, the gradient contributions of each path are summed during the backward pass | Not the same as gradient accumulation across micro-batches, nor cross-rank synchronization |
| 叶子张量 | leaf tensor | For a tensor that requires gradients, a tensor created directly by the user that has no traceable operation generating it | Leaves that require gradients accumulate `.grad` by default; intermediate tensors do not retain `.grad` by default |
| 激活 | activation | A tensor produced by a forward operator that may be consumed by a later forward or backward pass | Only the part needed by the backward formula belongs to saved tensors |
| 保存张量 | saved tensor | State that the backward formula needs to retain from the forward pass | May share storage with inputs or activations; the memory ledger must not count it twice for that reason |
| 有效监督位置 | effective supervised token | Token positions whose mask is 1 and that actually enter the loss numerator and denominator | The Attention mask controls visibility; the supervision mask controls loss positions |
| 累计窗口 | accumulation window | A group of micro-batches whose gradients are aggregated together before one update attempt | After the window ends, the step may be skipped because of overflow and is not merged into the next window's count |
| 梯度累积 | gradient accumulation | The gradients of multiple micro-batches are accumulated before one optimizer update is performed | Not the same as cross-rank gradient synchronization in data parallelism |
| 有效批次 | effective batch | The samples or effective tokens actually aggregated by one parameter update | Cannot be expressed by micro-batch size alone |
| 损失缩放 | loss scaling | Amplify the loss and gradients for the FP16 backward pass, then restore them before the update | `loss scale` is the scaling factor; BF16 usually does not rely on the same dynamic scaling |
| 非有限梯度 | non-finite gradient | The gradient contains `inf` or `nan` | Stop this update and investigate the source; when dynamic loss scaling is used, adjust the scale according to its rules as well |
| 有效更新 | effective update | One update in which the gradients are finite, the optimizer actually writes the parameters, and the related update clocks advance in sync | Calling the training loop does not mean the parameters have already been updated; overflow skips are not counted as effective updates |
| 更新时钟 | update clock | The scheduler, logging, and evaluation step counts advanced on the basis of successful parameter update counts | Should not be advanced directly by micro-batch numbers or failed update attempts |
| 训练状态生命周期 | training-state lifecycle | The interval from creation to final consumption and release of parameters, activations, saved tensors, gradients, optimizer state, and workspace | State category and residency device are two different dimensions |
| 工作区 | workspace | Runtime buffers temporarily allocated by an operator, kernel, or communication process | Not part of the model parameters, and not necessarily resident continuously until the end of the step |
| 已分配显存与保留显存 | allocated / reserved memory | The former is actually occupied by live tensors; the latter also includes memory retained by the allocator that is reusable but not yet returned | `reserved - allocated` is not the model state itself, nor can it be directly regarded as a memory leak |
| 激活检查点 | activation checkpointing | Save fewer activations and recompute forward segments during the backward pass | Changes the compute–memory relationship, not the mathematical objective |
| 激活卸载 | activation offload | Move saved state that is temporarily unused to the host and fetch it back before the backward pass | Trades transfer and synchronization for GPU residency; not the same as recomputation |
| 暴露传输时间 | exposed transfer time | The waiting that remains on the critical path after subtracting the part of the offload round-trip time that can overlap with computation | A longer total transfer time does not mean all of it increases the single-step time |
| 峰值重叠 | peak overlap | Multiple categories of state are resident in the same phase at the same time, forming a memory peak | The sum of parameter counts does not necessarily equal the runtime peak |
| 正确性门槛 | correctness gate | Check outputs, gradients, finite values, and update semantics before comparing performance | Faster performance cannot cover up wrong gradients |

## Usage rules

- Use “Chinese primary term (English)” on first occurrence, and use the Chinese primary term or a common abbreviation thereafter.
- `Autograd`, `VJP`, and `AMP` may be kept; ordinary narrative prefers Chinese primary terms such as “upstream gradient, saved tensor, accumulation window, effective update, and update clock”.
- `step`, `skip`, `allocated`, and `reserved` are kept only in framework output, code fields, or first-occurrence explanations; continuous Chinese narrative writes “update”, “skip”, “allocated memory”, and “reserved memory” respectively.
- Forward state, saved tensors, gradients, optimizer state, and workspace must be recorded separately, not collectively called “training memory”.
- Do not perform context-free bulk replacement on notebook JSON, code variables, and framework APIs.
