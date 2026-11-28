# 06. Correctness, Numerical Stability and Performance Evidence

## Learning Questions

The peak drops after recomputation, but each step gets slower — is this candidate worth keeping? First confirm that it still trains the same objective, then compare quality, capacity, and time. What is judged here is the training implementation or state strategy for the same model, not a comparison in which different model architectures must produce identical output.

## Core Mechanics

A performance improvement cannot offset a training-semantics error. A faster candidate path whose gradients are inconsistent, that produces non-finite values, or that changes the supervision accounting should not enter the performance ranking.

| Gate | Question to answer | Minimum evidence |
|:---|:---|:---|
| G0 · Input and supervision | Do the baseline and candidate use the same workload, labels, and valid-token accounting? | workload, random seed, shapes, dtype, supervision counts |
| G1 · Gradient correctness | Are the output, input gradients, and parameter gradients consistent within tolerance? | reference implementation, analytical gradients, or `gradcheck` |
| G2 · Update semantics | Are gradient accumulation, optimizer update steps, and scheduler update steps consistent? | update count, gradient scale, parameter delta |
| G3 · Numerical stability | Are the loss and gradients finite, and is the order of scaling or clipping correct? | NaN/Inf, overflow, gradient norm, skipped update count |
| G4 · Quality gate | Does the candidate path preserve task quality or convergence behavior? | validation loss, task metric, or the specified tolerance |
| G5 · Performance evidence | Do peak, time, and throughput improve? | peak memory, step time, throughput, repeated measurement |

### Gradient Safety under Mixed Precision

FP16, BF16, and FP32 have different dynamic ranges and storage costs. FP16 training may use loss scaling to amplify the backward signal and then restore the gradient scale before the update; if overflow is detected, the current update should be skipped and the scaling factor adjusted. The BF16 dynamic range is closer to FP32 and usually does not rely on `GradScaler`, but finite values and the gradient norm still need to be checked.

Recommended order of checks:

```text
Scale the loss and run the backward pass
→ finish gradient accumulation
→ restore the gradient scale
→ finite-value / overflow check
→ gradient clipping
→ optimizer update
→ learning-rate scheduler update
```

The scaling and restoring above apply only to paths that enable loss scaling; when it is not enabled, as with BF16, skip the corresponding steps. The order of the finite-value check and clipping for accumulated gradients can be verified in the [mixed-precision backward mechanism page](../../02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.ipynb); for scheduling that counts successful updates, confirm that optimizer steps are not skipped.

### From Baseline to Strategy Decision

| Stage | Main work | Output |
|:---|:---|:---|
| Training baseline | Record the model, data, effective batch, length, precision, and repeat count; fix the non-candidate variables | Baseline result JSON and environment record |
| Profiling attribution | Identify time hotspots, peak-memory stages, and I/O waits | Trace and bottleneck hypothesis |
| Candidate re-measurement | Single-item comparison isolates the main variable; combined comparison records every deliberate change | Candidate result JSON and failure record |
| Joint judgment | Pass G0–G4 first, then compare G5 | `accept / tune / reject` |

When precision itself is the candidate, record the types on both sides rather than forcing them to be identical; combined strategies may be compared together, but the entire difference cannot be attributed to one of them. To illustrate the trade-off, construct an example where the baseline peaks at 8 GiB with a 100 ms step and the candidate peaks at 6 GiB with a 130 ms step: if the budget requires no more than 7 GiB and no more than 150 ms per step, the candidate can meet the target when gradients, updates, and task quality all pass, even though it does not accelerate anything.

With only time and peak, and no gradient or quality checks, the conclusion is pending verification; when a gradient error has already been confirmed, fix the implementation first — capacity gains cannot offset it. When the comparison conditions themselves do not hold, fix the comparison first, and do not directly rank the candidate on performance either. A record should contain at least:

| Field group | Key fields |
|:---|:---|
| Workload | model, input shapes, batch, sequence length, dtype, random seed, repeat count |
| Correctness | output difference, gradient difference, finite values, update count, quality gate |
| Capacity | allocated peak, reserved peak, state ledger, and dominant objects |
| Time | step time, forward pass / backward pass / update breakdown, exposed transfer time |
| Decision | evidence level, failure record, conclusion, rationale, next action |

![Evidence gates from correctness to performance for a training candidate](../../docs/public/topic_discussion/backpropagation_training_mechanism/training_evidence_gates.svg)

## Verification and Next Steps

Use the pre-agreed targets to decide whether to keep, gather more evidence for, or reject the candidate, and preserve the failure reason alongside. When the real bottleneck still needs to be located, continue to [performance optimization](../performance_optimization/intro.md); when the training objective shifts to demonstrations, preferences, or rewards, continue to [post-training optimization](../post_training_optimization/intro.md).

## Related Reading

| Material | Purpose |
|:---|:---|
| [Part 00 · 19 Debugging and Anomaly Localization](../../00_Prerequisites/19_Debugging_and_Anomaly_Localization.ipynb) | Localize shape, numerical, gradient, and device anomalies. |
| [Part 00 · 20 Performance Evidence and Experiment Design](../../00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.ipynb) | Fix the workload, baseline, and candidate comparison. |
| [Part 02 · 73 Training Performance Analysis](../../02_PyTorch_Algorithms/73_Training_Performance_Analysis.ipynb) | Establish a baseline for a real training workload. |
| [Part 02 · 74 Candidate Admission and Handoff](../../02_PyTorch_Algorithms/74_Profiling_Driven_End_to_End_Optimization.ipynb) | Connect mechanism candidates to the timeline, attribution, and admission checks. |
| [Part 02 · 76 Activation Checkpointing and Offload Comparison](../../02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.ipynb) | Compare the quality, capacity, and time of single and combined strategies. |
