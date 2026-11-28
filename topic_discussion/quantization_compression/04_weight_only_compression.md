# 04. Weight-Only Quantization

## Learning Questions

This section answers: how weight-only quantization, GPTQ, and AWQ control weight quantization error without retraining the model, and how candidate artifacts enter the real execution path.

This section uses the already determined scale factors, zero points, quantization granularity, and calibration protocol to form weight-quantization candidates that carry quantization metadata, a calibration summary, and quality results.

## Core Mechanism

When the resident capacity and read bandwidth of model parameters become the main cost, weight quantization usually enters the candidate set before activation or KV Cache quantization. The following questions need to be answered in order:

- whether the weights can be compressed first, so that the model fits on the target card;
- after compression, whether the accuracy loss can be kept within an acceptable range.

GPTQ / AWQ emerged around exactly this problem.

Before forming a weight-quantization candidate, first confirm:

- whether weight residency is the main budget driver.
- whether you value the extreme compression ratio more, or steadier accuracy retention.
- whether there is a continued-training budget; with no training budget, the PTQ candidate should be verified first.

The core contradiction of weight quantization is: low bits can significantly reduce model residency cost, but certain layers, channels, and matrices are unusually sensitive to error. GPTQ / AWQ exist precisely to preserve these sensitive positions as much as possible during the post-training stage.

### From W8A16 to GPTQ / AWQ

W8A16, GPTQ, and AWQ are not three mutually independent terms, but a route that gradually increases the complexity of error control. If W8A16 already satisfies the quality and resource constraints, further increasing calibration complexity may not pay off.

| Route | Main problem it solves | Additional mechanism | What to verify first |
|:---|:---|:---|:---|
| W8A16 | First confirm whether low-bit weights can reduce residency and bandwidth | Usually keeps higher-precision activations | Representation, dequantization, VRAM, and basic quality |
| GPTQ | Weight reconstruction error is relatively large and needs stepwise compensation | Approximate second-order information and calibration samples | Sensitive-layer error, group size, task quality |
| AWQ | A few important channels have a greater effect on quality | Activation-aware scaling and channel protection | Activation distribution, protection ratio, execution backend support |

### Weight Representation and Execution

Weight quantization usually keeps low-bit weights and additionally stores group- or channel-level quantization parameters. At execution time, the matrix multiplication may complete dequantization inside the compute kernel, or may first generate higher-precision temporary values; this determines whether the actual temporary workspace, bandwidth, and latency remain acceptable after resident VRAM drops. GPTQ and AWQ are responsible for controlling error; artifact format, loader, and target-hardware compatibility still need separate execution verification.

| Method | Error-control idea | Inputs it depends on | Cost that cannot be ignored |
|:---|:---|:---|:---|
| GPTQ | Adjust quantized values stepwise according to weight reconstruction error | Calibration samples, weight statistics, and quantization configuration | Calibration time, format tied to the execution compute kernel |
| AWQ | Use activation sensitivity to protect important channels or weights | Representative activations, grouping, and scaling configuration | Activation distribution shift, execution backend support, and extra parameters |

![Weight quantization: from W8A16 to GPTQ / AWQ](../../docs/public/topic_discussion/quantization_compression/weight_only_compression.svg)

### Quality Regression Levels

Quality regression for GPTQ / AWQ should cover both “quantization error” and “real task behavior”. The calibration stage may use representative activations, but the final evaluation should use an independent validation set or business samples, and should cover the long inputs, structured outputs, and high-frequency sensitive tasks in the target service.

| Regression level | What is compared | Main metric | What the conclusion is used for |
|:---|:---|:---|:---|
| Weight level | Floating-point weights and quantized weights | Error, scale factors, changes in sensitive layers | Check whether quantization completed as expected |
| Output distribution level | Output distribution under the same input | Max error, KL, or consistency metrics | Locate numerical drift |
| Task level | Floating-point model and quantized model | Accuracy, format success rate, task quality | Judge whether quality meets the bar |
| Serving level | Baseline / candidate under the same workload | VRAM, TTFT, TPOT, throughput, P99 | Judge whether the deployment gain holds |

## Selection Conditions and Validation Evidence

1. The most basic option is easily deployable weight quantization such as W8A16.
2. If the compression is still insufficient or the accuracy degrades too much, look at GPTQ / AWQ.
3. Finally, confirm the gain from the quantized artifact, the execution path, and the target workload.

### From Calibration Data to Weight-Quantization Candidates

The methodological difference between GPTQ / AWQ must ultimately be realized as a reviewable candidate-generation chain. GPTQ leans more toward error compensation and approximately optimal reconstruction, while AWQ leans more toward activation awareness and sensitive-channel protection. CPU or mechanism simulation can verify grouped quantization, weight reconstruction error, and sensitivity ranking; a candidate also has to pass loading, compute-kernel hit, and target-workload re-measurement before it can form a deployment conclusion.

`calibration data → sensitivity / error statistics → quantization configuration → weight-quantization artifact → offline quality gate`

| Stage | Question it should answer | Record that cannot be omitted |
|:---|:---|:---|
| Calibration protocol | Does it reference the data roles, versions, and sampling rules frozen in 02? | Calibration manifest identifier, length, and domain summary |
| Quantization configuration | Are bit width, group size, scale factors, and retained layers explicit? | Complete configuration, version, and generation command |
| Weight-quantization artifact | Is the file complete, locatable, and reusable? | Path, hash / version identifier, manifest |
| Offline quality | Do weight, output distribution, and task quality pass the gate? | Independent evaluation results, failing samples, and sensitive-layer summary |
