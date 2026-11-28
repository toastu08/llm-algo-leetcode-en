# 02. Calibration Protocol and PTQ/QAT Branching

## Learning Questions

This section answers two consecutive questions: how to freeze the responsibilities of calibration, validation, and test data; and, when PTQ quality falls short, when it is worth bringing the quantization error back into the training process.

After the range search yields candidate scale parameters, you still need to freeze the responsibilities of the calibration, validation, and test data, and then choose PTQ, QAT, or low-bit adaptation based on independent quality results. Weight, activation, and mixed-bit-width candidates should reuse the same data protocol, so that changes in the data split do not interfere with the method comparison.

## Core Mechanism

The real first choice in quantization is not GPTQ versus AWQ, but what data to use first to estimate the range, and then what independent evidence to use to decide whether to train. The intervention timing determines:

- whether you can put it into practice quickly at minimum cost;
- whether you have a chance to let the model adapt to the quantization error;
- whether the quantization route will be tied to actions such as LoRA / QLoRA and continued training.

Before choosing the intervention timing, first confirm:

- whether you have a training budget.
- whether the accuracy loss after PTQ is already unacceptable.
- whether your goal is to obtain comparable candidates quickly, or to recover quality with training cost.

PTQ is cheap, fast, and suitable for rapid validation; QAT is heavier, but it lets the model learn to adapt to the quantization error during training. The difference between the two is not just the timing of “before or after training”, but how much complexity you are willing to pay to the training process.

### Calibration Protocol and Intervention Timing

PTQ usually first uses representative data to estimate the quantization parameters, then freezes the quantized representation to evaluate the model; QAT instead inserts fake quantization or an equivalent quantization-error simulation during training, so that the forward path perceives the deviation caused by discretization, while backpropagation still needs a trainable approximate gradient.

| Stage | Main state | Main risk | Minimum evidence |
|:---|:---|:---|:---|
| PTQ calibration | Model parameters basically unchanged, scale factor / zero point estimated | Calibration data does not represent the target input | Calibration-set summary, error distribution, task quality |
| PTQ execution | Quantization parameters frozen, received by the loader/execution backend | Format or compute-kernel mismatch | Loading state, execution path, quality and resource metrics |
| QAT / quantization fine-tuning | The training process adapts to quantization noise | Training cost, convergence, and deployment-format inconsistency | Training / validation curves, final quantized artifact, deployment re-check |

### Data Role Protocol

Calibration, validation, and test data carry different responsibilities. Calibration data must also cover the lengths, domains, and batch shapes that change the activation range, and cannot simply “take a few samples at random”. If you are only comparing the direction of PTQ and QAT, you can first use a small-scale, fixed-version calibration set; if you want to reach a training or inference conclusion, you must save the data version, sampling rules, length distribution, and an independent evaluation entry point.

| Data role | Main use | Fields that must be fixed | Common risk |
|:---|:---|:---|:---|
| Calibration set | Estimate scale factor, zero point, sensitivity, or activation range | Version, data split, sampling rules, sample count, length buckets, domain ratio, batch/concurrency shape | Distribution too narrow, range coverage insufficient |
| Validation set | Adjust the QAT or low-bit adaptation process | Version, data split, random seed, metrics, and evaluation script | Repeated tuning makes results overly optimistic |
| Test set / business samples | Provide final independent quality evidence | Fixed samples, metric version, run configuration | Differs from the calibration distribution, exposing long-context or format problems |

![Intervention timing of PTQ and QAT](../../docs/public/topic_discussion/quantization_compression/ptq_qat_timing.svg)

## Selection Conditions and Validation Evidence

### Choosing the Next Step from PTQ Results

PTQ is a low-cost branching step, not a quality guarantee; switching to QAT also does not directly imply it will be faster after deployment. Both schemes must use the same independent evaluation entry point and deployment target. CPU experiments can verify the process, error injection, and data responsibilities, while training stability and inference gains need real-workload evidence. Use the same quality evaluation result to decide the next step:

| PTQ observed result | Recommended action | Information handed to the next page |
|:---|:---|:---|
| Quality meets the bar, weights are still the main cost | Proceed to W8A16 or GPTQ / AWQ | Calibration protocol, quality threshold, target format |
| Quality drops slightly, training budget limited | Proceed to QLoRA or quantization fine-tuning | SFT model checkpoint, training budget, and validation protocol |
| Activation range or execution path becomes the bottleneck | Proceed to activation quantization / FP8 local mechanism validation | Activation statistics, target hardware, and workload |
| Memory or concurrency insufficient under long context | Proceed to KV Cache quantization | Cache ledger, context, and concurrency conditions |
| Cannot load or quality clearly below the bar | Pause deployment and locate the cause | Failure log, configuration differences, and re-measurement conditions |
