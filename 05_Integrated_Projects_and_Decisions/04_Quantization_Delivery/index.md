# 04 · Quantization Delivery Project

## Project Goal

This project fixes a small model, calibration and holdout data, a GPTQ configuration, and a serving workload; it generates a quantized artifact from the floating-point baseline and then completes the quality check, real loading, and serving pairing. It tests whether this fixed scheme meets the quality, latency, throughput, and memory requirements under the target workload, and does not compare the general merits of quantization algorithms. Data identity, artifact hashes, backend loading, request outputs, and resource metrics are all recorded by this project; Part 02's 40, 67, 82, and 83 sections serve only as method references, are not run inputs, and do not replace this project's measurements.

## Project Workflow

| Phase | Input | Verified by this project | Output |
|:---|:---|:---|:---|
| Fixed inputs | The model, calibration set, holdout set, and request workload fixed by this project | Verify the data split, model version, and run budget | Reproducible experiment identity |
| Quantization and admission | The floating-point baseline and the GPTQ W4A16 candidate | Evaluate the holdout NLL, artifact files, configuration, and hashes | A candidate that can enter serving tests |
| Serving pairing | This project's quantized artifact and the floating-point baseline | Fix the backend, hardware, request workload, and generation parameters, and measure task accuracy, latency, throughput, and memory | Paired serving evidence |
| Overall decision | All stage records of this project | Verify the quantization execution path, quality guard values, serving thresholds, and fallback conditions | `accept / tune / reject` delivery conclusion |

Quantization and serving run as two separate stages: first generate the quantized artifact and measure the holdout NLL, then load the same artifact to complete the floating-point–quantized serving pairing. The two stages are linked by this project's `RUN_LABEL`, model version, artifact manifest, and file hashes; offline NLL cannot replace real request quality or serving measurements.

The fixed request set is located at `benchmarks/workloads/part05_quantization_delivery.jsonl`, and each entry contains a request ID, a prompt, and a reference answer. The reference answer is used only for local scoring and is not sent to the serving model; this small arithmetic workload is used to check paired regression and does not represent a general capability evaluation.

## Environment and Running

Use `Q-CUDA-MECHANISM` for the quantization stage and `INF-VLLM-011-CU128` for the deployment stage. Each environment forbids installing the other's core dependencies, so they are not merged into one environment. The notebook's first configuration cell sets only this run's `RUN_LABEL` and stage; this project generates and passes its own artifacts and does not require running Part 02's quantization project first.

## Pre-registered Criteria

| Criterion | Pass condition |
|:---|:---|
| Quantization quality | This project's holdout NLL relative to BF16 does not exceed 1.10; the calibration set and evaluation set have different sample digests |
| Artifact admission | Artifact files, quantization configuration, and the SHA256 manifest are complete; real loading in vLLM succeeds |
| Serving pairing | The floating-point and quantized runs use the same model, request set, backend, hardware, and generation parameters; the quantized path is confirmed with no fallback |
| Serving targets | Full correctness on the 20 fixed requests is at least 80%, and the drop relative to the BF16 baseline is at most 10 percentage points; TTFT, TPOT, throughput, and memory meet the configuration thresholds |
| Source integrity | The stage files of this project exist and parse successfully, and the artifact hash re-check matches |

When required evidence is missing, the result is `pending`; when the artifact identity, execution path, or pairing conditions are wrong, it is `reject`; when the evidence is valid but a threshold is not met, it is `tune`. Only when all stage evidence is complete and the candidate passes all thresholds is it judged `accept`.

## Related Reading

- [40 · GPTQ and AWQ Weight Quantization](../../02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization.ipynb): reference for the GPTQ configuration and calibration evaluation methods.
- [67 · Quantized Inference and Deployment](../../02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.ipynb): reference for paired evidence of the floating-point and quantized backends.
