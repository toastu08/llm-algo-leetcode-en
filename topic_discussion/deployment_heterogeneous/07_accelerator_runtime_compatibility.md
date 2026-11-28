# 07 Accelerator and Runtime Compatibility

The same model file does not necessarily execute on the target device. The data types the device supports, the model artifacts the runtime can accept, the compute-kernel paths for critical operators, and serving capabilities jointly determine whether a candidate can enter benchmarking. Completing the compatibility check before deployment localizes “cannot load, fallback at execution time, output deviation, or performance anomaly” to a specific layer.

![Compatibility chain from device capability, artifact, and runtime to execution results](../../docs/public/topic_discussion/deployment_heterogeneous/accelerator_runtime_compatibility.svg)

| Object of check | Question to confirm | Handling on failure |
|:---|:---|:---|
| Device capability | Do available memory, dtype, interconnect, and critical instructions satisfy the candidate configuration? | Change precision, change device, or shrink the model/context budget |
| artifact | Are the weight format, tokenizer, quantization metadata, and revision complete? | Fix the manifest, reconvert, or reject the candidate |
| runtime / backend | Are the version, plugins, model architecture, and serving capabilities supported? | Change the runtime, enable a matching plugin, or fall back to another implementation |
| Critical path | Are kernels available for paths such as Attention, quantized linear, KV Cache, and communication? | Record the fallback; re-evaluate performance and cost |

## How the four capability gates narrow candidates layer by layer

Compatibility is not a matter of either “the device can see it” or “the model can import.” A candidate must pass at least four gates: sufficient device resources, an interpretable artifact, a loadable runtime, and an executable critical path. Passing an earlier layer does not prove that the next layer is satisfied.

![Four gates narrow candidates to a verifiable execution path](../../docs/public/topic_discussion/deployment_heterogeneous/compatibility_gate_flow.svg)

| Gate | Minimum input | Evidence that can be saved | Meaning after passing |
|:---|:---|:---|:---|
| device | Device model, memory, driver/runtime, available dtype | `hardware` field, environment log | Eligible to try the configuration |
| artifact | revision, format, quantization configuration, tokenizer/template | manifest, checksum information | Input and weights can be interpreted |
| runtime | backend version, model architecture, plugins, serving configuration | load log, capability matrix | An execution instance can be established |
| path | actual dtype, kernel/fallback, request output | trace, result JSON, failure record | Can enter a fixed-workload comparison |

## Why path fallback requires re-measurement

The runtime can provide conversion, generic kernels, or a CPU path for a mismatched candidate; this makes the request “run,” but it does not mean the original latency, memory, or cost expectations still hold. Treat the fallback as a new candidate: retain the trigger reason, actual dtype, execution device, and critical path, then re-measure under the same workload.

| Observed phenomenon | What to record first | Subsequent judgment |
|:---|:---|:---|
| Load failure | artifact / runtime version, missing operator or plugin | Fix the contract or reject the candidate; do not compare performance directly |
| Automatic dtype conversion | requested dtype, actual dtype, conversion location | Both quality and the memory ledger need re-measurement |
| Kernel fallback | original target path, fallback path, trigger condition | Use the trace and a benchmark with the same protocol to judge whether it is still acceptable |
| Device switch | original device, actual device, transfer, and waiting | Return to [Device Coordination and Data Path](./03_device_coordination_and_data_path.md) to explain the end-to-end change |

## How compatibility results enter a fixed workload

The compatibility matrix conclusion only answers “whether it is worth entering the benchmark”; it does not replace the real benchmark. After passing all gates, use a fixed workload to save the `artifact`, `hardware`, `backend`, actual dtype, fallback, quality, and performance fields; any gate failure should also be written to the result JSON, to facilitate re-measurement or candidate switching.

## From compatibility checking to single-GPU deployment

First write the compatibility conclusion into the candidate configuration of [Part 02 · 72 Single-Node Multi-Model Deployment](../../02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb); when object movement needs to be analyzed, go to [03 Device Coordination and Data Path](./03_device_coordination_and_data_path.md), and when a single instance cannot meet the SLO, go to [04 Multi-Device and Service Tiers](./04_multi_device_and_service_tiers.md).

- [vLLM Installation and Hardware Platforms](https://docs.vllm.ai/en/stable/getting_started/installation/): refer to the device support and plugin documentation of the actual version.
- [vLLM Platform API](https://docs.vllm.ai/en/latest/api/vllm/platforms/index.html): see how the platform checks configuration and dtype capabilities.
- [Part 01 · 1F Hardware Adaptation and System Constraints](../../01_Hardware_Math_and_Systems/1F.md): review the foundational concepts of devices, resource isolation, and feasibility judgment.
