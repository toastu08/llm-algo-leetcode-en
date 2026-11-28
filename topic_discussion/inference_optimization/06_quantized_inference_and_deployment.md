# 06 Quantized Inference and Deployment

## Learning Questions

The model has already been loaded into GPU memory, yet long contexts and concurrent requests may still exhaust KV capacity; another model may be limited by weight residency before a request even starts. The two cases need different bytes reduced, and quantized execution and quality costs also differ.

First distinguish weights, compute tensors, and request state, then trace how the corresponding artifact or runtime configuration affects execution. Comparison starts from the floating-point path of the same model and request protocol, and performance and task quality are checked separately.

## First Find the Residency or Read/Write to Reduce

Weight quantization changes the representation of model parameters, activation or compute formats change the tensors and matrix paths during execution, and KV quantization changes the historical state kept continuously during generation. Bit width is the number of bits used to store one value; lowering the bit width can reduce some bytes, but extra scaling, dequantization, layout conversion, and hardware support affect the actual time. In common names, W denotes weights and A denotes activations, for example W8A8 means both use an 8-bit representation; FP8 denotes an 8-bit floating-point format and is not the same as 8-bit integer.

For example, in a constructed capacity ledger, weights occupy 8 GiB, KV and workspace together occupy 3 GiB, and the available budget is 10 GiB. If the weights plus metadata occupy 5 GiB after compression, the total can drop to 8 GiB, thus accommodating requests that could not run before. But when the context keeps growing and KV increases by another 3 GiB, the total reaches 11 GiB again; weight compression did not change the cache growth per new token.

| Main constraint | Priority object | Cost observed at the same time |
| --- | --- | --- |
| Weight residency or parameter reads | Weight representation and the corresponding linear layers | Format, dequantization, matrix path, and task quality |
| Compute or activation reads and writes | Activations and the compute format | Scaling, overflow, kernel support, and numerical error |
| Context and concurrency capacity | KV state | State restoration, read cost, and long-context quality |

## The Three Object Classes Enter Different Execution Checks

After choosing a branch, first confirm how low-precision values are represented and restored through scaling; when a refresher is needed, read [Part 02 · 25 W8A16 Quantization](../../02_PyTorch_Algorithms/25_Quantization_W8A16.ipynb). If the scheme relies on calibration samples to determine ranges or clipping thresholds, continue to [Part 02 · 52 Quantization Calibration Range and Clipping](../../02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error.ipynb). For an existing artifact, first read the saved scaling information; a dynamic scheme obtains statistics at runtime; a KV scheme also needs to prepare the state used for append and restore.

The weight branch starts from the saved parameters and scaling information: first confirm that the artifact can be recognized by the target loader, then look at how the linear layers compute. The activation and compute branch also needs to observe runtime scaling statistics and input and accumulation precision; accumulation precision is the numerical format used to hold partial sums in matrix multiply-add and may be higher than the input precision. Static calibration, dynamic scaling, and kernel fusion incur different costs, and do not necessarily store another low-bit weight file. Range migration for integer W8A8 can be entered from [SmoothQuant](../../02_PyTorch_Algorithms/53_Activation_Quantization_and_SmoothQuant.ipynb), and the low-precision floating-point path from [FP8](../../02_PyTorch_Algorithms/41_FP8_Runtime_Low_Precision_Paths.ipynb).

The KV branch appends historical state as requests proceed, and must store the quantized state, scaling metadata, and possibly a retained high-precision window at the same time. A high-precision window is a stretch of historical state not yet quantized; for example, some schemes keep the most recent positions and compress older ones; its capacity must also be counted in total residency. Each step's read may also require restoring old state; when the cache gets smaller but restoration gets slower, the capacity benefit and generation latency move in different directions. [KV quantization](../../02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb) accordingly compares append, restore, and the residual window, rather than requiring a quantized weight file to be generated first.

Following the full call cost of Task1, suppose a floating-point matrix fragment takes 1 ms, low-precision matrix computation drops to 0.6 ms, but scaling and format conversion add 0.5 ms, so the full call instead becomes 1.1 ms. If this part of the overhead is reduced to 0.1 ms through fusion, the full call drops to 0.7 ms. Constructed values are used here; the comparison scope includes input conversion, matrix computation, and output processing.

Now look at the cache ledger of Task3: suppose the floating-point payload of a set of historical state is 4 GiB, the quantized payload is 1 GiB, and scaling metadata plus the high-precision residual window occupy another 0.2 GiB, for a total residency of 1.2 GiB. If each step's history read and attention originally required 2 ms, after quantization the read and computation take 1.2 ms and state restoration requires another 1 ms, for a total that still rises to 2.2 ms. Capacity can improve while per-step latency degrades; only when the added capacity can support the target context or concurrency and task quality meets the requirement is there reason to continue comparing overall request benefit. Constructed values are likewise used here; the actual cache format and whether restoration is fused are decided by the backend.

Quantization algorithms, file formats, and execution backends sit at different positions. GPTQ/AWQ generate quantized representations from data and weights; GGUF is a format that carries weights and metadata; the loader interprets the artifact, and the backend then selects the supported computation. A smaller file and the device actually using a low-bit kernel are two facts that must be confirmed separately.

If the comparison object is a quantized weight directory, first go through [Part 02 · 82 Quantized Artifact Evaluation](../../02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb) to check identity, quality, and target loading, then enter [Part 02 · 67 Quantized Inference and Deployment](../../02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.ipynb) to compare floating-point and quantized execution, and finally have [Part 02 · 83 Quantized Serving Profile Benchmark](../../02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb) increase request pressure. If what changes is runtime precision or KV configuration, fix the floating-point baseline and the target configuration under a backend that supports the corresponding path and compare, without additionally requiring a generated weight file; these two branches still need to check quality, actual execution, and request benefit separately.

Even if the above weights occupy only 5 GiB, execution may first restore them to floating-point tensors and then call ordinary matrix multiplication, saving file or resident capacity while adding conversion cost. A kernel that computes directly on the supported format may also show no latency benefit because of insufficient efficiency on small matrices. The figure below checks the three object classes separately and then converges on a re-measurement with the same task and request protocol.

![Weights, activations and computation, and KV state go through their own checks and then enter a common re-measurement](../../docs/public/topic_discussion/inference_optimization/quantized_deployment_zh.svg)

## Numerical Closeness and Task Usability Are Checked Separately

Checking logits (the unnormalized prediction scores for each token over the vocabulary) or output tensors with the same input can locate severe numerical regressions. Long contexts also need checking whether distant information can be used correctly, structured output needs checking fields and format, and tool calls need checking arguments; these task checks record correctness, termination, and repetition separately.

Quantization may change the token choice at some position, and the subsequently generated sequence and stopping time also change. If the answer ends early because of this, a drop in total time may come from generating less content; only by reading actual length, stop reason, and task checks together can this part of the change be explained.

| Verification layer | Observation | Action when not satisfied |
| --- | --- | --- |
| Representation and input | Weights: check model version, format, and file identity; runtime configuration: check precision and scaling; KV: check state format and metadata | First fix compatibility or provenance issues |
| Device execution | Tensor precision, kernel name, fallback log, and conversion time | Locate the layer where conversion or fallback occurs, and compute the benefit by actual call |
| Numerics and generation | Finiteness, error, actual length, and stop reason | Locate the error, adjust calibration or representation |
| Task and serving | Independent quality, latency, throughput, tail latency, and GPU memory | Adopt, adjust, or reject under pre-declared gates |

When you need to choose a calibration method and bit width, go to [Quantization and Compression](../quantization_compression/intro.md); for the floating-point/low-precision pairing of the target backend and the adoption decision, see [Benchmark and Decision](./07_benchmark_and_decision.md).

## Related Reading

- [Quantization calibration and error](../../02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error.ipynb)
- [KV Cache quantization](../../02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb)
- [GPTQ paper](https://arxiv.org/abs/2210.17323)
- [AWQ paper](https://arxiv.org/abs/2306.00978)
