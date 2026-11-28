# 01. Quantization Objects, Representation, and Error

## Learning Questions

This section answers two questions:

- What exactly does quantization compress: weights, activations, training state, or KV Cache?
- Why is the core of quantization not “a smaller bit width”, but “whether the error can be accepted by the system”?

After reading, you should be able to write a quantization problem definition: object, representation, target workload, error sources, quality floor, and evidence level, and choose the subsequent validation path based on it.

## Core Mechanism

Quantization is most easily misunderstood as “changing `fp16` to `int8`”. But what really determines the effect of quantization is not only the bit width, but three things:

- which type of object you are compressing;
- what scale factor / zero point / granularity you use to represent it;
- whether the quantization error falls on the most sensitive position of the system.

If these three things are not distinguished, the PTQ, QAT, GPTQ, AWQ, and FP8 that follow all become a stack of nouns.

Before starting quantization, first confirm:

- whether what you want to compress is weights, activations, gradients/optimizer state, or KV Cache.
- whether your goal is to save memory, reduce bandwidth, or work with the hardware execution stack.
- whether the error is more sensitive to training stability, task quality, or runtime capacity and speed.

The core contradiction of quantization is: low-bit representation can significantly reduce storage and bandwidth costs, but it also introduces representation error. The main thread of the quantization topic is to find a balance between “compression rate” and “error acceptability”.

### Quantization Mapping

When linearly quantizing a floating-point value `x`, the common form is:

```text
q = clamp(round(x / scale) + zero_point, q_min, q_max)
x_hat = (q - zero_point) * scale
```

`scale` determines how many discrete levels the numerical range maps to, `zero_point` handles the translation of an asymmetric range, and `clamp` handles values outside the range. The error comes not only from the bit width, but also from calibration samples, group or channel granularity, outlier handling, and the position where dequantization occurs. The quantization formula can only explain the numerical deviation; training stability, task quality, and runtime speed also depend on object lifecycle, model structure, execution path, and workload.

| Decision variable | What it changes | Result to observe |
|:---|:---|:---|
| Bit width | Number of representable levels and storage size | Quantization error, model size, loading memory |
| Scale factor / zero point | Mapping from the floating-point range to the integer range | Saturation ratio, mean squared error, output deviation |
| Granularity | The range over which a group of values shares one set of quantization parameters | Parameter overhead, error distribution, compute-kernel compatibility |
| Calibration data | The input distribution covered by the quantization parameters | Quality stability when the representative changes |

![Quantization objects: weights, activations, training state, and KV Cache](../../docs/public/topic_discussion/quantization_compression/quantization_objects.svg)

## Selection Conditions and Validation Evidence

Judge the route by “object → granularity → sensitivity → intervention timing”, and keep the corresponding evidence for the next stage. Weight quantization first affects residency size and bandwidth; activation quantization is more likely to run into execution-path and numerical-stability problems; KV Cache quantization is more about inference capacity and should not be conflated with weight quantization.

CPU or pure PyTorch experiments can verify the quantization formula, rounding, clipping, error statistics, and the difference between granularities; training stability, the inference execution path, and performance gains still need to be verified separately in the corresponding workload. After completing the object and error definition, proceed to [02 Calibration Protocol and PTQ/QAT Branching](./02_ptq_and_qat_timing.md) to decide whether quantization should happen after training, or whether the error needs to be brought back into the training process.

| What to observe first | More likely route | Evidence to keep for the next step |
|:---|:---|:---|
| Weight residency is the main cause of memory | W8A16, GPTQ / AWQ | Quantization config, calibration data version, weight error, and artifact list |
| Task quality is insufficient after PTQ, but there is still a training budget | QLoRA, QAT, or quantization fine-tuning | Adapter / merged model, validation-set quality, and training config |
| The matrix-multiply execution path or bandwidth is the main cause | Activation quantization, FP8 | Scale factor, data type, hardware capability, and compute kernel / execution backend evidence |
| Long context or high concurrency makes the cache the main cause | KV Cache quantization | Cache data type, context workload, memory, and TPOT |
