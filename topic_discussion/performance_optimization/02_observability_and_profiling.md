# 02 Resource Constraints and Candidate Cost

## Section Guide

The same kind of "slow" may come from the amount of computation, memory bandwidth, or from launch, synchronization, or waiting; residency capacity also limits the usable batch and concurrency. After fixing the comparison conditions, you need to choose the object to change based on these limits, and explain why it may improve the target metric.

This section estimates floating-point operations, transferred bytes, and residency capacity separately, proposes testable candidate hypotheses, and then uses actual execution and paired results to check whether the reduction turns into a gain.

## Which Kind of Resource Upper Bound Currently Constrains the Workload

| Existing evidence | Resource hypothesis that can be proposed | Conclusion that cannot be drawn directly |
|:---|:---|:---|
| Arithmetic intensity is low, and the measurement is close to the bandwidth reference under the same conditions | Transferred bytes may limit throughput | Reducing the representation bit width necessarily speeds things up |
| Arithmetic intensity is high, and the measurement is close to the compute reference matching the data type and shapes | Floating-point operations or the compute path may limit throughput | Replacing the compute kernel necessarily shortens the end-to-end time |
| Measured throughput is far below the resource reference for matching conditions | Launch, synchronization, queueing, communication, or I/O may be exposed on the critical path; whether the reference applies also needs checking | Confirming the specific source of waiting from Roofline alone |
| The peak is formed by multiple objects residing at the same time | Capacity first limits the runnable scale | Reducing any one object will lower the original peak |

## What Workload the Candidate Reduces

The candidate record separately states the object it acts on, the expected reduction, and the guardrail conditions. Quantization first distinguishes weights, activations, and KV: the weight size, temporary tensors, and the history state that grows with requests affect different stages separately, and reducing one kind of object does not necessarily change the original peak or critical path. Comparing FP32 with BF16 checks a change in floating-point precision; low-bit quantization also needs to record the scales, quantization configuration, and the actual compute path.

| Candidate action | Expected reduction | Possible added cost | Conditions that must be maintained |
|:---|:---|:---|:---|
| Weight quantization | Weight residency and read bytes | Scale metadata, dequantization, and format conversion | Independent quality evaluation, real loading, and the target compute kernel |
| Activation quantization | Activation representation and transfer bytes | Calibration or runtime scales, conversion, and outlier error | Target shapes, quality, and the actual intermediate tensor types |
| KV quantization | Per-token history state and read bytes | Scales, dequantization, and cache management | Long-context quality, cache execution path, and serving latency |
| Fuse adjacent operators | Intermediate tensor reads and writes and the number of launches | Fusion workspace, compilation, and shape constraints | Correctness and target shape hit |
| Activation recomputation | Saved tensors that cross the peak | Additional forward computation | Step time and convergence |
| Increase the batch size | Weight reads amortized per token | Activation/KV capacity and per-iteration latency | Peak, P99, or the step budget |
| Communication-computation overlap | Exposed communication time | Additional buffers, scheduling, and resource contention | Numerical consistency and total time |

![From attribution evidence to candidate hypotheses](../../docs/public/topic_discussion/performance_optimization/attribution_to_candidate_hypothesis.svg)

## Cost Transfer and Falsification Conditions

The [PERF-ROOFLINE resource reference experiment](../../02_PyTorch_Algorithms/PERF-ROOFLINE_Arithmetic_Intensity_and_Resource_Ceiling.ipynb) helps determine the possible resource limit, and the [PERF-CANDIDATE candidate comparison experiment](../../02_PyTorch_Algorithms/PERF-CANDIDATE_Constraint_to_Candidate_and_Cost_Transfer.ipynb) then checks the time, bytes, and output after the change. Even when a speedup is observed, the execution trace is still needed to distinguish a reduction in transfer, a change in the compute path, and a shortening of waits.

| Candidate hypothesis | Results that support it | Results that falsify it |
|:---|:---|:---|
| Activation recomputation can relieve the capacity limit | Saved tensors crossing the original peak decrease, and the peak drops | The release moment does not cross the original peak, or a new workspace peak occurs |
| Lower precision can relieve the transfer limit | The bytes read by the target compute path decrease, and the end-to-end time decreases in step | The artifact becomes smaller but execution falls back, or dequantization offsets the gain |
| Increasing the batch size can improve utilization | Throughput rises while latency and capacity stay within the gate | Throughput reaches a plateau while latency keeps increasing |
| Overlap can hide communication or transfer | Total time drops and the exposed wait shortens | The timeline overlaps but the total time does not change, or resource contention slows computation |
