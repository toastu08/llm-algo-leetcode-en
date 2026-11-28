# 05 Visual and Multimodal Critical Path

Performance attribution must start from a fixed task. Detection requests and VLM requests both include media read and visual computation, but the second half differs: detection proceeds to the prediction head and postprocessing, while VLM proceeds to the connector, prefill, and autoregressive decoding.

![Detection and VLM requests split from the shared input stages](../../docs/public/topic_discussion/multimodal/multimodal_critical_paths.svg)

## How Stage Boundaries Stay Comparable

| Branch | Fixed input | Stages to separate | Quality check |
|:---|:---|:---|:---|
| Detection | image version, size, batch size | read, preprocessing, vision backbone, prediction head, postprocessing | AP/AR, class and missed-detection slices |
| VLM | number of images, resolution, question, output limit | read, preprocessing, visual encoding, connector, prefill, decoding | task score, format, and failed responses |

Each stage records host time, device time, peak memory, and failure status. Asynchronous device execution must be confirmed with events or an execution trace; the elapsed time of a Python call cannot replace computation kernel time.

## How a Bottleneck Moves from Phenomenon to Execution Path

![How observable phenomena turn into stage evidence and candidate actions](../../docs/public/topic_discussion/multimodal/multimodal_bottleneck_evidence.svg)

| Phenomenon | Check first | Possible candidate action | Must re-test |
|:---|:---|:---|:---|
| High share in the input stage | decoding, scaling, data loading, and transfer | cache preprocessing results, prepare in parallel, or fix size buckets | end-to-end latency and data quality |
| High share in visual encoding | resolution, visual tokens, data type, and computation kernels | lower the visual budget, use low precision, or reuse visual features | task quality and peak memory |
| High share in detection postprocessing | number of candidates, filtering, and NMS/matching | narrow the candidates or change the export path | AP/AR and tail latency |
| Slow first token in VLM | visual tokens, prefill, and queueing | compress visual tokens, cache visual features, or split the schedule | TTFT, quality, and cache hits |

## How Attribution Results Enter Deployment Validation

A local stage becoming faster does not equal a serving benefit. The candidate must also re-test end-to-end latency, throughput, peak resources, and failure rate under the same quality protocol, runtime, and request distribution. When the runtime does not support the processor, vision tower, or export operators, record the compatibility failure and do not fill in performance results.

## From the Critical Path to the Candidate Decision

Continue reading [06 Visual and Multimodal Delivery Decision](./06_multimodal_delivery_decision.md). The general execution trace method is covered by [Performance Analysis](../performance_analysis/intro.md); artifacts and runtime compatibility are covered by [Deployment and Heterogeneous](../deployment_heterogeneous/intro.md).
