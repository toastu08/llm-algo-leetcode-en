# 04 Multimodal Workload, Cache, and Baseline

## Learning Questions

A text-only request usually enters prefill directly after tokenization; before that point, an image request also goes through media read, preprocessing, visual encoding, and connector mapping. A multimodal performance comparison must first separate these stages, then determine how visual tokens expand prefill and the KV state, and decide whether the bottleneck comes from the vision side, the language side, or the request configuration.

## Which Execution Stages an Image Request Adds

| Stage | Text-only request | Work added or changed by the image request | Metrics to record |
|:---|:---|:---|:---|
| Input preparation | tokenization and template | read, decode, resize, processor | input time, image specification, failure rate |
| Representation generation | text embedding | vision encoder and connector | visual encoding time, visual token count |
| Prefill | text context computation | text and visual tokens enter the context together | prefill time, TTFT, peak memory |
| Decode and state | output token generation | still autoregressive, but reads KV state that contains the visual/text context | TPOT, output length, visual/text KV occupancy |

![Stage comparison between text-only and image requests under the same task](../../docs/public/topic_discussion/multimodal/vlm_workload_baseline.svg)

## How Caches and Baselines Stay Comparable

The comparison does not use a "request without an image" to replace the multimodal baseline; instead, on the premise that the task goal is the same, it fixes the image workload and the text workload separately and states the input differences between the two.

| Field group | Image workload | Text control | Shared requirement |
|:---|:---|:---|:---|
| Task | image, question, expected answer, and quality rules | a text description or text task that can answer the same goal | success criteria and evaluation-set isolation |
| Input | number of images, resolution, visual tokens, text length | text length, template, and context | output limit, warmup, repetition rules |
| Environment | processor, vision tower, model, dtype, backend | model, dtype, backend | hardware, versions, concurrency, and record paths |
| Result | preprocessing, visual encoding, prefill, decode, TTFT/TPOT, VRAM | prefill, decode, TTFT/TPOT, VRAM | quality, failures, evidence level |

Visual features, visual tokens, and text tokens do not sit in the same cache locations: media preprocessing results can avoid repeated decode/resize; visual encoding results can avoid the same image entering the vision tower again; and visual tokens that enter the language model affect prefill and KV capacity just like the text context. A later caching strategy must record separately the hit object, the reuse scope, and the quality regression, and must not equate "the image has already been processed" with "the KV Cache has already been reused".

## How Stage Evidence Enters Bottleneck Attribution

| Capability to supplement | Entry point | Role in this page |
|:---|:---|:---|
| Benchmarking and stage attribution | [Performance Optimization](../performance_optimization/intro.md), [Part 02 · 66 Inference Performance Comparison](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb) | Fix the workload, time each stage, and record failures and evidence level |
| Prefill, decode, and KV | [Inference Optimization](../inference_optimization/intro.md), [Part 02 · 71 MLA / KV Project](../../02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.ipynb) | Determine how visual tokens change capacity and service metrics |
| Input processing and data contract | [Data Engineering](../data_engineering/intro.md) | Distinguish media parsing quality problems from model serving bottlenecks |

## What Baseline Can Support Multimodal Re-testing

A re-testable baseline must fix the model and processor, the image set and task, the resolution, the text template, the output limit, the hardware, the stage metrics, the quality rules, and the failure records. Only when token compression, caching, or backend candidates reuse these conditions can the difference be attributed to the modified mechanism.
