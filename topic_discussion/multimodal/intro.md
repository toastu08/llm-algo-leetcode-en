# Multimodal and Vision Inference

> Topic type: domain topic　Primary goal: explain how an image becomes a detection result or a language model context, and form a re-measurable quality, performance, and deployment judgment.

This topic unfolds along two image mainlines: visual representation enters object detection, or enters a vision-language model (VLM) through a connector. The two branches share the image source, preprocessing, and visual encoding foundations, but their output contracts differ: detection focuses on bounding boxes, classes, and AP/AR, while the VLM focuses on image–text task quality, visual tokens, and generation service metrics. Video, audio, and visual action recognition require new temporal data and run protocols, so they are verified separately as extension entries.

![Multimodal and vision inference route: from visual representation to a reviewable service](../../docs/public/topic_discussion/multimodal/multimodal_overview.svg)

## Learning Path

| Task / Topic | Question to answer at this stage | Learning entry and verification exit | Learning order | Main text entry |
|:---|:---|:---|:---|:---|
| Task0 · Visual representation and input identity | How do pixels become a computable, measurable visual representation? | Core: [Part 00 · 02 NumPy and Einsum](../../00_Prerequisites/02_NumPy_and_Einsum.ipynb); Extension: [Model Architecture](../llm_architecture_evolution/intro.md) | Image specification → CNN feature map / ViT visual token → representation ledger | [00 Visual Representation: From CNN to ViT](./00_visual_representation_cnn_to_vit.md) |
| Task1 · Detection output contract | How do dense candidates and set prediction change labels, matching, and postprocessing? | Core: [Data Engineering](../data_engineering/intro.md) | Annotation identity → candidate generation → matching/filtering → AP/AR | [01 Object Detection: From YOLO to DETR](./01_detection_yolo_to_detr.md) |
| Task2 · Real-time detection candidates | How are real-time detection candidates compared under fixed data, inputs, and runtime? | Core: [Performance Analysis](../performance_analysis/intro.md); Extension: [Deployment and Heterogeneous](../deployment_heterogeneous/intro.md) | Fixed detection contract → training/architecture differences → export path → quality–latency comparison | [02 Real-Time Detection Transformer](./02_realtime_detr_evolution.md) |
| Task3 · VLM input and fusion | How do visual features enter the language model context through a connector? | Core: [Part 02 · 04 MHA/GQA](../../02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb); Extension: [Model Architecture](../llm_architecture_evolution/intro.md) | Vision tower → connector → visual token → text output | [03 VLM Architecture and Image Input Contract](./03_vlm_architecture_and_input_contract.md) |
| Task4 · Multimodal request state | How does an image request change input preparation, prefill, caching, and decode? | Core: [Inference Optimization](../inference_optimization/intro.md) | Media reading → visual encoding → prefill → decode/cache | [04 Multimodal Workload, Cache, and Baseline](./04_vlm_workload_and_cache.md) |
| Task5 · Critical-path attribution | Which stage do the latency, memory, and failures of a detection or VLM request come from? | Core: [Part 00 · 17 Profiling Basics](../../00_Prerequisites/17_PyTorch_Profiling_Basics.ipynb), [Performance Analysis](../performance_analysis/intro.md) | Fixed workload → stage timing → execution trace → bottleneck attribution | [05 Visual and Multimodal Critical Path](./05_multimodal_profiling_and_deployment.md) |
| Task6 · Candidate delivery decision | How does a candidate pass the quality, performance, capacity, and deployment compatibility gates at the same time? | Extension: [Deployment and Heterogeneous](../deployment_heterogeneous/intro.md); Project: [Part 05 Integrated Projects](../../05_Integrated_Projects_and_Decisions/intro.md) | In-branch baseline → paired re-measurement → compatibility check → adopt/tune/reject | [06 Visual and Multimodal Delivery Decision](./06_multimodal_delivery_decision.md) |

![Multimodal knowledge map: inputs, branch mechanisms, evidence, and delivery judgment](../../docs/public/topic_discussion/multimodal/multimodal_knowledge_map.svg)

## Extension and Cross-Topic Entries

| Scenario | What to fix before entering this topic | Output of this topic | Handoff direction |
|:---|:---|:---|:---|
| Real-time detection | Image version, annotations, size, and quality protocol | Detection candidate card, stage latency, and failure slices | Performance analysis, deployment and heterogeneous |
| Image question answering or OCR | Image, question template, answer rules, and output limit | VLM input card, visual tokens, and request-stage evidence | Inference optimization, performance optimization |
| Media data governance | Source, license, parser, and evaluation isolation | Failed media and consumer contract | Data engineering |
| Video, audio, or action recognition | Temporal sampling, synchronization, and task metrics | Not yet forming a mainline conclusion in this topic | Subsequent independent extension |

## Experiments and Project Exit Points

CPU experiments are suitable for verifying image size, labels, visual tokens, and result fields; real GPU comparisons require a fixed model or detector, processor, image set, precision, runtime, warmup, and repetition count. Detection and the VLM use different quality protocols, so the speed or memory of the two branches cannot be ranked directly.

- To understand the two branches and their convergence evidence continuously: read the [multimodal question chain](./walkthrough.md).
- When you already have failure samples or performance phenomena: use the [multimodal judgment manual](./casebook.md).
- To check the environment, data, and result fields before running: see the [experiment assets](./experiment_assets.md).
- For terminology differences: see the [topic glossary](./glossary.md).
