# Multimodal Question Chain: How an Image Becomes a Deliverable Result

Start from the same image: first fix the source, size, and preprocessing, then observe how it enters the detection branch or the VLM branch. The final goal is not to obtain one output, but to let quality, latency, memory, and failure evidence all trace back to the same input and candidate identity.

## How an Image Becomes a Visual Representation

![From image grid to CNN feature map or ViT visual token](../../docs/public/topic_discussion/multimodal/cnn_vit_visual_representation.svg)

CNN aggregates information layer by layer with local feature maps, while ViT establishes global relationships with patch tokens. Resolution, patch size, and preprocessing rules together determine the visual computation volume, and must be written into the input identity.

## How the Detection Branch Forms an Object Set

![Comparison of detection paradigms: YOLO dense candidates and DETR object queries](../../docs/public/topic_discussion/multimodal/yolo_detr_detection_paradigms.svg)

Dense prediction and set prediction use different candidate, matching, and postprocessing paths. Before entering a real-time detection comparison, first fix the annotation version, input size, and AP/AR protocol.

![Evolution of the real-time DETR series in training, representation, and deployment paths](../../docs/public/topic_discussion/multimodal/rtdetr_evolution_deployment.svg)

## How the VLM Branch Enters the Language Model Context

![VLM from pixels to visual tokens, then to text output](../../docs/public/topic_discussion/multimodal/vlm_architecture_input.svg)

The vision tower, connector, and language model each change the representation length, fusion method, and generation state. The processor and chat template belong to candidate identity; you cannot record only the language model name.

![Stage comparison of text-only and image requests](../../docs/public/topic_discussion/multimodal/vlm_workload_baseline.svg)

## How the Two Branches Locate the Critical Path

![Detection and VLM requests split from shared input stages](../../docs/public/topic_discussion/multimodal/multimodal_critical_paths.svg)

The shared stages include media reading, preprocessing, and visual encoding; detection then enters the prediction head and postprocessing, while the VLM enters the connector, prefill, and decode. Stage timing is comparable only when the task and inputs are fixed.

![How observable phenomena turn into stage evidence and candidate actions](../../docs/public/topic_discussion/multimodal/multimodal_bottleneck_evidence.svg)

## How In-Branch Evidence Forms a Delivery Judgment

![The two visual branches pass through quality, performance, and compatibility gates respectively](../../docs/public/topic_discussion/multimodal/multimodal_delivery_gates.svg)

Detection and the VLM are paired with their respective baselines. A candidate can be adopted only after the quality gate, end-to-end gain, runtime compatibility, and rollback conditions are all satisfied; otherwise, keep the evidence for tune or reject.
