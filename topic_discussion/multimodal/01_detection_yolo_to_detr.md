# 01 Object Detection: From YOLO to DETR

## Learning Questions

Object detection must answer “what is there, where is it, and how confident is it” at the same time. YOLO-family models combine dense prediction, candidate filtering, and post-processing; DETR represents detection as a fixed number of object queries plus set matching, and directly outputs a set of objects. Understanding the output and training contracts of the two paradigms is a prerequisite for comparing real-time detection models and integrating a vision service.

## How Dense Prediction and Set Prediction Produce Detection Results

| Dimension | YOLO-family paradigm | DETR-family paradigm | Impact |
|:---|:---|:---|:---|
| Prediction organization | Grid/multi-scale dense candidates | object queries and decoder outputs | Candidate count and intermediate representation differ |
| Duplicate handling | Usually relies on NMS or equivalent filtering | Trained with set matching; inference outputs the set directly | Post-processing paths differ |
| Label assignment | anchor/position or dense supervision rules | Set supervision via bipartite matching | Training data and loss interpretation differ |
| Main quality metrics | AP, recall, false positives/false negatives | AP, recall, false positives/false negatives | Cannot be judged by single-frame FPS alone |

![Detection paradigm comparison between YOLO dense candidates and DETR object queries](../../docs/public/topic_discussion/multimodal/yolo_detr_detection_paradigms.svg)

## What Objects a Detection Workload Must Fix

| Field group | Record at least | Purpose |
|:---|:---|:---|
| Sample | image_id, original image size, image version, and split | Ensure the same input set can be re-measured |
| Annotation | bbox, class, occlusion/small-object attributes, and format | Check coordinate transforms and label compatibility |
| Preprocessing | resize, padding, augmentation, and coordinate mapping | Avoid accuracy differences caused by input transforms |
| Output | boxes, scores, labels, thresholds, and post-processing rules | Align model results with the evaluator |
| Results | AP/AR, class errors, false negatives/false positives, latency, and memory | Judge quality and real-time behavior at the same time |

## How Detection Evidence Enters the Real-Time Comparison

[Data Engineering](../data_engineering/intro.md) fixes the image source, annotation version, format parsing, and training/evaluation isolation; [02 Real-Time Detection Transformer](./02_realtime_detr_evolution.md) compares architectures and deployment candidates under the same class of inputs, annotations, and quality metrics. A VLM uses visual representations as language-model context, and does not treat bounding-box outputs directly as visual tokens.

## What Records Support Detection Candidate Comparison

A detection candidate must save the input/output contract, COCO-style annotation version, preprocessing, AP/AR, latency, memory, and failure samples together. Saving only single-frame outputs or average FPS cannot explain quality changes and end-to-end real-time behavior.
