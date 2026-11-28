# 02 Real-Time Detection Transformer: RT-DETR Evolution and Deployment Trade-offs

## Learning Questions

The real-time detection Transformer is not a matter of stacking features by version number. `RT-DETR → RT-DETRv2 → RT-DETRv3 → RT-DETRv4` address, respectively, the real-time encoder/decoder, deployable sampling and training strategies, dense supervision, and distillation assisted by visual foundation models. The learning focus is to identify which training or deployment path each generation changes, rather than putting the metrics of different papers directly into one ranking.

## Which Training or Execution Path Each Candidate Generation Changes

| Version/stage | Main question of interest | Comparison conditions to fix | Evidence that should not be mixed |
|:---|:---|:---|:---|
| RT-DETR | How to bring end-to-end DETR into the real-time detection range | backbone, input size, dataset, runtime | Direct comparison of FPS under different hardware/post-processing |
| RT-DETRv2 | How multi-scale sampling, operator deployability, and training strategy improve the baseline | sampling implementation, augmentation, export path | Looking only at training AP and ignoring deployment operators |
| RT-DETRv3 | How denser positive-sample supervision improves training and detection quality | label assignment, loss, training schedule | Writing a supervision change off as pure inference optimization |
| RT-DETRv4 | How to enhance a lightweight detector with visual foundation model representations | teacher, distillation configuration, student scale, and evaluation set | Leaving training-stage distillation cost out of the deployment conclusion |

![Evolution of the RT-DETR series across training, representation, and deployment paths](../../docs/public/topic_discussion/multimodal/rtdetr_evolution_deployment.svg)

## Real-Time Deployment Evidence Contract

| Field | Must be recorded | Why it is needed |
|:---|:---|:---|
| Model | Version, backbone, input size, weights, and training source | Distinguish architecture, training, and model-scale changes |
| Data | Detection set, annotation version, class mapping, and split | Make AP/AR reviewable |
| Execution | PyTorch/export format, runtime, precision, batch, warmup | Prevent framework differences from being misreported as model gains |
| Performance | Preprocessing, network forward pass, post-processing, end-to-end latency, P95, peak memory | Determine which segment the real-time constraint falls on |
| Quality | AP, AR, class errors, small objects, and failure samples | Prevent decisions based on FPS alone |

## How Detection Candidates Enter the Critical-Path Analysis

The visual backbone, input scale, and deployment path of real-time detection can provide a reference for the visual side of a VLM, but the object queries of a detection model and the visual tokens of a VLM are different objects. [03 VLM Architecture and Image Input Contract](./03_vlm_architecture_and_input_contract.md) explains how image features become language-model context, and [05 Visual and Multimodal Critical Path](./05_multimodal_profiling_and_deployment.md) then measures preprocessing, visual encoding, post-processing, and serving I/O for detection and VLMs separately.

Related reading: [Official RT-DETR / RT-DETRv2 implementation](https://github.com/thaianh-pham/RT-DETRv2), [Official RT-DETRv3 implementation](https://github.com/clxia12/RT-DETRv3), [Official RT-DETRv4 implementation](https://github.com/RT-DETRs/RT-DETRv4).

## What Evidence Supports Real-Time Detection Selection

A real-time detection candidate card must include the model version, data and input conditions, training source, export and runtime paths, quality metrics, end-to-end latency, peak memory, and compatibility failures. Only when these conditions can be matched can version differences enter the selection decision.
