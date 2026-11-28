# 00 Visual Representation: From CNN to ViT

## Learning Questions

Before an image enters a detection model or a vision-language model, it must first be converted into a computable representation. A CNN expands the receptive field layer by layer through local convolutions; a ViT splits the image into patch tokens and then uses attention to establish global relationships. The two paths differ in representation granularity, compute distribution, and input length, which directly affects subsequent detection, visual tokens, and deployment cost.

## How Local Features and Patch Tokens Organize an Image

| Mechanism | CNN | ViT | Impact on downstream tasks |
|:---|:---|:---|:---|
| Basic unit | Local convolution kernels and feature maps | Patches and token sequences | Determines how features are organized |
| Spatial relationships | Expands the receptive field layer by layer | Attention directly relates tokens | Affects long-range relationships and compute distribution |
| Multi-scale | Feature pyramid or downsampling layers | Patch hierarchy, windows, or extra feature layers | Affects small objects and different resolutions |
| Input cost | Pixel scale affects the feature map | Resolution and patch size determine the number of tokens | Affects visual encoding time, memory, and VLM prefill |

![From an image grid to a CNN feature map or ViT patch tokens](../../docs/public/topic_discussion/multimodal/cnn_vit_visual_representation.svg)

## Image Input Contract

| Field | What must be fixed | Why it must be recorded |
|:---|:---|:---|
| Image | Count, size, aspect ratio, color space, and format | Determines preprocessing and pixel cost |
| Preprocessing | resize, crop, normalize, padding, and interpolation method | The same image can produce different input tensors |
| Representation | backbone, patch size, output level, and dtype | Determines the feature/token count and the precision path |
| Task | Quality target for classification, detection, VQA, or OCR | Prevents comparing encoding speed alone |

## How Representation Changes Affect Downstream Tasks

| Capability to build | Entry point | How this page uses it |
|:---|:---|:---|
| Tensors, convolution, and basic visual compute | [Part 00 · 02 NumPy and Einsum](../../00_Prerequisites/02_NumPy_and_Einsum.ipynb), [Operator Optimization](../operator_optimization/intro.md) | Understand feature tensors, memory access, and visual encoding hotspots |
| Attention and Transformer blocks | [Part 02 · 04 Attention](../../02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb), [Part 02 · 05 LLaMA3 Block](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb) | Connect patch tokens to attention computation |
| Model architecture evolution | [LLM Architecture](../llm_architecture_evolution/intro.md) | Fill in residual, normalization, and Transformer design choices |

## What Records Support Representation Comparison

A representation ledger should record at least “pixel scale → feature map or patch tokens → downstream model input”, and state how representation length, visual compute, and memory change when resolution or patch size changes. Without a unified input and quality task, a representation scheme cannot be chosen by encoding speed alone.
