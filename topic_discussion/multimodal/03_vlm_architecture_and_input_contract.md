# 03 VLM Architecture and Image Input Contract

## Learning Questions

Images do not enter the language model directly. The vision encoder first converts pixels into visual features, the connector projects or compresses them into token representations that the language model can process, and then the visual tokens participate in subsequent context computation together with the text tokens. Only by understanding this data flow can you explain why multimodal requests change prefill, KV Cache, and the memory budget.

## How Images Enter the Language Model Context

| Component | Input and output | Main design choice | Effect on the workload |
|:---|:---|:---|:---|
| Image preprocessing | original image → tensor after resize/crop/normalize | resolution, aspect ratio, number of images | CPU/GPU preprocessing and pixel volume |
| Vision encoder | image tensor → patches/visual features | ViT type, patch size, number of layers | visual encoding computation and feature length |
| Connector | visual features → visual tokens | MLP, resampler, Q-Former, etc. | token count, representation dimension, and fusion cost |
| Language model | text tokens + visual tokens → output tokens | concatenation position, cross-attention, chat template | prefill length, KV residency, and decode |

![VLM from pixels to visual tokens, then to text output](../../docs/public/topic_discussion/multimodal/vlm_architecture_input.svg)

## Input Contract

| Field | What must be fixed | Why it affects the comparison |
|:---|:---|:---|
| Image | number, resolution, aspect ratio, format, and preprocessing rules | determines pixel volume, visual features, and token budget |
| Text | prompt, chat template, text length, and maximum output | determines language-side prefill and decode |
| Model | VLM, vision tower, connector, processor, dtype | affects the concrete path from image to token |
| Task | VQA, OCR, grounding, and other tasks plus quality rules | prevents comparing only speed while ignoring capability changes |

## How Visual Tokens Change Language Model Computation

| Capability to supplement | Entry point | Role in this page |
|:---|:---|:---|
| Attention and model blocks | [Part 02 · 04 Attention](../../02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb), [Part 02 · 05 LLaMA3 Block](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb) | Understand how visual tokens and text tokens enter context computation |
| Architecture choice | [Model Architecture](../llm_architecture_evolution/intro.md) | Read the differences in vision tower, connector, and fusion form |
| Inference state and service metrics | [Inference Optimization](../inference_optimization/intro.md) | Place the cost of visual tokens into prefill, KV, and request metrics |

## What Input Identity Can Support a VLM Comparison

A comparable VLM request must record the image processing rules, the visual token representation, the text template, the task quality metrics, and the model version. Later multimodal versus text-only comparisons must reuse this input identity and make clear whether the two requests carry the same task.
