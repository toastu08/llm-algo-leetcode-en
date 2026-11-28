# Multimodal and Vision Inference Topic Glossary

| Term | Meaning in this topic | Easily confused with |
|:---|:---|:---|
| visual representation | The feature map or visual tokens that pixels yield through the vision backbone | The final detection box or text answer |
| patch token | A sequence element formed after ViT splits the image grid | The language model's text token |
| dense prediction | Producing class and location candidates at a large number of spatial positions | The detection results that are finally kept |
| object query | A learnable query that DETR-family models use for set prediction | The visual tokens of a VLM |
| connector | A module that projects, compresses, or resamples visual features into the language model space | The vision encoder itself |
| visual token | A unit of visual representation that enters the language model context | The original image patch or the KV state |
| multimodal workload | A fixed combination of images, text, output limits, concurrency, and quality protocol | A run configuration that contains only a model name |
| visual feature cache | Reusing visual encoding results | Reusing the language model KV Cache |
| prefill | The stage in which the language model processes text and visual context | Image preprocessing or visual encoding |
| end-to-end detection latency | The total time of media reading, preprocessing, network forward pass, and postprocessing | Network forward-pass time alone |
| paired re-measurement | Comparing baseline and candidate under fixed inputs, environment, and quality protocol | A ranking of solutions in which model, resolution, and backend change at the same time |
