# Topic Discussion Visual Assets Audit

Last updated: 2026-08-17

## Scope

This checklist serves the image asset review for the cross-cutting topics and foundational support topics under `topic_discussion/`.

For now we do not perform a full image-by-image detailed review; we lock down three things first:

- Images must also be classified first before deciding whether they enter the main text
- Unreviewed images do not enter the main narrative position of the main text
- The `visual_assets` page can serve as an image buffer, but it is not automatic approval to enter the main text

## Current Rule

From now on, `topic_discussion` images uniformly follow the entry rules below:

1. An unreviewed image does not enter the main text.
2. If an unreviewed image needs temporary storage, it goes only in:
   - `*_visual_assets.md`
   - appendix pages
   - asset summary pages
3. Only after the following three steps are complete may an image enter the main text:
   - responsibility classification
   - initial readability review
   - action decision: keep / text reduction / Chinese localization / redraw / defer

## Role Model

Keep the same three-tier responsibility model as `Part02`:

### 1. Core Teaching Diagram

- Directly explains the core mechanism in a topic's main text
- One diagram preferably covers only one main thread
- Does not replace long explanatory passages in the main text

### 2. Route-Closure Diagram / Decision Diagram

- Responsible for explaining the connections between topic pages, the comparison framework, or the decision path
- Does not carry the main explanation of the underlying mechanism

### 3. Structural Placeholder Diagram / Transition Diagram

- Used to hold a place temporarily or to explain page boundaries
- Not prioritized for refinement
- Does not enter the main text before the draft is finalized

## Existing Asset Clusters

`topic_discussion` currently already has many image references, mainly distributed across these topics:

- `fine_tuning_training`
- `inference_optimization`
- `memory_performance_tuning`
- `communication_parallel`
- `profiling`
- `compiler_graph_optimization`
- `post_training_alignment`
- `quantization`
- `backpropagation_training_mechanism`
- `model_architecture`

There are also known local asset files:

- `topic_discussion/backpropagation_training_mechanism/attention_backward_impl_compare.svg`
- `topic_discussion/model_architecture/qwen_version_split.svg`
- `topic_discussion/model_architecture/deepseek_version_split.svg`

## Inference Optimization Audit

Review the `topic_discussion/inference_optimization` group first.

### Images Already in the Main Text

| Asset name | Main text page | Current responsibility judgment | Keep in main text? | Current main issue | Recommended action |
|:---|:---|:---|:---:|:---|:---|
| `request_lifecycle.svg` | `01_request_path_and_metrics.md` | Core teaching diagram | Y | The diagram itself still needs review, but its role on the page is reasonable | Keep in the main text; do an initial readability review later |
| `prefill_attention.svg` | `02_prefill_and_attention_kernel.md` | Core teaching diagram | Y | The diagram itself still needs review, but its role on the page is reasonable | Keep in the main text; do an initial readability review later |
| `decode_strategies.svg` | `03_decoding_strategies.md` | Core teaching diagram | Y | The diagram itself still needs review, but its role on the page is reasonable | Keep in the main text; do an initial readability review later |
| `kv_cache_lifecycle_zh.svg` | `04_kv_cache_lifecycle_and_reuse.md` | Core teaching diagram | Y | Already redone: covers growth, reuse, and capacity boundaries, and bridges to 07 | Keep in the main text; sync the docs mirror later |
| `kv_cache_backend_mechanisms_zh.svg` | `04_kv_cache_lifecycle_and_reuse.md` | vLLM / SGLang mechanism comparison diagram | Y | New: distinguishes physical paging from prefix reuse | Keep in the main text; sync the docs mirror later |
| `quantized_deployment.svg` | `05_quantized_inference_and_deployment.md` | Core teaching diagram | Y | The diagram itself still needs review, but its role on the page is reasonable | Keep in the main text; do an initial readability review later |
| `benchmark_decision.svg` | `06_benchmark_and_decision.md` | Route-closure diagram / decision diagram | Y | The diagram itself still needs review, but its role on the page is reasonable | Keep in the main text; do an initial readability review later |

### Current Conclusion

- The diagrams for `01-05` are all “main-text primary explanation diagrams” for now, and that role holds.
- The `06` diagram is more like a “closing decision diagram”, and placing it in the main text also holds.
- For this set, **no image clearly needs to be pulled back to `07_visual_assets.md` first**.

In other words, the main tension in the `inference_optimization` set is not “diagrams should not enter the main text”, but:

- Whether the diagram itself has been reviewed
- Whether the diagram contains too much text
- Whether the diagram is starting to replace the main-text explanation

### Follow-up Rules for This Set

In this set, a later image must meet the following conditions to enter the main text:

1. The diagram explains only one main question of the current page.
2. The diagram does not mix cross-page routes, algorithm details, and the final decision.
3. The diagram is registered in the asset table first, then a decision is made on whether it goes into the main text.

Currently recommended order of work:

1. Review `request_lifecycle.svg` image by image first
2. Then review `prefill_attention.svg`
3. Then review `decode_strategies.svg`
4. Then review `kv_cache_scheduling.svg`
5. Then review `quantized_deployment.svg`
6. Finally review `benchmark_decision.svg`

## Next Steps

It is recommended to proceed in topic batches later, rather than processing all `topic_discussion` images at once:

1. Review `inference_optimization` first
2. Then review `memory_performance_tuning`
3. Then review `communication_parallel / profiling`
4. Finally review the remaining foundational support topics

Each batch outputs at least:

- Which images in the topic have already entered the main text
- Which are core teaching diagrams
- Which are only route diagrams or placeholder diagrams
- Which should first be pulled back to the `visual_assets` page
