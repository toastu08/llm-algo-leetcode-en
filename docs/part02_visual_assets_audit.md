# Part02 Visual Assets Audit

Last updated: 2026-08-17

## Scope

This inventory only records the SVG assets in `Part02` that are currently **actually referenced by the main text**; the goal is to serve the following three kinds of follow-up work:

- Rendering and usability review
- Terminology consistency and whether to localize into Chinese
- Whether to keep, redraw, or downgrade to an appendix figure

Two kinds of content are not mixed in for now:

- SVGs under `docs/public/02_PyTorch_Algorithms/` that the main text does not yet reference
- ASCII / text flow blocks embedded in notebooks

But from the current consolidation angle, the diagram problem in `Part02` cannot be judged from individual SVGs alone; the boundaries among three representation formats also have to be considered at the same time:

- The `SVG` used for main diagrams in the main text
- The `ASCII / text block` used for local explanations inside notebooks / docs
- The `Mermaid` that has not yet formed a stable template

The current priority is not to keep adding diagrams, but to first separate the responsibilities of the three.

## Current Format Inventory

Based on the repository state as of 2026-08-17, diagram representation in `Part02` is roughly as follows:

- `SVG`
  - Already the main format for main diagrams in the `docs/02_PyTorch_Algorithms` main text
  - About `31` SVGs are currently actually referenced by the main text
  - This is the formal teaching-diagram format that should be kept going forward
- `ASCII / text block`
  - Mostly exists in source notebooks
  - Common uses are supplementing a local structure, a dimension flow, or a simplified flow
  - The current problem is not that “it must not exist”, but that it sometimes duplicates the main-explanation responsibility together with the formal SVG
- `Mermaid`
  - Currently it is basically not the actual main format in the `Part02` main text
  - So this round's priority is not “convert Mermaid in bulk”, but to first freeze Mermaid from continuing to enter the main-text narrative

In conclusion, the real mixed-format problem in `Part02` right now is closer to:

1. The formal main diagrams in the main text are already mostly SVG.
2. But some pages also keep a fairly long `ASCII / text block`, blurring the boundary between the “temporary structure block” and the “formal teaching diagram”.
3. `Mermaid` is not the main cleanup battleground right now; new additions should stop first, rather than investing in large-scale conversion first.

## Format Policy

`Part02` will be consolidated going forward under the following format policy:

### 1. SVG: Formal Main Diagrams in the Main Text

- As long as a diagram carries the core mechanism explanation of its section, it should enter the `SVG` system.
- Only `SVG` is allowed into main-narrative positions in the main text.
- Before entering the main text, it still has to pass the responsibility grading and readability review in this audit table.

### 2. ASCII / text block: Local Auxiliary Structure, Not a Main Diagram

- It may continue to exist in source notebooks / docs.
- Suitable for carrying:
  - Dimension flow
  - Very short two- or three-step local flows
  - The “minimum skeleton explanation” before a diagram
- Not suitable for carrying:
  - The section's only main diagram
  - Long passages of rule explanation
  - A complete mechanism diagram that duplicates the SVG

If an `ASCII / text block` already carries the responsibility that “without it the reader cannot understand the section's main mechanism”, it should be considered for absorption into a formal `SVG`, or conversely the duplicate SVG should be deleted.

### 3. Mermaid: Paused from Entering Part02 Main-Text Diagrams

- Before a stable template exists, `Mermaid` will no longer spread as a main-diagram format in the `Part02` main text.
- If it is to be re-enabled later, the preconditions are:
  - A clear responsibility boundary between it and `SVG`
  - A unified template
  - An assessment of stable rendering and maintenance cost

The more stable strategy at the current stage is: freeze new `Mermaid` additions and first sort out the existing `SVG + ASCII` relationship.

## Role Model

For now, a three-layer responsibility model is used to grade `Part02` images, so that diagram work does not repeat rework while changes are in progress.

### 1. Core Teaching Diagrams

This type of diagram has the highest priority and directly serves the single most core mechanism of a section.

What it should do:

- Explain the structural position
- Explain the data flow
- Explain component relationships

What it should not do:

- Replace long explanatory passages in the main text
- Cram the complete algorithm rules into the diagram
- Carry the three responsibilities of mechanism, case, and conclusion at the same time

### 2. Route Consolidation Diagrams / Project Diagrams

This type of diagram mainly serves route navigation, project closure, and benchmark consolidation.

What it should do:

- Explain how this page connects to the preceding and following pages
- Explain the comparison framework or delivery framework
- Help readers quickly locate “this page's role in the route”

What it should not do:

- Carry the main explanation of a single mechanism
- Turn a route diagram into a one-page mini-textbook

### 3. Structural Placeholder Diagrams / Transition Diagrams

This type of diagram has the lowest priority. Usually the page positioning, main-text depth, or final structure is not yet fully stable.

What it should do:

- Hold the structural position first
- Temporarily state the object or boundary this page discusses

What it should not do:

- Rush to polish the copy
- Rush to Chinese localization
- Invest redraw cost before the page's responsibility is settled

## Status Legend

| Status | Meaning |
|:---|:---|
| `ok` | Static structure is normal; ready for manual visual review |
| `dense` | Structure is usable, but information density is high; check readability first |
| `mismatch` | The diagram may not fully match the current page's responsibility |
| `reserved-style` | The diagram still clearly carries the tone of a reserved page / transition page; Chinese localization is not recommended first |

## Audit Table

| Asset name | Source page | Currently referenced | Type | Current status | Main issue | Recommended action | Priority | Notes |
|:---|:---|:---:|:---|:---|:---|:---|:---:|:---|
| `01_rmsnorm_diagram.svg` | `01_RMSNorm_Tutorial` | Y | Teaching diagram | `ok` | No obvious static issues | Enter manual visual review; terminology can be unified later | P0 | Text inside the diagram is in English |
| `02_swiglu_gate.svg` | `02_SwiGLU_Activation` | Y | Teaching diagram | `ok` | No obvious static issues | Enter manual visual review; terminology can be unified later | P0 | Text inside the diagram is in English |
| `03_rope_rotation.svg` | `03_RoPE_Tutorial` | Y | Teaching diagram | `ok` | No obvious static issues | Enter manual visual review; terminology can be unified later | P0 | Text inside the diagram is in English |
| `04_attention_heads.svg` | `04_Attention_MHA_GQA` | Y | Teaching diagram | `ok` | Quite a few text nodes, but still a main explanation diagram | Enter manual visual review; confirm terminology matches the main text | P0 | Text inside the diagram is in English |
| `05_llama_block.svg` | `05_LLaMA3_Block_Tutorial` | Y | Teaching diagram | `ok` | Uses dashed residual paths; manual confirmation of visual clarity needed | Enter manual visual review; can be a candidate for Chinese localization | P0 | Main structure diagram |
| `06_moe_router.svg` | `06_MoE_Router` | Y | Teaching diagram | `ok` | No obvious static issues | Enter manual visual review | P1 | Text inside the diagram is in English |
| `07_moe_balance.svg` | `07_MoE_Load_Balancing_Loss` | Y | Teaching diagram | `ok` | No obvious static issues | Enter manual visual review | P1 | Text inside the diagram is in English |
| `08_architecture_tricks.svg` | `08_Architecture_Tricks` | Y | Teaching diagram | `ok` | Text is slightly long; manual confirmation of wrapping and crowding needed | Enter manual visual review | P1 | Text inside the diagram is in English |
| `09_sft_alignment.svg` | `09_SFT_Training_Loop` | Y | Teaching diagram | `ok` | The token row is clear, but the lower half has too much rule explanation; the diagram is starting to take on main-text explanation responsibility | Keep the structure; reduce text first; Chinese localization can follow | P0 | Main teaching-chain diagram |
| `10_lora_adapter.svg` | `10_LoRA_Tutorial` | Y | Teaching diagram | `ok` | Structure is clear, but the bottom summary area is overfull and the bypass explanation text is too long | Keep the structure; trim the bottom summary; Chinese localization can follow | P0 | Main teaching-chain diagram |
| `11_wsd_curve.svg` | `11_LR_Schedulers_WSD_Cosine` | Y | Teaching diagram | `ok` | Too many long explanatory sentences | Enter manual visual review; assess whether to simplify the text | P0 | Text inside the diagram is in English |
| `12_gradient_accumulation.svg` | `12_Gradient_Accumulation` | Y | Teaching diagram | `ok` | Many dashed paths; manual confirmation of reading order needed | Enter manual visual review | P0 | Text inside the diagram is in English |
| `13_training_loop.svg` | `13_End_to_End_Fine_Tuning_Experiment` | Y | Teaching diagram | `dense` | More nodes and text; the closure narrative may be too dense | Do manual visual review first, then decide whether to split the diagram or reduce text | P0 | End-to-end closure diagram |
| `14_rlhf_memory_flow.svg` | `14_RLHF_PPO_Memory` | Y | Teaching diagram | `dense` | High information density; text inside the diagram is long | Do manual visual review first, then decide whether to split it into two diagrams | P0 | Main explanation diagram for alignment and memory |
| `17_autograd_attention_backward.svg` | `17_Autograd_Basics` | Y | Teaching diagram | `ok` | Many backward paths; manual confirmation of arrow and label clarity needed | Enter manual visual review | P0 | Text inside the diagram is in English |
| `19_checkpoint_offload.svg` | `19_Activation_Checkpointing_and_Activation_Offload` | Y | Teaching diagram | `ok` | Text is rather long; the checkpoint-versus-offload comparison needs manual confirmation | Enter manual visual review | P1 | Text inside the diagram is in English |
| `20_flashattention_tiling.svg` | `20_FlashAttention_Sim` | Y | Teaching diagram | `ok` | The main structural line is clear, but the two explanation cards have overly long text and read like a mini-lecture | Keep the structure; compress the explanation-card copy first; unify terminology later | P0 | Key inference-optimization diagram |
| `22_paged_attention_blocks.svg` | `22_vLLM_PagedAttention` | Y | Teaching diagram | `ok` | The logical-block versus physical-block comparison needs manual confirmation of readability | Enter manual visual review; unify terminology first | P0 | Key inference-optimization diagram |
| `23_speculative_decoding_flow.svg` | `23_Speculative_Decoding` | Y | Teaching diagram | `dense` | `Acceptance rule` and the bottom explanation area are overfull; too much algorithm detail is written into the diagram | Keep the main flow; reduce text first; move the acceptance rule back to the main text if necessary | P0 | Key inference-optimization diagram |
| `24_radix_attention_tree.svg` | `24_SGLang_RadixAttention` | Y | Teaching diagram | `dense` | The tree structure and explanatory sentences are numerous | Do manual visual review first, then decide whether to simplify the text | P0 | Key inference-optimization diagram |
| `25_quantization_pipeline.svg` | `25_Quantization_W8A16` | Y | Teaching diagram | `dense` | The main flow is clear, but the two explanation areas in the lower half make the diagram overfull | Keep the main flow; first cut the summary cards and reading-rule copy | P0 | Key quantization-route diagram |
| `26_qlora_flow.svg` | `26_QLoRA_and_4bit_Quantization` | Y | Teaching diagram | `dense` | Both the flow and the explanation are on the heavy side | Do manual visual review first; unify terminology later | P1 | Text inside the diagram is in English |
| `27_zero_sharding.svg` | `27_ZeRO_Optimizer_Sim` | Y | Teaching diagram | `ok` | Manual confirmation needed on whether the sharding comparison is intuitive | Enter manual visual review | P1 | Text inside the diagram is in English |
| `28_pipeline_bubble.svg` | `28_Pipeline_Parallelism_MicroBatch` | Y | Teaching diagram | `dense` | The bubble explanation is long; confirmation needed on whether the timing diagram is crowded | Do manual visual review first | P1 | Text inside the diagram is in English |
| `29_tensor_parallel_split.svg` | `29_Tensor_Parallelism_Sim` | Y | Teaching diagram | `ok` | Manual confirmation needed on whether the column-parallel/row-parallel comparison is clear enough | Enter manual visual review | P1 | Text inside the diagram is in English |
| `30_long_context_budget.svg` | `30_Long_Context_Fine_Tuning` | Y | Teaching diagram | `dense` | Reads more like a decision card than a single structure diagram; there is a lot of text | Decide after manual review whether to keep it as is | P1 | Style is not fully consistent with 01-29 above |
| `31_lora_variants_map.svg` | `31_LoRA_Variants_Theory` | Y | Comparison diagram | `dense` | Lots of text; style differs from the previous batch of SVGs | Decide after manual review whether a unified template is needed | P1 | Uses `Arial`, not a unified template |
| `32_sft_data_engineering_flow.svg` | `32_Data_Engineering_for_SFT` | Y | Flow diagram | `dense` | Explanatory sentences are too long; there is room to compress the copy | Do manual visual review first, then decide whether to simplify | P1 | Uses `Arial`, not a unified template |
| `38_pd_disaggregation.svg` | `38_Prefill_Decode_Disaggregation` | Y | Structure diagram | `reserved-style` | The main text is already a formal teaching page, but the diagram still says “reserved page keeps space for”; the responsibility is clearly misplaced | Rewrite the diagram copy first; keep the three-part structure, do not localize into Chinese first | P2 | Remove the “reserved / future page” tone first |
| `43_unified_memory_map.svg` | `43_Unified_Memory_Management` | Y | Structure diagram | `reserved-style` | The main text discusses the unified ledger, but the diagram is still a reserved-page explanation card, and the text is too long | Rewrite the diagram copy first; keep the tier structure and remove the reserved-page tone | P2 | Translating the old copy first is not recommended |
| `44_auto_tuning_loop.svg` | `44_Auto_Tuning_Framework` | Y | Flow diagram | `reserved-style` | The main text has already become a teaching-framework page, but the diagram still explains “future page must prevent” | Rewrite the diagram copy first; keep the Goal/Search/Measure/Decide skeleton | P2 | Change the responsibility first, then decide on Chinese localization |

## Role Groups

### A. Core Teaching Diagrams

- `01_rmsnorm_diagram.svg`
- `02_swiglu_gate.svg`
- `03_rope_rotation.svg`
- `04_attention_heads.svg`
- `05_llama_block.svg`
- `06_moe_router.svg`
- `07_moe_balance.svg`
- `08_architecture_tricks.svg`
- `09_sft_alignment.svg`
- `10_lora_adapter.svg`
- `11_wsd_curve.svg`
- `12_gradient_accumulation.svg`
- `13_training_loop.svg`
- `14_rlhf_memory_flow.svg`
- `17_autograd_attention_backward.svg`
- `19_checkpoint_offload.svg`
- `20_flashattention_tiling.svg`
- `22_paged_attention_blocks.svg`
- `23_speculative_decoding_flow.svg`
- `24_radix_attention_tree.svg`
- `25_quantization_pipeline.svg`
- `26_qlora_flow.svg`
- `27_zero_sharding.svg`
- `28_pipeline_bubble.svg`
- `29_tensor_parallel_split.svg`

Unified principles for this group:

- A diagram should preferably tell only one main mechanism line
- Explanatory sentences that can be removed should go back into the main text as much as possible
- Do “text reduction” first, then decide whether to localize into Chinese

### B. Route Consolidation Diagrams / Project Diagrams

- `30_long_context_budget.svg`
- `31_lora_variants_map.svg`
- `32_sft_data_engineering_flow.svg`

Unified principles for this group:

- The diagram mainly carries route positioning, the comparison framework, or delivery consolidation
- It is not required to explain the underlying mechanism as fully as a core teaching diagram
- If the text keeps growing, it should preferentially be split back into the main text or a table

### C. Structural Placeholder Diagrams / Transition Diagrams

- `38_pd_disaggregation.svg`
- `43_unified_memory_map.svg`
- `44_auto_tuning_loop.svg`

Unified principles for this group:

- First resolve the “misalignment between page responsibility and diagram responsibility”
- Do not make Chinese localization the first task
- First decide whether this page is a formal teaching page, a weak teaching page, or a transition page

## Current Decision

Starting “Chinese localization of all SVGs” directly is not recommended right now. A more stable order is:

1. First clarify the responsibility boundaries of `SVG / ASCII / Mermaid`
2. First do manual visual review of the formal `SVG` main diagrams at `P0 / P1`
3. First confirm whether the page positioning of `38 / 43 / 44` is stable
4. Then pick the key teaching diagrams from `P0` that will genuinely be kept long term and unify their terminology or localize them

Newly added conclusions:

- What `Part02` handles first right now is not “translate the text inside diagrams into Chinese first”, but “stop mixing main-diagram formats”
- `Mermaid` should not be the expansion direction for the next round of main-text diagrams
- `ASCII / text block` may be kept, but should be demoted back to auxiliary explanation and no longer compete with the formal main diagram
- Diagrams like `38` should not be pushed forward first as key main-text diagrams
- Before the responsibilities of the full image set are clarified, the payoff of locally polishing a single transition diagram is low
- The next step should proceed by responsibility batches, rather than making scattered edits in file order

## P0 First Batch Notes

The first batch of high-value diagrams has been reviewed first: `01 / 05 / 09 / 10 / 20 / 22 / 23 / 24 / 25`.

Current conclusions:

- `01 / 05`
  - Can be kept directly
  - The main issue is that the title, subtitle, or summary sentence is too long; no redraw is needed
- `09 / 10`
  - High teaching value
  - “keep the structure, compress the text” is currently more suitable than redrawing first
- `20 / 22`
  - The diagram's main structure is clear
  - The explanation-card copy is clearly excessive; reducing text first is recommended
- `23 / 24 / 25`
  - Belongs to the batch most prone to over-dense information right now
  - The preferred direction should be “the diagram keeps only the main structural line, and algorithm details go back to the main text”

Currently recommended diagram remediation strategy:

1. The diagram keeps the main structural line and is no longer made to carry long passages of main-text explanation.
2. Produce a “text-reduced” version of `09 / 10 / 20 / 23 / 25` first, then decide whether to localize into Chinese.
3. If Chinese localization is really needed, it should also be done after text reduction, not by directly translating long English explanations into Chinese sentence by sentence.

Status update (2026-08-17):

- `01_rmsnorm_diagram.svg`
  - One round of text reduction completed
  - Currently keeps the “short ASCII skeleton + formal SVG” structure
- `02_swiglu_gate.svg`
  - One round of text reduction completed
  - Currently keeps the “short ASCII skeleton + formal SVG” structure
- `09_sft_alignment.svg`
  - One round of text reduction completed
  - The bottom teaching checklist has been consolidated into one short closure
- `10_lora_adapter.svg`
  - One round of text reduction completed
  - The bottom summary area has been consolidated into one short closure
- `20_flashattention_tiling.svg`
  - One round of text reduction completed
  - The main structure is still kept; the explanation cards have been compressed
- `22_paged_attention_blocks.svg`
  - One round of text reduction completed
  - Still keeps the “logical sequence -> block table -> physical block pool” main structure
- `23_speculative_decoding_flow.svg`
  - One round of text reduction completed
  - The acceptance rule and teaching checklist have been consolidated from long explanation cards into a short closure
- `24_radix_attention_tree.svg`
  - One round of text reduction completed
  - The right-side and bottom explanations have been compressed; the main tree structure is kept
- `25_quantization_pipeline.svg`
  - One round of text reduction completed
  - The main mechanism line is kept; the teaching explanation cards have been compressed

## ASCII / Text Block First Batch

This round does not treat `ASCII / text block` as something that “must all be deleted”; instead it first checks whether it competes with the `SVG` for the main-explanation responsibility.

First batch to review: `01 / 02 / 20`.

### 01_RMSNorm_Tutorial

There are currently two `ASCII / text block` passages:

1. `x [B, T, D] -> RMS over D -> output [B, T, D]`
2. `x -> RMSNorm -> Attention / MLP -> residual add`

Current assessment:

- Both passages are fairly short.
- The first mainly supplements the dimensional intuition of “normalizing along the hidden dimension”.
- The second mainly supplements the minimum skeleton of “where RMSNorm sits in the block”.
- They do not independently carry the complete main explanation; the `SVG` is still carrying the main-text diagram responsibility.

Handling conclusion:

- Keep.
- Do not keep expanding them into longer ASCII flow diagrams.
- Later, if the `SVG` can already fully cover both layers of information — “position + dimension” — then consider deleting the more redundant of the two skeletons.

### 02_SwiGLU_Activation

There is currently one `ASCII / text block` passage:

1. `gate_proj / up_proj / multiply / down_proj`

Current assessment:

- This passage is a pre-diagram skeleton; its role is to first make the three-way branch relationship clear.
- It duplicates the `SVG`, but the amount of duplication is manageable.
- This kind of duplication is currently “use a minimum skeleton first to lower the barrier to reading the diagram” and does not count as a responsibility conflict.

Handling conclusion:

- Keep.
- Do not keep adding a second passage or more complex ASCII structure blocks.
- If `02_swiglu_gate.svg` later gets another round of trimming and can state the main path more plainly, reassess whether to absorb this passage.

### 20_FlashAttention_Sim

Current assessment:

- The main text of this page has no additional `ASCII / text block` main structure diagram.
- The current format problem is not an `ASCII vs SVG` conflict but the overly long explanation-card copy in `20_flashattention_tiling.svg` itself.
- Therefore this page should not be included in the priority batch for “delete ASCII first”.

Handling conclusion:

- No ASCII cleanup is needed.
- Continue handling it in the direction of “keep the structure, compress the SVG copy”.

### Batch Conclusion

For the `01 / 02 / 20` batch, the most stable line right now is:

- `01 / 02`
  - `ASCII / text block` may still be kept
  - But only as a pre-diagram skeleton, with no further expansion
- `20`
  - Currently not a page with mixed-format conflict
  - The main problem is still `SVG` information density

Therefore the next batch that genuinely deserves priority checking is not to keep watching `01 / 02 / 20`, but rather:

1. `23_Speculative_Decoding`
2. `24_SGLang_RadixAttention`
3. `25_Quantization_W8A16`

These three pages are more likely to have the problem that “too many rules are stuffed into the diagram, and the main text and the diagram have tangled responsibilities”.

Status update (2026-08-17):

- `01 / 02`
  - Conclusion unchanged: keep ASCII as a pre-diagram skeleton for now
  - Not yet in the “delete ASCII” stage
- `20`
  - Conclusion unchanged: the main problem is SVG copy density, not format conflict
  - One round of SVG text reduction completed

## Dense SVG Second Batch

The second batch turns to: `23 / 24 / 25`.

The core judgment for this batch differs from `01 / 02 / 20`:

- The main problem is not mixing `ASCII / text block` with `SVG`.
- The main problem is that the `SVG` itself has started to carry too much main-text explanation.
- So the focus of action is not “delete ASCII” but “take rules, boundaries, and long explanations back into the main text”.

### 23_Speculative_Decoding

Current assessment:

- There is no additional `ASCII / text block` main-structure-diagram conflict in the main text.
- The page already gives the acceptance-probability formula and the explanation of “why it is lossless” in the main text first.
- If `23_speculative_decoding_flow.svg` continues to carry the `acceptance rule`, rejection-branch details, and a long explanation area, it will form a duplicate explanation with the main text.

Handling conclusion:

- This page does not need priority ASCII cleanup.
- The `SVG` should keep only:
  - Draft model producing candidates
  - Target model verification
  - The main control-flow line after accepted / rejected
- The acceptance-probability formula, the losslessness explanation, and how to fall back after rejection should preferably stay in the main text and no longer be piled into the diagram.

### 24_SGLang_RadixAttention

Current assessment:

- The main text has already explained first:
  - The mechanism comparison between vLLM and SGLang
  - The longest-prefix-match formula
  - Why it suits multi-turn dialogue
- Therefore `24_radix_attention_tree.svg` should not carry the complete concept explanation again.
- The problem most likely to appear on this page is: the tree structure, path explanations, and several paragraphs of explanation all enter the diagram at once, so the reader reads it once in the diagram and then again in the main text.

Handling conclusion:

- This page is also not an ASCII conflict page.
- The `SVG` should mainly carry:
  - Shared-prefix path
  - Hit node
  - Miss new branch
- The `Longest Prefix Match` formula, the boundary comparison with PagedAttention, and the judgment of applicable scenarios should preferably go in the main text.

### 25_Quantization_W8A16

Current assessment:

- The main text has already explained in Step 1-3:
  - Why Weight-only Quantization is done first
  - The component responsibilities of `absmax_quantize` and `W8A16Linear`
  - The `absmax / scale / quantize / dequantize` mathematical formulas
- If `25_quantization_pipeline.svg` continues to hold long reading rule passages, boundary explanations, and formula conventions, it will clearly replace the main text.

Handling conclusion:

- This page likewise is not a target for priority ASCII cleanup.
- The `SVG` should mainly carry:
  - Float weight
  - Absmax / scale
  - Int8 storage
  - Dequantize -> linear forward
- The distinction between PTQ / QAT, why W8A16 is chosen, and the convention explanation for `127 vs 128` should preferably stay in the main text.

### Batch Conclusion

The unified conclusion for the `23 / 24 / 25` batch is:

- The main axis of the problem is not “mixed formats” but “the formal SVG becoming too much like main text”.
- Deleting the short structure blocks in the main text is not recommended as a priority right now.
- A more appropriate action is:
  1. The diagram keeps only the main structural line
  2. Formulas and rule explanations go back to the main text
  3. Boundary judgments and applicability conditions are no longer stuffed into the explanation cards at the bottom of the diagram

Suggested follow-up editing priority for this batch:

1. `23_speculative_decoding_flow.svg`
2. `25_quantization_pipeline.svg`
3. `24_radix_attention_tree.svg`

Reasons:

- `23 / 25` are more like the typical case of “too many rules written into the diagram”
- `24`'s problem is more that the tree structure and explanatory sentences are both on the heavy side, but the main-text boundary is already relatively clear

Status update (2026-08-17):

- `23`
  - One round of text reduction completed
  - The diagram currently keeps only the main control flow; rule explanations have clearly gone back to the main-text side
- `24`
  - One round of text reduction completed
  - The diagram currently mainly carries the “shared prefix -> hit -> new branch” main structural line
- `25`
  - One round of text reduction completed
  - The diagram currently mainly carries the “quantized storage -> dequantization -> linear forward” main line

## Reduced SVG Follow-up

Building on the first two batches, `09 / 10 / 13 / 14 / 20 / 22 / 23 / 24 / 25` have entered the state of “a text-reduced version first”.

### 13_End_to_End_Fine_Tuning_Experiment

Current assessment:

- The main structure of `13_training_loop.svg` still holds.
- The main problem is not that the flow is wrong, but that the “proof items” at the bottom have become half a page of lecture notes.
- The main text already provides the minimum report template, criteria, and chain explanation, so the diagram does not need to carry these explanations again.

Handling conclusion:

- One round of text reduction completed.
- Keep the main closure and three side chains:
  - Evaluation path
  - Report path
  - Control path
- The bottom explanation has been compressed into a one-sentence closure.

### 14_RLHF_PPO_Memory

Current assessment:

- The main flow of `14_rlhf_memory_flow.svg` and the structural value of “multiple objects coexisting” are still very high.
- The main problem is that two whole explanation cards tell the main text over again.
- Splitting into two diagrams is not needed yet; reducing text first is effective enough.

Handling conclusion:

- One round of text reduction completed.
- Keep the `prompt -> actor -> reward -> critic -> advantage -> PPO update` main chain.
- The two explanation cards have been compressed into:
  - A short explanation of the memory ledger
  - A one-sentence comparison with SFT

### Follow-up Conclusion

As of 2026-08-17, the batch of high-value teaching diagrams handled so far can be divided into two types:

1. Text-reduced and structurally stable:
   - `09 / 10 / 20 / 22 / 23 / 24 / 25 / 13 / 14`
2. Reviewed but still worth watching later:
   - `01 / 02`
   - The conclusion so far is still to keep the short ASCII skeleton and not rush further changes

This means the next step should not go back to repeatedly fixing the same batch, but should turn to one of two kinds of follow-up work:

- Fill in lightweight reviews of the remaining `P0 / P1` teaching diagrams
- Or start screening the list of “which diagrams are worth long-term Chinese localization”

## Next Suggested Steps

1. First take inventory of `ASCII / text block`:
   - Which are merely short auxiliary skeletons
   - Which already duplicate the SVG
   - Which actually substitute for the main-diagram responsibility
2. Review `A. Core Teaching Diagrams` one by one via screenshots or page previews:
   - Whether text overflows
   - Whether boxes and arrows are crowded
   - Whether long sentences affect the reading order
3. For `B. Route Consolidation Diagrams / Project Diagrams`, first judge:
   - Whether this diagram serves only route positioning
   - Whether too much mechanism explanation has been stuffed in
   - Whether it should be split back into the main text / a table
4. For `38 / 43 / 44`, first judge page responsibility:
   - Whether to keep them as formal main text
   - Whether they need redrawing into more teaching-oriented diagrams
   - Whether they should be downgraded to transition diagrams / appendix diagrams
5. After page positioning stabilizes, draw up the Chinese-localization list, rather than applying a one-size-fits-all rule.

## Reserved-Style Follow-up

The current conclusion for the `38 / 43 / 44` group is already clear:

- The main text itself is no longer a reserved page but a formal teaching page.
- But the diagram assets still continue the old tone of “reserved page keeps space for / future page should...”.
- So the first priority for this group of diagrams is not translation but **changing the responsibility**.

Currently recommended actions:

1. `38_pd_disaggregation.svg`
   - Keep the `Prefill Service -> Handoff -> Decode Service` three-part skeleton
   - Delete all “reserved / future page” tone
   - Change it to genuinely answer “why split the pool, what the cost is, and when splitting is worthwhile”
2. `43_unified_memory_map.svg`
   - Keep the `GPU Tier / Host Tier / Policy` structure
   - Delete “this reserved page should eventually explain”
   - Change it to genuinely answer “which objects stay resident, which can migrate, and how migration cost enters the budget”
3. `44_auto_tuning_loop.svg`
   - Keep the `Goal / Search / Measure / Decide` skeleton
   - Delete “future page must prevent”
   - Change it to genuinely answer “screen by constraints first, score uniformly, then output the recommended configuration”
