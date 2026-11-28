# 01 · SFT Data, Supervision Positions, and Long-Sample Handling

Supervised fine-tuning (SFT) uses demonstration responses to train the model to generate the expected content under a given input. An instruction—response sample can be fed into the model in full, yet the training loss is computed only on the response part: the prompt stays as context, and whether the model is required to predict the prompt is decided by the supervision objective. The template, the labels, and truncation together determine what this sample actually teaches the model.

## From a Dialogue to Prediction Positions

Take “Question: What is 1+1? Answer: 2” as an example. The dialogue template first marks the user and assistant roles, and the tokenizer then converts the whole dialogue into the tokens the model uses. The labels record the target token to be predicted at each position. Let $[p_1,p_2,a_1,a_2,\mathrm{EOS},\mathrm{PAD}]$ denote a simplified sequence: $p_1,p_2$ denote the prompt part, $a_1,a_2$ denote the response, EOS is the end-of-response marker, and PAD is batch padding. These symbols only describe positional relations and do not correspond to actual tokenization results.

In autoregressive training, each position predicts the next token. Therefore, the first response token is predicted by the output at the last prompt position, and the second response token is predicted by the output at the first response position. With the “response-only supervision, including the end marker” scheme, this sample provides three target positions.

The attention mask controls which positions may be attended to, and the label mask decides which predictions enter the loss. Ignoring the prompt in the loss does not mean masking the prompt; otherwise the response loses the question context. The labels and the outputs must also be aligned by “predict the next token”; shifting by one position trains a different target.

| Sequence part | Whether it serves as available context | Whether it is a prediction target in this example |
|:---|:---|:---|
| Prompt tokens and role markers | Yes, they provide context in causal order | No |
| The two response tokens | Yes, tokens already produced are available to later positions | Yes |
| The end-of-response marker | Yes, handled according to the template | Yes |
| Padding added for batching | Excluded by the padding and attention rules | No |

![SFT input positions, next-token targets, and loss-selection alignment](../../docs/public/topic_discussion/post_training_optimization/sft_prediction_and_label_alignment.svg)

## The Loss Denominator and the Supervision Amount After Truncation

The model gives a probability for the next token, and the negative log probability of the target token measures the loss of this prediction: the lower the target probability, the larger the loss. The average loss under response-only supervision is the sum of the losses at valid response positions divided by the number of valid targets. In this example the denominator is 3, not the length of the whole input. If truncation removes most of the response, the prompt may still be long, but few targets remain available for training; when the response is cut off completely, the sample has no valid supervision.

Long-sample handling must therefore look at both the input length and how much of the response is retained. Packing two short samples into one window can reduce padding, but samples that were originally independent still need the corresponding attention boundaries; the target labels must also keep their respective response spans. Extending the window, truncation, and packing change different parts, so “the window is full” alone cannot measure training-data utilization.

## Duplicates, Wrong Answers, and the Data Mixture

If the same question enters both the training set and the evaluation set after its template is changed, the model may score high from memorization. The fingerprint here is a content identifier computed after processing the text with fixed rules: computed only on the task input, it can check for overlap on the same task with identical normalized content; computed on the full sample, it is used to check whether an entire record is duplicated. Rewrites or near-duplicates still require similarity checks or manual review. Only by keeping the source and the version can you trace whether a duplicate came from collection, conversion, or synthesis.

Duplicate samples also change the training weights: when one kind of easy question appears more often, that kind receives more updates even if the sampling procedure weights every record equally. Adding difficult or domain samples may improve coverage, but wrong answers are also learned as supervision. Synthetic data likewise needs its answers, task completability, and diversity checked, and must be isolated from the evaluation data; deduplication cannot replace answer validation.

![Samples form valid supervision positions after passing the quality and isolation checks](../../docs/public/topic_discussion/post_training_optimization/sft_data_supervision_pipeline.svg)

## From Sample Checks to Training

Sample sources and isolation are covered in [Part 02 · 32 Data and Leakage Audit](../../02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb), and supervision positions and loss in [Part 02 · 13 SFT Training Loop](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb); truncation and packing can be compared with [Part 02 · 30 Long-Context Fine-Tuning](../../02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning.ipynb). When demonstrations need to be supplemented, use [Part 02 · PT-SYNTHETIC-DATA Synthetic Instruction Generation and Verifier Admission](../../02_PyTorch_Algorithms/PT-SYNTHETIC-DATA_Instruction_Generation_and_Verifier_Admission.ipynb). After valid supervision is determined, continue by choosing the [parameter update scope](./02_lora_peft_design.md); the two meet in training control.
