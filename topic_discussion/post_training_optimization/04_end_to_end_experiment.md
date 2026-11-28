# 04 · SFT Baseline, Upgrade Conditions, and Training Delivery

A model that still answers correctly in memory when training ends may behave differently after it is saved and reloaded, because of a template change or a base-model mismatch; when training continues, a missing optimizer state can likewise change subsequent updates. Completing one round of SFT requires confirming task performance, inference loading, and training resumption separately.

## The Difference Between Saving a Model for Inference and Resuming Training

For inference, the model needs its weights, tokenizer, special tokens, template, and generation settings restored; an adapter also depends on the matching base model. After reloading, comparing outputs on the same set of inputs, with fixed decoding settings and random conditions, reveals differences caused by parameters that were not loaded or by a template change.

Resuming training additionally requires saving a checkpoint, that is, the parameters and resumption state corresponding to a given point in training progress. Taking an Adam-family optimizer as an example, the first and second moments record the moving statistics of historical gradients and their squares; if these statistics are re-initialized, the next update may still differ even when the same weights are read in. The data cursor records sample-reading progress, and the random state records the current position of the random number generator; together they affect what is read next and which random results are used. Keeping only the original random seed cannot substitute for the mid-run state.

| Usage | Main content to restore | Behavior to compare |
|:---|:---|:---|
| Reloading for inference | Model or adapter, matching base model, tokenizer, template, and generation settings | Generation behavior under the same inputs |
| Resuming training from a checkpoint | The parameters needed for training above, plus the optimizer, scheduler, successful update steps, data progress, and random state | Whether subsequent batches and updates match the resumption plan |

![SFT moving from fixed inputs, effective updates, and independent verification into resumption artifacts and inference delivery](../../docs/public/topic_discussion/post_training_optimization/sft_artifact_delivery.svg)

<a id="sft-upgrade-conditions"></a>

## When SFT Is Complete and When to Upgrade

SFT learns the task interface, output format, instruction following, and answer content from demonstrations. If the same kind of error can still be improved by better demonstrations and coverage, continuing SFT is often more direct than immediately adding a reward system. If an existing instruction model already meets these requirements, it can be re-measured first, and then a decision can be made to adopt it directly or use it as the starting point for preference or reward optimization.

Another kind of problem is “being able to generate reasonable answers, yet not stably choosing the more suitable behavior”. Preferred and non-preferred responses under the same prompt can be used for offline preference training; when the current policy needs to try new solutions and the results can be scored, an online update can be considered. Whether the feedback can distinguish between responses, and whether the score agrees with the real task, determines whether such an upgrade has a learnable direction.

| Main remaining problem | Comparable next step | Basis for the choice |
|:---|:---|:---|
| The target task and capability retention already meet the requirements | Move to independent evaluation and the adoption decision | Confirm the preset quality, safety, and resource conditions; there is no need to keep training in order to upgrade |
| Format or basic task behavior is unstable | Add demonstrations and continue SFT | Observe whether independent tasks improve with the demonstrations |
| Reviewable response pairs already exist | Offline preference optimization such as DPO | The ranking under the same prompt can express the target preference |
| A single response has reliable positive and negative labels | Binary-feedback methods such as KTO | The label meaning is clear and there is no need to force pairing |
| New behavior of the current policy needs to be explored | Online methods such as PPO, GRPO, and RLOO | The reward can distinguish task performance and, together with the chosen method, construct advantages |
| Rule rewards tie on many samples or diverge from the success rate | Adjust sampling, the verifier, or task difficulty | First restore the discriminative power of the feedback and the task meaning |
| External facts or domain knowledge are missing | Compare retrieval-augmented generation (RAG), data supplementation, or continual pretraining | Separate problems that retrieval can solve from gaps in parametric knowledge |

## Which Later Comparisons the Baseline Serves

A reloadable, evaluable SFT model provides a common starting point for later methods. Freezing it also yields a source of the reference policy: the policy here is the probability distribution with which the model generates the next token under a given context, and the reference policy stays fixed within the current round of training, to measure how far the updated model has deviated. Only when later candidates are compared with the common starting point on the same tasks can we separate the capabilities that actually changed after adding preference, reward, or exploration.

For stage selection, see [Part 02 · 33 Fine-Tuning Admission](../../02_PyTorch_Algorithms/33_Fine_Tuning_Readiness.ipynb), and for effective updates, see [Part 02 · 15 End-to-End Fine-Tuning](../../02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.ipynb). When further training is needed, go to [Offline Preference](./05_dpo_and_preference_optimization.md) or [Online Reward Update](./06_rlhf_and_ppo_system_cost.md) respectively; both the baseline and the training candidates use [Independent Evaluation](./10_evaluation_and_adoption_decision.md) to judge task gains and adoption conditions.
