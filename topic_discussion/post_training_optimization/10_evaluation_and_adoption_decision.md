# 10 · Independent Evaluation, Capability Regression, and Adoption Decisions

Preference losses and rewards reflect how the model performs on the training objective, whereas independent evaluation compares answers on tasks that did not take part in the training of that candidate, using a fixed scoring method. It has to check target-task improvement, capability regression, and running cost at the same time; capability regression here means that the performance of original tasks degrades.

## When the Total Score Rises, Which Errors May Be Averaged Away

Suppose an illustrative evaluation set contains 100 tasks, 20 of which require tool calls. The baseline answers 15 of the tool tasks correctly and 60 of the other tasks, for a total of 75; the candidate answers 10 and 70 correctly, for a total of 80. The overall success rate rises from 75% to 80%, yet the tool tasks drop from 75% to 50%.

Such averages need to be broken down further by task, length, language, or safety category, and the failures checked group by group; these subsets are the failure slices mentioned later. Safety and refusals also have to be observed together: more refusals may reduce unsafe answers, and may also wrongly refuse normal tasks. Latency, VRAM, and the failure rate describe another part of the cost of the model in actual operation.

![How post-training evaluation conflicts enter the decision](../../docs/public/topic_discussion/post_training_optimization/post_training_decision_conflicts.svg)

## The Same Tasks, Decoding, and Scoring Method

The baseline is a fixed comparison starting point, and the candidate is the model or adapter to be judged. Both should answer the same frozen set of tasks, that is, fixed problems and their versions, and adopt the same decoding and scoring settings. If one side samples more times while the other generates only once, or if the scoring rules change midway, the difference in success rate is mixed with differences in evaluation method. Repeated runs can also show whether the difference is stable; a single score increase cannot automatically rule out sampling fluctuation.

Development data is used to adjust training and parameters, the validation set is used for screening in a pre-agreed way, and the final holdout set is used after the candidate is frozen. If training, online feedback, and repeated tuning keep touching the final test questions, the holdout set gradually loses its independence. Provenance, deduplication, and decontamination therefore have to cover newly added feedback, not just the initial training data.

Model judges use another model to score according to agreed criteria, while rule verifiers check encoded answer conditions, tests, or environment results. When they disagree with manual spot checks, go back to the specific answers: did the scoring understand a different requirement, or did the rules miss an answer error? The judge model, the scoring prompt, and the display order of answers should also be fixed, so that where the disagreement comes from can be explained.

<a id="能力提升与学生压缩使用不同参照"></a>

## Capability Gains and Student Compression Use Different References

A capability-improvement experiment requires a preset gain to be reached. Student distillation supervises the student with the teacher's answers or probability distributions; when used for compression, it may allow some quality loss in exchange for a smaller artifact or lower deployment cost. The quality tolerance and the minimum resource gain need to be decided before the results are seen, and cost is measured for the target device, backend, and batch size.

When comparing different distillation methods, the student starts from the same parameter starting point, and the data or trajectory source, the teacher feedback, and the training dose are controlled separately. The task-quality gap of the student relative to the teacher measures capability retention, the comparison with the student before training measures the training gain; the change brought by the extra training amount also needs to be separated out.

| Training goal | Main comparison object | Change to explain |
|:---|:---|:---|
| SFT task adaptation | The model before the update and the model after supervised training | Target-task improvement and retention of existing capabilities |
| Preference or online reward optimization | The common starting point and each training candidate | Whether the training feedback turns into real task gains |
| Independent student distillation | The student before joint training and the distilled student; additionally compared with the frozen teacher | The student's training gain, the quality gap relative to the teacher, and the deployment cost |

## Deciding to Keep, Adjust, or Reject from the Evaluation Results

When re-measuring an existing model, first judge whether it meets the task, capability-retention, safety, and resource requirements; if the goal is already met, the existing plan can be kept. When comparing newly trained candidates, then check the preset gains and hard constraints according to the table below. The conclusion applies to the tested tasks and running conditions; inference reloading, failure recovery, or cross-backend uses still need corresponding verification.

| Decision | Condition for it to hold | Follow-up handling |
|:---|:---|:---|
| Keep (accept) | Reaches the preset capability gain, or reaches the compression gain within the quality tolerance; safety, capability retention, and resource requirements pass | Save the candidate identity, the applicable scope, and an available rollback point |
| Adjust (tune) | There is a fixable problem, or evaluation evidence that could be completed is missing, so adoption is not yet possible | Adjust the data, reward, or configuration around the specific failure group, complete the missing checks, and then re-measure under the same protocol |
| Reject (reject) | The comparison is invalid, a quality requirement that must be met is not reached, or a safety or resource hard constraint is triggered | Keep the original baseline and record the reason for rejection |

For specific experiment entries, registered results, and artifacts, see the [experiment asset table](./experiment_assets.md), and for computation conventions, the [formula reference](./formula_reference.md). Whether training actually completes parameter updates can be checked against the [correctness note in the backpropagation topic](../backpropagation_training_mechanism/06_correctness_and_performance_evidence.md).
