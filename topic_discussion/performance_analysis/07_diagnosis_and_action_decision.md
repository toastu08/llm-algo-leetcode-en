# 07 From Attribution to Action

At the end of an investigation, write down the stage where the problem occurs, the causes that are currently supported, the phenomena that remain unexplained, and the next action. A first diagnosis can go directly to candidate selection; when a change already exists, use the comparison results to decide whether to expand the re-measurement or roll back.

## Choosing the Next Step from the Existing Records

First select an action according to the table below. The parentheses preserve the status values used in the result records; expanding the re-measurement means that more pre-declared workload conditions need to be checked, not that the candidate has been finally adopted.

| Next action | When to choose it | Concrete operation and record |
|:---|:---|:---|
| Continue re-measurement (`inspect`) | The input or timing conditions are incomplete, or there is an unexplained conflict between records | Specify the missing fields, the collection method, and the cause to be verified |
| Select an optimization candidate (`optimize`) | The timeline, residency, or resource comparison already supports one main constraint | Propose the object to change, the amount expected to be reduced, and the cost that may be added |
| Expand the scope of re-measurement (`validate`) | The target gain already exists under the current workload and quality passes, and the applicable range still needs to be checked | Re-collect the matching baseline and candidate for pre-declared lengths, batch sizes, or concurrency |
| Roll back an existing change (`revert`) | The existing change triggers a stop condition, or a clear regression or quality failure appears | Restore the specified baseline or the plan that already passed, and save the trigger condition and the failure record |

![From evidence to action decisions](../../docs/public/topic_discussion/performance_analysis/action_decision_board.svg)

## What a Diagnosis Must at Least Retain

Connect the phenomenon, the raw records, the cause, and the action in the same diagnosis. An unverified explanation notes the next comparison; a verified explanation is accompanied by the corresponding record and the conditions under which it applies.

| Field group | Must be retained | Role handed to performance optimization |
|:---|:---|:---|
| Measurement object and conditions | Phenomenon, stage, target metric, workload, and environment | Keep the candidate re-measurement conditions unchanged |
| Raw records | Baseline samples, execution trace, object residency, profile, and result paths | Allow the records behind the current judgment to be re-checked |
| Cause and open questions | Time or residency records, main constraint, discriminating comparison, counterexamples, and unexplained phenomena | State which object should change, and what result would overturn the current explanation |
| Guardrail conditions | Correctness, quality, failure rate, capacity, SLO, and regression threshold | Prevent local gains from hiding degradation |
| Next action | Re-measurement, candidate selection, expanded re-measurement, or rollback, and the corresponding status value | Specify the operation, the entry conditions, and the stop conditions |

## Delivering the Diagnostic Record

After completing the above records, go to the [performance optimization topic](../performance_optimization/intro.md) to turn the main constraint into candidates and run paired re-measurement. Single-item and combined re-measurement check the end-to-end metrics, the guardrail conditions, and the rollback plan at the same time; for multi-GPU attribution, go to the [communication and parallelism topic](../communication_parallelism/intro.md) to complete the real topology and the records for each process.
