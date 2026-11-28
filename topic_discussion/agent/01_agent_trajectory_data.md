# 01 Agent Trajectory Data and Validation

## Learning Questions

Agent data is not a single `prompt → response` sample, but a replayable "goal → multi-step actions → tool feedback → terminal result". Trajectories used for training or evaluation must preserve both the basis for each action and the environment feedback; otherwise the model only imitates surface text and cannot learn when to call a tool, when to correct itself, or when to stop.

## How a Task Blueprint Becomes a Usable Trajectory

| Stage | What it produces | Minimum fields | Quality problem |
|:---|:---|:---|:---|
| Task blueprint | executable goal and constraints | task_id, goal, initial_state, success_rule | the goal is vague or unachievable |
| Candidate trajectory | multiple model action paths | step, thought/plan, tool_call, tool_args | keeping only successful samples distorts the distribution |
| Environment feedback | real or controlled tool returns | observation, latency, status, side_effect | simulated feedback is inconsistent with the real tool |
| Validation and labeling | trainable or evaluable trajectories | verifier, outcome, error_type, quality_label | a successful outcome masks dangerous or inefficient paths |

![Task blueprint, candidate trajectories, and validation data](../../docs/public/topic_discussion/agent/agent_trajectory_data.svg)

## Why Behavior and Outcome Must Be Saved Together

| Field group | At minimum includes | Purpose |
|:---|:---|:---|
| Traceable input | task, data source, tool version, environment version | replay the same task |
| Actions per step | step, tool called, arguments, model output, and time | identify invalid loops, wrong calls, and long trajectories |
| Environment evidence | observation, exit code, file/state changes, timeout | decide whether an action actually took effect |
| Quality label | success, partial success, failure, violation, human/rule validation | distinguish "answered correctly" from "completed the task" |
| Splits and versions | train/eval, data version, decontamination rules | prevent the same trajectory from leaking into evaluation |

## How Trajectories Enter the Data and Training Pipeline

[Data Engineering](../data_engineering/intro.md) is responsible for sources, deduplication, versions, quality, and lineage; this page adds the agent-specific task state, tool feedback, and trajectory validation. [Post-Training Optimization](../post_training_optimization/intro.md) is responsible for turning qualified trajectories into SFT, preference, or RL training signals. The two share evaluation isolation and data versions, but model-generated text must not replace environment validation.

## Which Trajectories Can Enter Training or Evaluation

After completing this page, you should have a trajectory data schema and validation rules: they must cover at least success, tool errors, timeouts, repeated calls, and unrecoverable failures. The next page connects the same schema to an isolated environment to ensure that data production and evaluation use reproducible tool feedback.
