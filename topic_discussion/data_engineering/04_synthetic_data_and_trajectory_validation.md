# 04 Synthetic Data and Trajectory Validation

Synthetic data is used to fill scarce scenarios; it does not mean copying model outputs directly back into the training set. Before entering the data pool, you must know what gap a sample targets, which generator produced it, what validation it went through, and whether failure samples were retained.

![Synthetic data moves from the task blueprint into validation routing](../../docs/public/topic_discussion/data_engineering/synthetic_data_validation_flow.svg)

## How the Task Blueprint Constrains the Generation Scope

A task blueprint fixes at least the capability goal, input constraints, allowed tools, success conditions, and independent evaluation slices. The generator version, prompt template, sampling parameters, and source samples together form the generation identity; a change in any one of them produces a new candidate data version.

| Blueprint field | Question to answer | Risk when missing |
|:---|:---|:---|
| Capability gap | Is the gap to fill knowledge, format, reasoning, or tool use? | Generation volume increases but the target capability does not change |
| Input boundary | What are the length, language, domain, and difficulty ranges? | The data distribution drifts away from real tasks |
| Success condition | What is the reference answer, test, constraint, or human rule? | Cannot distinguish a fluent answer from a correct answer |
| Failure slice | Which kinds of failures should be retained separately? | Only successful samples remain, masking generator bias |

## How the Verifier Routes Candidate Samples

Validation strength is decided by the task. Mathematics and code can use reference answers or execution tests; tool trajectories must check the consistency of call arguments, execution results, and the final answer; open-ended answers need preference review or human sampling. A single score cannot replace process evidence.

![Rules, execution, and human review form different validation paths](../../docs/public/topic_discussion/data_engineering/trajectory_validation_routes.svg)

| Validation path | Minimum evidence | Pass condition |
|:---|:---|:---|
| Rule validation | Parse result, rule version, failure reason | Output format and all hard constraints are satisfied |
| Execution validation | Environment, input, return value, test log | Execution succeeds and the result satisfies the task assertions |
| Preference or human review | Review protocol, reviewer or model version, disagreements | Reaches the agreement threshold and retains disagreement samples |

## How Qualified Samples Enter the Data Version

Passing validation does not mean the data can be trained on directly. You also need to check duplication with the raw data and the evaluation set, generator bias, difficulty distribution, and large numbers of templated variants of the same task. The final version retains the qualified set, rejected set, validation summary, and generation configuration together, so that subsequent training can explain which type of samples a gain or regression came from.

## From Synthetic Candidate to Post-Training Interface

Qualified answers can be converted into SFT samples, paired candidates into preference data, and execution processes with reward and policy versions into online reinforcement learning trajectories. Continue with [05 Post-Training Data Interfaces and Diagnostics](./05_post_training_data_interfaces.md); the execution semantics of tool trajectories are supplemented by [Agent Trajectory Data and Validation](../agent/01_agent_trajectory_data.md).
