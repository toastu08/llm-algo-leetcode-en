# 00 Agent Workload and Execution Trace

## Learning Questions

Agent performance and reliability cannot be measured by a single model call alone. A task round-trips between model generation, tool execution, context updates, and retries; therefore, only after "task completion" is broken down into a recordable trajectory do the later data, sandbox, scheduling, and evaluation work share a common object.

## How a Single-Turn Request Expands into a Task Trajectory

| Object | In single-turn inference | In an agent task | Result to record |
|:---|:---|:---|:---|
| Input | prompt and generation parameters | goal, context, tool schema, and initial state | task ID, version, input summary |
| Execution | Prefill → Decode | model step ↔ tool step ↔ state update | step number, action, duration, state change |
| Output | a piece of text | final result, tool side effect, or failure | completion, error category, reproducible evidence |
| Quality | single-turn quality or latency | completion rate, tool correctness, trajectory soundness, cost | task-level quality and resource results |

![An agent from task input to an auditable trajectory](../../docs/public/topic_discussion/agent/agent_workload_trace.svg)

## Which Conditions Must Be Fixed Before Comparison

Before comparing agent policies, first fix the task set and tool behavior. The same prompt with different tool latency, return values, or environment state cannot be regarded as the same workload.

| Contract field | What must be fixed or saved | Why it affects the conclusion |
|:---|:---|:---|
| Task | task type, goal, initial state, success conditions, and maximum steps | determines the meaning of trajectory length and completion rate |
| Model call | model, version, temperature, max output, system prompt | affects action selection and token cost |
| Tools | schema, version, timeout, retries, and simulated returns | affects executability, waiting, and the error distribution |
| Context | memory rules, truncation, compression, and injected content | affects the per-step input length and behavioral consistency |
| Evidence | trace, logs, outputs, environment snapshot, and failure reasons | makes task results reviewable and comparable |

## What External Evidence a Trajectory Needs

| Capability to supplement | Entry point | Role in the agent |
|:---|:---|:---|
| Request phases, queue, and serving metrics | [Inference Optimization](../inference_optimization/intro.md), [Part 02 · 70 Serving Scheduling](../../02_PyTorch_Algorithms/70_Serving_Scheduler_Benchmark.ipynb) | Separate model waiting, queue waiting, and tool waiting |
| Trajectory data, rewards, and evaluation | [Post-Training Optimization](../post_training_optimization/intro.md), [Part 02 · 50 Preference Data and Evaluation](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb) | Define trajectory quality, verifiers, and the regression set |
| trace, resources, and critical path | [Performance Optimization](../performance_optimization/intro.md) | Record the time cost of the model, tools, network, and sandbox |

## What Records Can Support Later Comparisons

A usable agent workload card should include the task goal, tool set, success conditions, maximum steps, model configuration, environment version, and execution trajectory fields. Trajectory data production and sandbox re-measurement must both reference the same workload identity, so that behavior changes can be separated from environment changes.
