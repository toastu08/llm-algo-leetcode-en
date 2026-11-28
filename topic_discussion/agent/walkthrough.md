# Agent Task Question Chain: From Goal to Reviewable Result

This article follows a task that needs to look up material and write a controlled result. The starting point is a task goal with success conditions; the endpoint is not a plausible-looking piece of text but a trajectory that can be replayed: every model action, tool call, environment observation, state change, and final judgment can be matched.

`Task goal → model action → tool execution → environment observation → state update or retry → task evaluation → adoption judgment`

## Why a single generation cannot describe a task

The model may first choose a tool and read the result, and then decide the next action. A single task therefore contains multiple model calls and tool calls, and may also involve timeouts, parameter errors, invalid loops, and recovery. First use [00 Agent Workload and Execution Chain](./00_agent_workload_and_trace.md) to fix the task identity, success conditions, maximum steps, model configuration, and tool version.

![An agent from task input to an auditable trajectory](../../docs/public/topic_discussion/agent/agent_workload_trace.svg)

## How tool feedback becomes a usable trajectory

The tool name and parameters output by the model only represent an action proposal. Only the status, exit code, structured result, and side effects returned by the execution environment can prove whether the action took effect. [01 Agent Trajectory Data and Validation](./01_agent_trajectory_data.md) binds the task blueprint, candidate actions, environment feedback, and validation results to the same trajectory, and stores successes, repairable failures, and unrecoverable failures separately.

![Task blueprint, candidate trajectories, and validation data](../../docs/public/topic_discussion/agent/agent_trajectory_data.svg)

## Why tools must go through a controlled environment

Training, data production, and evaluation are comparable only when permissions, dependencies, resource budgets, and reset rules are consistent. [02 Agent Sandbox and Execution Environment](./02_agent_sandbox_environment.md) separates action proposals from actual execution: the tool interface first validates parameters, the sandbox then controls files, network, compute resources, and timeouts, and finally saves the environment snapshot and state differences.

![An agent tool call goes through the sandbox and produces replayable evidence](../../docs/public/topic_discussion/agent/agent_sandbox_execution.svg)

<a id="多步任务怎样调度和恢复"></a>

## How multi-step tasks are scheduled and recovered

Each step can enter the ready queue only after its dependency state is complete; while a tool is waiting, other tasks can continue model calls, but the same trajectory cannot skip an observation that has not yet returned. The scheduling record must at least distinguish the model queue, tool queue, sandbox waiting, and retry time. Request selection and the serving queue can reuse [Inference Optimization](../inference_optimization/intro.md); task-level dependencies, tool waiting, and context state must be new fields of the agent trajectory.

Recovery cannot just resend the last text request. The system needs to find the last committed state, determine whether the tool call has side effects, and decide whether to retry, compensate, or terminate; otherwise it may write twice or bind old observations to new policy actions.

<a id="怎样同时评估质量可靠性和成本"></a>

## How to evaluate quality, reliability, and cost at the same time

Task success rate answers whether the final goal was completed; tool correctness answers whether the action is legal and the parameters are valid; trajectory quality answers whether there are invalid loops or unnecessary steps. Latency and cost must also be split into model generation, tool execution, sandbox startup, network waiting, and retries. The above metrics must share the task ID and trajectory ID to explain "quality improved but cost out of control" or "latency decreased but success rate regressed".

<a id="什么时候需要改变协议或编排框架"></a>

## When a protocol or orchestration framework needs to change

First check whether the failure comes from tool capability, the parameter contract, environment permissions, state dependencies, or task scheduling. MCP, function calling, and business APIs solve the tool access problem, while orchestration frameworks solve state flow, concurrency, recovery, and observability; neither can replace missing tool capabilities. Only when the success rate, error distribution, stage time, and resource cost on the same batch of tasks are fixed do framework candidates become comparable.

If the failure comes from invalid parameters or inconsistent return formats, fix the tool contract first; if tool waiting blocks other tasks, compare queue and concurrency strategies; if side effects make retries unsafe, first add idempotency, compensation, or commit points. A framework name alone is not evidence of benefit.

<a id="什么时候才进入-agentic-rl"></a>

## When to enter Agentic RL

First compare the original model with SFT on validated tool trajectories. If the errors come mainly from tool formats, parameters, or observation use, SFT still has room for direct improvement; enter Agentic RL only when the model needs to discover better multi-step behavior through online exploration and the environment can give stable rewards or terminal-state validation.

[Part 05 · Post-Training Delivery Integrated Project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md#小模型-agentic-rl-扩展) uses the same batch of frozen tasks to compare the original baseline, tool-trajectory SFT, and SFT + Agentic RL. The adoption judgment reads task success rate, tool correctness, replanning after failure, safety regression, sampling cost, and rollback evidence at the same time, and cannot look only at the total reward score.
