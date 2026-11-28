# Agent Infrastructure Topic Glossary

This table explains concepts that are easily confused in multi-step tasks, tool execution, and training feedback. For the project-wide canonical usage, see [Terminology and Bilingual Writing Conventions](../../docs/terminology.md).

| Chinese primary term | English / abbreviation | Meaning in this topic | Easily confused concepts | Learning entry point |
|:---|:---|:---|:---|:---|
| 智能体任务 | agent task | A multi-step workload with a goal, initial state, tool set, success conditions, and termination conditions | A single text generation | [00 Workload and Execution Chain](./00_agent_workload_and_trace.md) |
| 动作 | action | The reply, tool call, or termination operation chosen by the model at a given step | The tool has already executed | [00 Workload and Execution Chain](./00_agent_workload_and_trace.md) |
| 观察 | observation | Structured feedback returned by a tool or environment after it executes an action | The model's guess about the result | [01 Trajectory Data and Validation](./01_agent_trajectory_data.md) |
| 轨迹 | trajectory | A record that starts from the initial state and stores actions, observations, state changes, and the terminal state in order | Saving only the final answer | [01 Trajectory Data and Validation](./01_agent_trajectory_data.md) |
| 工具契约 | tool contract | The tool name, parameter schema, return format, failure states, and side-effect constraints | A specific integration protocol | [02 Sandbox and Execution Environment](./02_agent_sandbox_environment.md) |
| 沙盒 | sandbox | A controlled environment that restricts permissions, network, files, resources, and execution time | An ordinary Python virtual environment | [02 Sandbox and Execution Environment](./02_agent_sandbox_environment.md) |
| 环境快照 | environment snapshot | A record that can reproduce the task's initial state, dependencies, and visible resources | A list of package versions only | [02 Sandbox and Execution Environment](./02_agent_sandbox_environment.md) |
| 工具副作用 | tool side effect | Changes that a tool call produces in files, databases, services, or external state | The text returned by the tool | [02 Sandbox and Execution Environment](./02_agent_sandbox_environment.md) |
| 任务成功率 | task success rate | The proportion of tasks that reach the terminal success condition under the frozen task set and scoring protocol | Mean reward or answer quality | [Agent Task Question Chain](./walkthrough.md) |
| 轨迹新鲜度 | trajectory freshness | Whether the policy version, environment version, reward state, and consumption state of a trajectory still satisfy the current update conditions | The newer the trajectory generation time, the better | [Post-Training Optimization · Trajectory Lifecycle](../post_training_optimization/08_trajectory_lifecycle_and_environment_interaction.md) |
| Agentic RL | agentic reinforcement learning | The policy executes multi-step actions in tools or an environment and optimizes task behavior based on environment feedback | A fixed policy optimization algorithm | [Part 05 · Agentic RL Extension](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md#小模型-agentic-rl-扩展) |
| MCP | Model Context Protocol | A standardized integration protocol for tools and context | Tool capability itself or an agent framework | [00 Workload and Execution Chain](./00_agent_workload_and_trace.md) |

MCP, API, JSON, CPU, GPU, and stable framework names may be kept in their original form; ordinary narrative uses the Chinese primary term. Tool integration protocols, orchestration frameworks, and policy update algorithms belong to different layers and cannot substitute for one another.
