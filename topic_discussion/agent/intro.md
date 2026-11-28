# Agent Infrastructure

> Topic type: domain topic　Primary goal: move the model from single-shot generation to observable, evaluable, and reproducible multi-step task execution.

Inference optimization focuses on how a single model call can be faster and cheaper; agent infrastructure focuses on how multi-step tasks are completed reliably. An agent task requires model calls, tool calls, context management, an execution environment, trajectory logs, and final evaluation to work together, and its workload is a dynamic call graph that may fail, fall back, and branch.

This topic reuses the serving metrics of inference optimization, the data and rewards of post-training optimization, and the execution-trajectory evidence of performance optimization, and focuses on explaining the relationship between tool use, sandbox execution, trajectory scheduling, and task-level evaluation.

## Learning Path

First fix the task workload, trajectory data, and safe execution environment, then study trajectory scheduling and observability; only when the task, tools, sandbox, and evaluation protocol can be reproduced are the results of framework selection and Agentic RL comparable.

| Task / Topic | Question to answer at this stage | Learning entry and verification exit | Learning order | Main text entry |
|:---|:---|:---|:---|:---|
| Task0 · Agent panorama and core chain | How does single-turn inference evolve into multi-step task execution? | Core: [Inference Optimization](../inference_optimization/intro.md), [Post-Training Optimization](../post_training_optimization/intro.md) | Model call → tool call → environment feedback → task evaluation | [00 Agent Workload and Execution Chain](./00_agent_workload_and_trace.md) |
| Task1 · Trajectory data production and validation | How do trajectories that contain tool calls and environment feedback pass validation before entering a data version? | Core: [Data Engineering](../data_engineering/intro.md), [Post-Training Optimization](../post_training_optimization/intro.md) | Task blueprint → candidate trajectory → environment feedback → validation triage | [01 Agent Trajectory Data and Validation](./01_agent_trajectory_data.md) |
| Task2 · Sandbox and execution environment | How does tool execution isolate resources and produce reproducible feedback? | Core: [Deployment and Heterogeneous Systems](../deployment_heterogeneous/intro.md) | Tool contract → permissions and resources → execution logs → environment snapshot | [02 Agent Sandbox and Execution Environment](./02_agent_sandbox_environment.md) |
| Task3 · Trajectory-aware scheduling and context management | How are multi-stage, failure-prone tasks scheduled and how is state reused? | Core: [Inference Optimization](../inference_optimization/intro.md); Project: [Part 02 · 70 Serving Scheduling](../../02_PyTorch_Algorithms/70_Serving_Scheduler_Benchmark.ipynb) | Dependency state → ready queue → scheduling → retry and context reuse | [How multi-step tasks are scheduled and recovered](./walkthrough.md#多步任务怎样调度和恢复) |
| Task4 · Task evaluation and observability | How do completion rate, tool correctness, trajectory quality, latency, and cost map to the same task? | Core: [Performance Optimization](../performance_optimization/intro.md); Extension: [Part 02 · 50 Preference Data and Evaluation](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb) | Task identity → trajectory events → error classification → quality and cost report | [How to evaluate quality, reliability, and cost at the same time](./walkthrough.md#怎样同时评估质量可靠性和成本) |
| Task5 · Frameworks and tool protocols | How do tool capabilities, collaboration modes, and runtime constraints determine the orchestration choice? | Core: [00 Agent Workload and Execution Chain](./00_agent_workload_and_trace.md); Project: [Part 05 Integrated Projects](../../05_Integrated_Projects_and_Decisions/intro.md) | Capability requirements → tool contract → orchestration candidates → failure and cost comparison | [When a protocol or orchestration framework needs to change](./walkthrough.md#什么时候需要改变协议或编排框架) |
| Task6 · Agentic RL and integrated delivery | How do data, sandbox, trajectory sampling, reward, and evaluation form a recoverable training loop? | Core: [Post-Training Optimization](../post_training_optimization/intro.md); Project: [Part 05 · Post-Training Delivery Integrated Project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md#小模型-agentic-rl-扩展) | Fixed task → trajectory sampling → reward and update → independent evaluation → adoption decision | [When to enter Agentic RL](./walkthrough.md#什么时候才进入-agentic-rl) |

![Agent infrastructure learning path: from task trajectories to training and delivery](../../docs/public/topic_discussion/agent/agent_infrastructure_roadmap.svg)

![Agent infrastructure knowledge map: tools, state, environment, and evidence](../../docs/public/topic_discussion/agent/agent_infrastructure_knowledge_map.svg)

## Extension and Cross-Topic Entries

| Topic | Capability reused by this topic | Object added by this topic |
|:---|:---|:---|
| Inference Optimization | Request metrics, scheduling, KV state, and inference backends | Dynamic trajectories, tool dependencies, task failures, and retries |
| Post-Training Optimization | SFT, preference data, RL / RLVR, rewards, and evaluation | Tool trajectories, environment feedback, and Agentic RL tasks |
| Data Engineering | Collection, cleaning, deduplication, synthesis, and lineage | Task blueprints, trajectory validation, and execution-feedback data |
| Performance Optimization | Execution traces, cost, resources, and benchmarking methods | Task-level SLO, tool waiting, sandbox resources, and end-to-end success rate |

MCP, function calling, and business APIs can all serve as tool access methods. This topic first checks whether tool capabilities, parameter constraints, returned results, and failure states meet the task's needs, and then compares specific protocols or frameworks; framework names cannot replace evidence about task success rate, trajectory correctness, and resource cost.

To understand continuously how a task moves from input to an adoption decision, read the [agent task question chain](./walkthrough.md); to locate the object to check based on a failure symptom, use the [agent judgment manual](./casebook.md); for conceptual distinctions, see the [topic glossary](./glossary.md).

## Experiments and Project Exit Points

Once the task, tool interfaces, sandbox constraints, and trajectory fields are fixed, scheduling, framework, and training candidates become comparable. Agentic RL also needs the policy version, reward components, task quality, sampling cost, and rollback state to jointly support the adoption decision. See the [experiment asset table](./experiment_assets.md) for the currently runnable assets, reusable environments, and evidence gaps.

- Local scheduling and serving behavior are verified by the Part 02 projects;
- The combination of data, training, sandbox, and evaluation is carried by the Part 05 integrated projects;
- When scenario or framework dependencies change, establish a new task identity and comparison in Part 05, and do not carry over training or release conclusions from other tasks.
