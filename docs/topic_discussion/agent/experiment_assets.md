# Agent Infrastructure Experiment Asset Registry

This table registers the environments, input contracts, evidence layers, and current gaps reused by agent tasks. The topic currently has no independent Agent GPU Profile; model inference is validated by the inference topic environment, trajectory training by the post-training environment, and the sandbox and tool environment are fixed by specific integrated projects. When a unified environment is missing, do not use simulated tools or a single generation as a stand-in for end-to-end evidence.

## Environment and evidence division of labor

| Environment or evidence layer | Direct entry point | Questions it can answer | Cannot replace |
|:---|:---|:---|:---|
| CPU trajectory and contract exercises | [00 Workload](./00_agent_workload_and_trace.md), [01 Trajectory Data](./01_agent_trajectory_data.md), [02 Sandbox Environment](./02_agent_sandbox_environment.md) | Fields, state, validation triage, permissions, and resource rules | Real model behavior, tool side effects, and training gains |
| Inference environment | [Inference Optimization Quickstart](../inference_optimization/quickstart.md) | Model calls, request queues, context, and generation cost | Tool execution correctness and Agentic RL updates |
| Post-training environment | [Post-Training Optimization Quickstart](../post_training_optimization/quickstart.md) | Tool trajectory SFT, rewards, policy versions, and online updates | Sandbox permissions, external state, and production serving conclusions |
| Project sandbox | [Part 05 · Post-Training Delivery Integrated Project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery_Project.md#小模型-agentic-rl-扩展) | Real tool execution, environment feedback, task completion, and replay | General conclusions about other tasks, tools, or safety boundaries |

## Validation order

| Order | Validation target | Must be fixed or saved | Condition for proceeding to the next step |
|:---|:---|:---|:---|
| 0 | Task and scoring | Task set, initial state, success conditions, maximum number of steps, and evaluation version | The task is executable, and the scoring can distinguish success from failure |
| 1 | Tools and sandbox | Tool contract, permissions, resources, timeouts, reset, and side effects | The same action can be replayed and produce an explainable state |
| 2 | Raw model baseline | Model version, sampling configuration, complete trajectories, and failure slices | The known main failures come from model behavior rather than environment faults |
| 3 | Tool trajectory SFT | Data version, validation results, training artifacts, and frozen evaluation | Tool selection, parameters, or observation use improves stably |
| 4 | Agentic RL candidate | Policy version, sampled trajectories, reward components, update and recovery state | Online exploration brings independent task gains beyond SFT |
| 5 | Comprehensive adoption decision | Success rate, safety, replanning, latency, cost, and rollback evidence | An `accept / tune / reject` conclusion is formed |

## Current asset registry

| Asset or experiment | Fixed control | Result asset | Current status |
|:---|:---|:---|:---|
| Agent workload card | The same tasks, tools, and success conditions | Pending unified registration | Fields and the execution chain are defined; a unified executable example is missing |
| Trajectory data validation | Candidate trajectory → environment feedback and validation triage | Pending unified registration | The data contract is defined; a real tool trajectory set has not been registered |
| Sandbox execution | The same action executed and replayed in a fixed environment | Pending unified registration | Permission, resource, and log requirements are defined; the project sandbox has not been fixed |
| Agentic RL control | Raw baseline → tool trajectory SFT → SFT + Agentic RL | Pending unified registration | Part 05 has defined the experiment groups; an independent runnable project and real results have not yet been formed |

The topic can currently support designing and auditing experiments, but it cannot claim to have Agentic RL GPU gains. After an independent project is established, the task data version, tool and sandbox versions, model artifacts, run tags, result paths, and failure records should be registered.
