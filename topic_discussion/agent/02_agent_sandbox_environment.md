# 02 Agent Sandbox and Execution Environment

## Learning Questions

Tool calls are both the source of agent capability and the source of uncontrolled side effects. A sandbox separates "the model proposes an action" from "whether the action is permitted to execute and what evidence it leaves after execution", so that training, data production, and evaluation can be reproduced under the same environment contract.

## How Model Actions Pass Through a Controlled Execution Layer

| Layer | What it is responsible for | Common constraints | Evidence to save |
|:---|:---|:---|:---|
| Tool interface | schema, parameter types, and return format | parameter validation, allowed tool list | tool name, args, schema version |
| Execution isolation | running commands, accessing files and the network | container, user permissions, network policy | image, dependency lock, resource quota |
| Resource control | limiting task consumption and the spread of exceptions | timeout, CPU/GPU, memory, concurrency | budget, start/end time, termination reason |
| State and logging | recording replayable results | temporary directory, snapshot, structured trace | observation, exit code, state difference |

![Agent tool calls pass through the sandbox and produce replayable evidence](../../docs/public/topic_discussion/agent/agent_sandbox_execution.svg)

## Which Conditions Determine Whether an Environment Can Be Reproduced

| Field | Content that must be explicit | What learners need to check |
|:---|:---|:---|
| Image and dependencies | image, package versions, model/tool versions | whether the same task can be run again |
| Permission boundary | file mounts, network, keys, and write scope | whether a tool has been granted unnecessary permissions |
| Resource budget | timeout, CPU, GPU, memory, disk, and concurrency | whether the failure comes from resource exhaustion |
| Reset policy | new environment per task, snapshot restore, or persistent state | whether the previous task contaminated the current result |
| Logging and replay | trace, standard output, errors, state snapshot | whether the failed step can be located and reproduced |

## What External Evidence Sandbox Results Need

| Capability to supplement | Entry point | Role in this page |
|:---|:---|:---|
| Deployment, resources, and heterogeneous environments | [Deployment and Heterogeneous](../deployment_heterogeneous/intro.md) | Understand runtime resources, devices, and the serving contract |
| Environment, configuration, and I/O | [Part 00 · 04 Configuration and I/O](../../00_Prerequisites/04_Python_Config_and_Data_Entry.ipynb) | Manage paths, configuration, and temporary results |
| Observability | [Performance Optimization](../performance_optimization/intro.md) | Write tool waiting, resource exhaustion, and model time into the same trace |

## What Records Can Prove a Tool Actually Executed

A reviewable sandbox contract contains at least the allowed tools, image and dependencies, resource budget, timeout, reset method, log fields, and success conditions. Only when these conditions are consistent can differences in scheduling policy and task quality be attributed to candidate behavior rather than to environment changes.
