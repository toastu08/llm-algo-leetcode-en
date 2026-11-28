# Deployment and Heterogeneous Systems Topic Glossary

| Chinese primary term | English or abbreviation | Meaning in this topic | Easily confused boundaries |
|:---|:---|:---|:---|
| 模型产物 | model artifact | The set of weights, configuration, and related files that can be saved, verified, and loaded | A file existing does not mean the target inference backend can load it |
| 产物清单 | artifact manifest | A structured manifest recording file roles, sources, versions, hashes, and dependencies | Not the same as the model configuration file |
| 推理后端 | inference backend | The runtime or serving engine responsible for loading the model and executing requests | A framework declaring support does not mean the target compute path actually takes effect |
| 语义参考路径 | semantic reference path | A reference execution mode that uses a fixed model and input to confirm output semantics | It does not carry production serving throughput conclusions |
| 工作负载 | workload | The combination of model, input and output lengths, concurrency, request distribution, quality set, and run conditions | A model name alone cannot define a workload |
| 能力门槛 | capability gate | Checks whether the device, runtime, data type, loader, and compute kernel satisfy the conditions before entering a performance comparison | A successful startup is only one of these items |
| 静默回退 | silent fallback | The system does not fail explicitly but switches to high precision, the CPU, or another non-target path for execution | Correct functionality cannot prove the target optimization takes effect |
| 状态交接 | state handoff | KV state, intermediate representations, or request state moving between stages or devices | Not ordinary stateless request forwarding |
| 服务目标 | service-level objective, SLO | An acceptance target set for latency, throughput, availability, or error rate | The fastest single result is not a service-level objective |
| 首词元延迟 | time to first token, TTFT | The time between a request and the first output token | It includes queueing, prefill, and serving overhead together |
| 逐词元时间 | time per output token, TPOT | The mean or percentile time to generate each output token after the first token | It cannot replace end-to-end latency |
| 预填充—解码分离 | prefill-decode disaggregation | Running prefill and per-token decoding in different resource pools | State handoff and network cost must be verified separately |
| 端—边—云放置 | edge-cloud placement | Placing objects and stages across device tiers according to data boundaries, latency, capacity, and cost | Adding tiers does not guarantee better performance |
| 证据等级 | evidence level | Distinguishing the evidence scope of CPU mechanisms, load validation, real backend benchmarks, and deployment runs | Different levels cannot be merged into a single kind of performance conclusion |
| 降级路径 | fallback path | A controlled alternative used when a candidate does not meet capability, capacity, or stability conditions | The trigger conditions and output differences should be recorded |
| 回滚 | rollback | Restoring the verified version, configuration, and artifact after a release candidate fails | Old weights alone, without the environment and configuration, cannot complete a rollback |

When a term appears for the first time in the body text, use the Chinese primary term and keep the English or abbreviation in parentheses where necessary. Model names, inference backend names, configuration fields, and JSON fields keep their official spelling.
