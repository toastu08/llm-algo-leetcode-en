# Communication and Parallelism Topic Glossary

Chinese and English writing across the tutorial follows the [terminology and writing conventions](../../docs/terminology.md). This table only supplements concepts that are easily confused in communication and parallelism contexts.

| Chinese primary term | English / abbreviation | Meaning in this topic | Easily confused concepts |
|:---|:---|:---|:---|
| 进程编号 | rank | The number of a distributed process within a process group | Not necessarily equal to the physical GPU number |
| 进程总数 | world size | The number of ranks participating in a given distributed job or process group | Not necessarily the number of machines, and not automatically the number of all visible GPUs |
| 进程组 | process group | The set of ranks that participate in the same set of communication operations | The world group is only the default process group |
| 拓扑域 | topology domain | A set of devices or ranks that share a certain class of link and bandwidth conditions | A process group describes communication members, while a topology domain describes physical connection conditions; the two are not necessarily the same |
| 通信后端 | communication backend | The runtime that implements distributed communication semantics; GPU scenarios usually use NCCL | PyTorch Distributed is the programming interface, and NCCL is a commonly used GPU communication backend |
| 点对点通信 | P2P communication | One rank sends data to or receives data from another rank | Different from collective communication, which requires multiple ranks to participate jointly |
| 集合通信 | collective | A data exchange that multiple ranks complete jointly under agreed semantics | Not an arbitrary point-to-point message |
| 载荷 | payload | The number of effective data bytes in one communication transfer or aggregation | Not equal to total link traffic or model size |
| All-Reduce | All-Reduce | Reduces the inputs of all ranks and returns the complete result to every rank | Reduce-Scatter keeps only result shards |
| Reduce-Scatter | Reduce-Scatter | Reduces first, then leaves result shards with different ranks | Often combined with All-Gather to form a sharded-state flow |
| All-Gather | All-Gather | Collects each rank's shard and restores the full tensor | Does not perform numerical reduction |
| All-to-All | All-to-All | Rearranges and exchanges different data fragments by target rank | In EP, the payload changes with the routing distribution |
| 通信—计算重叠 | overlap | Communication and independent computation execute concurrently on the timeline | Total communication time does not disappear; only the exposed part is reduced |
| 暴露通信时间 | exposed communication time | Communication time that is not covered by effective computation and still lies on the critical path | Not equal to the total NCCL Kernel duration |
| 数据并行 | DP | Multiple workers hold model replicas and process different data | Training DP usually synchronizes gradients, whereas a Serving Replica mainly distributes requests |
| 分布式数据并行 | DDP | Replicates the model and keeps parameter updates consistent through gradient synchronization | Does not shard the resident ownership of parameters, gradients, and optimizer state |
| 全分片数据并行 | FSDP | Shards parameters, gradients, and optimizer state by process, and aggregates them as execution requires | Related to the ZeRO approach, but the API, execution timing, and state-dict contract differ |
| 零冗余优化 | ZeRO | Gradually shards optimizer state, gradients, and parameters by stage | Stage numbers describe state ownership and do not directly represent end-to-end speed |
| 张量并行 | TP | Splits matrices, heads, or intermediate representations within a layer | Different from PP, which splits layers |
| 流水线并行 | PP | Splits stages by layer or block | A micro-batch is used to fill the pipeline; it is not gradient accumulation itself |
| 流水线气泡 | pipeline bubble | Time or slots in which a stage is idle because its dependencies are not yet satisfied | Cannot be inferred from the micro-batch count alone; it is still limited by the slowest stage |
| 上下文并行 | CP | Splits attention state and computation along the sequence or context dimension | Different from TP's head/hidden-dimension splitting |
| 专家并行 | EP | Places MoE experts on different ranks and exchanges tokens | Unlike static TP, the load is determined dynamically by routing |
| 设备网格 | Device Mesh | Organizes ranks and process groups with multiple named dimensions to carry composite parallel layouts | Only a topology and grouping abstraction; it does not automatically provide an optimal partitioning strategy |
| 整组调度 | gang scheduling | Starts a distributed job only when all required worker resources are ready | Solves consistent resource startup; it does not prove collective communication or scaling efficiency |
| 放置组 | placement group | Declares resource packing and placement constraints for a group of workers | An orchestration-layer concept, not equal to a PyTorch process group |
| 专家容量 | expert capacity | The upper limit of tokens a single expert may receive in one batch of inputs | Too small a capacity causes overflow; too large a capacity may amplify memory use and load imbalance |
| 容量溢出 | overflow | The state after the tokens routed to an expert exceed its capacity | Dropping, falling back, or rerouting produces different quality and performance results |
| 服务副本 | serving replica | Each instance holds a model replica that can process requests independently | Training gradients are not synchronized; not equal to training data parallelism |
| 最慢进程时间 | max-rank time | The maximum of the time used by all ranks in the same step | Global synchronization performance is determined by the slowest rank; averaging across ranks hides hotspots |
| 扩展效率 | scaling efficiency | The ratio of the actual gain after adding devices to the ideal linear gain | "It runs" or an increase in total throughput does not mean high efficiency |
| 检查点清单 | checkpoint manifest | A manifest that records checkpoint identifiers, state roles, shards, sizes, and commit status | A file's existence does not mean the state is complete or has been atomically committed |
| 可恢复性 | recoverability | Whether a checkpoint can restore consistent execution under the declared rank layout and training state | Different from loading only model weights for inference |

Body text uses the Chinese primary term; code, Profiler events, environment variables, and JSON fields keep their original English identifiers.
