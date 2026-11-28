# 09 · Online Training Delivery and Execution System

Generating answers, computing rewards, and updating parameters — any one of these stages being too slow can make the other stages wait. The programs that take on these stages are called workers, and the role that executes parameter updates is called the learner; roles, processes, and physical devices do not map one-to-one. Adding sampling processes does not necessarily raise training throughput: if reward computation can no longer keep up, newly added answers keep sitting in the queue, and the gap between the generation version and the learner version may also widen.

## Convert Stage Speeds to a Common Unit

The sampling engine usually describes speed in output tokens, the trainer may report time per step, and the reward service counts by answer. You need to combine answer length, group size, and update batch to convert them into the time needed for the same batch of work or an equivalent trajectory processing rate. For example, if each answer outputs 20 tokens on average and the sampling speed is 200 output tokens per second, that is about 10 answers per second; if the same trajectory participates in multiple update rounds according to plan, the training side must also count the total cost of these reuses.

Here is a schematic example with fixed processing capacity: if the stages can run in parallel, invalid samples, transfer, and synchronization overhead are ignored, and the training reuse cost is amortized per trajectory, the processing capacities of sampling, reward, and training are 30, 20, and 25 trajectories per second. The pipeline's ideal throughput ceiling is 20 per second. If sampling keeps delivering 30 per second with no rate limiting or dropping, the queue in front of the reward stage grows by 10 per second instead of reaching a steady queue. Continuing to add sampling capacity will not break through this bottleneck; when devices are shared, stage contention and switch time must also be counted separately.

![Stage relationships among trajectory sampling, reward, update, candidate delivery, and recovery](../../docs/public/topic_discussion/post_training_optimization/rl_engineering_loop.svg)

## Shared GPUs and Separate Deployment

When co-located, sampling and training use the same devices or device pool, so the weight handoff may be more direct, but the two contend for compute and VRAM. Generation needs the KV Cache, that is, the keys and values of historical tokens kept for reuse during later decoding; the update needs activations, gradients, and optimizer state for the backward pass. Which resources are released and which stay resident during a stage switch changes the available capacity and the waiting time.

With separate deployment, sampling, reward, and training can each scale out independently, but updated weights must be transferred to the sampling side. While the sampling side keeps using the old version, it produces old-version trajectories; transfer time, synchronization frequency, and queue backlog together determine how stale the trajectories become. Hybrid deployment requires analyzing these contentions and handoffs along the concrete resource placement and cannot infer benefit from a topology name alone.

## Why the Queue Also Needs Version and Consumption State

In the speed example above, trajectories waiting behind the reward queue wait longer while the learner may keep updating. The queue must store not only answers but also the generation version, reward state, and consumption identity, so that it can decide which trajectories are still suitable for use after a backlog.

Retries bring another class of problem: a sampling retry may regenerate a task, a reward retry may leave multiple scoring results, and a training retry may commit an update twice. The trajectory ID, scoring version, and batch commit records distinguish these cases. A checkpoint saves recoverable parameters and training progress; reading a checkpoint that was not fully written cannot guarantee that the parameters, the optimizer, and the queue consumption progress correspond.

## Division of Labor Among the Engine, Trainer, and Orchestration Layer

The engine executes generation, the trainer organizes the loss and parameter updates, and the orchestration layer arranges resources and tasks for each stage. Different systems may combine these responsibilities. When analyzing waits, you can map the generation, scoring, synchronization, and update intervals on the device against the workers' commit and queue records to locate which step delayed the subsequent computation.

| Execution work | Common components | Part it takes on |
|:---|:---|:---|
| Reward modeling and policy objectives | Trainers such as TRL | Organize training for the corresponding objectives |
| Batch trajectory generation | vLLM, SGLang, and others | Generation, KV Cache, and batch scheduling |
| Multi-role collaboration | verl, OpenRLHF, and others | Connect sampling, reward, update, and weight synchronization |
| Resource placement and retries | Ray or the framework's built-in scheduler | Allocate devices and execute tasks |
| Training state or model sharding | PyTorch FSDP (fully sharded data parallelism), DeepSpeed, Megatron Core, and others | Share state, computation, and communication |

For stage processing rates and resource placement, see [Part 02 · PT-RL-SYSTEM Sampling, Training, and Reward System](../../02_PyTorch_Algorithms/PT-RL-SYSTEM_Rollout_Training_and_Reward_System.ipynb); for the actual environment and results, see the [experiment assets table](./experiment_assets.md). To locate cross-stage waits, combine with [performance analysis](../performance_analysis/intro.md); after checking system recovery and execution efficiency, use [independent evaluation](./10_evaluation_and_adoption_decision.md) to judge whether the policy really improves task performance.
