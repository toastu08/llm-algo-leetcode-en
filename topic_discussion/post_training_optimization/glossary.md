# Post-Training Optimization Topic Glossary

The whole tutorial follows the [Terminology and Bilingual Writing Conventions](../../docs/terminology.md). This table focuses on the data, objectives, state, and project terms used along the post-training chain; for upstream gradients, saved tensors, accumulation windows, effective updates, update clocks, and the training-state lifecycle, see the [Backpropagation and Training Mechanics Topic Glossary](../backpropagation_training_mechanism/glossary.md); for data identity and fingerprints, see the [Data Engineering Glossary](../data_engineering/glossary.md); for teachers, students, and distillation artifacts, see the [Quantization and Compression Topic Glossary](../quantization_compression/glossary.md).

## Training Stages, Data, and Artifacts

| Chinese primary term | English / abbreviation | Meaning in this topic | Easily confused boundaries |
|:---|:---|:---|:---|
| 预训练 | pretraining | Using large-scale corpora to build general representations and foundational capabilities | It is the upstream background of post-training, not an algorithm branch of this topic |
| 持续预训练 | continued pretraining | Continuing next-token training on domain, time-period, or long-context corpora | Different from SFT, which uses an instruction–response supervision objective |
| 基础模型 | base model | A model that has completed pretraining and has not yet completed post-training for the target behavior | Not equal to a behavior baseline that has gone through SFT |
| 后训练 | post-training | The training stage that builds task interfaces, preference behavior, or reward-driven policies on top of a base model | Includes SFT and preference / reward optimization; not equal to doing only reinforcement learning |
| 对齐 | alignment | Making model behavior satisfy target preferences, safety requirements, or task constraints | A category of objectives; does not specifically mean PPO, DPO, or any single algorithm |
| 提示与回复 | prompt / response | The model input context and the target or generated content | Code fields and data schemas may keep `prompt` and `response` |
| 监督微调 | SFT | Training next-token prediction with instruction–response supervision signals | Belongs to post-training, but shares the training-control mechanism with pretraining |
| 标签与标签掩码 | labels / label masking | Specifying which tokens enter the supervised loss and marking positions such as the prompt and padding as ignored | The Attention mask controls visibility; `labels` controls loss positions |
| 损失 | loss | The value of the current training objective on one batch | A drop in loss does not automatically mean independent task quality has improved |
| 参数高效微调 | PEFT | Training only a small number of newly added or selected parameters | LoRA is one kind of PEFT; not equal to all low-resource training |
| 适配器 | adapter | Trainable incremental parameters saved separately from the base | Merged weights and a standalone adapter are different artifacts |
| 检查点 | checkpoint | A saved point from which training can be resumed or the model state reproduced | Model weights alone, without the optimizer, scheduler, and progress, are not necessarily resumable |
| 产物 | artifact | The set of deliverable files such as the model, adapter, configuration, manifest, and hashes | Not just one weights file |
| 基线与候选 | baseline / candidate | The existing scheme and the scheme to be validated, compared under a fixed workload | A “new model” is not automatically a candidate; its identity and comparison conditions must be fixed |

## Preferences, Rewards, and Policy Objectives

| Chinese primary term | English / abbreviation | Meaning in this topic | Easily confused boundaries |
|:---|:---|:---|:---|
| 偏好对 | preference pair | The preferred response (`chosen`) and the non-preferred response (`rejected`) under the same prompt | Both responses must use the same prompt, template, and response token range |
| 策略 | policy | The probability distribution with which the model chooses the next token or action given a context; also used for the model that realizes that distribution | Distinguish it from a deployment service instance, the reference policy, and the old-policy snapshot |
| 参考策略 | reference policy | A fixed policy that provides a relative constraint for the preference objective | Not equal to the old-policy snapshot used during rollout |
| 行为策略与旧策略 | behavior policy / old policy | The former actually generates trajectories; the latter is the comparison snapshot saved by the update algorithm | Whether the two are consistent requires checking the version, sampling distribution, and probability computation; they cannot be merged on the basis of name alone |
| 策略比率 | policy ratio | The ratio of the current policy's probability to the old policy's probability for the same action or response; the granularity is defined by the objective | PPO clipping acts on the objective and does not guarantee that every ratio always stays inside the clipping range |
| KL 散度与 KL 约束 | KL divergence / KL penalty | The deviation of the current policy's distribution from the reference policy, used as a training constraint | Cannot fix wrong rewards or contaminated data; a change in the coefficient requires re-measurement under a fixed workload |
| 奖励 | reward | Task feedback given by the environment, a rule-based verifier, or a reward model | Reward is not equal to training loss and does not automatically represent real task quality |
| 奖励覆盖率 | reward coverage | The share of trajectories that obtain a valid reward rather than timing out or being undecidable | High coverage does not mean the reward can distinguish candidates |
| 奖励区分度 | reward discriminability | The ability of the reward to form a stable relative difference among candidates | A uniform distribution is not the goal; many ties, all-positive / all-negative values, or saturation all weaken the update signal |
| 奖励塑形 | reward shaping | Combining several signals such as correctness, format, length, and KL into update feedback | Each component must be recorded separately so that the total reward does not hide reward hacking |
| 终止奖励与逐 Token 奖励 | terminal / token-level reward | Feedback provided at the end of the trajectory or at each generated position, respectively | Where the reward is placed changes how return and advantage propagate |
| 奖励模型 | reward model | A map from a trajectory or response to a scalar preference signal | Reward is not equal to value; value is the expected-return baseline |
| 奖励模型快照 | reward model snapshot | An immutable reward model version bound to specific model weights, tokenizer, data version, and scoring configuration | Recording only the model name is not enough to reproduce scores; one comparison run must use the same snapshot |
| 成对奖励目标 | pairwise reward objective | Enlarging the scalar score gap between the preferred and non-preferred responses under the same prompt | Constrains only relative ordering; does not guarantee that absolute scores are comparable across prompts |
| 奖励校准 | reward calibration | Adjusting, on held-out preference pairs, the confidence scale that maps score differences to probabilities | Temperature can adjust confidence but cannot fix wrong ordering or data contamination |
| 奖励过度优化 | reward overoptimization | The policy keeps raising the proxy reward while independent quality, safety, or robustness has already declined | Must be identified with hidden evaluation and a rollback gate; looking only at the mean reward is not enough |
| 奖励—质量背离 | reward-quality divergence | The proxy reward keeps rising while correctness, safety, or robustness on the frozen evaluation set declines | Evidence of a reward loophole or distribution shift; it should not be interpreted as training still improving |
| 回报 | return | The cumulative subsequent reward starting from the current position | Distinguish it from the single-step reward and the final task score |
| 价值与价值模型 | value / Critic | The estimate of a state's future return and the model that produces it | The Critic outputs value and does not directly replace the reward model |
| PPO 模型角色 | policy / reference / reward / value models | The current policy generates and updates, the reference policy constrains drift, the reward model provides feedback, and the value model estimates the return baseline | The old policy is usually the policy snapshot at sampling time and does not have to reside long-term as a fifth independent model |
| 优势 | advantage | The update signal of the return relative to a baseline | PPO can use a value baseline; GRPO can use a group baseline |
| 广义优势估计 | generalized advantage estimation / GAE | Estimating the advantage of each action by decay-weighting the temporal-difference residuals formed from rewards and adjacent state values | True termination and collection truncation handle subsequent value differently; this is not the reward model's score |
| 组内基线 | group baseline | Constructing a relative advantage from the intra-group statistics of candidate rewards under the same prompt | When the intra-group reward variance is near zero, the update signal degenerates |

## Trajectories, Environments, and Online State

| Chinese primary term | English / abbreviation | Meaning in this topic | Easily confused boundaries |
|:---|:---|:---|:---|
| 采样轨迹 | rollout | A sampling record carrying the policy version, tokens, actions, rewards, and state | Not just the final prompt–response text; the process name may also be written as rollout |
| 轨迹身份 | rollout identity | Identity fields composed of the rollout ID, prompt ID, model and policy versions, tokenizer, sampling configuration, and reward version | File paths and generation times cannot replace these fields |
| 轨迹预留 | rollout reservation | Binding a set of rewarded trajectories atomically to a particular update batch before the parameter update commits | Reservation does not mean consumption; after a failed update, the trajectories must be released or isolated according to the recovery rules |
| 轨迹消费 | rollout consumption | Marking the corresponding trajectories, after a parameter update commits successfully, as no longer usable for the same update semantics | Cannot be marked before the update commits; otherwise recovery after a failure is not possible |
| Agentic RL | agentic reinforcement learning | Constructing rewards on multi-turn interaction trajectories with tools or environments and updating the policy | Not a standalone update algorithm; it can reuse methods such as PPO and GRPO, while sandboxing and tool execution belong to Agent Infra |
| 环境轨迹 | environment trajectory | A replayable interaction record composed of the task, observations, model actions, tool results, and terminal state | An environment return is not a model-generated action; the two must keep distinct sources |
| 动作掩码 | action mask | Marking which tokens in the trajectory are generated by the policy and enter the policy loss | Not equal to the Attention mask, and tool-returned content cannot be counted in the policy gradient |
| 环境观察 | environment observation | The state and results returned to the policy after a tool or sandbox execution | Used as subsequent context but does not automatically become a training target |
| 采样批次与更新批次 | rollout batch / update batch | The set of trajectories collected by one generation round and the set of data consumed by one parameter update, respectively | The two may differ in size, splitting, and version; they must be related through rollout identity |
| 策略新鲜度 | policy freshness | How close the behavior distribution of a trajectory is to the current learning policy; this topic checks it using the version gap together with the action-probability deviation | A close version does not guarantee a usable trajectory; the reward, algorithm, and reuse conditions must also be checked |
| 策略滞后 | policy lag / staleness | The degree to which the trajectory's generating version lags behind the current learner version | The version gap is a clue to lag but cannot replace the actual probability-deviation check |
| 在策略与离策略 | on-policy / off-policy | Whether the trajectory comes from the current target policy distribution or from another behavior-policy distribution | The generating policy and the actual sampling distribution must be checked; file time or version labels alone are not enough |
| 策略版本激活 | policy version activation | The sampling side may switch versions only after the new policy file is written and confirmed through version, hash, and worker checks | A generated file does not mean all workers are already using the new policy |

## Execution, Evaluation, and Adoption

| Chinese primary term | English / abbreviation | Meaning in this topic | Easily confused boundaries |
|:---|:---|:---|:---|
| 验证器 | verifier | Checking a response or trajectory with rules, execution results, or the environment's terminal state | Covers only encoded rules; quality dimensions outside the rules still need independent checks |
| 模型评审器 | LLM-as-a-Judge | Using a model to compare or score outputs under fixed scoring rules | Must record the model, prompt, order, and consistency; it cannot be treated as absolute ground truth |
| 学习器与工作进程 | learner / worker | The role that performs parameter updates and the processes that handle stages such as sampling and reward | Roles, processes, and physical GPUs are not concepts at the same layer |
| 共置与解耦部署 | colocated / disaggregated | The system topology in which sampling, reward, and update roles share or split compute resources | A resource and scheduling choice; it does not change the mathematical definition of reward and advantage |
| 阶段倍率 | stage multiplier | The number of objects one upstream work unit expands into at a stage, for example `G` trajectories generated per prompt | Without converting the multiplier first, sampling, reward, and update throughput cannot be compared directly |
| 等价处理率 | equivalent processing rate | The rate after converting each stage's processing rate to the same work unit | The raw “trajectories per second” and “prompt groups per second” cannot be directly minimized |
| 队列余量 | queue slack | A stage's equivalent processing rate minus the arrival rate | A negative slack means the queue will keep growing; it does not mean a run has already gone OOM |
| 互连域 | fabric domain | The scope of communication resources whose transfer edges share bandwidth and contention | Occupancy within one fabric domain must be aggregated; independent fabric domains cannot simply be added serially |
| 可验证奖励强化学习 | RLVR | Using rules, executors, or a verifier to produce checkable rewards | Verifiable does not mean the reward design has no loopholes |
| 回滚门槛 | rollback gate | Withdrawing the candidate when safety, quality, or stability degrades | An improved training loss cannot bypass the rollback condition |
| 独立评测 | independent evaluation | Comparing the baseline and candidate with data isolated from training and a fixed scoring protocol | Once a validation set has been reused to select models, it can no longer serve as a final holdout that did not participate in selection |
| 开发、验证与最终留出集 | development / validation / final holdout | The development set tunes hyperparameters, the validation set screens candidates under a protocol, and the final holdout is evaluated after the candidate is frozen | Actual use determines independence; the file name alone is not enough |

## Teacher Feedback and Student Distillation

Teacher–student training first distinguishes the trajectory source from the supervision source, then compares student quality and deployment cost. For detailed definitions of distribution objectives and compressed artifacts, see the [Quantization and Compression Topic Glossary](../quantization_compression/glossary.md); for the computational relations, see the [Formula Index](./formula_reference.md#教师反馈与独立学生训练).

| Chinese primary term | English / abbreviation | Meaning in this topic | Easily confused boundaries |
|:---|:---|:---|:---|
| 冻结教师 | frozen teacher | A model whose parameters stay unchanged and that provides responses or probability distributions for the specified context | Teacher quality needs independent checking; teacher feedback is not the scalar reward of a reward model |
| 学生起点 | student initialization | The student weights and tokenization configuration shared by all distillation routes under comparison | A student that has already undergone other training cannot pose as the common starting point |
| 固定轨迹蒸馏 | fixed-trajectory / offline distillation | Training the student on pre-saved response trajectories, with the teacher scoring them in advance or computing distributions during training | Offline means the trajectories do not update with the current student; it does not mean the teacher must run offline |
| 学生在策略蒸馏 | student on-policy distillation / OPD | Generating trajectories from the current student, then having the frozen teacher supervise those contexts | Teacher-generated responses do not count as student on-policy sampling; the trajectory version must still be recorded |
| 广义知识蒸馏 | generalized knowledge distillation / GKD | A distillation method that configures the trajectory source and the teacher–student distribution objective separately | The trajectory mixing ratio and the KL direction control different variables |
| 教师分布与奖励反馈 | teacher distribution / reward feedback | The former gives probability supervision over vocabulary positions; the latter evaluates the outcome of a response or action | Even when the same model provides the feedback, distribution distillation cannot be called a GRPO update directly |
| 质量保持 | quality retention | The student meets the pre-specified teacher-relative quality requirement on the same independent task | A student better than its own starting point has not necessarily reached the teacher quality requirement |
| 回答截断率 | response truncation rate | The share of tested responses that hit a specified truncation condition such as the length limit | Truncation and answer-parsing failures are counted separately; ratios with different denominators cannot be compared directly |

## Usage Rules

- Use “Chinese primary term (English)” on first occurrence, and use the Chinese primary term or a common abbreviation thereafter.
- `SFT`, `LoRA`, `QLoRA`, `DPO`, `KTO`, `PPO`, `GRPO`, `RLOO`, `RLVR`, and `GKD` can be used directly; ordinary narrative prefers “baseline, candidate, workload, artifact, execution backend”.
- `prompt`, `response`, `labels`, `chosen`, `rejected`, `reward`, and similar forms are kept only in code fields, formulas, JSON, or first-occurrence explanations; continuous Chinese narrative uses “prompt, response, label, preferred response, non-preferred response, reward”.
- `policy`, `reference`, `rollout`, `judge`, `verifier`, `checkpoint`, and `artifact` are given the Chinese primary term on first occurrence, and the Chinese term is preferred thereafter; framework class names and APIs are not translated.
- Code fields such as `old_policy`, `policy_ratio`, `kl_coef`, and `rollout_batch` keep their original names; the body text writes “old policy”, “policy ratio”, “KL coefficient”, and “rollout batch” respectively.
- Data versions, policy versions, model revisions, and artifact hashes are recorded separately and not summarized as “versions match”; the `revision` and `hash` code fields keep their original names.
- Do not perform context-free bulk replacement on Notebook JSON, code variables, and framework APIs.
