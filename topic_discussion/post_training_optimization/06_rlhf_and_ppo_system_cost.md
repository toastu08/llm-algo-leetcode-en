# 06 · Reward Signals, PPO, and RLHF

After the model generates a new answer to the current question, the reward can tell the training process “whether this result is good this time”. But the same score does not necessarily represent the same progress for easy and hard questions. Proximal policy optimization (PPO) relates the reward to a value estimate, constructs an advantage relative to the expectation, and then uses it to adjust the probability of the actions in the answer.

The policy is the probability distribution with which the model generates the next token under a given context. In plain text generation, an action is the choice of the next token, and the preceding prompt together with the already-generated content forms the current state; these states, actions, and their feedback make up one sampling trajectory.

## Answer Scores and Rewards on Actions

Task feedback can come from a reward model trained on human preferences, or from tests, rules, or the environment. The source determines the meaning of the score: a format rule can judge format, a code test can judge whether the covered tests pass, and a reward model learns the preferences in its annotation data.

An answer-level reward usually has to be placed on positions in the trajectory. For example, when the task reward is given only at the end of the answer, the preceding tokens have no immediate task score but can still receive update signals through the subsequent return. The return is the reward accumulated from the current action onward, and discounting lowers the weight of more distant rewards. A process reward instead provides feedback at the corresponding action. A timeout or an undeterminable result means the feedback did not complete normally, and should be handled separately from a confirmed task failure.

When multiple components are added, the total score may mask a conflict: the format score rises while answer correctness falls, and the total score may still improve. Keeping the components separate is the only way to explain what the model actually improved.

## From Reward to Value and Advantage

The value model estimates the expected return in the current state, while the advantage measures how good the actual result is relative to this expectation. Consider a simplified terminal position first: assume that real termination follows here with no additional reward terms, the task reward is 1, and the value estimate is 0.4; then the return at this position is 1, and the advantage can be taken as $1-0.4=0.6$. If the task reward is 0, the same value estimate gives an advantage of $-0.4$.

Multi-token, multi-step trajectories additionally have to handle reward propagation and the termination boundary. Generalized advantage estimation (GAE) first compares “the current reward plus the discounted value of the next state” with “the value of the current state”, and their difference is called the temporal-difference residual; it then weights the current and subsequent residuals with decay to obtain the advantage estimate. After real termination, no further value is counted; when a time limit truncates the trajectory while the task has not terminated, whether the final-state value is used to fill in the return should follow the collection protocol.

## The Three Probability Roles in One PPO Update

The model that generates the answers is called the behavior policy. The following takes the configuration in which the behavior policy is the old policy used as the ratio denominator as an example: the old log probability of the action is saved during sampling, the current policy recomputes the probability on the same action and context during the update, and the two form the policy ratio. The advantage decides whether to raise or lower the tendency toward that action. The old probabilities and the already-constructed advantages are used as fixed data in this round of updates, while the reference policy separately provides the deviation constraint.

| Object | Role in this round of computation | Whether it changes with the current policy update |
|:---|:---|:---|
| Old probabilities left by the behavior policy | Describe the probability when the action was generated, and serve as the ratio denominator | The saved value is fixed |
| Current policy probability | Forms the ratio and the trainable objective | Changes |
| Frozen reference policy probability | Measures the deviation relative to the reference distribution | The reference model is fixed |
| Value estimate | Constructs the advantage and fits the return target | The value model updates through its own objective |

For example, take a clipping range of 0.2 and a positive advantage for some action. When the ratio rises from 1 to 1.1, the clipped objective still encourages changes in this direction; when it rises to 1.5, the objective is compared with the gain after clipping at 1.2, which limits the objective benefit of continuing to increase the ratio. Clipping acts on the objective, and does not guarantee that all action probability ratios always stay within the interval.

KL divergence measures the deviation of probability distributions, and the reference KL constraint brings this deviation into the training objective. It compares the current policy with the frozen reference policy, whereas the PPO ratio compares the current policy with the old policy; the two have different comparison objects. The log-probability differences of the tokens already sampled on the trajectory can take part in the corresponding estimate, but they are not the exact value of a full-vocabulary KL at each position. If the reward ranks wrong answers ahead of correct ones, the update signal will still favor wrong answers; the KL constraint also does not replace a check of the reward ranking.

![The PPO loop of policy generation, trajectory, reward and value, constrained update, and independent evaluation](../../docs/public/topic_discussion/post_training_optimization/rlhf_ppo_system_loop.svg)

## Why Online Updates Need to Coordinate Multiple Model Roles

Sampling must save the response, action positions, and behavior probabilities; scoring must run the reward model or the verifier; value estimation and policy updates again need the corresponding models and training state. Even if this work is executed in stages, it may still contend for resources through model residency, trajectory caching, and weight synchronization. Old probabilities can be saved as data, so there is no need to keep an extra full copy of the old model resident all the time for this purpose.

Reinforcement learning from human feedback (RLHF) describes the training route that uses human feedback, and PPO is one of the update methods that can be adopted. When existing preference pairs can cover the target behavior, offline methods can save the continuous sampling and scoring; when new behavior of the current model needs to be explored, online methods add this computation and state management. Whether the peaks of the various roles occur at the same time depends on the actual scheduling, and independent peaks cannot be added directly.

For returns and advantages, see [Part 02 · PT-REWARD-SIGNAL](../../02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.ipynb); when using a learned score, go on to [Part 02 · PT-REWARD-MODEL Reward Model and Calibration](../../02_PyTorch_Algorithms/PT-REWARD-MODEL_Reward_Model_Training_and_Calibration.ipynb), and for probability roles and clipping, see [Part 02 · 16 PPO](../../02_PyTorch_Algorithms/16_RLHF_PPO_Memory.ipynb). When a baseline needs to be constructed from a group of answers to the same prompt, continue with [GRPO and RLOO](./07_grpo_and_groupwise_alignment.md); after the update method is decided, go on to [Trajectory Lifecycle](./08_trajectory_lifecycle_and_environment_interaction.md).
