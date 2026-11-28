# 07 · GRPO, RLOO, and In-Group Rewards

Three answers are generated for the same question, with rewards of 0, 1, and 3. Besides looking at each score individually, one can also compare how each answer performs relative to the other answers in the same group. Group relative policy optimization (GRPO) and leave-one-out policy optimization (RLOO) both use this relationship to construct advantages, that is, update signals relative to a comparison baseline, but they choose different baselines and scaling.

## Two Baselines for the Same Group of Rewards

Suppose a group has $K>1$ scorable answers, the $i$-th reward is $r_i$, and the group mean is $\mu=K^{-1}\sum_{j=1}^K r_j$. For the three answers above, $K=3$ and $\mu=4/3$. GRPO first centers the rewards, obtaining:

$$
(r_1-\mu,r_2-\mu,r_3-\mu)=(-4/3,-1/3,5/3).
$$

This shows that the first and second answers are below the in-group average, and the third is above it. The standard deviation describes how spread out the rewards are around the mean; when standard-deviation scaling is used, it then adjusts the scale of the advantage. The GRPO exercise in this topic uses the population standard deviation, with a positive number $\varepsilon$ as the denominator lower bound, that is, dividing by $\max(\sigma_g,\varepsilon)$, where $\sigma_g$ is the in-group standard deviation; whether other configurations scale, which standard deviation they use, and what numerical protection they apply should be checked separately.

RLOO uses “the mean of the other rewards excluding itself” for the current answer. Let the leave-one-out baseline be $b_i$ and the advantage be $A_i$; then:

$$
b_i=\frac{\sum_{j\ne i}r_j}{K-1},\qquad A_i=r_i-b_i.
$$

The leave-one-out baselines of the three answers are 2, 1.5, and 0.5, and the advantages are $(-2,-0.5,2.5)$. They have the same sign as the unscaled in-group centered rewards, but a different magnitude: here they differ by a factor of $K/(K-1)=1.5$. The scaling, clipping, and reduction in the objective further affect the update, so the two algorithms cannot be treated as the same merely because the advantages have the same sign.

![The same rewards pass through the group mean, the leave-one-out baseline, and standard-deviation scaling to different advantages](../../docs/public/topic_discussion/post_training_optimization/group_baseline_and_advantage_comparison.svg)

## How Answer Advantages Enter the Policy Objective

The policy ratio compares the probabilities that the current policy and the old policy give to the same action or answer. The GRPO objective in this topic applies the advantage of one answer to its several valid action tokens, computing a token-level ratio at each position; the RLOO exercise first sums the log probabilities of the whole answer and then forms a sequence-level ratio. The in-group advantage answers “how this answer compares with other answers”, while the ratio granularity decides “over what scope the policy change is computed”; the two need to be understood separately.

The group baseline saves the training of an independent value model, but still requires generating multiple answers, computing rewards, and organizing clipping and the reference constraint according to the chosen objective. Clipping changes the incentive that the objective gives to probability changes, and does not guarantee that all ratios after the update fall within the clipping interval.

If all three rewards are identical, both the centered rewards and the leave-one-out advantages are zero, and this group has no reward difference to learn from. Other terms in the objective, such as the reference constraint, may still produce gradients. Increasing the group size can improve this kind of signal only when scorable, distinguishable answers are actually generated.

## Verifiable Rewards and Update Algorithms

PPO, GRPO, and RLOO are update methods; reinforcement learning with verifiable rewards (RLVR) describes feedback that comes from rules, tests, or inspectable environment results. Scoring with code tests can be combined with different update methods; it does not amount to choosing GRPO.

A verifier can execute, and can also miss real task requirements. For example, if all answers receive the same high score merely for satisfying the format, correctness cannot be distinguished within the group; when hidden boundary tests are missing, the model may also learn a pattern that only passes the existing tests. Timeouts and undeterminable results should keep an independent state, to avoid being mixed in with confirmed wrong answers.

![GRPO candidate groups pass through rewards and in-group normalization to form relative advantages](../../docs/public/topic_discussion/post_training_optimization/grpo_groupwise_candidates.svg)

## What Happens When Reward Differences Are Insufficient

| In-group phenomenon | Effect on the update signal | Available control |
|:---|:---|:---|
| All answers tie | The reward advantage is zero | Check sampling diversity and the verifier's discrimination |
| Only the format score varies | The update mainly reflects the format preference | Observe the format and correctness rewards separately |
| High scores concentrate on abnormally short answers | It may favor a length proxy | Compare the task success rates of answers with similar lengths |
| The reward rises while the independent success rate falls | Scoring and the task objective may diverge | Review the divergent samples and the rule coverage |

In-group computation and objective granularity are covered in [Part 02 · 18 GRPO](../../02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.ipynb) and [Part 02 · PT-RLOO](../../02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.ipynb), and reward reduction in the [formula reference](./formula_reference.md). After the update objective is decided, the generation version and consumption state still need to be managed; continue in [Trajectory Lifecycle](./08_trajectory_lifecycle_and_environment_interaction.md) to check when an answer can be used for an update.
