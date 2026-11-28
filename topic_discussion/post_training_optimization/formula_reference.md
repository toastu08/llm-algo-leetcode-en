# Post-Training Optimization Formula Reference and Symbol Conventions

This page collects the formulas used in supervision, preference, reward, trajectory, and teacher–student training, and explains the computation object, valid positions, and reduction denominator. The mechanism pages explain the derivations and verification; for gradients, accumulation windows, and effective updates, see the [Backpropagation and Training Mechanics Formula Index](../backpropagation_training_mechanism/formula_reference.md); for distillation distribution objectives, see [On-Policy Distillation and GKD Mechanisms](../../02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.ipynb).

## How to Use This Page

When reading a formula, confirm four things in order: whether the computation object is a token, a response, a preference pair, or a candidate group; which positions are excluded by a mask; which dimension is summed first; and what denominator is used last. This page covers post-training objectives and their reduction granularity; the backpropagation topic covers how these scalar objectives form gradients and commit updates.

## Shared Symbols

| Symbol | Meaning | Common granularity |
|:---|:---|:---|
| $x$ / $q$ | Input sequence or prompt | Sample |
| $y$ | Response; $y^+$ and $y^-$ denote the preferred and non-preferred responses, respectively | Response |
| $b,t$ | Batch index and sequence position | Token |
| $m_{b,t}$ | Valid-target or action mask, taking the value 0 or 1 | Token |
| $\pi_\theta$ | Current trainable policy | Token conditional distribution |
| $\pi_{\mathrm{ref}}$ | Frozen reference policy | Token conditional distribution |
| $\pi_{\mathrm{old}}$ | The old policy that generated the current trajectory or was saved before the update | Token conditional distribution |
| $r_t,G_t,V_t,A_t$ | Immediate reward, discounted return, state value, and advantage; some mechanism pages denote the return as $R_t$ | Time step / Token |
| $T,\gamma,\lambda$ | The last valid position of the reward sequence, the discount factor, and the GAE decay coefficient; the latter two take values in $[0,1]$ | Valid action sequence |
| $\sigma(z),\mathbf1(E)$ | The Sigmoid function $1/(1+e^{-z})$; 1 when condition $E$ holds, otherwise 0 | Scalar |
| $c$ | Binary feedback label; 1 means desirable and 0 means undesirable | Response |
| $g,i,K$ | Prompt group, intra-group response index, and number of responses per group | Response group |
| $S_g$ | Index set of scorable responses in prompt group $g$ | Response group |
| $z_{KL}$ | The non-negative baseline that KTO estimates from independent KL samples with gradients stopped | Batch |
| $\beta$ | Coefficient of the reference constraint or preference objective; its meaning is determined by the objective it belongs to | Objective function |
| $\epsilon,\epsilon_l,\epsilon_h$ | Symmetric, lower-side, and upper-side clipping ranges; $\varepsilon>0$ alone denotes a numerical-stability term | Objective function |

## Supervised Fine-Tuning and Parameter Adaptation

The autoregressive loss first selects the positions to predict, then reduces over the valid supervision tokens. In the table below, $x_{1:T}$ is a sequence of length $T$, $x_{\le0}$ denotes the starting context, and $b$ is the sample index. In LoRA, $W_0$ is the frozen weight, $W'$ is the adapted weight, $d_{in},d_{out}$ are the input and output dimensions, $r$ is the low-rank dimension, and $\alpha$ is the scaling parameter. In the length statistics, $L_i$ is the length of sample $i$, $N>0$ is the number of samples, $C$ is the window upper limit, and $\#$ denotes a count.

| Mechanism | Canonical expression | Granularity and reduction | Body text and code observables |
|:---|:---|:---|:---|
| Autoregressive decomposition | $p_\theta(x_{1:T})=\prod_{t=0}^{T-1}p_\theta(x_{t+1}\mid x_{\le t})$ | The output at position $t$ predicts position $t+1$ | [13 SFT Supervision Boundary and Loss](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb): `shift_logits`, `shift_labels` |
| SFT valid-target loss | $L_{\mathrm{SFT}}=-\dfrac{\sum_{b,t}m_{b,t}\log p_\theta(x_{b,t+1}\mid x_{b,\le t})}{\sum_{b,t}m_{b,t}}$ | The total number of valid tokens must be greater than 0; sum the numerator and denominator first, then reduce once | [13 SFT Supervision Boundary and Loss](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb): `loss_sum`, `valid_token_count` |
| Sample-equal-weight evaluation loss | $L_{\mathrm{sample}}=\dfrac1N\sum_{i=1}^N\dfrac{\sum_t m_{i,t}\ell_{i,t}}{\sum_t m_{i,t}}$ | $\ell_{i,t}$ is the negative log probability of the target token; each sample's valid-target count and $N$ are both greater than 0. Average over tokens within each sample first, then over samples | [Part 02 · 63 LoRA Variant Selection](../../02_PyTorch_Algorithms/63_LoRA_Variants_Benchmark.ipynb): historical evaluation used this convention; it cannot be mixed directly with the all-token weighted metric of Part 02 · 13 / 15, and switching conventions requires redefining the threshold and re-measuring with new labels |
| LoRA weight increment | $W'=W_0+sBA$, where $A\in\mathbb{R}^{r\times d_{in}}$ and $B\in\mathbb{R}^{d_{out}\times r}$ | Linear module; standard LoRA commonly uses $s=\alpha/r$ | [14 LoRA](../../02_PyTorch_Algorithms/14_LoRA_Tutorial.ipynb): trainable parameters, bypass output, merge error |
| LoRA parameter count | $N_{\mathrm{LoRA}}=r(d_{in}+d_{out})$ | Accumulate item by item over the target modules | [31 LoRA Variants](../../02_PyTorch_Algorithms/31_LoRA_Variants_Theory.ipynb): `trainable_params`, `parameter_budget` |
| Length overflow rate | $r_{\mathrm{overflow}}=\#\{L_i>C\}/N$ | Sample-level statistic; $C$ is the target window | [30 Long-Context Fine-Tuning](../../02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning.ipynb): length distribution, retained supervision |

## Preferences, Rewards, and Policy Updates

The reward first determines the feedback direction, then forms the advantage through the return and a baseline. The reward sequences below include the terminal position $T$, and the value after true termination is $V_{T+1}=0$; when a run is truncated by the time limit without terminating, whether to use the subsequent value is decided by the collection protocol. $r_\theta(x,y)$ is the reward model score, $\Delta r_i$ is the pairwise score difference, $z_i\in\{0,1\}$ is the preference label, and $M>0$ is the number of calibration pairs; the calibration temperature is denoted separately as $\tau>0$.

Policy log probabilities are all computed on the same response or action and its context. In KTO, $s_\theta,s_{\mathrm{ref}}$ are the sequence log probabilities of the current response, $d_j^{\mathrm{KL}}$ is the sequence offset of the $j$-th independent KL sample, and $B_{\mathrm{KL}}>0$ is their count. In GRPO, $\mu_g,\sigma_g$ are the intra-group reward mean and standard deviation; $s_{i,t}$ is the PPO-style clipped gain, and $\widehat D_{\mathrm{KL},i,t}$ is the reference-constraint estimator. $\operatorname{clip}$ clips the input to the given interval, and $\mathbb E$ denotes the mean over the declared valid positions or sample distribution.

| Mechanism | Canonical expression | Granularity and reduction | Body text and code observables |
|:---|:---|:---|:---|
| Pairwise reward objective | $L_{\mathrm{RM}}=-\log\sigma(r_\theta(x,y^+)-r_\theta(x,y^-))$ | Response pairs within the same prompt | [Reward model](../../02_PyTorch_Algorithms/PT-REWARD-MODEL_Reward_Model_Training_and_Calibration.ipynb): scores, margin, pairwise loss |
| Reward probability calibration | $\hat p_i(\tau)=\sigma(\Delta r_i/\tau)$, $\operatorname{Brier}(\tau)=M^{-1}\sum_i(\hat p_i(\tau)-z_i)^2$ | Independent held-out preference pairs; a positive temperature adjusts only confidence and does not change score ordering | [Reward model](../../02_PyTorch_Algorithms/PT-REWARD-MODEL_Reward_Model_Training_and_Calibration.ipynb): temperature, Brier error, hidden quality |
| Constrained token reward | $r_t=m_t[\mathbf1(t=T)r^{task}-\beta_{KL}(\log\pi_\theta-\log\pi_{ref})]$ | Valid action tokens; terminal task feedback is written only at the terminal position | [Reward signal](../../02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.ipynb): task feedback, policy shift, action mask |
| Discounted return | $G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k=r_t+\gamma G_{t+1}$, $G_{T+1}=0$ | Includes the terminal reward; padding, prompt, and non-action positions do not enter the valid sequence | [Reward signal](../../02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.ipynb): token reward, return |
| GAE | $\delta_t=r_t+\gamma V_{t+1}-V_t$, $A_t=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}$ | $\delta_t$ is the temporal-difference residual; accumulation stops at the true termination point and does not cross trajectory boundaries | [Reward signal](../../02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.ipynb) / [16 PPO](../../02_PyTorch_Algorithms/16_RLHF_PPO_Memory.ipynb): TD residual, advantage, value target |
| DPO | $z=\beta[(\log\pi_\theta(y^+\mid x)-\log\pi_{\mathrm{ref}}(y^+\mid x))-(\log\pi_\theta(y^-\mid x)-\log\pi_{\mathrm{ref}}(y^-\mid x))]$<br>$L_{\mathrm{DPO}}=-\log\sigma(z)$ | Log probabilities are first aggregated over the response token range, then the loss is computed over preference pairs | [17 DPO](../../02_PyTorch_Algorithms/17_DPO_Loss_Tutorial.ipynb): response log-prob, implicit reward, preference margin |
| KTO binary feedback objective | $d_\theta=s_\theta-s_{\mathrm{ref}}$<br>$z_{\mathrm{KL}}=\max(0,B_{\mathrm{KL}}^{-1}\sum_j d_j^{\mathrm{KL}})$<br>$\ell^+=1-\sigma(\beta(d_\theta-z_{\mathrm{KL}})),\quad \ell^-=1-\sigma(\beta(z_{\mathrm{KL}}-d_\theta))$ | The current response and the independent KL samples are kept separate; $z_{\mathrm{KL}}$ stops the gradient, and the positive and negative sample weights and counts are recorded separately | [PT-KTO](../../02_PyTorch_Algorithms/PT-KTO_Binary_Feedback_Alignment.ipynb): response aggregation, independent KL baseline, binary objective and reward diagnostics |
| PPO policy ratio and clipped objective | $\rho_t=\exp(\log\pi_\theta-\log\pi_{old})$, $L_t^{clip}=\min(\rho_tA_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)$ | Maximize this gain; when minimizing the loss, use $-\mathbb E_t[L_t^{clip}]$; the old probabilities and advantages stop the gradient | [16 PPO](../../02_PyTorch_Algorithms/16_RLHF_PPO_Memory.ipynb): policy ratio, clipped objective, clip fraction |
| PPO value objective | $L_V=\frac12\mathbb E_t[(V_\phi(s_t)-G_t)^2]$ | $\phi$ is the value model parameter and $s_t$ is the state; the return target is frozen in the value model update | [16 PPO](../../02_PyTorch_Algorithms/16_RLHF_PPO_Memory.ipynb): policy, value, and state ledger |
| GRPO intra-group advantage | $A_i=(r_i-\mu_g)/\max(\sigma_g,\varepsilon)$ | Candidate group under the same prompt; whether the population or sample standard deviation is used must be recorded; a zero-variance group should not create a direction | [Reward signal](../../02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.ipynb) / [18 GRPO](../../02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.ipynb): group mean, group standard deviation, candidate advantage |
| GRPO constrained objective | $L=\dfrac{1}{K}\sum_{i=1}^{K}\dfrac{\sum_t m_{i,t}[-s_{i,t}+\beta\widehat D_{\mathrm{KL},i,t}]}{\sum_t m_{i,t}}$ | Each of the $K$ candidates is averaged over valid response tokens, then weighted equally within the group; $s_{i,t}$ is the clipped policy gain | [18 GRPO](../../02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.ipynb): clipped objective, Reference KL, candidate equal weighting |
| RLOO reward shaping | $R_i=r_i^{ext}-\beta\sum_t m_{i,t}(\log\pi_{old}-\log\pi_{ref})$ | The KL is summed over response tokens before it enters the reward; unscorable responses remain missing | [PT-RLOO](../../02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.ipynb): external reward, Reference KL, and valid response range |
| RLOO leave-one-out advantage | $b_{g,-i}=(\lvert S_g\rvert-1)^{-1}\sum_{j\in S_g,j\ne i}R_{g,j}$, $A_{g,i}=R_{g,i}-b_{g,-i}$ | $R_{g,i}$ is the shaped response reward; requires $\lvert S_g\rvert\ge2$. When the requirement is not met, the expression is not computed; the exercise sets the advantage to zero and records that no valid comparison exists | [PT-RLOO](../../02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.ipynb): group boundary, missing reward, leave-one-out advantage |
| RLOO sequence clipped objective | $\rho_i=\exp[\log\pi_\theta(y_i\mid x_i)-\log\pi_{\mathrm{old}}(y_i\mid x_i)]$<br>$L_i=-\min[\rho_iA_i,\operatorname{clip}(\rho_i,1-\epsilon_l,1+\epsilon_h)A_i]$ | Aggregate the response tokens first to obtain the sequence score; the old policy and advantage stop the gradient | [PT-RLOO](../../02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.ipynb): sequence ratio, asymmetric clipping, and gradient isolation |

## Evaluation, Online Governance, and System Ledger

First compute coverage and win rate by sample count, then convert stage throughput to the same work unit. $n_{expected},n_{evaluated}$ are the planned and completed evaluation counts, and $n_{candidate},n_{baseline}$ are the win counts on each side; every denominator must be greater than 0, and no valid decision is recorded as missing. $j_i^{(1)},j_i^{(2)}$ are two scorings of the same response pair, $\widetilde j_i^{(swap)}$ is the scoring after swapping positions and restoring the original direction, and $N$ is the number of samples participating in the consistency comparison.

For online candidates, the subscripts $c,b$ denote the candidate and baseline, and $W,R,S,C$ denote the win-rate, repeatability, safety, and cost metrics, with the specific definitions recorded with the fixed evaluation protocol. The version gap $\Delta v$ is used only for orderable update counts; the action $a_t$, state $s_t$, and mask $m_t$ are used for probability comparisons on the same frozen trajectory.

The raw processing rate of system stage $j$ is $q_j$, each common work unit expands into $m_j>0$ objects at that stage, and $\lambda$ is the arrival rate of common units. On edge $e$, the per-object size is $z_e$ bytes, the multiplier is $m_e$, the arrival rate is $\lambda_e$, the link bandwidth is $B_e>0$ bytes/second, and the overlap ratio is $o_e\in[0,1]$; $f$ is the shared fabric domain, $b_e$ is the byte rate, and $u_e,x_e,X_f$ are dimensionless occupancy estimates, not end-to-end seconds.

| Mechanism | Canonical expression | Granularity and reduction | Body text and code observables |
|:---|:---|:---|:---|
| Preference evaluation coverage and win rate | $C_{eval}=n_{evaluated}/n_{expected}$, $R_{decision}=(n_{candidate}+n_{baseline})/n_{evaluated}$, $W_{non\text{-}tie}=n_{candidate}/(n_{candidate}+n_{baseline})$ | Preference pairs; a tie counts as a completed evaluation but does not enter the non-tie win-rate denominator | [50 Preference Data and Evaluation](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb): planned count, completed count, win/loss/tie, and decisive-decision count |
| Scoring consistency | $C_{repeat}=N^{-1}\sum_i\mathbf1(j_i^{(1)}=j_i^{(2)})$, $C_{swap}=N^{-1}\sum_i\mathbf1(j_i^{(1)}=\widetilde j_i^{(swap)})$, $C_{judge}=\min(C_{repeat},C_{swap})$ | The same batch of preference pairs; a scoring after swapping response positions is first restored to the original direction | [50 Preference Data and Evaluation](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb): repeat consistency, swap consistency, and conservative consistency |
| Online candidate deltas | $\Delta W=W_c-W_b$, $\Delta R=R_c-R_b$, $\Delta S=S_c-S_b$, $\rho_C=(C_c-C_b)/C_b$ | The candidate and baseline under the same frozen evaluation protocol; $C_b>0$ | [51 Online DPO](../../02_PyTorch_Algorithms/51_Online_DPO.ipynb): quality, repeatability, safety, and cost thresholds |
| Policy version and behavior deviation | $\Delta v=v_{\mathrm{current}}-v_{\mathrm{behavior}}$, $D_{\mathrm{beh}}=\dfrac{\sum_t m_t\lvert\log\pi_{\mathrm{current}}(a_t\mid s_t)-\log\pi_{\mathrm{behavior}}(a_t\mid s_t)\rvert}{\sum_t m_t}$ | Valid action positions of a single trajectory; the version gap and behavior deviation must be checked together | [Trajectory lifecycle](../../02_PyTorch_Algorithms/PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.ipynb): version state, mean deviation over action positions, and admission reasons |
| Pipeline capacity and queue slack | $c_j=q_j/m_j$, $C_{pipe}=\min_j c_j$, $s_j=c_j-\lambda$ | All stages are first converted to the same work unit; $s_j<0$ means the queue is growing | [RL system](../../02_PyTorch_Algorithms/PT-RL-SYSTEM_Rollout_Training_and_Reward_System.ipynb): stage equivalent processing rate, bottleneck, and queue slack |
| Cross-pool transfer exposure | $b_e=z_em_e\lambda_e$, $u_e=b_e/B_e$, $x_e=u_e(1-o_e)$, $X_f=\sum_{e\in f}x_e$ | Edge-level load is first aggregated by shared fabric domain; different fabric domains are not added serially | [RL system](../../02_PyTorch_Algorithms/PT-RL-SYSTEM_Rollout_Training_and_Reward_System.ipynb): byte rate, bandwidth occupancy, exposed occupancy, and critical fabric domain |

## Agent Environment Trajectories and Reward Attribution

Here $T$ is uniformly the last action position: action $a_t$ is executed in state $s_t$, returns observation $o_{t+1}$ and reward $r_t$, and the final state is $s_{T+1}$. The task, process, safety, and cost components are denoted $r_t^{task},r_t^{process},r_t^{safety},r_t^{cost}$ respectively, with the last two recorded as non-negative penalties; the return accumulates along the valid action sequence.

| Mechanism | Canonical expression | Granularity and reduction | Body text and code observables |
|:---|:---|:---|:---|
| Multi-step environment trajectory | $\tau=(s_0,a_0,o_1,r_0,\ldots,s_T,a_T,o_{T+1},r_T,s_{T+1})$ | Success, failure, timeout, and truncation are recorded separately; observations and actions keep distinct sources | [Agentic RL mechanism page](../../02_PyTorch_Algorithms/PT-AGENTIC-RL_Environment_Trajectory_and_Credit_Assignment.ipynb): environment version, actions, observations, rewards, and termination reasons |
| Reward components and trajectory return | $r_t=r_t^{task}+r_t^{process}-r_t^{safety}-r_t^{cost}$, $G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k$ | The reward is attributed only to valid model actions; tool observations are kept as state evidence and do not pose as policy actions | [Agentic RL mechanism page](../../02_PyTorch_Algorithms/PT-AGENTIC-RL_Environment_Trajectory_and_Credit_Assignment.ipynb): component ledger, action mask, and discounted return |

<a id="教师反馈与独立学生训练"></a>

## Teacher Feedback and Independent Student Training

Distillation first determines who generates the responses, then determines how the teacher supervises those positions. $\mu_{off}$ is the frozen-trajectory distribution, $\pi_S$ is the current student policy, and $\lambda_{on}\in[0,1]$ is the share of student on-policy trajectories; it differs from the $\lambda$ of GAE. $d_t$ is the teacher–student distribution difference at the same context position, and $m_t$ marks valid response tokens. The teacher parameters are frozen; sampled discrete trajectories are used as constants, and gradients are computed through the student distribution.

| Mechanism | Canonical expression | Granularity and reduction | Body text and code observables |
|:---|:---|:---|:---|
| Trajectory source | $\mu_{\lambda_{on}}=(1-\lambda_{on})\mu_{off}+\lambda_{on}\pi_S$ | Fixed trajectories are mixed with current student trajectories; the teacher feedback source and the trajectory generator are recorded separately | [DISTILL-OPD](../../02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.ipynb): trajectory source, student version, frozen teacher |
| Response-position reduction | $L_{KD}=\dfrac{\sum_t m_t d_t}{\sum_t m_t}$ | The number of valid positions is greater than 0; whether cross-sample reduction uses token-equal or sample-equal weighting must be declared separately | [DISTILL-OPD](../../02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.ipynb): response mask, difference numerator and denominator |
| KL direction and GKD distribution objective | The definitions of forward KL, reverse KL, and GJS are given in [On-Policy Distillation and GKD Mechanisms](../../02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.ipynb) | The distribution objective, trajectory mixing ratio, and number of training steps are controlled separately; identical names are not enough to prove identical configuration | [Part 02 · 88 Distilled Student Delivery](../../02_PyTorch_Algorithms/88_Distilled_Student_Delivery_Project.ipynb): common student starting point, routes, and independent evaluation |

## Easily Confused Computation Units and Reduction Methods

| Easily confused object | Difference |
|:---|:---|
| Attention mask and target / action mask | The former controls which positions the model can see; the latter determines which positions enter the training objective. |
| Token averaging and sample averaging | When response lengths differ, the two denominators produce different losses and gradient weights. |
| Reference policy, behavior policy, and old policy | The reference policy provides a fixed deviation reference; the behavior policy describes the actual sampling distribution; the old policy is the fixed comparison snapshot used by the update objective. Whether the behavior policy and the old policy are consistent requires checking the sampling settings and the probability computation. |
| Log-probability difference on sampled tokens and full KL | The former is an estimate on already-sampled actions and cannot directly be called the exact KL of the full vocabulary distribution. |
| Candidate-level advantage and token-level policy ratio | GRPO can apply one candidate advantage to the valid tokens of that response, but the two have different granularities. |
