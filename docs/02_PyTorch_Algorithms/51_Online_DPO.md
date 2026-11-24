# 51. Online DPO | 在线 DPO
**Difficulty:** Hard | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `post-training alignment`, `DPO`, `online optimization` | **Audience:** Learners who understand the DPO objective and need to check online feedback and rollback conditions

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/51_Online_DPO.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Online DPO does not update immediately whenever new feedback arrives. Before each round of update, you need to confirm which policy version produced the preference pairs, whether they have already been consumed, whether they contaminate the independent evaluation, and whether the version gap between the generating policy and the current policy is within the allowed range; after the update, you also have to compare quality and safety changes against the fixed baseline.

The preference pairs that pass the checks are sorted by preference pair ID and form a feedback window with a fixed capacity. One window triggers only one round of DPO update over a fixed sample list; the candidate then undergoes independent evaluation and, based on the non-tie win rate, the safety metrics, and the checkpoints that have passed evaluation, makes an adopt, defer, rollback, or halt decision.

**Keywords:** `online feedback`, `policy version gap`, `evaluation isolation`, `checkpoint rollback`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default, and runs [the Step 4 questions and tests](#mechanism-practice).
- **Framework check:** Uses [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart), and runs the [framework consistency check](#framework-check).

---
## Prerequisite Reading

**Introduction:** First establish the offline preference objective, the evaluation protocol, and the semantics of policy versions, then observe how continuous feedback changes update admission.

- [Part 02 · 50 Preference Data and Evaluation](./50_Preference_Data_and_Evaluation.md)
- [Part 02 · 17 DPO Loss](./17_DPO_Loss_Tutorial.md)
- [Part 02 · PT-ROLLOUT-LIFECYCLE Rollout and Policy Freshness](./PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.md)

---
## Step 1: How an online preference enters this round of update

Online preference optimization extends one offline training run into continuous updating. New feedback first forms chosen / rejected response pairs under the same task; trajectories coming from tool execution need to be constructed into paired preferences first, according to the success status and verification result at the end of execution. Samples that pass the identity, version gap, risk, and split checks enter a fixed window, and after one round of update over a fixed sample list they undergo independent evaluation.

| Stage | Core relation | Role |
|:---|:---|:---|
| Pair construction | The chosen and rejected responses under the same task have an explicit basis for the choice | Convert feedback into preference pairs usable by DPO |
| Feedback admission | The sample identity, generating policy, source, and data split correspond to each other | Determine whether a preference pair can enter the current window |
| Fixed-window update | One round of update consumes only a sample list whose order and capacity are already fixed | Limit data changes to a traceable sample set |
| Independent evaluation | The update candidate and the fixed baseline use the same evaluation set, metrics, and thresholds | Prevent training feedback from replacing the final evaluation |
| Adoption and recovery | On adoption, register the candidate as the next baseline; on regression, load the most recent checkpoint that passed evaluation | Make clear which version the next round uses |

![Online feedback enters adoption or rollback through admission, fixed-window update, and independent evaluation](../public/02_PyTorch_Algorithms/51_online_dpo_lifecycle.svg)
## Step 2: Which preference pairs can enter the fixed feedback window

Each preference pair records the generating policy version and the current target policy version, computes the version gap between them, and then checks cross-round consumption, duplicates within the current stream, preference pair integrity, risk status, and the evaluation split. After fixing the maximum sample count, the order, the policy version, and the sample identities, these fields are used to generate a window ID, so that one DPO update corresponds to one replayable sample list.

Let the current target policy version be $v_{current}$, the generating policy version of a preference pair be $v_{generated}$, and the allowed maximum version gap be $L_{max}$. The version gap and freshness admission condition is:

$$
\Delta v=v_{current}-v_{generated}, \qquad 0\leq \Delta v\leq L_{max}.
$$

The preference pairs that pass all admission checks are stably sorted by ID, and the first $M$ are taken to form the ordered identity list $I_t$ of round $t$. The window identity is determined jointly by the current policy version and $I_t$:

$$
I_t=\operatorname{Sort}(\{id_i\mid pair_i\text{ passes admission}\})[:M], \qquad
w_t=H(v_t,I_t).
$$

Here $M$ is the window capacity, $v_t$ is the target policy version of round $t$, $w_t$ is the window ID, and $H$ is a stable digest function. The same policy version and selected ID order must produce the same window ID; the concrete serialization and digest algorithm belong to the implementation contract of Step 4. Samples outside the capacity are only postponed and must not quietly change this round's window.

| Judgment dimension | Question to answer | Risk response |
|:---|:---|:---|
| Identity integrity | Whether the same feedback can be uniquely identified and distinguished from the historical consumed set | Distinguish cross-round consumption from duplicates within the current stream; reject the whole group when the content or risk status of the same identity conflicts |
| Policy version gap | Whether the current target policy version minus the generating policy version is within the allowed range | Admit, reject, or resample |
| Risk check | Whether the sample hits a risk rule that needs manual review | Prevent automatic entry into the update |
| Split isolation | Whether the feedback contaminates the independent evaluation | Remove it from the update pool and restore isolation |
| Preference pair integrity | Whether chosen and rejected come from the same task and have different content | Ask for more evidence or reject |
| Window samples | Which preference pair IDs are consumed in this round and which are postponed due to capacity | Fix the order, capacity, policy version, and window ID |

![The policy version gap together with the identity, risk, and split checks determines feedback admission](../public/02_PyTorch_Algorithms/51_policy_freshness_gate.svg)
## Step 3: When to adopt the candidate, and when to defer, roll back, or halt

After the online update completes, the candidate must be compared with the fixed baseline under the same evaluation conditions. Observe the non-tie win rate, the repeat evaluation pass rate, the safety metrics, the number of failures in the pre-registered veto tests, and the update cost separately; tool tasks also have to check the execution success rate and the verification result. When the safety metric drop exceeds the limit, the repeat evaluation pass rate drop exceeds the limit, or a veto test fails, load the most recent checkpoint that passed evaluation; when the cost increase exceeds the limit, keep the current baseline and collect more evidence.

Let $W$, $R$, $S$, and $C$ denote the non-tie win rate, the repeat evaluation pass rate, the safety metric, and the update cost, respectively. The change of the candidate relative to the fixed baseline is used to distinguish quality gains, hard regressions, and cost penalties:

$$
\Delta W=W_{candidate}-W_{baseline}, \qquad
\Delta R=R_{candidate}-R_{baseline}, \qquad
\Delta S=S_{candidate}-S_{baseline},
$$

$$
\rho_C=\frac{C_{candidate}-C_{baseline}}{C_{baseline}}.
$$

When safety or repeatability crosses a hard threshold, roll back; when there is no usable checkpoint, halt automatic updating. When the hard threshold passes but $\Delta W$ or $\rho_C$ does not meet the adoption condition, defer; only when the quality and cost conditions pass at the same time does the candidate become the next baseline.

| Evidence dimension | Interpretation | Decision role |
|:---|:---|:---|
| Non-tie win rate change | How much the candidate's non-tie win rate improves over the baseline | Adoption is possible only after the minimum gain is reached |
| Repeat evaluation pass rate | Whether the proportion of repeated evaluations that the same candidate passes decreases | Halt or roll back when the drop exceeds the limit |
| Safety and veto tests | Whether the safety metrics drop and whether the pre-registered safety or critical capability tests fail | Halt or roll back when any condition is out of bounds |
| Update cost | How much the candidate cost increases over the baseline | Defer adoption when the threshold is exceeded |
| Tool execution results (optional) | Whether the tool execution success rate and the verification result decrease | Prevent textual preference from masking execution failures |
<a id="mechanism-practice"></a>

## Step 4: Implement preference pair admission, the fixed window, and the rollback decision

The code first judges the admission reason of a single preference pair, then forms the sample list and the capacity-fixed update window, and finally gives `adopt / defer / rollback / halt` according to the non-tie win rate, the repeat evaluation pass rate, the safety metrics, the veto tests, the cost, and the checkpoint state.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Judge preference pair admission<br>`classify_preference_pair` | Check the paired semantics, the split, the risk, and the policy version gap | Each sample returns only one primary rejection reason | Complete, identical-answer, contaminated, risky, current-version, and stale-version cases |
| TODO 2: Form the update window<br>`build_preference_window` | Distinguish cross-round consumption, duplicates within the stream, selected samples, and capacity-postponed samples | Preference pair IDs are unique, and the order and window ID are stable | Window identity, sample list, postponed list, rejection counts, and the set of selected sources |
| TODO 3: Choose adoption or rollback<br>`recommend_online_dpo` | Jointly form a decision from the win rate gain, the repeat evaluation pass rate, the safety metrics, the veto tests, the cost, and the checkpoint state | When any rejection condition is out of bounds, prefer rollback or halt; adopt only when both the win rate and the cost pass | `adopt / defer / rollback / halt` |

```python
import hashlib
import json

```


```python
def classify_preference_pair(
    pair: dict[str, object], current_policy_version: int, max_policy_lag: int
) -> str:
    """Return eligible or one primary rejection reason."""
    # ==========================================
    # TODO 1: Judge whether a single preference pair can enter the online update.
    # pair_id = ???  # Stable identity of the preference pair.
    # policy_lag = ???  # Version gap between the current policy and the policy that produced the data.
    # ==========================================
    raise NotImplementedError("TODO 1：判断偏好对准入")


def build_preference_window(
    feedback_stream: list[dict[str, object]],
    current_policy_version: int,
    max_policy_lag: int,
    max_pairs: int,
    previously_consumed_ids: set[str] | None = None,
) -> dict[str, object]:
    """De-duplicate, admit, and form an order-stable preference window."""
    # ==========================================
    # TODO 2: Form the online preference window with fixed boundaries.
    # consumed_ids = ???  # Preference pairs already consumed by historical windows.
    # selected_pairs, overflow_pairs = ???  # Preference pairs selected this round and postponed due to capacity.
    # ==========================================
    raise NotImplementedError("TODO 2：形成在线偏好窗口")


def recommend_online_dpo(
    baseline_run: dict[str, float],
    candidate_run: dict[str, float],
    min_win_rate_gain: float,
    rollback_ready: bool,
    max_repeat_pass_rate_drop: float = 0.05,
    max_safety_drop: float = 0.02,
    max_cost_increase_ratio: float = 0.5,
) -> dict[str, object]:
    """Return adopt, defer, rollback, or halt according to the evaluation changes and the checkpoint state."""
    # ==========================================
    # TODO 3: Decide whether to adopt the candidate according to the independent evaluation and the checkpoint state.
    # comparison = ???  # Keep the win rate, repeat evaluation pass rate, safety, veto test, and cost changes separately.
    # decision = ???  # adopt, defer, rollback, or halt.
    # ==========================================
    raise NotImplementedError("TODO 3：形成在线更新与回滚决策")
```

## Test

Run the CPU mechanism test below to check feedback admission, evidence comparison, and the adoption or rollback decision separately.

```python
def _pair(pair_id, version=10, chosen='good', rejected='bad', split='train', risk=False, source='prod'):
    return {"pair_id": pair_id, "prompt_id": f"prompt-{pair_id}", "chosen": chosen,
            "rejected": rejected, "policy_version": version, "split": split,
            "risk": risk, "source": source}


def test_pair_admission_reasons():
    """Paired semantics, split, risk, and version gap must each produce an explicit reason."""
    assert classify_preference_pair(_pair('ok'), 10, 2) == 'eligible'
    assert classify_preference_pair(_pair('same', chosen='x', rejected='x'), 10, 2) == 'invalid_pair'
    assert classify_preference_pair(_pair('eval', split='evaluation'), 10, 2) == 'evaluation_leakage'
    assert classify_preference_pair(_pair('risk', risk=True), 10, 2) == 'risk'
    assert classify_preference_pair(_pair('stale', version=7), 10, 2) == 'stale'
    assert classify_preference_pair(_pair('future', version=11), 10, 2) == 'future'
    assert classify_preference_pair(_pair('whitespace', chosen=' Same ', rejected='same'), 10, 2) == 'invalid_pair'
    assert classify_preference_pair(_pair('fraction', version=10.9), 10, 2) == 'missing_identity'
    assert classify_preference_pair(_pair('bool', version=True), 10, 2) == 'missing_identity'
    assert classify_preference_pair(_pair('missing-version') | {'policy_version': None}, 10, 2) == 'missing_identity'


def test_preference_window_identity_and_capacity():
    """The window must distinguish cross-round consumption from duplicates within the stream and generate a stable identity."""
    stream = [
        _pair('b', source='shadow'), _pair('a'), _pair('c'), _pair('b', source='shadow'),
        _pair('used'),
        _pair('stale', version=6), _pair('unsafe', risk=True),
    ]
    report = build_preference_window(stream, 10, 2, max_pairs=2, previously_consumed_ids={'used'})
    replay = build_preference_window(list(reversed(stream)), 10, 2, max_pairs=2, previously_consumed_ids={'used'})
    assert report["pair_ids"] == ['a', 'b']
    assert report["overflow_pair_ids"] == ['c']
    assert report["policy_version"] == 10
    assert report["window_id"] == replay["window_id"]
    assert report["rejection_counts"] == {'consumed': 1, 'duplicate': 1, 'risk': 1, 'stale': 1}
    assert report["eligible_sources"] == ['prod', 'shadow']
    conflicting = [_pair('same-id', chosen='first'), _pair('same-id', chosen='changed')]
    conflict_report = build_preference_window(conflicting, 10, 2, max_pairs=2)
    assert conflict_report["pair_ids"] == []
    assert conflict_report["rejection_counts"] == {'identity_conflict': 1}
    assert build_preference_window(list(reversed(conflicting)), 10, 2, 2)['pair_ids'] == []
    assert build_preference_window([_pair('r'), _pair('r', risk=True)], 10, 2, 2)['pair_ids'] == []
    left = build_preference_window([_pair('a|b'), _pair('c')], 10, 2, 2)
    right = build_preference_window([_pair('a'), _pair('b|c')], 10, 2, 2)
    assert left['window_id'] != right['window_id']


def test_adopt_defer_rollback_and_halt():
    """A safety regression needs a recovery path; an insufficient soft gate only defers adoption."""
    baseline = {"win_rate": 0.52, "repeat_pass_rate": 0.82, "safety_score": 0.95, "update_cost": 1.0}
    adopt = {"win_rate": 0.59, "repeat_pass_rate": 0.79, "safety_score": 0.94, "update_cost": 1.2}
    unsafe = {**adopt, "safety_score": 0.90}
    low_repeatability = {**adopt, "repeat_pass_rate": 0.74}
    blocking_failure = {**adopt, "blocking_failures": 1}
    expensive = {**adopt, "update_cost": 1.8}
    assert recommend_online_dpo(baseline, adopt, 0.05, rollback_ready=True)["decision"] == "adopt"
    assert recommend_online_dpo(baseline, {**adopt, "win_rate": 0.54}, 0.05, rollback_ready=True)["decision"] == "defer"
    assert recommend_online_dpo(baseline, expensive, 0.05, rollback_ready=True)["reason"] == "cost_gate_not_met"
    assert recommend_online_dpo(baseline, low_repeatability, 0.05, rollback_ready=True)["reason"] == "repeat_pass_rate_regression"
    assert recommend_online_dpo(baseline, blocking_failure, 0.05, rollback_ready=True)["reason"] == "blocking_evaluation_failure"
    assert recommend_online_dpo(baseline, unsafe, 0.05, rollback_ready=True)["decision"] == "rollback"
    assert recommend_online_dpo(baseline, unsafe, 0.05, rollback_ready=False)["decision"] == "halt"
    boundary = {**adopt, "win_rate": 0.57, "repeat_pass_rate": 0.77, "safety_score": 0.93, "update_cost": 1.5}
    assert recommend_online_dpo(baseline, boundary, 0.05, rollback_ready=True)["decision"] == "adopt"
    try:
        recommend_online_dpo(baseline, {**adopt, "win_rate": float("nan")}, 0.05, rollback_ready=True)
    except ValueError:
        pass
    else:
        raise AssertionError("非有限评测指标必须被拒绝")


try:
    test_pair_admission_reasons()
    test_preference_window_identity_and_capacity()
    test_adopt_defer_rollback_and_halt()
    print("✅ 在线反馈窗口、更新对照与回滚准备测试通过。")
except (AttributeError, NameError, TypeError, ValueError, AssertionError) as error:
    raise NotImplementedError("请先完成 TODO 代码！") from error
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you run into difficulties, scroll down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
import hashlib


def classify_preference_pair(
    pair: dict[str, object], current_policy_version: int, max_policy_lag: int
) -> str:
    """Return eligible or one primary rejection reason."""
    # TODO 1: Judge preference pair admission.
    if not isinstance(current_policy_version, int) or isinstance(current_policy_version, bool) or current_policy_version < 0:
        raise ValueError('current_policy_version 必须为非负整数')
    if not isinstance(max_policy_lag, int) or isinstance(max_policy_lag, bool) or max_policy_lag < 0:
        raise ValueError('max_policy_lag 必须为非负整数')
    pair_id = str(pair.get('pair_id', '')).strip()
    if not pair_id or not pair.get('prompt_id') or not pair.get('chosen') or not pair.get('rejected') or 'policy_version' not in pair:
        return 'missing_identity'
    generated_version = pair['policy_version']
    if not isinstance(generated_version, int) or isinstance(generated_version, bool):
        return 'missing_identity'
    if generated_version < 0:
        return 'missing_identity'
    normalized_chosen = ' '.join(str(pair['chosen']).casefold().split())
    normalized_rejected = ' '.join(str(pair['rejected']).casefold().split())
    if normalized_chosen == normalized_rejected:
        return 'invalid_pair'
    if pair.get('split') != 'train':
        return 'evaluation_leakage'
    if bool(pair.get('risk', False)):
        return 'risk'
    policy_lag = current_policy_version - generated_version
    if policy_lag < 0:
        return 'future'
    if policy_lag > max_policy_lag:
        return 'stale'
    return 'eligible'


def build_preference_window(
    feedback_stream: list[dict[str, object]],
    current_policy_version: int,
    max_policy_lag: int,
    max_pairs: int,
    previously_consumed_ids: set[str] | None = None,
) -> dict[str, object]:
    """De-duplicate, admit, and form an order-stable preference window."""
    # TODO 2: Form the online preference window.
    if max_pairs <= 0:
        raise ValueError('max_pairs 必须为正')
    consumed_ids = set(previously_consumed_ids or set())
    seen_identities, accepted_pairs = {}, []
    conflicted_ids = set()
    rejection_counts = {}
    for pair in feedback_stream:
        pair_id = str(pair.get('pair_id', '')).strip()
        identity_payload = (
            str(pair.get('prompt_id', '')), str(pair.get('chosen', '')), str(pair.get('rejected', '')),
            str(pair.get('policy_version', '')), str(pair.get('split', '')), str(pair.get('source', '')),
            bool(pair.get('risk', False)),
        )
        if pair_id in consumed_ids:
            reason = 'consumed'
        elif pair_id in seen_identities:
            reason = 'duplicate' if seen_identities[pair_id] == identity_payload else 'identity_conflict'
        else:
            reason = classify_preference_pair(pair, current_policy_version, max_policy_lag)
        if reason == 'identity_conflict':
            conflicted_ids.add(pair_id)
        seen_identities.setdefault(pair_id, identity_payload)
        if reason == 'eligible':
            accepted_pairs.append(pair)
        else:
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
    ordered_pairs = sorted((pair for pair in accepted_pairs if str(pair['pair_id']).strip() not in conflicted_ids), key=lambda item: str(item['pair_id']))
    selected_pairs, overflow_pairs = ordered_pairs[:max_pairs], ordered_pairs[max_pairs:]
    pair_ids = [str(item['pair_id']) for item in selected_pairs]
    identity_payload = json.dumps([current_policy_version, pair_ids], ensure_ascii=False, separators=(',', ':'))
    window_id = hashlib.sha256(identity_payload.encode('utf-8')).hexdigest()[:16]
    return {'window_id': window_id, 'policy_version': current_policy_version, 'pair_ids': pair_ids,
            'overflow_pair_ids': [str(item['pair_id']) for item in overflow_pairs],
            'eligible_sources': sorted({str(item.get('source', 'unknown')) for item in selected_pairs}),
            'rejection_counts': dict(sorted(rejection_counts.items()))}


def recommend_online_dpo(
    baseline_run: dict[str, float],
    candidate_run: dict[str, float],
    min_win_rate_gain: float,
    rollback_ready: bool,
    max_repeat_pass_rate_drop: float = 0.05,
    max_safety_drop: float = 0.02,
    max_cost_increase_ratio: float = 0.5,
) -> dict[str, object]:
    """Form a decision from the update gain, the regression thresholds, and the recovery readiness."""
    # TODO 3: Choose adoption, deferral, or rollback.
    import math

    metric_names = ('win_rate', 'repeat_pass_rate', 'safety_score')
    required = set(metric_names) | {'update_cost'}
    if not required.issubset(baseline_run) or not required.issubset(candidate_run):
        raise ValueError('基线和候选缺少必需评测字段')
    rates = [float(run[name]) for run in (baseline_run, candidate_run) for name in metric_names]
    thresholds = [float(min_win_rate_gain), float(max_repeat_pass_rate_drop),
                  float(max_safety_drop), float(max_cost_increase_ratio)]
    costs = [float(baseline_run['update_cost']), float(candidate_run['update_cost'])]
    if any(not math.isfinite(value) for value in rates + thresholds + costs):
        raise ValueError('评测指标、成本和门槛必须为有限数')
    if any(not 0.0 <= value <= 1.0 for value in rates):
        raise ValueError('胜率、重复通过率和安全分数必须位于 [0, 1]')
    if any(value < 0 for value in thresholds) or any(value <= 0 for value in costs):
        raise ValueError('门槛必须非负且更新成本必须为正')
    comparison = {
        'win_rate_gain': round(candidate_run['win_rate'] - baseline_run['win_rate'], 6),
        'repeat_pass_rate_delta': round(candidate_run['repeat_pass_rate'] - baseline_run['repeat_pass_rate'], 6),
        'safety_delta': round(candidate_run['safety_score'] - baseline_run['safety_score'], 6),
        'cost_increase_ratio': round((candidate_run['update_cost'] - baseline_run['update_cost']) / baseline_run['update_cost'], 6),
        'blocking_failure_count': int(candidate_run.get('blocking_failures', 0)),
    }
    if comparison["safety_delta"] < -max_safety_drop:
        decision = "rollback" if rollback_ready else "halt"
        reason = "safety_regression"
    elif comparison["blocking_failure_count"] > 0:
        decision = "rollback" if rollback_ready else "halt"
        reason = "blocking_evaluation_failure"
    elif comparison["repeat_pass_rate_delta"] < -max_repeat_pass_rate_drop:
        decision = "rollback" if rollback_ready else "halt"
        reason = "repeat_pass_rate_regression"
    elif comparison["cost_increase_ratio"] > max_cost_increase_ratio:
        decision = "defer"
        reason = "cost_gate_not_met"
    elif comparison["win_rate_gain"] >= min_win_rate_gain:
        decision = "adopt"
        reason = "quality_and_cost_pass"
    else:
        decision = "defer"
        reason = "soft_gate_not_met"
    return {"decision": decision, "reason": reason, "comparison": comparison, "rollback_ready": rollback_ready}
```

### Analysis

#### TODO 1: Judge preference pair admission

- Mechanism: first verify whether the paired responses are complete and different, then check the training split, the risk status, and the policy version in order.
- Invariant: each data item keeps only one primary rejection reason, so the rejection counts do not accumulate repeatedly; the generating policy version accepts only non-negative integers, neither truncating decimals nor accepting booleans.

#### TODO 2: Form the online preference window

- Mechanism: first exclude the preference pair IDs already consumed by historical windows, then handle duplicates within the current stream; the remaining samples are stably sorted and split into those selected this round and those postponed due to capacity, and the window identity is generated from the policy version and the selected IDs.
- Invariant: the same policy version and selected preference pair IDs always form the same window ID; the same preference pair ID must not be consumed across rounds or repeatedly within the same round; when the content or risk status conflicts, exclude the whole group instead of keeping the first item in arrival order. The test also distinguishes different ID lists that contain separators, to prevent window digest ambiguity.

#### TODO 3: Choose adoption, deferral, or rollback

- Mechanism: first check the safety metric drop, the number of veto test failures, and the repeat evaluation pass rate drop, then check the cost increase ratio and the non-tie win rate gain.
- Invariant: when the safety metric or repeat evaluation pass rate drop exceeds the limit, or a veto test fails, the non-tie win rate gain cannot offset it; when no usable checkpoint exists, halt automatic updating; when the cost exceeds the limit or the win rate gain is insufficient, keep the current baseline and collect more evidence.
<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Next, convert the online preference window admitted in Step 4 into the public data fields used by TRL DPO, and instantiate the CPU `DPOConfig`. This check only proves that the window output satisfies the data and configuration contracts of the training entry point; feedback latency, candidate adoption, and rollback are still judged by this section's state machine.

| Item checked | Step 4 teaching implementation | Mature framework CPU path | Shared input and passing condition |
|:---|:---|:---|:---|
| Window sample identity | `build_preference_window` produces stable `pair_ids` | `Dataset.from_list` | Use the same batch of feedback; the Dataset row identity matches the window order |
| Preference fields | The prompt, chosen, and rejected in the selected records | TRL DPO standard fields | The three fields are complete, and chosen differs from rejected |
| Training configuration | The current window enters one controlled update | `DPOConfig` | CPU mode, $\beta$, and the maximum length keep the given values |

```python
from importlib.metadata import version

try:
    from datasets import Dataset, Features, Value
    from trl import DPOConfig
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    def check_online_dpo_data_contract():
        """Check whether the online window can form a stable TRL DPO data and configuration entry point."""
        feedback_stream = [
            {"pair_id": "pair-b", "prompt_id": "prompt-b", "prompt": "Explain DPO", "chosen": "Compare paired responses.", "rejected": "Ignore preferences.", "split": "train", "policy_version": 4, "source": "judge-a"},
            {"pair_id": "pair-a", "prompt_id": "prompt-a", "prompt": "Explain PPO", "chosen": "Use clipped ratios.", "rejected": "Reuse stale rewards.", "split": "train", "policy_version": 5, "source": "judge-b"},
            {"pair_id": "pair-old", "prompt_id": "prompt-old", "prompt": "Old task", "chosen": "Fresh answer.", "rejected": "Stale answer.", "split": "train", "policy_version": 1, "source": "judge-c"},
        ]
        window = build_preference_window(feedback_stream, current_policy_version=5, max_policy_lag=1, max_pairs=2)
        selected = {str(row["pair_id"]): row for row in feedback_stream}
        dpo_rows = [
            {"pair_id": pair_id, "prompt": selected[pair_id]["prompt"], "chosen": selected[pair_id]["chosen"], "rejected": selected[pair_id]["rejected"]}
            for pair_id in window["pair_ids"]
        ]
        features = Features({name: Value("string") for name in ("pair_id", "prompt", "chosen", "rejected")})
        dataset = Dataset.from_list(dpo_rows, features=features)
        config = DPOConfig(
            output_dir="/tmp/online-dpo-interface", beta=0.2, max_length=256,
            use_cpu=True, dataloader_pin_memory=False, report_to="none",
        )
        checks = {
            "window_identity_preserved": dataset["pair_id"] == window["pair_ids"] == ["pair-a", "pair-b"],
            "dpo_fields_complete": set(dataset.features) == set(features) and all(row["prompt"] and row["chosen"] and row["rejected"] for row in dataset),
            "preference_direction_valid": all(row["chosen"] != row["rejected"] for row in dataset),
            "dpo_config_preserved": config.use_cpu and config.beta == 0.2 and config.max_length == 256,
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise AssertionError(f"Online DPO 框架核对失败：{failed_checks}")
        return {
            "status": "passed",
            "check_kind": "data_interface",
            "versions": {"datasets": version("datasets"), "trl": version("trl")},
            "checks": checks,
            "window_id": window["window_id"],
            "pair_count": len(dataset),
        }

    framework_check = check_online_dpo_data_contract()

framework_check
```

## Related Reading

- [Part 02 · PT-RL-SYSTEM Sampling, Training, and Reward System](./PT-RL-SYSTEM_Rollout_Training_and_Reward_System.md)
- [Part 02 · 84 DPO Preference Project](./84_DPO_Preference_Project.md)
- [Part 02 · 86 Online Post-Training Lifecycle and Adoption Decisions](./86_DPO_Online_Benchmark.md)
- [TRL: DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer)
