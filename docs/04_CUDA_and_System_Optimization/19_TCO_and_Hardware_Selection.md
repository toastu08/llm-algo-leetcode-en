# 19. TCO and Hardware Selection | 按负载、容量与成本选择硬件

**Difficulty:** Advanced | **Environment:** [CPU-first](#runtime-environment) | **Tags:** `TCO`, `capacity planning`, `SLO`, `hardware selection` | **Audience:** learners who understand performance and resource constraints

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/19_TCO_and_Hardware_Selection.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The device with the lowest quote may not fit the working set, and the device that completes requests fastest may sit idle for long periods. Given three candidate plans, first check capacity, quality, and service requirements, then compare cost on the same business volume; when busy hours or request demand change, re-evaluate the choice. This section gives capacity, service conditions, and cost within the same observation period, compares feasible plans with constructed data, and does not use real device quotes or performance measurements.

<a id="runtime-environment"></a>
## Runtime Environment

Use the [base CPU environment](../guide.md#base-cpu); only the Python standard library is required. The capacity, P99, and qualified throughput in the input are given by the problem; the code does not run models, read bills, or query devices.

## Prerequisite Reading

First unify the basis for cost and business output, then judge which plans can enter the comparison.

- [Part 01 · 33 TCO and Cost Model](../01_Hardware_Math_and_Systems/33_TCO_and_Cost_Model.md): how procurement, energy, operations, and migration make up the cost of the same observation period.
- [18 Implementation Selection](./18_CUDA_vs_Triton_vs_PyTorch.md): when you need to judge whether to rewrite an implementation, distinguish local gains from the full call cost.

## Step 1: How do capacity and service conditions screen out candidates

First fix the model representation, request type, and length distribution, then give the service-level objective (SLO), that is, the threshold of the metrics the service is expected to reach; measured metrics are compared with the target rather than treating the target as an achieved result. In this example, the working-set peak is 22 GiB, with another 4 GiB reserved for runtime headroom not counted in the peak; the quality check must pass, P99 first-response time must not exceed 150 ms, and the actual demand during busy periods is 10 requests/s, abbreviated as QPS. P99 is the 99th percentile of first-response time, used to describe the request latency on the slower side; before comparison, fix the request set, sampling window, and percentile statistic. Capacity and peak must use the same statistical scope, and the 4 GiB is only headroom for this example.

The 12/20 requests per second in the table are the sustained service capability that meets the quality and latency requirements within the validated range, not the actual business volume. The P99 upper bound also belongs to that valid range; when demand exceeds capability, the old P99 cannot continue to be treated as the result under that load. The evidence must also match the model, representation, and request distribution; if any one changes, first mark it as needing re-measurement, and do not infer new conditions from old throughput. For ease of comparison, this example assumes that all actual demand within the valid range is completed as qualified; a real system must separately measure the number of qualified requests.

| Candidate | Device capacity / after reserve deduction | Quality | P99 upper bound within valid range | SLO-qualified capability | Current screening |
| --- | --- | --- | --- | --- | --- |
| A | 24/20 GiB | Not measured | Not measured | Not measured | Insufficient capacity; excluded first |
| B | 32/28 GiB | Passed | 120 ms | 12 requests/s | Meets current requirements |
| C | 48/44 GiB | Passed | 100 ms | 20 requests/s | Meets current requirements |

![First check capacity and evidence applicability, then hand candidates that pass the service conditions to the cost comparison](../public/04_CUDA_and_System_Optimization/19_tco_feasibility_decision.svg)

## Step 2: How does the same business volume convert to unit cost

Total Cost of Ownership (TCO) includes hardware use, host, energy, operations, and adaptation expenses within the same observation period. Here we continue with the simplified linear cost whose basis has already been unified, and no longer compute procurement and depreciation item by item; the fixed cost F already includes the idle baseline, and v is the added cost per busy hour. H is the busy wall-clock hours of a single plan within the 30-day observation period, ranging from 0 to 720, not the cumulative GPU hours of multiple devices.

$$
C(H)=F+vH,\qquad N=qH\times3600,\qquad
C_{\text{per million qualified requests}}=\frac{C(H)}{N}\times10^6.
$$

q is the business request rate actually completed as qualified, not the device's maximum processing capability. In this example, B costs 600 + 2H and C costs 300 + 5H, using the same "cost unit"; when H=100 and q=10, both cost 800 and both produce 3.6 million qualified requests, for a unit cost of about 222.22. If 12 and 20 are used in place of the same business demand, requests that have not yet occurred are counted in the denominator. When H or the business volume is zero, the unit cost is undefined, so keep an empty value rather than filling in zero; when the capacity or service screening does not pass, the plan does not enter this cost ranking either.

## Step 3: How does the cost curve intersection change the choice

Setting the two candidates' costs equal gives 600 + 2H = 300 + 5H, so H=100 hours. At 40 busy hours C is cheaper, and at 200 busy hours B is cheaper; at 100 hours the two tie, and cost alone cannot select a unique plan for you. In general the intersection is $H^*=(F_C-F_B)/(v_B-v_C)$: two lines with the same slope but different fixed costs are parallel, and if the costs are both the same the lines coincide over the whole range; after computing the intersection, also check whether it falls within the observation period.

Cost comparison is always limited to the feasible set. When demand is raised to 15 requests/s, B's existing capability of 12 cannot cover the new demand, while C's 20 still covers it; this judgment depends on the evidence applicability range declared earlier and does not claim that B still has a P99 of 120 ms at 15 requests/s. If the request length, model, or representation changes, both should be re-measured first. When all candidates fail, keep no feasible candidate and the exclusion reasons; when there is no business output, keep the cost but make no unit-cost adoption judgment.

| Busy hours | B: 600 + 2H | C: 300 + 5H | When both are feasible |
| --- | --- | --- | --- |
| 40 hours | 680 | 500 | C costs less |
| 100 hours | 800 | 800 | Tie |
| 200 hours | 1000 | 1300 | B costs less |

## Step 4: Implement screening, same-business-volume cost, and scenario comparison

Complete the local mechanisms in the three functions. Input validation, intersection computation, and report assembly are already provided; `evidence_applies` in a candidate indicates whether the record applies to the current model, representation, and request distribution, not a fact automatically verified by the program. `max_slo_qps` is the qualified capability under the given service conditions, and the cost denominator uses the actual demand; only after screening passes does the scenario comparison call the cost computation.

The tests first create capacity, quality, latency, and capability failures one by one, then check re-measurement needs, cost reversal, ties, zero business volume, and no intersection. Amounts use the given units; ties are handled with a relative tolerance of 1e-12 and an absolute tolerance of 1e-9 for floating-point computation differences, which does not mean a quote difference that is negligible in business terms.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `screen_candidate` | Produce the per-item pass conditions `checks` | Capacity, evidence, quality, P99, and capability are judged separately, including equality boundaries | Single/multiple failures; when capacity is insufficient, no fabricated performance input is required |
| TODO 2 / `comparable_cost` | Produce the total cost, qualified request count, and unit cost | Same observation period, actual business volume, hours to seconds; zero output keeps None | Same cost at 100 hours; a capability change does not change the business denominator |
| TODO 3 / `compare_scenarios` | Produce `decision` | Select only within the feasible set; keep all ties and no-solution/zero-output cases | 40/100/200 hours, 15 requests/s, and evidence invalidation |


```python
import copy
import math

```


```python
def _number(value, name, *, positive=False):
    """Check for a finite non-negative number; reject booleans and implicit string conversion."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name}须为有限{'正' if positive else '非负'}数")
    return value


def _validate_candidate(candidate):
    """Check the resource, cost, and evidence inputs of a constructed plan; does not replace real stress testing."""
    if not isinstance(candidate, dict) or not isinstance(candidate.get("name"), str) or not candidate["name"]:
        raise ValueError("候选须有非空名称")
    for key in ("capacity_gib", "fixed_cost", "busy_cost_per_hour"):
        _number(candidate[key], key)
    if type(candidate["evidence_applies"]) is not bool:
        raise ValueError("evidence_applies须为布尔值")
    if candidate["quality_passed"] is not None and type(candidate["quality_passed"]) is not bool:
        raise ValueError("quality_passed须为布尔值或None")
    for key in ("p99_ms", "max_slo_qps"):
        if candidate[key] is not None:
            _number(candidate[key], key)
    if candidate["evidence_applies"] and any(
            candidate[key] is None for key in ("quality_passed", "p99_ms", "max_slo_qps")):
        raise ValueError("证据适用时须提供完整质量、延迟与合格容量输入")


def _validate_requirements(requirements):
    """Unify the units of capacity, service requirements, and the single-plan observation period."""
    for key in ("peak_gib", "reserve_gib"):
        _number(requirements[key], key)
    for key in ("max_p99_ms", "demand_qps", "period_hours"):
        _number(requirements[key], key, positive=True)


def screen_candidate(candidate, requirements):
    """Judge capacity and evidence applicability first, then screen quality, latency, and qualified service capability."""
    _validate_candidate(candidate)
    _validate_requirements(requirements)
    # TODO 1: Compute the pass conditions item by item; when a performance input is missing, the corresponding condition is False.
    # checks = ???  # Use capacity_gib, peak_gib, reserve_gib, evidence_applies, and the three service metrics.
    checks = None
    if checks is None:
        raise NotImplementedError("TODO 1：填写 checks")
    if not checks["capacity"]:
        return {"status": "ineligible", "reasons": ["capacity"]}
    if not checks["evidence"]:
        return {"status": "needs_retest", "reasons": ["evidence"]}
    failures = [key for key in ("quality", "latency", "throughput") if not checks[key]]
    return {"status": "ineligible" if failures else "eligible", "reasons": failures}


def comparable_cost(candidate, demand_qps, busy_hours, period_hours=720):
    """Compute the cost and actual business output for the same observation period; return None for the unit cost at zero output."""
    _validate_candidate(candidate)
    _number(demand_qps, "demand_qps")
    _number(busy_hours, "busy_hours")
    _number(period_hours, "period_hours", positive=True)
    if busy_hours > period_hours:
        raise ValueError("繁忙小时不能超过单方案观察期")
    # TODO 2: Unify the observation period and the actual business volume; do not use max_slo_qps as the request count.
    # total_cost, qualified_requests, cost_per_million = ???  # F, v, H, actual demand, and 3600 seconds/hour.
    total_cost = None
    qualified_requests = None
    cost_per_million = None
    if total_cost is None or qualified_requests is None:
        raise NotImplementedError("TODO 2：填写成本与合格业务量")
    if qualified_requests > 0 and cost_per_million is None:
        raise NotImplementedError("TODO 2：填写 cost_per_million")
    for name, value in (("total_cost", total_cost), ("qualified_requests", qualified_requests)):
        _number(value, name)
    if cost_per_million is not None:
        _number(cost_per_million, "cost_per_million")
    return {"total_cost": total_cost, "qualified_requests": qualified_requests,
            "cost_per_million": cost_per_million}


def cost_crossover(left, right, period_hours):
    """Find the intersection given linear costs; parallel, coincident, and out-of-range cases are each kept as a separate status."""
    _validate_candidate(left)
    _validate_candidate(right)
    _number(period_hours, "period_hours", positive=True)
    slope_difference = left["busy_cost_per_hour"] - right["busy_cost_per_hour"]
    if slope_difference == 0:
        return {"status": "identical" if left["fixed_cost"] == right["fixed_cost"] else "parallel",
                "busy_hours": None}
    hours = (right["fixed_cost"] - left["fixed_cost"]) / slope_difference
    if not math.isfinite(hours):
        raise ValueError("交点计算超出有限数值范围")
    return {"status": "inside" if 0 <= hours <= period_hours else "outside", "busy_hours": hours}


def compare_scenarios(candidates, requirements, busy_hours):
    """Compare cost only among feasible candidates, keeping no-solution, zero-output, and tie results."""
    _validate_requirements(requirements)
    _number(busy_hours, "busy_hours")
    if busy_hours > requirements["period_hours"]:
        raise ValueError("繁忙小时不能超过观察期")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("候选须为列表或元组")
    for candidate in candidates:
        _validate_candidate(candidate)
    if len({candidate["name"] for candidate in candidates}) != len(candidates):
        raise ValueError("候选名称不能重复")
    screening = {c["name"]: screen_candidate(c, requirements) for c in candidates}
    eligible = [c for c in candidates if screening[c["name"]]["status"] == "eligible"]
    costs = {c["name"]: comparable_cost(c, requirements["demand_qps"], busy_hours,
                                      requirements["period_hours"]) for c in eligible}
    # TODO 3: Handle no feasible candidate, zero output, and cost comparison; keep all tied optimal names.
    # decision = ???  # Use eligible, costs, and busy_hours; judge ties with the given numerical tolerance.
    decision = None
    if decision is None:
        raise NotImplementedError("TODO 3：填写 decision")
    crossings = [{"left": left["name"], "right": right["name"],
                  **cost_crossover(left, right, requirements["period_hours"])}
                 for index, left in enumerate(eligible) for right in eligible[index + 1:]]
    return {**decision, "screening": screening, "costs": costs, "crossings": crossings}

```

## Correctness Tests


```python
def make_tco_case():
    """Construct independent dictionaries each time; the example values are not device quotes or measurements."""
    requirements = {"peak_gib": 22, "reserve_gib": 4, "max_p99_ms": 150,
                    "demand_qps": 10, "period_hours": 720}
    candidates = [
        {"name": "A", "capacity_gib": 24, "quality_passed": None, "p99_ms": None,
         "max_slo_qps": None, "evidence_applies": False, "fixed_cost": 100, "busy_cost_per_hour": 1},
        {"name": "B", "capacity_gib": 32, "quality_passed": True, "p99_ms": 120,
         "max_slo_qps": 12, "evidence_applies": True, "fixed_cost": 600, "busy_cost_per_hour": 2},
        {"name": "C", "capacity_gib": 48, "quality_passed": True, "p99_ms": 100,
         "max_slo_qps": 20, "evidence_applies": True, "fixed_cost": 300, "busy_cost_per_hour": 5},
    ]
    return candidates, requirements


def expect_value_error(call):
    """Invalid input must be rejected before computation; do not catch ordinary assertions to fake a pass."""
    try:
        call()
    except ValueError:
        return
    raise AssertionError("未拒绝非法输入")


def test_tco_selection():
    """Check screening, same-business-volume cost, reversal, and evidence invalidation, and verify that the inputs are unchanged."""
    candidates, requirements = make_tco_case()
    snapshot = copy.deepcopy((candidates, requirements))
    a, b, c = candidates
    assert screen_candidate(a, requirements) == {"status": "ineligible", "reasons": ["capacity"]}
    assert screen_candidate(b, requirements) == {"status": "eligible", "reasons": []}
    boundary = dict(b, capacity_gib=26, p99_ms=150, max_slo_qps=10)
    assert screen_candidate(boundary, requirements)["status"] == "eligible"
    for field, value, reason in (("capacity_gib", 25.9, "capacity"),
                                 ("quality_passed", False, "quality"),
                                 ("p99_ms", 150.1, "latency"), ("max_slo_qps", 9.9, "throughput")):
        assert reason in screen_candidate(dict(boundary, **{field: value}), requirements)["reasons"]
    multiple = dict(b, quality_passed=False, p99_ms=200, max_slo_qps=1)
    assert screen_candidate(multiple, requirements)["reasons"] == ["quality", "latency", "throughput"]
    assert screen_candidate(dict(b, evidence_applies=False), requirements) == {
        "status": "needs_retest", "reasons": ["evidence"]}

    b_cost = comparable_cost(b, 10, 100)
    c_cost = comparable_cost(c, 10, 100)
    assert b_cost["total_cost"] == c_cost["total_cost"] == 800
    assert b_cost["qualified_requests"] == c_cost["qualified_requests"] == 3_600_000
    assert math.isclose(b_cost["cost_per_million"], 222.22222222222223)
    assert comparable_cost(dict(b, max_slo_qps=1000), 10, 100) == b_cost
    assert comparable_cost(b, 10, 0)["cost_per_million"] is None
    assert comparable_cost(b, 0, 100)["cost_per_million"] is None
    assert comparable_cost(b, 10, 720)["qualified_requests"] == 25_920_000

    for hours, selected, status in ((40, ["C"], "selected"), (100, ["B", "C"], "tie"),
                                     (200, ["B"], "selected")):
        report = compare_scenarios(candidates, requirements, hours)
        assert report["selected"] == selected and report["status"] == status, (hours, report)
        assert set(report["costs"]) == {"B", "C"}
        assert report["crossings"] == [{"left": "B", "right": "C", "status": "inside", "busy_hours": 100}]
    assert compare_scenarios(candidates, dict(requirements, demand_qps=15), 100)["selected"] == ["C"]
    report = compare_scenarios([a, dict(b, evidence_applies=False)], requirements, 100)
    assert report["status"] == "no_feasible" and report["selected"] == []
    assert report["screening"]["B"]["status"] == "needs_retest"
    assert compare_scenarios([], requirements, 40)["status"] == "no_feasible"
    assert compare_scenarios(candidates, requirements, 0)["status"] == "no_output"
    assert compare_scenarios([dict(b, fixed_cost=0), dict(c, fixed_cost=0, busy_cost_per_hour=0)],
                             requirements, 40)["selected"] == ["C"]
    assert cost_crossover(b, dict(c, busy_cost_per_hour=2), 720)["status"] == "parallel"
    assert cost_crossover(b, dict(b, name="B2"), 720)["status"] == "identical"
    assert cost_crossover(b, dict(c, fixed_cost=5000), 720)["status"] == "outside"
    assert cost_crossover(b, dict(c, fixed_cost=600), 720) == {"status": "inside", "busy_hours": 0}
    scaled = [dict(item, fixed_cost=item["fixed_cost"] * 10,
                   busy_cost_per_hour=item["busy_cost_per_hour"] * 10) for item in candidates]
    assert compare_scenarios(scaled, requirements, 200)["selected"] == ["B"]
    assert (candidates, requirements) == snapshot

    invalid_cases = [
        lambda: screen_candidate(dict(b, capacity_gib=float("nan")), requirements),
        lambda: screen_candidate(dict(b, quality_passed=1), requirements),
        lambda: screen_candidate(dict(b, p99_ms=None), requirements),
        lambda: screen_candidate(dict(b, evidence_applies=1), requirements),
        lambda: screen_candidate(b, dict(requirements, demand_qps=0)),
        lambda: comparable_cost(b, 10, -1),
        lambda: comparable_cost(b, 10, 721),
        lambda: comparable_cost(b, True, 100),
        lambda: comparable_cost(dict(b, fixed_cost=float("inf")), 10, 100),
        lambda: comparable_cost(b, 10, 100, 0),
        lambda: comparable_cost(b, 1e308, 720),
        lambda: compare_scenarios([b, b], requirements, 40),
        lambda: compare_scenarios(candidates, requirements, float("nan")),
    ]
    for call in invalid_cases:
        expect_value_error(call)
    print({"status": "passed", "scope": "constructed_cpu_decision",
           "screening": "capacity/quality/latency/throughput/evidence",
           "sensitivity_hours": [40, 100, 200], "invalid_cases": len(invalid_cases),
           "hardware_benchmark": "not_run"})


test_tco_selection()

```

---

Complete the problem and check the tests first, then look down at the reference implementation.

## Reference Code and Analysis

### Code


```python
def _number(value, name, *, positive=False):
    """Check for a finite non-negative number; reject booleans and implicit string conversion."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name}须为有限{'正' if positive else '非负'}数")
    return value


def _validate_candidate(candidate):
    """Check the resource, cost, and evidence inputs of a constructed plan; does not replace real stress testing."""
    if not isinstance(candidate, dict) or not isinstance(candidate.get("name"), str) or not candidate["name"]:
        raise ValueError("候选须有非空名称")
    for key in ("capacity_gib", "fixed_cost", "busy_cost_per_hour"):
        _number(candidate[key], key)
    if type(candidate["evidence_applies"]) is not bool:
        raise ValueError("evidence_applies须为布尔值")
    if candidate["quality_passed"] is not None and type(candidate["quality_passed"]) is not bool:
        raise ValueError("quality_passed须为布尔值或None")
    for key in ("p99_ms", "max_slo_qps"):
        if candidate[key] is not None:
            _number(candidate[key], key)
    if candidate["evidence_applies"] and any(
            candidate[key] is None for key in ("quality_passed", "p99_ms", "max_slo_qps")):
        raise ValueError("证据适用时须提供完整质量、延迟与合格容量输入")


def _validate_requirements(requirements):
    """Unify the units of capacity, service requirements, and the single-plan observation period."""
    for key in ("peak_gib", "reserve_gib"):
        _number(requirements[key], key)
    for key in ("max_p99_ms", "demand_qps", "period_hours"):
        _number(requirements[key], key, positive=True)


def screen_candidate(candidate, requirements):
    """Judge capacity and evidence applicability first, then screen quality, latency, and qualified service capability."""
    _validate_candidate(candidate)
    _validate_requirements(requirements)
    # TODO 1: Compute the pass conditions item by item; when a performance input is missing, the corresponding condition is False.
    # checks = ???  # Use capacity_gib, peak_gib, reserve_gib, evidence_applies, and the three service metrics.
    checks = {
        "capacity": candidate["capacity_gib"] - requirements["reserve_gib"] >= requirements["peak_gib"],
        "evidence": candidate["evidence_applies"],
        "quality": candidate["quality_passed"] is True,
        "latency": candidate["p99_ms"] is not None and candidate["p99_ms"] <= requirements["max_p99_ms"],
        "throughput": candidate["max_slo_qps"] is not None and candidate["max_slo_qps"] >= requirements["demand_qps"],
    }
    if checks is None:
        raise NotImplementedError("TODO 1：填写 checks")
    if not checks["capacity"]:
        return {"status": "ineligible", "reasons": ["capacity"]}
    if not checks["evidence"]:
        return {"status": "needs_retest", "reasons": ["evidence"]}
    failures = [key for key in ("quality", "latency", "throughput") if not checks[key]]
    return {"status": "ineligible" if failures else "eligible", "reasons": failures}


def comparable_cost(candidate, demand_qps, busy_hours, period_hours=720):
    """Compute the cost and actual business output for the same observation period; return None for the unit cost at zero output."""
    _validate_candidate(candidate)
    _number(demand_qps, "demand_qps")
    _number(busy_hours, "busy_hours")
    _number(period_hours, "period_hours", positive=True)
    if busy_hours > period_hours:
        raise ValueError("繁忙小时不能超过单方案观察期")
    # TODO 2: Unify the observation period and the actual business volume; do not use max_slo_qps as the request count.
    # total_cost, qualified_requests, cost_per_million = ???  # F, v, H, actual demand, and 3600 seconds/hour.
    total_cost = candidate["fixed_cost"] + candidate["busy_cost_per_hour"] * busy_hours
    qualified_requests = demand_qps * busy_hours * 3600
    cost_per_million = total_cost / qualified_requests * 1e6 if qualified_requests > 0 else None
    if total_cost is None or qualified_requests is None:
        raise NotImplementedError("TODO 2：填写成本与合格业务量")
    if qualified_requests > 0 and cost_per_million is None:
        raise NotImplementedError("TODO 2：填写 cost_per_million")
    for name, value in (("total_cost", total_cost), ("qualified_requests", qualified_requests)):
        _number(value, name)
    if cost_per_million is not None:
        _number(cost_per_million, "cost_per_million")
    return {"total_cost": total_cost, "qualified_requests": qualified_requests,
            "cost_per_million": cost_per_million}


def cost_crossover(left, right, period_hours):
    """Find the intersection given linear costs; parallel, coincident, and out-of-range cases are each kept as a separate status."""
    _validate_candidate(left)
    _validate_candidate(right)
    _number(period_hours, "period_hours", positive=True)
    slope_difference = left["busy_cost_per_hour"] - right["busy_cost_per_hour"]
    if slope_difference == 0:
        return {"status": "identical" if left["fixed_cost"] == right["fixed_cost"] else "parallel",
                "busy_hours": None}
    hours = (right["fixed_cost"] - left["fixed_cost"]) / slope_difference
    if not math.isfinite(hours):
        raise ValueError("交点计算超出有限数值范围")
    return {"status": "inside" if 0 <= hours <= period_hours else "outside", "busy_hours": hours}


def compare_scenarios(candidates, requirements, busy_hours):
    """Compare cost only among feasible candidates, keeping no-solution, zero-output, and tie results."""
    _validate_requirements(requirements)
    _number(busy_hours, "busy_hours")
    if busy_hours > requirements["period_hours"]:
        raise ValueError("繁忙小时不能超过观察期")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("候选须为列表或元组")
    for candidate in candidates:
        _validate_candidate(candidate)
    if len({candidate["name"] for candidate in candidates}) != len(candidates):
        raise ValueError("候选名称不能重复")
    screening = {c["name"]: screen_candidate(c, requirements) for c in candidates}
    eligible = [c for c in candidates if screening[c["name"]]["status"] == "eligible"]
    costs = {c["name"]: comparable_cost(c, requirements["demand_qps"], busy_hours,
                                      requirements["period_hours"]) for c in eligible}
    # TODO 3: Handle no feasible candidate, zero output, and cost comparison; keep all tied optimal names.
    # decision = ???  # Use eligible, costs, and busy_hours; judge ties with the given numerical tolerance.
    if not eligible:
        decision = {"status": "no_feasible", "selected": []}
    elif busy_hours == 0:
        decision = {"status": "no_output", "selected": []}
    else:
        minimum = min(row["cost_per_million"] for row in costs.values())
        selected = [name for name, row in costs.items()
                    if math.isclose(row["cost_per_million"], minimum, rel_tol=1e-12, abs_tol=1e-9)]
        decision = {"status": "tie" if len(selected) > 1 else "selected", "selected": selected}
    if decision is None:
        raise NotImplementedError("TODO 3：填写 decision")
    crossings = [{"left": left["name"], "right": right["name"],
                  **cost_crossover(left, right, requirements["period_hours"])}
                 for index, left in enumerate(eligible) for right in eligible[index + 1:]]
    return {**decision, "screening": screening, "costs": costs, "crossings": crossings}

```

### Analysis

#### TODO 1: Separate runnable, re-measurable, and adoptable

- After deducting the reserve, capacity must cover the working set; after capacity passes, judge evidence applicability, and finally check quality, P99, and qualified capability, keeping all failure reasons for the service conditions.
- The boundary sample should pass at 26 GiB capacity, 150 ms P99, and 10 requests/s; the per-item failure and evidence-invalidation cases distinguish "not adoptable" from "needs re-measurement," instead of sending everything into the cost ranking.

#### TODO 2: Normalize by the qualified requests that actually occur

- Fixed cost plus the added cost of busy hours gives the total, and the request count uses the actual demand multiplied by busy hours and then by 3600. The capability upper bound is used only for screening, not as the actual business denominator; at zero output the unit cost is `None`.
- At 100 hours and 10 requests/s, both plans have a cost of 800 and 3.6 million requests; changing the capability upper bound to 1000 should still give the same cost result, which can reveal the error of using capability in place of business volume.

#### TODO 3: Compare only within the feasible set and keep undecided branches

- When there is no feasible plan, keep no solution; when there is a plan but zero busy hours, keep zero output; other scenarios compare the unit cost and return all tied names within tolerance, rather than arbitrarily choosing one by input order.
- 40/100/200 hours select C, a tie, and B respectively; when demand rises to 15 only C is feasible, and when evidence is invalid the old plan is excluded. These constructed scenarios check the connection between screening and cost comparison and do not constitute a real device selection conclusion.


## Related Reading

When replacing the constructed conditions with real plans, check the device support scope and the definition of the service metrics separately.

- [Part 01 · 34 Heterogeneous Accelerators and Runtime Constraints](../01_Hardware_Math_and_Systems/34_Heterogeneous_Accelerators_and_Runtime_Constraints.md): device capabilities, software paths, and migration conditions.
- [Google SRE: Service Level Objectives](https://sre.google/sre-book/service-level-objectives/): distinguish actual metrics from target thresholds, and read why latency percentiles cannot be replaced by averages.
