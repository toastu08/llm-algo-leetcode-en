# 16. DeepSpeed Zero Config | ZeRO 分片与卸载配置

**Difficulty:** Advanced | **Environment:** [CPU-first](#runtime-environment) | **Tags:** `DeepSpeed`, `ZeRO`, `CPU Offload` | **Audience:** learners who understand training states and collective communication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/16_DeepSpeed_Zero_Config.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The optimizer state has already been sharded, so why might every rank still hold the full parameters? Both are labeled CPU offload, so what changes when the optimizer is offloaded versus when the model parameters are offloaded?

The ZeRO stage determines which states are sharded, and the offload options determine where the related states reside. First compare the ownership of parameters, gradients, and optimizer states along these two dimensions, then check which CPU offload combinations satisfy the requirements.

<a id="runtime-environment"></a>
## Runtime Environment

- **Basic exercise:** use the [basic CPU environment](../guide.md#base-cpu) to run the [exercises and tests](#mechanism-practice). The Python standard library generates and checks the configuration subset defined on this page; no GPU or DeepSpeed is required.
- **Framework check:** use an existing, separate environment that contains DeepSpeed and go to the [config parsing check](#framework-check). Environment selection and commands are in the [Quickstart](../topic_discussion/operator_optimization/quickstart.md#zero-config-check); here only config parsing is called, two GPUs are not required, and the training process group is not initialized. If dependencies are missing, skip explicitly; if installed but import or parsing fails, raise an error.

## Prerequisite Reading

First understand the training states, then distinguish how collective operations change data ownership.

- [Part 02 · 27 ZeRO State Sharding](../02_PyTorch_Algorithms/27_ZeRO_Optimizer_Sim.md): the sharding scope of parameters, gradients, and optimizer states.
- [13 Collective Communication](./13_Distributed_Communication_Primitives.md): the results of rank, reduction, and gather.

## Step 1: Which states does the stage change ownership of

In ordinary data parallelism, every rank keeps the full parameters, gradients, and optimizer states; optimizer states include the statistics needed for the update and are not equal to the model parameters themselves. ZeRO-1 shards the optimizer states, ZeRO-2 additionally shards the reduced gradients, and ZeRO-3 further shards the parameters. stage 0 means this set of ZeRO sharding is not enabled.

Taking two ranks as an example, split the states into two shards A and B by their corresponding model positions. In ZeRO-2, rank0 is responsible for the gradients and optimizer states of A and rank1 for B, but both still have the full parameters. After switching to ZeRO-3, the parameters are also sharded by these two positions, and the parameters needed to compute a layer are gathered according to the implementation requirements. Sharding does not mean that only half of the full model is occupied at every moment; gather buffers, activations, and temporary workspaces still affect the peak.

![State ownership in ZeRO-2 and ZeRO-3](../public/04_CUDA_and_System_Optimization/zero_stage_state_ownership.svg)

## Step 2: Sharding and CPU offload are two separate choices

Sharding describes "which rank is responsible for which part", and offload describes "which kind of device the related states reside on". The CPU optimizer offload path puts the optimizer states and the update computation on the CPU; where the model parameters reside is controlled by the separate parameter offload option.

For example, after a ZeRO-2 configuration enables CPU optimizer offload, the GPU still has to keep the full low-precision model parameters and complete the forward and backward computations; the CPU update, host memory, data movement, and communication all contribute to the actual cost. Parameter offload also requires the sharding and on-demand loading arrangement of ZeRO-3. The field meanings and applicable stages follow the [DeepSpeed ZeRO configuration documentation](https://deepspeed.readthedocs.io/en/stable/zero3.html). `overlap_comm` requests that gradient reduction overlap with the backward computation, and `pin_memory` selects pinned host memory. The former changes the time arrangement and the latter changes the host transfer conditions; the actual effect is checked through the communication timeline, effective transfer behavior, and whole-step time.

![Comparing CPU offload residency locations under fixed ZeRO-3 ownership](../public/04_CUDA_and_System_Optimization/16_zero3_cpu_residency_choices.svg)

## Step 3: Which offload combinations must be rejected

The configuration subset in this section only chooses no offload or offload to CPU: optimizer offload corresponds to stages 1–3, and parameter offload corresponds only to stage 3. NVMe is a protocol for accessing non-volatile storage; extending to NVMe offload also requires specifying the storage path, buffers, and corresponding runtime environment.

For example, stage 2 can be configured with CPU optimizer offload, while parameter offload requires stage 3; invalid combinations should raise an explicit error. stage 3 keeps parameter sharding whether or not parameter offload is enabled, and the two choices control ownership and residency location separately.

| Choice | Relationship checked in this section | Still requires a real run to check |
| --- | --- | --- |
| stage 0, no offload | ZeRO sharding is not enabled | Full training configuration and optimizer |
| stage 1/2, CPU optimizer offload | Sharded objects include optimizer states | CPU update, memory, and movement cost |
| stage 3, CPU parameter offload | Sharded objects include parameters | On-demand loading, gather, and residency peak |
| overlap_comm / pin_memory switches | Boolean input and correct field positions | Communication timeline and effective transfer behavior |

<a id="mechanism-practice"></a>

## Step 4: Generate and check the sharding and CPU offload configuration

The skeleton provides the input checks and dictionary assembly. Complete the shard set for each stage, the optimizer offload fields, and the parameter offload fields; an offload that is not enabled emits no corresponding field. The default call keeps ZeRO-2 with CPU optimizer offload, and other combinations are selected through explicit arguments.

The tests check the state relationships for stages 0–3, switch combinations, invalid requests, independent returned dictionaries, and the JSON round trip. They verify the configuration subset defined in this section and do not call the DeepSpeed schema or training engine.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `zero_partitioned_states` | Compute `partitioned_states` | The stage adds optimizer, gradients, and parameters step by step | The exact sets for the four stages and invalid stages |
| TODO 2 / `build_zero_config` | Generate `optimizer_fields` | Set CPU and pin_memory when enabled, otherwise empty | Stages 1–3, switch propagation, and returned-value independence |
| TODO 3 / `build_zero_config` | Generate `parameter_fields` | Generated only when parameter offload is requested | Stage 3 combinations; requests at stages 0–2 are rejected |


```python
import json

```


```python
def zero_partitioned_states(stage):
    """Return the sharded objects for a stage; this is the semantic model of this section and does not call DeepSpeed."""
    if isinstance(stage, bool) or not isinstance(stage, int) or stage not in (0, 1, 2, 3):
        raise ValueError("stage must be an integer from 0 to 3")
    # TODO 1: partitioned_states; use stage to select the set of optimizer, gradients, and parameters.
    partitioned_states = None
    if partitioned_states is None:
        raise NotImplementedError("请完成 TODO 1：partitioned_states")
    return partitioned_states


def build_zero_config(stage=2, optimizer_offload=True, parameter_offload=False,
                      overlap_comm=True, pin_memory=True):
    """Generate a zero_optimization fragment with no offload / CPU offload and check the sharding combination."""
    states = zero_partitioned_states(stage)
    flags = (optimizer_offload, parameter_offload, overlap_comm, pin_memory)
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("offload, overlap and pin_memory flags must be bool")
    if optimizer_offload and "optimizer" not in states:
        raise ValueError("optimizer offload requires ZeRO stage 1, 2 or 3")
    if parameter_offload and "parameters" not in states:
        raise ValueError("parameter offload requires ZeRO stage 3")
    # TODO 2: optimizer_fields; include offload_optimizer when enabled, otherwise return an empty dictionary.
    optimizer_fields = None
    if optimizer_fields is None:
        raise NotImplementedError("请完成 TODO 2：optimizer_fields")
    # TODO 3: parameter_fields; include offload_param when enabled, otherwise return an empty dictionary.
    parameter_fields = None
    if parameter_fields is None:
        raise NotImplementedError("请完成 TODO 3：parameter_fields")
    return {"stage": stage, "overlap_comm": overlap_comm,
            "contiguous_gradients": True, **optimizer_fields, **parameter_fields}

```

## Tests


```python
def test_zero_config():
    """Check the four sharding relationships, 36 valid configurations, invalid combinations, and dictionary independence."""
    expected_states = [set(), {"optimizer"}, {"optimizer", "gradients"},
                       {"optimizer", "gradients", "parameters"}]
    for stage, expected in enumerate(expected_states):
        assert zero_partitioned_states(stage) == expected
    valid_cases = 0
    for stage in range(4):
        for optimizer in (False, True):
            for parameters in (False, True):
                if (optimizer and stage == 0) or (parameters and stage != 3):
                    continue
                for overlap in (False, True):
                    for pinned in (False, True):
                        config = build_zero_config(stage, optimizer, parameters, overlap, pinned)
                        expected = {"stage": stage, "overlap_comm": overlap,
                                    "contiguous_gradients": True}
                        if optimizer:
                            expected["offload_optimizer"] = {"device": "cpu", "pin_memory": pinned}
                        if parameters:
                            expected["offload_param"] = {"device": "cpu", "pin_memory": pinned}
                        assert config == expected
                        assert json.loads(json.dumps({"zero_optimization": config})) == {
                            "zero_optimization": expected}
                        valid_cases += 1
    invalid = [{"stage": value} for value in (-1, 4, True, 2.0, "2", None)]
    invalid += [{"stage": 0, "optimizer_offload": True}]
    invalid += [{"stage": stage, "optimizer_offload": False, "parameter_offload": True}
                for stage in (0, 1, 2)]
    invalid += [{key: value} for key in ("optimizer_offload", "parameter_offload",
                                       "overlap_comm", "pin_memory")
                for value in (0, 1, "true", None)]
    for kwargs in invalid:
        try:
            build_zero_config(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError: {kwargs}")
    first, second = build_zero_config(), build_zero_config()
    first["offload_optimizer"]["pin_memory"] = False
    assert second["offload_optimizer"]["pin_memory"] is True
    assert build_zero_config()["stage"] == 2
    assert valid_cases == 36
    print({"status": "passed", "state_cases": 4, "valid_configs": valid_cases,
           "invalid_cases": len(invalid), "framework_execution": "not_run"})


test_zero_config()

```

## Reference Code and Analysis

### Code


```python
def zero_partitioned_states(stage):
    """Return the sharded objects for a stage; this is the semantic model of this section and does not call DeepSpeed."""
    if isinstance(stage, bool) or not isinstance(stage, int) or stage not in (0, 1, 2, 3):
        raise ValueError("stage must be an integer from 0 to 3")
    # TODO 1: partitioned_states; use stage to select the set of optimizer, gradients, and parameters.
    partitioned_states = (frozenset(), frozenset({"optimizer"}),
                          frozenset({"optimizer", "gradients"}),
                          frozenset({"optimizer", "gradients", "parameters"}))[stage]
    if partitioned_states is None:
        raise NotImplementedError("请完成 TODO 1：partitioned_states")
    return partitioned_states


def build_zero_config(stage=2, optimizer_offload=True, parameter_offload=False,
                      overlap_comm=True, pin_memory=True):
    """Generate a zero_optimization fragment with no offload / CPU offload and check the sharding combination."""
    states = zero_partitioned_states(stage)
    flags = (optimizer_offload, parameter_offload, overlap_comm, pin_memory)
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("offload, overlap and pin_memory flags must be bool")
    if optimizer_offload and "optimizer" not in states:
        raise ValueError("optimizer offload requires ZeRO stage 1, 2 or 3")
    if parameter_offload and "parameters" not in states:
        raise ValueError("parameter offload requires ZeRO stage 3")
    # TODO 2: optimizer_fields; include offload_optimizer when enabled, otherwise return an empty dictionary.
    optimizer_fields = ({"offload_optimizer": {"device": "cpu", "pin_memory": pin_memory}}
                        if optimizer_offload else {})
    if optimizer_fields is None:
        raise NotImplementedError("请完成 TODO 2：optimizer_fields")
    # TODO 3: parameter_fields; include offload_param when enabled, otherwise return an empty dictionary.
    parameter_fields = ({"offload_param": {"device": "cpu", "pin_memory": pin_memory}}
                        if parameter_offload else {})
    if parameter_fields is None:
        raise NotImplementedError("请完成 TODO 3：parameter_fields")
    return {"stage": stage, "overlap_comm": overlap_comm,
            "contiguous_gradients": True, **optimizer_fields, **parameter_fields}

```

### Analysis

#### TODO 1: Accumulate the sharded objects by stage

- stage 0 shards nothing, and stages 1, 2, and 3 add optimizer states, gradients, and parameters in turn; the immutable sets represent the objects each stage is responsible for sharding and are used by the later validity checks.
- The four exact-set assertions distinguish stage 2 from stage 3 and prevent every stage from being treated as having sharded parameters; the invalid offload requests check whether a wrong set lets an unsupported combination through.

#### TODO 2: Generate the optimizer offload fields only when requested

- When enabled, return a separate `offload_optimizer` field with device cpu and forward `pin_memory`; when disabled it is empty, so a default value cannot accidentally enable offload.
- The combinations across stages and the pinned-memory switch check whether the fields change with the input; modifying one returned value and then comparing the other result checks that the configuration shares no mutable dictionary.

#### TODO 3: Keep parameter offload separate from optimizer offload

- Parameter offload uses `offload_param` and requires the shard set to include parameters; it is an independent choice from optimizer offload and does not share a switch.
- The four offload combinations at stage 3 and the invalid requests at stages 0–2 check field independence and applicability. The JSON round trip only checks serialization and does not mean DeepSpeed has parsed the configuration or run training.


<a id="framework-check"></a>

## Framework Conformance Check (Optional)

A standard-library dictionary being serializable does not mean the framework has read these fields. This section hands the 36 valid configurations to DeepSpeed's `get_zero_config` and compares the stage, the two kinds of offload, pinning, and the communication overlap switch; only explicit fields are checked, and other framework defaults are not pinned down. Entry point and field basis are in the [DeepSpeed ZeRO configuration documentation](https://deepspeed.readthedocs.io/en/stable/zero3.html#zero-configurations).

Run the completed implementation or the reference code first, then run this unit; the command-line tester automatically selects the reference implementation. Malformed input should be rejected by the schema, while the cross-stage restrictions of stage and offload record this page's policy and the framework behavior separately: even if the framework accepts the fields, that does not mean the optimizer, sharding, or real training has been checked. The current environment lacks DeepSpeed, so the parsing status is not executed; no GPU or training result records are produced.

| Check item | Comparison in this section | Framework entry point | Acceptance and evidence |
| --- | --- | --- | --- |
| Valid configuration | Stages 0–3, two kinds of CPU offload, overlap_comm and pin_memory combinations | `get_zero_config` | Explicit fields match for the 36 configurations, and caller input is unchanged |
| Malformed input | Out-of-range stage, unsupported device, unknown field | DeepSpeed configuration schema | The three kinds of request raise ValidationError, and other exceptions remain failures |
| Cross-stage conditions | stage 0 optimizer offload, stage 2 parameter offload | This page's policy and framework parsing run separately | Rejected here; framework accept / reject is shown separately, and training feasibility is not inferred |


```python
def _check_zero_parser(parse_zero):
    """Compare parsed fields configuration by configuration, and distinguish schema rejection from this page's stage policy."""
    import copy
    from pydantic import ValidationError

    def selected_fields(parsed):
        """Compare only the fields this page explicitly controls, without constraining other framework defaults."""
        result = {"stage": int(parsed.stage),
                  "overlap_comm": parsed.overlap_comm,
                  "contiguous_gradients": parsed.contiguous_gradients}
        for key in ("offload_optimizer", "offload_param"):
            nested = getattr(parsed, key)
            if nested is not None:
                result[key] = {"device": getattr(nested.device, "value", nested.device),
                               "pin_memory": nested.pin_memory}
        return result

    parsed_rows = []
    for stage in range(4):
        for optimizer in (False, True):
            for parameters in (False, True):
                if (optimizer and stage == 0) or (parameters and stage != 3):
                    continue
                for overlap in (False, True):
                    for pinned in (False, True):
                        config = build_zero_config(stage, optimizer, parameters, overlap, pinned)
                        wrapped = {"zero_optimization": config}
                        before = copy.deepcopy(wrapped)
                        parsed = parse_zero(wrapped)
                        actual = selected_fields(parsed)
                        if actual != config:
                            raise AssertionError(f"解析后显式字段改变：{config!r} -> {actual!r}")
                        if wrapped != before:
                            raise AssertionError("解析改写了调用方配置")
                        parsed_rows.append({"requested": config, "parsed": actual})
    if len(parsed_rows) != 36:
        raise AssertionError("合法配置覆盖不完整")

    malformed = [
        ("stage_out_of_range", {"stage": 4}),
        ("unsupported_offload_device",
         {"stage": 3, "offload_param": {"device": "cuda"}}),
        ("unknown_field", {"stage": 2, "tutorial_unknown_field": True}),
    ]
    rejected = []
    for name, config in malformed:
        try:
            parse_zero({"zero_optimization": config})
        except ValidationError:
            rejected.append(name)
        else:
            raise AssertionError(f"schema未拒绝约定的格式错误：{name}")

    # Do not require the schema to validate every runtime condition of stage and offload; record each one's actual behavior separately.
    cross_stage = [
        ({"stage": 0, "optimizer_offload": True},
         {"stage": 0, "offload_optimizer": {"device": "cpu", "pin_memory": True}}),
        ({"stage": 2, "parameter_offload": True},
         {"stage": 2, "offload_param": {"device": "cpu", "pin_memory": True}}),
    ]
    observations = []
    for local_request, config in cross_stage:
        try:
            build_zero_config(**local_request)
        except ValueError:
            pass
        else:
            raise AssertionError("本页策略未拒绝不支持的stage组合")
        try:
            parsed = parse_zero({"zero_optimization": config})
        except ValidationError:
            outcome, fields = "rejected_by_schema", None
        else:
            outcome, fields = "accepted_by_schema_only", selected_fields(parsed)
        observations.append({"requested": config, "local_policy": "rejected",
                             "framework_outcome": outcome, "parsed": fields})
    return {
        "checks": {"explicit_fields_preserved": True, "caller_input_unchanged": True,
                   "legal_subset_covered": True, "malformed_configs_rejected": True,
                   "cross_stage_local_policy_enforced": True},
        "valid_config_count": len(parsed_rows), "parsed_rows": parsed_rows,
        "schema_rejections": rejected, "cross_stage_observations": observations,
    }


def check_zero_framework_conformance():
    """Check this page's configuration against the DeepSpeed ZeRO parsed fields without starting training or a process group."""
    import importlib.metadata
    import importlib.util
    import platform

    if importlib.util.find_spec("deepspeed") is None:
        try:
            importlib.metadata.version("deepspeed")
        except importlib.metadata.PackageNotFoundError:
            return {"status": "skipped", "reason": "deepspeed_not_installed",
                    "evidence_scope": "zero_config_parsing", "training_execution": "not_run"}
        raise ImportError("发现DeepSpeed元数据但缺少模块，请检查目标环境")
    # If installed but the import or parsing fails, raise an error directly; do not downgrade it to a missing-dependency skip.
    from deepspeed.runtime.zero.config import get_zero_config

    details = _check_zero_parser(get_zero_config)
    return {"status": "passed", "check_kind": "framework_conformance",
            "evidence_scope": "zero_config_parsing",
            "versions": {name: importlib.metadata.version(name)
                         for name in ("deepspeed", "pydantic", "torch")},
            "python": platform.python_version(), "training_execution": "not_run",
            "process_group_created_by_check": False, **details}


framework_check = check_zero_framework_conformance()
if framework_check["status"] == "skipped":
    print("SKIPPED: 当前环境未安装DeepSpeed；CPU题目不受影响，框架解析尚未执行。")
else:
    print({"status": framework_check["status"], "scope": framework_check["evidence_scope"],
           "versions": framework_check["versions"], "checks": framework_check["checks"],
           "valid_config_count": framework_check["valid_config_count"],
           "schema_rejections": framework_check["schema_rejections"],
           "cross_stage_observations": framework_check["cross_stage_observations"],
           "training_execution": framework_check["training_execution"]})

```

## Related Reading

After the configuration explains the residency choices, estimate the movement cost next and check the actual fields of the target framework.

- [17 CPU / NVMe Offload](./17_Heterogeneous_Training_CPU_Offload_NVMe_Offload.md): data path, bandwidth, and hideable time.
- [DeepSpeed ZeRO configuration](https://deepspeed.readthedocs.io/en/stable/zero3.html): applicability conditions for stage, optimizer, and parameter offload.
