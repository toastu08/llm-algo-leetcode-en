# INF-EXECUTION-DISPATCH. Inference Fusion and Backend Dispatch | 推理融合与后端分派

**Difficulty:** Medium | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `fusion`, `execution dispatch`, `fallback` | **Audience:** readers who understand the model forward computation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-EXECUTION-DISPATCH_Inference_Fusion_and_Backend_Dispatch.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

For example, a residual addition followed by RMSNorm can be executed operator by operator immediately (eager), merged by a compiling backend, or dispatched directly to a dedicated compute kernel. A backend is the implementation responsible for receiving and executing this computation. A fusable pattern appearing in the graph is only a candidate; the input shape, data type, device, and backend capability together determine the actual path. After this section, you will be able to identify candidates from an operator sequence, explain why a backend accepts or rejects one, and use runtime evidence to distinguish "compiled successfully" from "hit the specific fused kernel".

<a id="runtime-environment"></a>

## Runtime Environment

The basic exercise uses [BASE-CPU](../guide.md#base-cpu) and does not require a GPU. The single-GPU experiment in Step 5 uses [INF-CUDA-MECHANISM](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart) and is run separately from the CPU exercise.

## Prerequisite Reading

First understand why intermediate tensors incur read/write overhead, then observe how an execution backend chooses a fusion path.

- [20. FlashAttention Sim](./20_FlashAttention_Sim.md)
- [Part 01 · 19 Operator Fusion Introduction](../01_Hardware_Math_and_Systems/19_Operator_Fusion_Introduction.md)
## Step 1: From the model graph to the actual execution path

A computation graph uses nodes for operators and edges for tensor dependencies. With compilation or pattern dispatch, graph capture collects these operators and dependencies, and pattern recognition then forms fusion candidates; immediate eager execution or an explicit call to a dedicated kernel does not necessarily go through this flow. The graph capture here collects the model computation, not the CUDA Graph capture and replay of GPU work. A candidate enters the compiled graph or a dedicated compute kernel only after passing the capability gate of the execution backend; otherwise it must fall back, and the failure reason is recorded.

| Stage | Main object | Key question |
|---|---|---|
| Model semantics | Attention, MLP, normalization, sampling | Which operators have data dependencies |
| Graph and pattern | Node sequence, tensor shape, data type (dtype) | Whether a stable fusion candidate forms |
| Capability gate | Device, execution backend, compute kernel constraints | Whether the current input can hit the optimized path |
| Execution and evidence | Optimized execution, eager execution, fallback | What actually executed, and why |

![Dispatch chain from the inference graph to the execution path](../public/02_PyTorch_Algorithms/inf_execution_dispatch_overview.svg)
## Step 2: Which patterns are worth forming into fusion candidates

Taking a residual addition followed by RMSNorm as an example, executing them separately requires writing back the addition result and then reading it into the normalization; fusion can keep processing that result inside the same kernel. Fusion may reduce compute kernel launches and intermediate tensor materialization, but it also increases register pressure, compilation constraints, and debugging cost. Candidate identification is responsible for discovering patterns, not for guaranteeing a benefit.

| Pattern | Overhead it may reduce | Common constraint |
|---|---|---|
| QKV projection + RoPE | Intermediate tensor write-back and kernel launches | Attention head layout, position encoding implementation |
| Residual addition + RMSNorm | Reading and writing the residual and the normalization input | Data type, hidden dimension, numerical stability |
| Linear map + SiLU + element-wise multiply | SwiGLU intermediate activation | Tensor shape, registers, quantization format |
| Logits processing + sampling | Multiple small kernel launches | Dynamic policy and random number generator state |

![Fusion candidates and their main constraints](../public/02_PyTorch_Algorithms/inf_execution_dispatch_candidates.svg)
## Step 3: How capability gates decide hits and fallbacks

"Backend installed" and "current candidate executable" are two different things. If any of the pattern, data type, device, sequence length, and dynamic shape conditions is not satisfied, recompilation, a backend switch, or an eager fallback may be triggered. Bucketing groups similar input lengths into a small number of supported shape buckets so that compilation results can be reused; padding and mask handling also carry extra cost. The graph capture result shows whether the compilation path is complete, while the profiling record is used to confirm which operators and kernels actually executed.

| Gate | Passing condition | Action after failure |
|---|---|---|
| Pattern | The backend declares support for the candidate pattern | Try the next backend |
| Data type / device | Supported jointly by the compute kernel and the hardware | Change precision, change path, or fall back |
| Shape | Length and dimensions are within the supported range | Recompile, bucket, or fall back |
| Dynamic shape | The backend can handle the current dynamicity | Fix the shape, split the graph, or run eagerly |
| Execution evidence | Graph capture and profiling agree with the target path | Keep only the capability pre-check conclusion |

## Step 4: Implement candidate identification, capability checks, and execution dispatch

This problem reproduces execution dispatch with ordered operators, a workload, and a backend capability dictionary. The pattern scan, rejection reasons, and fallback report are given; you will complete the longest-pattern priority, the five capability judgments, and backend selection. What is returned here is the choice derived from the capability dictionary, not an actual compilation or kernel hit record; the real path is verified separately in Step 5. The tests cover pattern overlap, a single capability failure, backend priority, and the eager fallback.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Identify fusion candidates<br>`identify_fusion_candidates` | Identify non-overlapping fusion candidates | Longer patterns match first; consumed nodes must not be reused | Competition between long and short patterns, non-overlap, and input with no candidates |
| TODO 2: Check capability gates<br>`evaluate_backend_capability` | Check backend capabilities item by item | Pattern, data type, device, shape, and dynamic shape gates are recorded separately | Supported path and each rejection reason |
| TODO 3: Select the execution path<br>`dispatch_candidate` | Select the first compatible execution path | Select by explicit priority; keep the fallback reasons when all are rejected | Priority, fallback, and actual path records |

```python
from typing import Dict, List, Sequence

```


```python
FUSION_PATTERNS = {
    ('linear_qkv', 'rope'): 'qkv_rope',
    ('residual_add', 'rms_norm'): 'residual_rmsnorm',
    ('linear_gate', 'silu', 'multiply'): 'swiglu',
    ('logits', 'temperature', 'top_k'): 'sampling_chain',
}


def identify_fusion_candidates(ops: Sequence[str]) -> List[Dict[str, object]]:
    """Identify non-overlapping contiguous fusion patterns from a sequence of ordered operators."""
    # ==========================================
    # TODO 1: Let longer patterns take part in matching first, so that short patterns do not consume nodes early.
    # ==========================================
    # ordered_patterns = ???  # (ops, name) list sorted by pattern length in descending order.
    raise NotImplementedError("请完成 TODO 1：ordered_patterns")
    candidates: List[Dict[str, object]] = []
    index = 0
    while index < len(ops):
        matched = None
        for pattern_ops, pattern_name in ordered_patterns:
            end = index + len(pattern_ops)
            if tuple(ops[index:end]) == pattern_ops:
                matched = {
                    'pattern': pattern_name,
                    'start': index,
                    'end': end,
                    'ops': list(pattern_ops),
                }
                break
        if matched is None:
            index += 1
        else:
            candidates.append(matched)
            index = matched['end']
    return candidates


def evaluate_backend_capability(
    candidate: Dict[str, object],
    workload: Dict[str, object],
    backend: Dict[str, object],
) -> Dict[str, object]:
    """Check whether the candidate pattern and the workload satisfy the backend capability constraints."""
    # ==========================================
    # TODO 2: Each variable checks only one kind of backend constraint.
    # ==========================================
    # pattern_supported = ???  # Whether the candidate pattern is in the backend's supported set.
    # dtype_supported = ???  # Whether the workload dtype is supported.
    # device_supported = ???  # Whether the workload device is supported.
    # sequence_supported = ???  # Whether the sequence length does not exceed the backend limit.
    # dynamic_shape_supported = ???  # A static shape always passes; a dynamic shape requires explicit backend support.

    raise NotImplementedError("请完成 TODO 2：五类能力判断")
    checks = {
        'unsupported_pattern': pattern_supported,
        'unsupported_dtype': dtype_supported,
        'unsupported_device': device_supported,
        'sequence_too_long': sequence_supported,
        'dynamic_shape_not_supported': dynamic_shape_supported,
    }
    reasons = [reason for reason, passed in checks.items() if not passed]
    return {
        'backend': str(backend.get('name', 'unknown')),
        'supported': not reasons,
        'reasons': reasons,
    }


def dispatch_candidate(
    candidate: Dict[str, object],
    workload: Dict[str, object],
    backends: List[Dict[str, object]],
) -> Dict[str, object]:
    """Select the first compatible backend; when all fail, fall back to eager and keep the reasons."""
    capability_reports = [
        evaluate_backend_capability(candidate, workload, backend)
        for backend in backends
    ]
    # ==========================================
    # TODO 3: Select the first supported report according to list priority.
    # ==========================================
    # selected = ???  # The first supported item in the capability reports; None when absent.
    raise NotImplementedError("请完成 TODO 3：selected")
    rejected = {
        report['backend']: list(report['reasons'])
        for report in capability_reports
        if not report['supported']
    }
    if selected is not None:
        return {
            'execution_path': selected['backend'],
            'decision': 'optimized',
            'rejected_backends': rejected,
        }
    return {
        'execution_path': 'eager',
        'decision': 'fallback',
        'rejected_backends': rejected,
    }

```

## Tests

The tests verify longest-pattern priority, capability gates, and the eager fallback separately; they do not depend on a GPU or a specific compiling backend.

```python
def test_candidate_identification():
    """Verify contiguous patterns, longest matching, and non-overlapping consumption."""
    ops = ['embedding', 'linear_qkv', 'rope', 'attention', 'residual_add', 'rms_norm', 'linear_gate', 'silu', 'multiply']
    candidates = identify_fusion_candidates(ops)
    assert [item['pattern'] for item in candidates] == ['qkv_rope', 'residual_rmsnorm', 'swiglu']
    assert candidates[0]['start'] == 1 and candidates[0]['end'] == 3
    assert candidates[-1]['ops'] == ['linear_gate', 'silu', 'multiply']


def test_backend_capability_gate():
    """Verify that dtype and dynamic shape independently block a candidate hit."""
    candidate = {'pattern': 'swiglu'}
    workload = {'dtype': 'float16', 'device': 'cuda', 'seq_len': 2048, 'dynamic_shape': False}
    backend = {'name': 'compiled', 'patterns': ['swiglu'], 'dtypes': ['float16'], 'devices': ['cuda'], 'max_seq_len': 4096, 'supports_dynamic_shape': False}
    assert evaluate_backend_capability(candidate, workload, backend)['supported'] is True
    dtype_failure = evaluate_backend_capability(candidate, {**workload, 'dtype': 'float32'}, backend)
    assert dtype_failure['supported'] is False and 'unsupported_dtype' in dtype_failure['reasons']
    dynamic_failure = evaluate_backend_capability(candidate, {**workload, 'dynamic_shape': True}, backend)
    assert 'dynamic_shape_not_supported' in dynamic_failure['reasons']


def test_dispatch_and_fallback():
    """Verify that incompatible backends are skipped and that all failures fall back to eager."""
    candidate = {'pattern': 'qkv_rope'}
    workload = {'dtype': 'float16', 'device': 'cuda', 'seq_len': 1024, 'dynamic_shape': False}
    unsupported = {'name': 'backend-a', 'patterns': ['swiglu'], 'dtypes': ['float16'], 'devices': ['cuda'], 'max_seq_len': 4096, 'supports_dynamic_shape': True}
    supported = {**unsupported, 'name': 'backend-b', 'patterns': ['qkv_rope']}
    selected = dispatch_candidate(candidate, workload, [unsupported, supported])
    assert selected['execution_path'] == 'backend-b'
    assert 'backend-a' in selected['rejected_backends']
    fallback = dispatch_candidate(candidate, workload, [unsupported])
    assert fallback['execution_path'] == 'eager' and fallback['decision'] == 'fallback'


def test_inference_execution_dispatch():
    """Gather the fusion candidate, capability gate, and execution fallback tests."""
    try:
        test_candidate_identification()
        test_backend_capability_gate()
        test_dispatch_and_fallback()
        print('✅ 推理融合与后端分派测试通过：候选、能力门槛和回退均通过。')
    except NotImplementedError:
        raise
    except (NameError, AttributeError, TypeError, ValueError, AssertionError) as error:
        raise NotImplementedError('请先完成 TODO 代码或检查字段名！') from error


test_inference_execution_dispatch()
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code and pass the tests yourself first.<br>
> If you get stuck, look further down at the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
FUSION_PATTERNS = {
    ('linear_qkv', 'rope'): 'qkv_rope',
    ('residual_add', 'rms_norm'): 'residual_rmsnorm',
    ('linear_gate', 'silu', 'multiply'): 'swiglu',
    ('logits', 'temperature', 'top_k'): 'sampling_chain',
}


# TODO 1: Identify non-overlapping fusion candidates.
def identify_fusion_candidates(ops: Sequence[str]) -> List[Dict[str, object]]:
    """Identify non-overlapping contiguous fusion patterns from a sequence of ordered operators."""
    ordered_patterns = sorted(FUSION_PATTERNS.items(), key=lambda item: len(item[0]), reverse=True)
    candidates: List[Dict[str, object]] = []
    index = 0
    while index < len(ops):
        matched = None
        for pattern_ops, pattern_name in ordered_patterns:
            end = index + len(pattern_ops)
            if tuple(ops[index:end]) == pattern_ops:
                matched = {
                    'pattern': pattern_name,
                    'start': index,
                    'end': end,
                    'ops': list(pattern_ops),
                }
                break
        if matched is None:
            index += 1
        else:
            candidates.append(matched)
            index = matched['end']
    return candidates


# TODO 2: Check backend capabilities item by item.
def evaluate_backend_capability(
    candidate: Dict[str, object],
    workload: Dict[str, object],
    backend: Dict[str, object],
) -> Dict[str, object]:
    """Check whether the candidate pattern and the workload satisfy the backend capability constraints."""
    pattern_supported = candidate.get('pattern') in backend.get('patterns', [])
    dtype_supported = workload.get('dtype') in backend.get('dtypes', [])
    device_supported = workload.get('device') in backend.get('devices', [])
    sequence_supported = int(workload.get('seq_len', 0)) <= int(backend.get('max_seq_len', 0))
    dynamic_shape_supported = (
        not bool(workload.get('dynamic_shape', False))
        or bool(backend.get('supports_dynamic_shape', False))
    )
    checks = {
        'unsupported_pattern': pattern_supported,
        'unsupported_dtype': dtype_supported,
        'unsupported_device': device_supported,
        'sequence_too_long': sequence_supported,
        'dynamic_shape_not_supported': dynamic_shape_supported,
    }
    reasons = [reason for reason, passed in checks.items() if not passed]
    return {
        'backend': str(backend.get('name', 'unknown')),
        'supported': not reasons,
        'reasons': reasons,
    }


# TODO 3: Select the first compatible execution path.
def dispatch_candidate(
    candidate: Dict[str, object],
    workload: Dict[str, object],
    backends: List[Dict[str, object]],
) -> Dict[str, object]:
    """Select the first compatible backend; when all fail, fall back to eager and keep the reasons."""
    capability_reports = [
        evaluate_backend_capability(candidate, workload, backend)
        for backend in backends
    ]
    selected = next((report for report in capability_reports if report['supported']), None)
    rejected = {
        report['backend']: list(report['reasons'])
        for report in capability_reports
        if not report['supported']
    }
    if selected is not None:
        return {
            'execution_path': selected['backend'],
            'decision': 'optimized',
            'rejected_backends': rejected,
        }
    return {
        'execution_path': 'eager',
        'decision': 'fallback',
        'rejected_backends': rejected,
    }

```

### Analysis

#### TODO 1: Identify fusion candidates

- Identify contiguous patterns from the ordered operators and try longer candidates first. One operator node can be consumed by only one candidate; after a hit, the cursor moves to the end of the pattern.
- Competition between long and short patterns, non-overlapping consumption, and input with no candidates are each verified by a test.

#### TODO 2: Check capability gates

- The candidate pattern and the workload enter the backend capability check together. The pattern, data type, device, sequence length, and dynamic shape are judged separately, and rejection reasons are kept.
- The supported path and each single capability failure both return a locatable report.

#### TODO 3: Select the execution path

- The backend list expresses explicit priority, and the first path that passes the capability gate is selected. When all candidates fail, it must fall back to eager execution and keep the rejection reason of each backend.
- Priority, the optimized path, and the full fallback each verify the path selected by the capability rule.

## Step 5: GPU mechanism experiment — eager / compile dispatch under shape variation

For environment creation and preflight, see the [Inference Optimization Experiments Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart); for the page and result fields, see the [Inference Optimization Experiment Asset Table](../topic_discussion/inference_optimization/experiment_assets.md). The experiment changes the token count under a fixed data type, hidden dimension, and block depth, and takes a paired eager / `torch.compile` measurement of the same Residual + RMSNorm + SwiGLU computation.

| Comparison target | Fixed condition | Observation evidence |
|---|---|---|
| Path correctness | Same weights, input, and tolerance | Output agreement, compilation failure |
| Shape sensitivity | Data type, hidden dimension, block depth, warmup, and repeat count | Median, P95, speedup |
| Dispatch contract | The CPU problem uses the same pattern, data type, device, and shape conditions | Graph count, graph breaks, main GPU operators, accepted or fallen-back shapes |
| Execution path | The same compiled object triggers compilation or a cache hit by shape | First-call cost, steady-state latency, peak memory |
| Resource cost | Same process and device | Peak allocated memory |

### 5.1 Environment and fixed workload

First create and preflight `INF-CUDA-MECHANISM` according to the [Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart). By default only the plan is registered; for a real run, change only `RUN_MODE` and `RUN_LABEL`, and the remaining configuration together defines the same set of dispatch conditions.


```python
# The GPU experiment is off by default; enable it after the INF-CUDA-MECHANISM preflight passes.
RUN_MODE = 'dry_run'  # Default 'dry_run'; change to 'real_gpu' for a real run.
RUN_LABEL = 'default'  # Default 'default'; for a formal re-measurement use a unique label, so results are not overwritten.
PROFILE_ID = 'INF-CUDA-MECHANISM'  # Default and only supported single-GPU mechanism environment.
WORKLOAD_ID = 'inference-execution-dispatch'  # Stable workload identity.
WORKLOAD_VERSION = 'v3'  # v3 separates the first compilation cost from steady-state execution evidence.
GPU_RESULT_PATH = f'benchmarks/results/inf_execution_dispatch_compile_{RUN_LABEL}.json'

GPU_DTYPE = 'float16'  # Default float16; candidates in the same group must stay consistent.
GPU_TOKEN_COUNTS = [1, 32, 256, 1024]  # Default covers decode, small-batch, prefill, and larger prefill loads.
GPU_HIDDEN_SIZE = 1024  # Default hidden dimension; check memory before increasing it.
GPU_BLOCK_DEPTH = 4  # Default stacks four blocks of identical structure, so the fusion benefit can amortize dispatch overhead.
GPU_WARMUP = 10  # Default warms up each path 10 times, not counted in latency.
GPU_REPEATS = 30  # Default measures each path 30 times, used for median and P95.
GPU_ATOL = 2e-2  # Default absolute tolerance, suited to float16 accumulation error.
GPU_RTOL = 2e-2  # Default relative tolerance, shared by eager and compile.
GPU_MIN_SPEEDUP = 1.05  # Default requires at least a 5% gain before the shape counts as a steady-state benefit candidate.
GPU_MAX_P95_RATIO = 1.05  # Default allows the compiled path a P95 regression of at most 5%.

```

### 5.2 Execute and save JSON

```python
import json
import math
import statistics
import time
from pathlib import Path

from tools.project_runtime import resolve_project_root

GPU_DISPATCH_REPORT = None
if RUN_MODE == 'real_gpu':
    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        raise RuntimeError('本实验需要 CUDA GPU。')
    if not hasattr(torch, 'compile'):
        raise RuntimeError('当前 PyTorch 不提供 torch.compile。')
    dtype = getattr(torch, GPU_DTYPE)

    class ResidualSwiGLUBlock(nn.Module):
        """Build an inference fragment that exposes normalization, gated activation, and residual write-back."""

        def __init__(self, hidden_size):
            super().__init__()
            self.norm = nn.RMSNorm(hidden_size)
            self.gate = nn.Linear(hidden_size, hidden_size, bias=False)
            self.up = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, x):
            normalized = self.norm(x)
            return x + torch.nn.functional.silu(self.gate(normalized)) * self.up(normalized)

    class ResidualSwiGLUStack(nn.Module):
        """Stack compute fragments to a fixed depth to observe whether the compilation benefit can amortize dispatch overhead."""

        def __init__(self, hidden_size, depth):
            super().__init__()
            self.blocks = nn.ModuleList([ResidualSwiGLUBlock(hidden_size) for _ in range(depth)])

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    def percentile(values, ratio):
        """Return the nearest-rank quantile of discrete samples."""
        ordered = sorted(values)
        index = max(0, min(len(ordered) - 1, math.ceil(ratio * len(ordered)) - 1))
        return ordered[index]

    def measure(fn, x):
        """Measure steady-state latency with CUDA Events and record the peak memory of this path."""
        with torch.inference_mode():
            for _ in range(GPU_WARMUP):
                fn(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            values = []
            for _ in range(GPU_REPEATS):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn(x)
                end.record()
                end.synchronize()
                values.append(start.elapsed_time(end))
        return {
            'median_ms': statistics.median(values),
            'p95_ms': percentile(values, 0.95),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        }

    def profile_operator_keys(fn, x):
        """Return the main operators with device execution time, excluding compilation control events."""
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.inference_mode(), torch.profiler.profile(activities=activities) as profile:
            fn(x)
            torch.cuda.synchronize()
        events = sorted(
            profile.key_averages(),
            key=lambda event: getattr(event, 'self_device_time_total', getattr(event, 'self_cuda_time_total', 0.0)),
            reverse=True,
        )
        excluded = ('dynamo', 'compile', 'cache lookup')
        return [event.key for event in events if not any(term in event.key.lower() for term in excluded)][:10]

    model = ResidualSwiGLUStack(GPU_HIDDEN_SIZE, GPU_BLOCK_DEPTH).cuda().to(dtype).eval()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    rows = []
    failures = []
    for token_count in GPU_TOKEN_COUNTS:
        x = torch.randn(token_count, GPU_HIDDEN_SIZE, device='cuda', dtype=dtype)
        try:
            with torch.inference_mode():
                eager_output = model(x)
                compile_start = time.perf_counter()
                compiled_output = compiled(x)
                torch.cuda.synchronize()
                first_call_ms = (time.perf_counter() - compile_start) * 1000
                output_close = torch.allclose(
                    eager_output, compiled_output, atol=GPU_ATOL, rtol=GPU_RTOL
                )

                explanation = torch._dynamo.explain(model)(x)
                graph_count = int(getattr(explanation, 'graph_count', 0))
                graph_break_count = int(getattr(explanation, 'graph_break_count', 0))

                eager_metrics = measure(model, x)
                compiled_metrics = measure(compiled, x)
                eager_operator_keys = profile_operator_keys(model, x)
                compiled_operator_keys = profile_operator_keys(compiled, x)

            speedup = eager_metrics['median_ms'] / compiled_metrics['median_ms']
            p95_ratio = compiled_metrics['p95_ms'] / eager_metrics['p95_ms']
            rows.append({
                'token_count': token_count,
                'output_close': bool(output_close),
                'graph_count': graph_count,
                'graph_break_count': graph_break_count,
                'first_call_ms': first_call_ms,
                'eager_operator_keys': eager_operator_keys,
                'compiled_operator_keys': compiled_operator_keys,
                'eager': eager_metrics,
                'compiled': compiled_metrics,
                'speedup': speedup,
                'p95_ratio': p95_ratio,
                'benefit_gate_passed': speedup >= GPU_MIN_SPEEDUP and p95_ratio <= GPU_MAX_P95_RATIO,
            })
        except Exception as error:
            failures.append({'token_count': token_count, 'type': type(error).__name__, 'message': str(error)})

    correctness_passed = bool(rows) and all(row['output_close'] for row in rows)
    captured_without_breaks = bool(rows) and all(
        row['graph_count'] >= 1 and row['graph_break_count'] == 0 for row in rows
    )
    accepted_cases = sum(row['benefit_gate_passed'] for row in rows)
    decision = (
        'accept_for_selected_shapes'
        if correctness_passed and captured_without_breaks and accepted_cases > 0 and not failures
        else 'tune_or_fallback'
    )
    GPU_DISPATCH_REPORT = {
        'schema_version': 'inference-mechanism-gpu/v3',
        'semantic_id': 'INF-EXECUTION-DISPATCH',
        'profile_id': PROFILE_ID,
        'run_label': RUN_LABEL,
        'workload': {
            'id': WORKLOAD_ID,
            'version': WORKLOAD_VERSION,
            'token_counts': GPU_TOKEN_COUNTS,
            'hidden_size': GPU_HIDDEN_SIZE,
            'block_depth': GPU_BLOCK_DEPTH,
            'dtype': GPU_DTYPE,
            'warmup': GPU_WARMUP,
            'repeats': GPU_REPEATS,
        },
        'hardware': {
            'device': torch.cuda.get_device_name(0),
            'torch_version': torch.__version__,
            'cuda': torch.version.cuda,
        },
        'candidate_matrix': rows,
        'summary': {
            'correctness_passed': correctness_passed,
            'captured_without_breaks': captured_without_breaks,
            'accepted_cases': accepted_cases,
            'total_cases': len(GPU_TOKEN_COUNTS),
            'minimum_speedup': GPU_MIN_SPEEDUP,
            'maximum_p95_ratio': GPU_MAX_P95_RATIO,
        },
        'failure': failures or None,
        'evidence_level': 'local_mechanism_benchmark',
        'decision': decision,
    }
    output = resolve_project_root(Path.cwd()) / GPU_RESULT_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(GPU_DISPATCH_REPORT, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'结果已保存：{output}')
else:
    print("GPU 实验默认关闭；INF-CUDA-MECHANISM 预检通过后将 RUN_MODE 改为 'real_gpu'。")

```

### 5.3 Read the results

```python
import json
from pathlib import Path

from tools.project_runtime import resolve_project_root

result_path = resolve_project_root(Path.cwd()) / GPU_RESULT_PATH
if result_path.exists():
    report = json.loads(result_path.read_text(encoding='utf-8'))
    print({key: report.get(key) for key in ('workload', 'hardware', 'summary', 'failure', 'evidence_level', 'decision')})
    print()
    print('形状 × 执行路径摘要')
    for row in report.get('candidate_matrix', []):
        print({
            'token_count': row['token_count'],
            'output_close': row['output_close'],
            'graph_break_count': row['graph_break_count'],
            'first_call_ms': round(row['first_call_ms'], 2),
            'eager_median_ms': round(row['eager']['median_ms'], 4),
            'compiled_median_ms': round(row['compiled']['median_ms'], 4),
            'compiled_p95_ms': round(row['compiled']['p95_ms'], 4),
            'speedup': round(row['speedup'], 4),
            'p95_ratio': round(row['p95_ratio'], 4),
            'benefit_gate_passed': row['benefit_gate_passed'],
            'compiled_operator_keys': row['compiled_operator_keys'],
        })
else:
    print(f'尚未找到结果文件：{result_path}。先运行 5.2。')

```

### 5.4 Interpret the results and make a decision

First check output agreement and the failure items, then compare the first-call cost, graph breaks, median, P95, and peak memory of each token scale. A successful `torch.compile` only proves that compile dispatch is available; only shapes whose steady-state benefit passes the gate enter the candidate bucketing.

| Observation | Field to read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Run and convention | `failure`, workload, token count, block depth | `rtx5070ti_dispatch_v3`: four layers, tokens `1/32/256/1024`, no run failures | The conclusion applies only to the current FP16 synthetic block and fixed shapes |
| Correctness and path | `output_close`, graph count, graph breaks, operator names | All four scales agree, each is a single graph with no graph breaks; the compiled path shows Triton fused operators | A successful compile proves the path is available but cannot by itself prove dispatch is worthwhile |
| Resources and performance | Median, P95, `speedup`, `p95_ratio` | Tokens 1/32 give `1.12×/1.33×` and pass the gate; 256 gives only `1.03×`; 1024 regresses P95 by about `30%` | Treat only 1/32 as a steady-state candidate and keep eager for 256/1024 |
| First call and decision | `first_call_ms`, `accepted_cases`, `decision` | First call about `454–658 ms`; 2/4 shapes pass; `accept_for_selected_shapes` | This acceptance applies only to high-reuse steady-state paths; 1/32 needs about 31k/18k calls to amortize the first-call cost |

## Related Reading

Continue by checking the compile entry point, the attention backends, and the actual operator records in profiling.

- [PyTorch `torch.compile` official documentation](https://pytorch.org/docs/stable/generated/torch.compile.html)
- [PyTorch SDPA official documentation](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [TorchInductor GPU Profiling](https://pytorch.org/docs/stable/torch.compiler_inductor_profiling.html)