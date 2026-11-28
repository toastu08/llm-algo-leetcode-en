# 18. Triton Compilation Artifacts and Execution | Triton 编译产物与实际执行核对

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `compilation specialization`, `execution checking` | **Audience:** learners who can implement basic Triton kernels and are ready to inspect generated code and actual calls

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/18_Triton_Compilation_Artifacts_and_Execution.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

For the same vector computation, is the code generated after changing the block size still the same code? And why might a new scale factor reuse an existing artifact?

The source code defines the computation, while the input types, compile-time constants, and target device jointly affect the generated result; the host having prepared code does not mean that the GPU has already executed it. This section uses scale plus bias to connect the source code, the specialized artifact, and the actual call, and explains what each of them can show.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.
- **Compilation observation:** the correctness and path tests use torch.profiler to capture CUDA activity; after running the reference answer, you can continue to [view the compilation artifacts](#view-current-compilation-artifact).

## Prerequisite Reading

First understand the input range of a Program, and why compilation, search, and timing are different stages.

- [01. Triton Vector Addition](./01_Triton_Vector_Addition.md): Program indexing and tail masks.
- [09. Autotuning and Benchmark Measurement](./09_Triton_Autotune_and_Profiling.md): compile-time parameters, tuning keys, and preparation cost.

## Step 1: Trace from the same source code to this call

Given a contiguous FP32 vector, compute the scale first and then add the bias; both operations can be completed within one kernel. The source code defines the computation, but the generated implementation also depends on the input type, the compile-time constants, the compilation options, and the target GPU. For example, BLOCK=128 and BLOCK=256 change the working range of one Program; even though both produce the same output, you cannot conclude from the function name alone that they are the same artifact.

Several specialized artifacts may share an entry-point name, so the name itself is not a unique identity. The source code, the compile-time constants, and the target conditions jointly determine the context of the generated code; an actual call still has to be associated with one of those artifacts, instead of merely knowing that a function with the same name was executed.

![Correspondence between the source code, the specialized artifact, and the actual call](../public/03_Triton_Kernels/compilation_artifact_execution.svg)

## Step 2: Which conditions can be determined at compile time

With length 512 and BLOCK=128, the grid contains four complete blocks, and a path that omits the per-element boundary check can be generated for this condition; with length 513, the fifth block has only one valid position and needs a mask. FULL_BLOCK uses a compile-time boolean constant to express whether the grid consists entirely of complete blocks, and BLOCK is also determined at compile time. Changing these constants changes the compilation identity; the binary size is another observable quantity and should be read together with the artifacts.

If the length, the scale factor, and the bias are kept as runtime parameters that are not specialized by value, then under the same device and the same input signature, 512 and 768 elements can reuse the BLOCK=128 complete-block implementation; when the factor changes from 0.5 to −1.5, the new value must still be applied to the output. Reuse depends on the same source code, target, compilation options, and other context; a version or source-location change may also change artifact identity, so comparisons should be made under explicitly stated conditions.

| Parameter or condition | Role in the current computation | What to check after it changes |
| --- | --- | --- |
| BLOCK, FULL_BLOCK | Compile-time constants | Compilation identity, code form, and applicable input conditions |
| length, alpha, bias | Runtime parameters; value specialization disabled | Whether the new inputs and factors are handled correctly |
| input type, target, and compilation options | Part of the compilation identity | They cannot be treated as the same artifact across environments just because the source code is the same |

## Step 3: How to distinguish generated code, launch, and actual execution

Just-in-time compilation (JIT) generates or reads executable code for the current specialization requirements, and the intermediate representation (IR) records the stepwise lowering of the same computation: TTIR describes the higher-level Triton computation, TTGIR further expresses the GPU layout, and LLVM IR bridges to target code generation; PTX is NVIDIA's virtual instruction representation, cubin is the target GPU binary, and SASS denotes the corresponding machine instructions. Taking scale plus bias as an example, the element-wise relation within a block is first mapped to the GPU data layout and then enters the target instructions; this is the compilation transformation process. Each environment may provide different artifacts, and the actual instruction sequence has to be observed together with the corresponding code or disassembly.

The preparation stage may hit the cache, in which case what is recorded is the code preparation time. Next, launch this [compiled object](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/compiler/compiler.py): the observer records the object, the grid, and the arguments, the [profiler device events](https://docs.pytorch.org/docs/2.11/profiler.html) record GPU activity, and the output values are then used to check the result of this call. If there is only a host-side marker, continue localizing along whether the call was issued, whether collection is available, and event correlation. Several artifacts may share an entry-point name, so the summary and the object-call record together connect "which code was prepared" and "what was called this time"; precise instruction analysis is handled by the artifact inspection described above.

![Stepwise lowering from block-level computation to target device code](../public/03_Triton_Kernels/18_compiler_representation_layers.svg)

<a id="mechanism-practice"></a>

## Step 4: Connect the specialization conditions, the fused computation, and the actual launch

Complete the three mechanism points: the full-block condition, the scale-plus-bias computation, and the launch of the compiled object. The skeleton provides artifact reading, export, and profiler observation; the kernel and the launch function are both on this page. Inputs are limited to contiguous, non-empty, gradient-free one-dimensional CUDA FP32 tensors, and BLOCK compares 128, 256, and 512. Python blanks keep named variables or call hints, and the kernel-local TODO assertions are removed after the computation is completed.

Before the compilation preparation, fill the output with NaN; first check that the preparation stage leaves the output unchanged, then launch that object directly and jointly check the object call, the CUDA events, and the values; an alternative implementation that bypasses the object but returns correct values should be rejected. After export, recompute SHA256 to check the content, and in the same round compare reuse under identical conditions with the specialization identity after BLOCK changes. The CPU condition checks and the device compilation and execution are reported separately, and summary comparisons are limited to the current version and call context.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `choose_full_block` | Decide whether the full-block path holds | A non-divisible length must not drop the mask | Condition checks and invalid inputs for 1, 127, 128, 257, 512, and 768 |
| TODO 2 / `inspected_affine_kernel` | Complete the scale and bias computation | Use this call's alpha and bias; do not hard-code constants | PyTorch numeric comparison across lengths, block sizes, and factors |
| TODO 3 / `launch_compiled_affine` | Launch the current compiled object directly | Use the checked artifact, the grid, and the complete argument sequence | Joint check of the object call and grid, real CUDA events, and the current input and output |


```python
import hashlib
import json
import math
from pathlib import Path
import tempfile

import torch
import triton
import triton.language as tl

```


```python
def choose_full_block(n_elements, block):
    """Decide whether the grid for this round can omit the tail mask entirely."""
    if type(n_elements) is not int or n_elements <= 0:
        raise ValueError("n_elements 必须是正整数")
    if type(block) is not int or block not in (128, 256, 512):
        raise ValueError("本节仅比较 BLOCK=128、256、512")
    # ==========================================
    # TODO 1: Decide whether the no-tail path holds
    # Purpose: omit the mask only when every Program covers a complete valid block.
    # full_block = ???
    # ==========================================
    full_block = None
    if full_block is None:
        raise NotImplementedError("TODO 1：请填写 full_block")
    return full_block


@triton.jit(do_not_specialize=["n_elements", "alpha", "bias"])
def inspected_affine_kernel(X, Y, n_elements, alpha, bias,
                            FULL_BLOCK: tl.constexpr, BLOCK: tl.constexpr):
    """The same fused computation, generating full-block and tail-masked code respectively."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL_BLOCK:
        x = tl.load(X + offsets)
    else:
        x = tl.load(X + offsets, mask=offsets < n_elements, other=0.0)
    # ==========================================
    # TODO 2: Complete the scale and bias in the same kernel
    # Purpose: alpha and bias are runtime inputs; constants from one test cannot be hard-coded.
    # y = ???
    # ==========================================
    tl.static_assert(False, "TODO 2：补全 y 的计算并移除此断言")
    if FULL_BLOCK:
        tl.store(Y + offsets, y)
    else:
        tl.store(Y + offsets, y, mask=offsets < n_elements)


def prepare_affine(x, alpha, bias, block=256, *, full_block=None):
    """Check the inputs and prepare the specialized artifact without executing the kernel."""
    if (not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim != 1
            or x.dtype != torch.float32 or not x.is_contiguous() or x.requires_grad):
        raise ValueError("输入必须是连续、无需梯度的一维 CUDA float32 张量")
    eligible = choose_full_block(x.numel(), block)
    if (type(alpha) not in (int, float) or type(bias) not in (int, float)
            or not (math.isfinite(alpha) and math.isfinite(bias))):
        raise ValueError("alpha 和 bias 必须是有限的 Python int 或 float，且不含 bool")
    if full_block is None:
        full_block = eligible
    if type(full_block) is not bool:
        raise ValueError("full_block 必须是 bool")
    if full_block and not eligible:
        raise ValueError("输入有尾部，不能强制使用无掩码路径")
    with torch.cuda.device(x.device):
        output = torch.full_like(x, float("nan"))
        compiled = inspected_affine_kernel.warmup(
            x, output, x.numel(), float(alpha), float(bias),
            FULL_BLOCK=full_block, BLOCK=block, num_warps=4, grid=(1,),
        )
    for name in ("asm", "hash", "name", "src"):
        if not hasattr(compiled, name):
            raise RuntimeError(f"当前 Triton 缺少编译产物接口 {name}，请核对版本，不自动升级")
    return output, compiled, full_block


def launch_compiled_affine(compiled, x, output, alpha, bias, full_block, block):
    """Launch the same prepared artifact directly, avoiding another JIT call that switches the implementation."""
    if full_block and not choose_full_block(x.numel(), block):
        raise ValueError("不能对有尾部的输入启动无掩码产物")
    grid = (triton.cdiv(x.numel(), block), 1, 1)
    with torch.cuda.device(x.device):
        # ==========================================
        # TODO 3: Launch the current compiled object
        # Purpose: use this object and the given grid; do not switch to PyTorch or re-select a JIT path.
        # compiled[grid](???)
        # Note: the argument order matches the kernel signature, including the positions of the two compile-time parameters.
        # ==========================================
        raise NotImplementedError("TODO 3：请启动当前 compiled 对象")


def artifact_payloads(compiled):
    """Read the text IR, PTX, and binary of this artifact; do not infer the instruction path."""
    required = {"ttir", "ptx", "cubin"}
    if not required.issubset(compiled.asm):
        raise RuntimeError(f"需要 NVIDIA 产物 {sorted(required)}，实际为 {sorted(compiled.asm)}")
    return {
        name: value if isinstance(value, bytes) else value.encode("utf-8")
        for name, value in compiled.asm.items()
    }


def compilation_manifest(compiled):
    """Connect the source code, the signature, the constants, and the digest of each artifact."""
    payloads = artifact_payloads(compiled)
    return {
        "source_sha256": hashlib.sha256(compiled.src.fn.src.encode("utf-8")).hexdigest(),
        "compile_hash": compiled.hash,
        "entry_point": compiled.name,
        "signature": {str(key): str(value) for key, value in compiled.src.signature.items()},
        "constants": {str(key): value for key, value in compiled.src.constants.items()},
        "target": str(compiled.metadata.target),
        "artifacts": {
            name: {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
            for name, value in sorted(payloads.items())
        },
    }


def export_compilation(compiled, directory):
    """Export artifacts that can be checked byte by byte; stop when a file with the same name exists and do not overwrite it."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payloads = artifact_payloads(compiled)
    manifest = compilation_manifest(compiled)
    paths = {name: directory / f"kernel.{name}" for name in payloads}
    paths["manifest"] = directory / "manifest.json"
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("目标目录已有同名产物，请使用空目录")
    for name, value in payloads.items():
        paths[name].write_bytes(value)
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return paths


def profile_compiled_launch(compiled, x, output, alpha, bias, full_block, block):
    """Capture one actual CUDA call; the event name must match the entry point of the current artifact."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("CUDA profiler 不可用，不能把无设备事件记为路径核对通过")
    observed_launches = []

    class LaunchObserver:
        """Bind the invoked object to this artifact and record the actual launch arguments."""

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                expected_grid = (triton.cdiv(x.numel(), block), 1, 1)
                if grid != expected_grid or kwargs:
                    raise RuntimeError("启动网格或参数形式与当前产物契约不符")
                if (len(args) != 7 or args[0] is not x or args[1] is not output
                        or args[2:] != (x.numel(), float(alpha), float(bias), full_block, block)):
                    raise RuntimeError("没有按当前输入、输出和参数启动已检查的对象")
                observed_launches.append(grid)
                return compiled[grid](*args)
            return launch

    torch.cuda.synchronize(x.device)
    label = f"compiled-affine:{compiled.hash}"
    with torch.profiler.profile(activities=activities) as profiler:
        with torch.profiler.record_function(label):
            launch_compiled_affine(LaunchObserver(), x, output, alpha, bias, full_block, block)
        torch.cuda.synchronize(x.device)
    if len(observed_launches) != 1:
        raise RuntimeError("当前编译对象须实际启动一次，不能改走另一实现")
    cuda_events = [
        event.name for event in profiler.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    if compiled.name not in cuda_events:
        raise RuntimeError(
            f"未观察到产物入口 {compiled.name!r} 的 CUDA 事件；实际事件为 {cuda_events!r}。"
            "请核对 CUPTI/profiler 能力，不能只用 CPU 标记代替。"
        )
    assert any(event.name == label for event in profiler.events())
    return {"compile_hash": compiled.hash, "entry_point": compiled.name,
            "observed_launch_count": len(observed_launches),
            "observed_grid": list(observed_launches[0]), "cuda_events": cuda_events}

```

## Correctness and Path Tests


```python
def test_compilation_artifacts_and_execution():
    """Check the specialization conditions first, then verify the values, the artifact identity, the export, and the actual CUDA events."""
    for size, block, expected in ((1, 128, False), (127, 128, False),
                                  (128, 128, True), (257, 256, False),
                                  (512, 256, True), (768, 128, True),
                                  (128, 512, False), (512, 512, True)):
        assert choose_full_block(size, block) is expected, (size, block)
    for size, block in ((0, 128), (-1, 128), (128, 0), (128, 192), (True, 128), (128, True)):
        try:
            choose_full_block(size, block)
        except ValueError:
            pass
        else:
            raise AssertionError(f"未拒绝非法输入 {(size, block)}")
    if not torch.cuda.is_available():
        print("SKIPPED: CPU 特化条件通过；编译产物与执行事件需要 NVIDIA GPU。")
        return {"status": "skipped", "cpu_conditions": "passed"}

    torch.manual_seed(23)
    cases = [
        (1, 128, 0.5, 0.25),
        (257, 128, -1.5, 0.125),
        (512, 128, 0.5, 0.25),
        (768, 128, -1.5, 0.125),
        (512, 256, 0.5, 0.25),
        (512, 512, 0.5, 0.25),
        (513, 512, -1.5, 0.125),
    ]
    rows = []
    examples = {}
    for size, block, alpha, bias in cases:
        x = torch.randn(size, device="cuda", dtype=torch.float32)
        output, compiled, full_block = prepare_affine(x, alpha, bias, block)
        assert torch.isnan(output).all().item(), "warmup 准备产物，不应执行或改写输出"
        identity = compilation_manifest(compiled)
        trace = profile_compiled_launch(compiled, x, output, alpha, bias, full_block, block)
        expected = alpha * x + bias
        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-6)
        assert output.shape == x.shape and output.dtype == x.dtype and output.device == x.device
        assert output.data_ptr() != x.data_ptr()
        assert trace["compile_hash"] == identity["compile_hash"]
        assert trace["entry_point"] == identity["entry_point"]
        assert trace["observed_launch_count"] == 1
        assert trace["observed_grid"] == [triton.cdiv(size, block), 1, 1]
        assert all(item["bytes"] > 0 for item in identity["artifacts"].values())

        with tempfile.TemporaryDirectory(prefix="triton-compile-check-") as directory:
            paths = export_compilation(compiled, directory)
            saved = json.loads(paths["manifest"].read_text(encoding="utf-8"))
            assert saved == identity
            for kind, item in saved["artifacts"].items():
                data = paths[kind].read_bytes()
                assert len(data) == item["bytes"]
                assert hashlib.sha256(data).hexdigest() == item["sha256"]
            try:
                export_compilation(compiled, directory)
            except FileExistsError:
                pass
            else:
                raise AssertionError("导出不应覆盖已存在的同名产物")
        key = (size, block)
        examples[key] = {"compiled": compiled, "manifest": identity, "trace": trace}
        rows.append({
            "elements": size, "block": block, "full_block": full_block,
            "compile_hash": identity["compile_hash"],
            "artifacts": sorted(identity["artifacts"]),
            "cuda_entry": trace["entry_point"],
            "max_abs_error": (output - expected).abs().max().item(),
        })

    # Runtime factor and length changes still execute the new inputs; they are not required to generate different code.
    assert examples[(512, 128)]["manifest"]["compile_hash"] == examples[(768, 128)]["manifest"]["compile_hash"]
    assert examples[(512, 128)]["manifest"]["compile_hash"] != examples[(512, 256)]["manifest"]["compile_hash"]
    x = torch.randn(257, device="cuda", dtype=torch.float32)
    try:
        prepare_affine(x, 0.5, 0.25, 128, full_block=True)
    except ValueError:
        pass
    else:
        raise AssertionError("不能把有尾部的形状送入无掩码路径")

    invalid_cases = [
        lambda: prepare_affine(torch.ones(4), 0.5, 0.25),
        lambda: prepare_affine(torch.ones(4, device="cuda", dtype=torch.float16), 0.5, 0.25),
        lambda: prepare_affine(torch.ones(2, 2, device="cuda"), 0.5, 0.25),
        lambda: prepare_affine(torch.ones(8, device="cuda")[::2], 0.5, 0.25),
        lambda: prepare_affine(torch.empty(0, device="cuda"), 0.5, 0.25),
        lambda: prepare_affine(torch.ones(4, device="cuda", requires_grad=True), 0.5, 0.25),
        lambda: prepare_affine(x, float("nan"), 0.25),
        lambda: prepare_affine(x, 0.5, float("inf")),
        lambda: prepare_affine(x, True, 0.25),
        lambda: prepare_affine(x, 0.5, "0.25"),
        lambda: prepare_affine(x, 0.5, 0.25, full_block=1),
    ]
    for index, call in enumerate(invalid_cases):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法输入用例{index}未被拒绝")

    # Check that the launcher does not jump to another implementation with the same name; do not manufacture illegal device accesses.
    original_launcher = globals()["launch_compiled_affine"]

    def substituted_launch(compiled, values, destination, alpha, bias, full_block, block):
        """Simulate a wrong implementation that returns correct output while bypassing the current compiled object entirely."""
        destination.copy_(alpha * values + bias)

    try:
        globals()["launch_compiled_affine"] = substituted_launch
        output, compiled, full_block = prepare_affine(x, 0.5, 0.25, 128)
        try:
            profile_compiled_launch(compiled, x, output, 0.5, 0.25, full_block, 128)
        except RuntimeError as error:
            assert "实际启动一次" in str(error)
        else:
            raise AssertionError("绕过当前编译对象的替代实现未被拒绝")
    finally:
        globals()["launch_compiled_affine"] = original_launcher

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        values = torch.randn(513, device="cuda")
        destination, compiled, full_block = prepare_affine(values, -0.75, 0.125, 512)
        launch_compiled_affine(compiled, values, destination, -0.75, 0.125, full_block, 512)
        expected = -0.75 * values + 0.125
    stream.synchronize()
    torch.testing.assert_close(destination, expected, atol=1e-6, rtol=1e-6)

    global compilation_examples
    compilation_examples = examples
    report = {
        "status": "passed", "evidence_scope": "local_compilation_and_execution",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "triton": triton.__version__, "cases": rows,
        "invalid_cases": len(invalid_cases), "nondefault_stream": "passed",
        "substituted_launch": "rejected",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


test_compilation_artifacts_and_execution()

```

---
> Complete the problem area and run the tests first, then look at the reference implementation.

## Reference Code and Analysis

### Code


```python
def choose_full_block(n_elements, block):
    """Decide whether the grid for this round can omit the tail mask entirely."""
    if type(n_elements) is not int or n_elements <= 0:
        raise ValueError("n_elements 必须是正整数")
    if type(block) is not int or block not in (128, 256, 512):
        raise ValueError("本节仅比较 BLOCK=128、256、512")
    # ==========================================
    # TODO 1: Decide whether the no-tail path holds
    # Purpose: omit the mask only when every Program covers a complete valid block.
    # full_block = ???
    # ==========================================
    full_block = n_elements % block == 0
    if full_block is None:
        raise NotImplementedError("TODO 1：请填写 full_block")
    return full_block


@triton.jit(do_not_specialize=["n_elements", "alpha", "bias"])
def inspected_affine_kernel(X, Y, n_elements, alpha, bias,
                            FULL_BLOCK: tl.constexpr, BLOCK: tl.constexpr):
    """The same fused computation, generating full-block and tail-masked code respectively."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL_BLOCK:
        x = tl.load(X + offsets)
    else:
        x = tl.load(X + offsets, mask=offsets < n_elements, other=0.0)
    # ==========================================
    # TODO 2: Complete the scale and bias in the same kernel
    # Purpose: alpha and bias are runtime inputs; constants from one test cannot be hard-coded.
    # y = ???
    # ==========================================
    y = alpha * x + bias
    if FULL_BLOCK:
        tl.store(Y + offsets, y)
    else:
        tl.store(Y + offsets, y, mask=offsets < n_elements)


def prepare_affine(x, alpha, bias, block=256, *, full_block=None):
    """Check the inputs and prepare the specialized artifact without executing the kernel."""
    if (not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim != 1
            or x.dtype != torch.float32 or not x.is_contiguous() or x.requires_grad):
        raise ValueError("输入必须是连续、无需梯度的一维 CUDA float32 张量")
    eligible = choose_full_block(x.numel(), block)
    if (type(alpha) not in (int, float) or type(bias) not in (int, float)
            or not (math.isfinite(alpha) and math.isfinite(bias))):
        raise ValueError("alpha 和 bias 必须是有限的 Python int 或 float，且不含 bool")
    if full_block is None:
        full_block = eligible
    if type(full_block) is not bool:
        raise ValueError("full_block 必须是 bool")
    if full_block and not eligible:
        raise ValueError("输入有尾部，不能强制使用无掩码路径")
    with torch.cuda.device(x.device):
        output = torch.full_like(x, float("nan"))
        compiled = inspected_affine_kernel.warmup(
            x, output, x.numel(), float(alpha), float(bias),
            FULL_BLOCK=full_block, BLOCK=block, num_warps=4, grid=(1,),
        )
    for name in ("asm", "hash", "name", "src"):
        if not hasattr(compiled, name):
            raise RuntimeError(f"当前 Triton 缺少编译产物接口 {name}，请核对版本，不自动升级")
    return output, compiled, full_block


def launch_compiled_affine(compiled, x, output, alpha, bias, full_block, block):
    """Launch the same prepared artifact directly, avoiding another JIT call that switches the implementation."""
    if full_block and not choose_full_block(x.numel(), block):
        raise ValueError("不能对有尾部的输入启动无掩码产物")
    grid = (triton.cdiv(x.numel(), block), 1, 1)
    with torch.cuda.device(x.device):
        # ==========================================
        # TODO 3: Launch the current compiled object
        # Purpose: use this object and the given grid; do not switch to PyTorch or re-select a JIT path.
        # compiled[grid](???)
        # Note: the argument order matches the kernel signature, including the positions of the two compile-time parameters.
        # ==========================================
        compiled[grid](x, output, x.numel(), float(alpha), float(bias), full_block, block)


def artifact_payloads(compiled):
    """Read the text IR, PTX, and binary of this artifact; do not infer the instruction path."""
    required = {"ttir", "ptx", "cubin"}
    if not required.issubset(compiled.asm):
        raise RuntimeError(f"需要 NVIDIA 产物 {sorted(required)}，实际为 {sorted(compiled.asm)}")
    return {
        name: value if isinstance(value, bytes) else value.encode("utf-8")
        for name, value in compiled.asm.items()
    }


def compilation_manifest(compiled):
    """Connect the source code, the signature, the constants, and the digest of each artifact."""
    payloads = artifact_payloads(compiled)
    return {
        "source_sha256": hashlib.sha256(compiled.src.fn.src.encode("utf-8")).hexdigest(),
        "compile_hash": compiled.hash,
        "entry_point": compiled.name,
        "signature": {str(key): str(value) for key, value in compiled.src.signature.items()},
        "constants": {str(key): value for key, value in compiled.src.constants.items()},
        "target": str(compiled.metadata.target),
        "artifacts": {
            name: {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
            for name, value in sorted(payloads.items())
        },
    }


def export_compilation(compiled, directory):
    """Export artifacts that can be checked byte by byte; stop when a file with the same name exists and do not overwrite it."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payloads = artifact_payloads(compiled)
    manifest = compilation_manifest(compiled)
    paths = {name: directory / f"kernel.{name}" for name in payloads}
    paths["manifest"] = directory / "manifest.json"
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("目标目录已有同名产物，请使用空目录")
    for name, value in payloads.items():
        paths[name].write_bytes(value)
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return paths


def profile_compiled_launch(compiled, x, output, alpha, bias, full_block, block):
    """Capture one actual CUDA call; the event name must match the entry point of the current artifact."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("CUDA profiler 不可用，不能把无设备事件记为路径核对通过")
    observed_launches = []

    class LaunchObserver:
        """Bind the invoked object to this artifact and record the actual launch arguments."""

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                expected_grid = (triton.cdiv(x.numel(), block), 1, 1)
                if grid != expected_grid or kwargs:
                    raise RuntimeError("启动网格或参数形式与当前产物契约不符")
                if (len(args) != 7 or args[0] is not x or args[1] is not output
                        or args[2:] != (x.numel(), float(alpha), float(bias), full_block, block)):
                    raise RuntimeError("没有按当前输入、输出和参数启动已检查的对象")
                observed_launches.append(grid)
                return compiled[grid](*args)
            return launch

    torch.cuda.synchronize(x.device)
    label = f"compiled-affine:{compiled.hash}"
    with torch.profiler.profile(activities=activities) as profiler:
        with torch.profiler.record_function(label):
            launch_compiled_affine(LaunchObserver(), x, output, alpha, bias, full_block, block)
        torch.cuda.synchronize(x.device)
    if len(observed_launches) != 1:
        raise RuntimeError("当前编译对象须实际启动一次，不能改走另一实现")
    cuda_events = [
        event.name for event in profiler.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    if compiled.name not in cuda_events:
        raise RuntimeError(
            f"未观察到产物入口 {compiled.name!r} 的 CUDA 事件；实际事件为 {cuda_events!r}。"
            "请核对 CUPTI/profiler 能力，不能只用 CPU 标记代替。"
        )
    assert any(event.name == label for event in profiler.events())
    return {"compile_hash": compiled.hash, "entry_point": compiled.name,
            "observed_launch_count": len(observed_launches),
            "observed_grid": list(observed_launches[0]), "cuda_events": cuda_events}

```

### Analysis

#### TODO 1: Omit the mask only when there is no tail

- Check whether the length is divisible by the block size. A grid rounded up only guarantees that all elements are covered; it does not guarantee that the last block is entirely valid.
- The tests check both the complete 128/128 block and the 257/256 tail block, and reject zero length and an illegal block size; a tail input forced onto the unmasked path should be rejected before compilation.

#### TODO 2: Form the output with this call's runtime factors

- `y = alpha * x + bias` preserves the complete computation dependency. The factors are not declared as compile-time constants, so the values from the first test cannot be fixed into the implementation.
- The full-block and tail paths share the computation, and only the boundary conditions of loading and writing back differ. Reference comparisons with different factors and lengths can expose a stale result, a missing bias, or hard-coded factors.

#### TODO 3: Launch the compiled object that was just read

- Apply a three-dimensional grid to the current `compiled`, then pass the pointers, the length, the factors, and the constant positional arguments according to the kernel signature. Do not recompute the output through the JIT selector or through PyTorch.
- The output values, the observer record, the CUDA events, and the compilation summary are checked together. An identical entry-point name cannot distinguish all specialization versions, so the record still keeps the source code, the constants, and the digest of each artifact; the tests also check reuse under identical conditions and the identity difference after BLOCK changes.

<a id="view-current-compilation-artifact"></a>

### View the Current Compilation Artifact

After running the answer and the tests, you can read a representative compiled object kept in memory. Below, only a limited number of lines is printed; when you need the complete text, look at the corresponding entry of `compiled.asm`. The export function accepts an explicit target directory and refuses to overwrite files with the same name. The tests on this page verify export only in a temporary directory and do not write compilation caches into the repository.


```python
if "compilation_examples" in globals():
    compiled = compilation_examples[(512, 128)]["compiled"]
    print(json.dumps(compilation_manifest(compiled), ensure_ascii=False, indent=2))
    for stage in ("ttir", "ttgir", "llir", "ptx"):
        if stage in compiled.asm:
            print(f"\n{stage}（前 16 行）")
            print("\n".join(compiled.asm[stage].splitlines()[:16]))
else:
    print("尚无本页设备产物；先运行答案和测试。无 GPU 或 profiler 缺失不能登记为通过。")

```

## Related Reading

First learn more about the specialization rules for runtime parameters, then integrate the verified kernel into a PyTorch operator.

- [Triton: jit](https://triton-lang.org/main/python-api/generated/triton.jit.html): runtime parameters and specialization control.
- [19. PyTorch Operator Integration](./19_Triton_PyTorch_Op_Integration.md): checking the forward pass, gradients, and full-graph calls.
