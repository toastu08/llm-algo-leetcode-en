# 54. KV Cache Quantization Strategies | KV Cache 量化策略

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `quantization`, `KV Cache`, `KIVI` | **Audience:** readers who understand attention and quantization scaling

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The model can already fit into VRAM, so why can it still run out of space once the conversation gets longer? Each time a new token is generated, the key and value states that later attention will read must be saved for it. Long contexts and high concurrency make the KV Cache a persistent cost in inference VRAM and bandwidth. Although K and V participate in Attention together, they do not have to share the same quantization axis. Methods represented by KIVI start from the distribution differences between the two and choose a more suitable scaling granularity for each.

This section compares K/V quantization axes, the high-precision residual window, restoration error, and cache capacity, and explains why a smaller cache does not necessarily generate each token faster.
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [`BASE-CPU`](../guide.md#base-cpu) and run [the problems and tests in Step 4](#mechanism-practice).
- **Framework check:** use [`Q-CPU`](../topic_discussion/quantization_compression/quickstart.md#q-cpu-quickstart) and run the [framework consistency check](#framework-check).
- **GPU measurement:** use `Q-CUDA-MECHANISM`; the experiment environment, run configuration, and fixed workload are described in [Step 5](#gpu-experiment).

---
## Prerequisite Reading

First understand why the KV Cache grows with each request, then distinguish paged management from quantization: the former decides how state is allocated and reused, and the latter changes the representation and byte count of each state.

- [Part 01 · 11 KV Cache and Memory Growth](../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.md)
- [52. Quantization Calibration and Error Control](./52_Quantization_Calibration_and_Error.md)
- [22. vLLM PagedAttention](./22_vLLM_PagedAttention.md)

## Step 1: Why K and V can adopt different quantization strategies

Each Decode step appends a new Key (key state, K) and Value (value state, V), and they are read repeatedly in subsequent Attention. If one global scale factor were used uniformly, it could both amplify quantization error and ignore the different distributions of K and V. The dot product of Key and the current Query (query, Q) decides which positions to attend to, and Value is then aggregated by the attention weights. Based on the observed distribution differences, KIVI uses per-channel Key quantization and per-token grouped Value quantization; the quantization axis describes which values share a range, not that both sides need the same scale value.

| State | Role in Attention | Focus during quantization | Typical benefit |
|---|---|---|---|
| Key | Participates in matching with Query | channel range, aggregation over historical tokens | lower cache capacity and read bandwidth |
| Value (value state) | Participates in weighted aggregation | local range of each token | more stable restoration error |
| Paging / prefix reuse | Manages allocation and reuse of state | pages, prefixes, and residency policy | complementary to quantization, does not change the bit width |

![Overview of the K/V quantization strategies](../public/02_PyTorch_Algorithms/54_kv_quantization_overview.svg)
## Step 2: How the two quantization axes determine the scale shape

This section uses the teaching shape `[batch, heads, tokens, head_dim]`. Key aggregates its range per channel along the token dimension, obtaining a scale factor for each channel; Value aggregates its range per token along the `head_dim` dimension, obtaining a scale factor for each token. Both require the scale factor to broadcast correctly with the quantized tensor.

Let $K,V\in\mathbb R^{B\times H\times L\times D}$. Key per-channel scaling reduces over the token dimension $L$, and Value per-token scaling reduces over the channel dimension $D$ of each head:

$$
s^K_{b,h,1,d}=\frac{\max_l|K_{b,h,l,d}|}{q_{\max}},\qquad
s^V_{b,h,l,1}=\frac{\max_d|V_{b,h,l,d}|}{q_{\max}}.
$$

Here $s$ is the restoration scale: encoding computes $q=\operatorname{clip}(\operatorname{round}(x/s),-q_{\max},q_{\max})$, and restoration uses $\hat x=sq$; an all-zero range is protected by a positive lower bound. $B,H,L,D$ denote the batch size, the number of KV heads, the number of cached tokens, and the head dimension, respectively; keeping the reduced dimension of length 1 allows broadcasting back to the original tensor. Real grouped schemes also limit the length covered by the statistics; these two formulas treat one segment of input as one group and use symmetric code values, and do not reproduce the asymmetric zero point, full grouping, and packing kernel of KIVI.

| Scheme | Reduction dimension | Scale shape | Question it is suited to answer |
|---|---|---|---|
| Key per-channel | Token dimension | `[..., 1, head_dim]` | How the same channel shares a range across historical tokens |
| Value per-token | `head_dim` dimension | `[..., tokens, 1]` | How the channels within one token share a range |
| Single grouping strategy | fixed-size local group | depends on the group | simple to implement, but may not fit the K/V distribution |

![The two K/V quantization axes](../public/02_PyTorch_Algorithms/54_kv_quantization_axes.svg)
## Step 3: What append, flush, and read each add in cost

New tokens first enter the high-precision residual window, that is, the most recent segment of state that has not yet been quantized; this window is not the sliding attention window that discards old history. Once the limit is exceeded, only the old state that overflows in this round can be quantized while keeping the existing quantized segments unchanged; alternatively, after accumulating to a threshold, the entire prefix can be restored and re-quantized. The two update rules differ in restoration error, flush frequency, and amount of metadata, so the same window length cannot be used to infer the same cost. In the implementation version locked by the current environment, Transformers/HQQ establishes a quantized base segment on the first append, keeps newly added state afterward, and re-quantizes the complete prefix when the threshold is reached.

Reading requires restoring each segment in historical order and then attaching the high-precision tail. If the entire floating-point K/V is restored explicitly first, the temporary tensor and the concatenation still incur memory and time costs; a fused kernel may instead restore while reading. Ignoring metadata, the quantized prefix capacity is approximately $2BHL_qD\,b/8$, and the high-precision tail occupies another $2BHRD\,b_h/8$, where $L_q$ and $R$ are the lengths of the two segments and $b$ and $b_h$ are their respective bit widths. The actual ledger must also count scales, zero points, packing padding, and the underlying storage; a small slice may still reference a complete large tensor. The goal is to compare cache residency, restoration overhead, generation speed, and quality at the same time, rather than comparing only the nominal bit width.

| State or cost | Update or read method | What needs to be checked |
|---|---|---|
| Quantized prefix | incremental segmentation or re-quantization at the threshold | historical order, rewrite scope, number of segments, and scale bytes |
| High-precision window | append the latest state, flush at the threshold | actual residual length, flush timing, underlying storage of the slice |
| Attention read | restore history and attach the high-precision tail, or fuse restoration | shape, order, error, and temporary allocation of the complete K/V |
| Generation cost | statistics, quantization, restoration, concatenation, and computation | standalone Decode timing and fixed-trajectory quality; record the whole-segment average time separately |

<a id="mechanism-practice"></a>

## Step 4: Implement K/V quantization on different axes and appended state

The problem area uses K/V state with shape `[batch, heads, tokens, head_dim]` to reproduce quantization on different axes and a multi-round append lifecycle. The skeleton already provides quantized code generation, restoration, segmented state, and both the actual container bytes and the theoretical packed bytes; you need to complete the Key quantization axis, the Value quantization axis, and how many old tokens should be flushed from the high-precision window in each round.

| TODO / function | Mechanism to implement | Constraints that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Quantize Key per channel<br>`quantize_key_per_channel` | Estimate the per-channel range of Key along the token dimension and generate quantized codes | scale shape is `[..., 1, head_dim]`, all-zero channels still finite | shape, all-zero input, and restoration error |
| TODO 2: Quantize Value per token<br>`quantize_value_per_token` | Estimate the per-token range of Value along the head dimension and generate quantized codes | scale shape is `[..., tokens, 1]`, each token independent | shape, all-zero input, and restoration error |
| TODO 3: Flush state that overflows the high-precision window<br>`append_and_partition` | Compute the number of old tokens flushed from the high-precision window in this round | zero when there is no overflow, the quantized prefix is not rewritten, the total token count is conserved, the read order is unchanged | consecutive appends, old segments preserved, full read, and residency ledger |


```python
from math import isfinite
import torch
```


```python
class KVQuantizationStrategies:
    """Simulate symmetric quantization on different axes plus incremental segmentation; this does not reproduce the complete KIVI or HQQ.

    The input shape is [batch, heads, tokens, head_dim]. Key aggregates its range along the token dimension,
    and V aggregates its range along `head_dim`; the latest token is kept in the high-precision residual window.
    """

    def __init__(self, qmax: int = 7, eps: float = 1e-8):
        # qmax=7 represents the teaching numeric range of signed 4-bit; the tensor is still stored in an int8 container.
        if type(qmax) is not int or not 1 <= qmax <= 127:
            raise ValueError('qmax must be an integer in [1, 127] for the INT8 container.')
        if not isfinite(eps) or not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max:
            raise ValueError('eps must be finite and within the positive normal FP32 range.')
        self.qmax = qmax
        self.code_bits = qmax.bit_length() + 1
        self.eps = eps

    @staticmethod
    def _validate_tensor(x, *, allow_empty=False):
        """Check the single-layer cache shape and the finite input required by the FP32 teaching computation."""
        if x.ndim != 4 or any(x.shape[d] <= 0 for d in (0, 1, 3)) or (not allow_empty and x.shape[-2] == 0):
            raise ValueError('cache must have nonempty [batch, heads, tokens, head_dim] dimensions.')
        if not x.is_floating_point() or not bool(torch.isfinite(x.float()).all()):
            raise ValueError('cache input must be floating point and finite in FP32.')

    def _validate_pair(self, key, value, *, allow_empty=False):
        """K/V use the same shape, device, and high-precision dtype."""
        self._validate_tensor(key, allow_empty=allow_empty)
        self._validate_tensor(value, allow_empty=allow_empty)
        if key.shape != value.shape or key.device != value.device or key.dtype != value.dtype:
            raise ValueError('K/V must share shape, device and dtype.')

    def _validate_state(self, state):
        """One state must keep its quantization configuration, paired segments, and token ledger."""
        if not isinstance(state, dict) or state.get('quantization_config') != (self.qmax, self.eps):
            raise ValueError('state quantization configuration does not match this strategy.')
        self._validate_pair(state['key_residual'], state['value_residual'], allow_empty=True)
        counts = [len(state[name]) for name in ('key_q_segments', 'key_scale_segments', 'value_q_segments', 'value_scale_segments')]
        if len(set(counts)) != 1:
            raise ValueError('quantized segments and scales must be paired.')
        key_tokens = sum(t.shape[-2] for t in state['key_q_segments'])
        value_tokens = sum(t.shape[-2] for t in state['value_q_segments'])
        if key_tokens != value_tokens or state.get('total_tokens') != key_tokens + state['key_residual'].shape[-2]:
            raise ValueError('state token ledger is inconsistent.')

    def _quantize(self, x: torch.Tensor, scale: torch.Tensor):
        """Divide by the restoration scale to generate signed code values; low-bit packing is not performed."""
        return torch.clamp(torch.round(x.float() / scale), -self.qmax, self.qmax).to(torch.int8)

    def restore(self, quantized: torch.Tensor, scale: torch.Tensor):
        """Restore the floating-point approximation with a scale factor compatible with the quantization axis."""
        if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
            raise ValueError('restore scale must be finite and positive.')
        return quantized.to(scale.dtype) * scale

    def quantize_key_per_channel(self, key: torch.Tensor):
        """Estimate the range of each channel along the token dimension to obtain a [..., 1, head_dim] scale factor."""
        self._validate_tensor(key)
        # TODO 1 (Key quantization axis): aggregate absmax along the token dimension with keepdim, then generate a broadcastable scale factor.
        # Note: the scale factor of an all-zero channel must still be finite; do not aggregate along head_dim.
        # key_absmax = ???  # Aggregate along the token dimension with keepdim.
        # key_scale = ???   # absmax/qmax with a positive lower bound; restoration multiplies by this scale.
        # key_q = ???       # INT8 Key quantized codes.
        raise NotImplementedError("TODO 1: quantize Key per channel")

    def quantize_value_per_token(self, value: torch.Tensor):
        """Aggregate the range of each token along head_dim to obtain a [..., tokens, 1] scale factor."""
        self._validate_tensor(value)
        # TODO 2 (V quantization axis): aggregate absmax along head_dim with keepdim, then generate a broadcastable scale factor.
        # Note: keep an independent scale factor for each token; do not aggregate along the token dimension.
        # value_absmax = ???  # Aggregate along head_dim with keepdim.
        # value_scale = ???   # absmax/qmax of each token, with a positive lower bound.
        # value_q = ???       # INT8 V quantized codes.
        raise NotImplementedError("TODO 2: quantize Value per token")

    def append_and_partition(self, state: dict | None, new_key: torch.Tensor,
                             new_value: torch.Tensor, residual_length: int):
        """Append new state, and quantize only the old tokens that overflow the high-precision window in this round."""
        if type(residual_length) is not int or residual_length <= 0:
            raise ValueError('residual_length must be a positive integer.')
        self._validate_pair(new_key, new_value)
        new_key, new_value = new_key.detach(), new_value.detach()
        if state is not None:
            self._validate_state(state)
            old = state['key_residual']
            if old.shape[:-2] + old.shape[-1:] != new_key.shape[:-2] + new_key.shape[-1:] or old.device != new_key.device or old.dtype != new_key.dtype:
                raise ValueError('cache batch, heads, head_dim, dtype and device must stay fixed.')
            if state['residual_length'] != residual_length:
                raise ValueError('residual_length must stay fixed within one cache.')

        if state is None:
            empty_shape = new_key.shape[:-2] + (0, new_key.shape[-1])
            state = {
                "key_q_segments": [], "key_scale_segments": [],
                "value_q_segments": [], "value_scale_segments": [],
                "key_residual": new_key.new_empty(empty_shape),
                "value_residual": new_value.new_empty(empty_shape),
            }

        key_residual_all = torch.cat((state["key_residual"], new_key), dim=-2)
        value_residual_all = torch.cat((state["value_residual"], new_value), dim=-2)
        # TODO 3 (window flush mechanism): compute only the number of old tokens that exceed residual_length in this round.
        # flush_tokens = ???  # zero when there is no overflow; do not count already quantized segments again.
        raise NotImplementedError("TODO 3: compute newly flushed token count")

        key_flush = key_residual_all[..., :flush_tokens, :]
        value_flush = value_residual_all[..., :flush_tokens, :]
        key_residual = key_residual_all[..., flush_tokens:, :].clone()
        value_residual = value_residual_all[..., flush_tokens:, :].clone()
        key_q_segments = list(state["key_q_segments"])
        key_scale_segments = list(state["key_scale_segments"])
        value_q_segments = list(state["value_q_segments"])
        value_scale_segments = list(state["value_scale_segments"])
        if flush_tokens:
            key_q, key_scale = self.quantize_key_per_channel(key_flush)
            value_q, value_scale = self.quantize_value_per_token(value_flush)
            key_q_segments.append(key_q)
            key_scale_segments.append(key_scale)
            value_q_segments.append(value_q)
            value_scale_segments.append(value_scale)

        quantized_tokens = sum(segment.shape[-2] for segment in key_q_segments)
        return {
            "key_q_segments": key_q_segments,
            "key_scale_segments": key_scale_segments,
            "value_q_segments": value_q_segments,
            "value_scale_segments": value_scale_segments,
            "key_residual": key_residual,
            "value_residual": value_residual,
            "quantization_config": (self.qmax, self.eps),
            "residual_length": residual_length,
            "flushed_tokens": flush_tokens,
            "quantized_tokens": quantized_tokens,
            "total_tokens": quantized_tokens + key_residual.shape[-2],
        }

    def read_state(self, state):
        """Restore the entire prefix in append order and concatenate the tail; the temporary complete floating-point K/V is not counted in the persistent ledger."""
        self._validate_state(state)
        keys = [self.restore(q, scale) for q, scale in zip(state['key_q_segments'], state['key_scale_segments'])]
        values = [self.restore(q, scale) for q, scale in zip(state['value_q_segments'], state['value_scale_segments'])]
        return (torch.cat(keys + [state['key_residual'].float()], dim=-2),
                torch.cat(values + [state['value_residual'].float()], dim=-2))

    def state_bytes(self, state):
        """Account for the tensors, metadata, and independent underlying storage of the current state; Python objects and allocator caches are not included."""
        self._validate_state(state)
        codes = state['key_q_segments'] + state['value_q_segments']
        scales = state['key_scale_segments'] + state['value_scale_segments']
        residuals = [state['key_residual'], state['value_residual']]
        tensors = codes + scales + residuals
        storage_bytes = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            storage_bytes[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
        metadata_bytes = sum(t.numel() * t.element_size() for t in scales)
        residual_bytes = sum(t.numel() * t.element_size() for t in residuals)
        code_bytes = sum(t.numel() * t.element_size() for t in codes)
        return {'code_bits': self.code_bits, 'metadata_bytes': metadata_bytes,
                'residual_bytes': residual_bytes, 'container_code_bytes': code_bytes,
                'logical_state_bytes': code_bytes + metadata_bytes + residual_bytes,
                'physical_storage_bytes': sum(storage_bytes.values()),
                'minimum_packed_state_bytes': sum((t.numel() * self.code_bits + 7) // 8 for t in codes) + metadata_bytes + residual_bytes}

    def compare(self, key: torch.Tensor, value: torch.Tensor):
        """Return the shapes, bytes, and restoration error of the two quantized states."""
        self._validate_pair(key, value)
        key_q, key_scale = self.quantize_key_per_channel(key)
        value_q, value_scale = self.quantize_value_per_token(value)
        key_restored = self.restore(key_q, key_scale)
        value_restored = self.restore(value_q, value_scale)
        return {
            "key_scale_shape": tuple(key_scale.shape),
            "value_scale_shape": tuple(value_scale.shape),
            "key_mse": torch.mean((key.float() - key_restored) ** 2),
            "value_mse": torch.mean((value.float() - value_restored) ** 2),
            "code_bits": self.code_bits,
            "packing_implemented": False,
            "raw_bytes": key.numel() * key.element_size() + value.numel() * value.element_size(),
            "container_quantized_bytes": (key_q.numel() * key_q.element_size()
                                          + value_q.numel() * value_q.element_size()
                                          + key_scale.numel() * key_scale.element_size()
                                          + value_scale.numel() * value_scale.element_size()),
            "packed_quantized_bytes": (((key_q.numel() * self.code_bits + 7) // 8)
                                       + ((value_q.numel() * self.code_bits + 7) // 8)
                                       + key_scale.numel() * key_scale.element_size()
                                       + value_scale.numel() * value_scale.element_size()),
        }

```

## Test

The tests verify the K/V quantization axes, all-zero ranges, multiple append rounds, quantized segments staying unchanged, the high-precision window boundary, and both logical bytes and actual storage; each of the three mechanism TODOs has its own test entry point.


```python
# Mechanism tests: K/V quantization axes, appended state, high-precision residual window, and the capacity ledger.
def test_key_per_channel_scale_shape():
    """TODO 1: The Key scale factor is 1 along the token dimension and keeps head_dim."""
    key = torch.randn(1, 2, 5, 8)
    key_q, key_scale = KVQuantizationStrategies().quantize_key_per_channel(key)
    assert key_q.shape == key.shape
    assert key_scale.shape == (1, 2, 1, 8)


def test_value_per_token_scale_shape():
    """TODO 2: The value scale factor keeps one scalar for each token."""
    value = torch.randn(1, 2, 5, 8)
    value_q, value_scale = KVQuantizationStrategies().quantize_value_per_token(value)
    assert value_q.shape == value.shape
    assert value_scale.shape == (1, 2, 5, 1)


def test_append_state_contract():
    """Skeleton contract: the total number of K/V tokens is conserved after appending."""
    strategy = KVQuantizationStrategies()
    key = torch.randn(1, 2, 3, 8)
    value = torch.randn(1, 2, 3, 8)
    new_key = torch.randn(1, 2, 2, 8)
    new_value = torch.randn(1, 2, 2, 8)
    state = strategy.append_and_partition(None, key, value, residual_length=4)
    state = strategy.append_and_partition(state, new_key, new_value, residual_length=4)
    assert state["total_tokens"] == 5
    assert state["quantized_tokens"] + state["key_residual"].shape[-2] == 5
    assert state["quantized_tokens"] + state["value_residual"].shape[-2] == 5


def test_residual_window_partition_contract():
    """TODO 3: The old prefix beyond the window is quantized, and the latest token stays high precision."""
    key = torch.randn(1, 2, 3, 8)
    value = torch.randn(1, 2, 3, 8)
    new_key = torch.randn(1, 2, 2, 8)
    new_value = torch.randn(1, 2, 2, 8)
    strategy = KVQuantizationStrategies()
    state = strategy.append_and_partition(None, key, value, residual_length=2)
    state = strategy.append_and_partition(state, new_key, new_value, residual_length=2)
    assert state["quantized_tokens"] == 3
    assert sum(segment.shape[-2] for segment in state["key_q_segments"]) == 3
    assert state["key_residual"].shape[-2] == 2
    assert state["value_residual"].shape[-2] == 2


def test_previous_quantized_segments_are_not_rewritten():
    """TODO 3: Consecutive appends only add new segments and do not rewrite the quantized prefix."""
    strategy = KVQuantizationStrategies()
    state = strategy.append_and_partition(
        None, torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4), residual_length=2
    )
    first_segment = state["key_q_segments"][0].clone()
    state = strategy.append_and_partition(
        state, torch.randn(1, 1, 2, 4), torch.randn(1, 1, 2, 4), residual_length=2
    )
    assert len(state["key_q_segments"]) == 2
    assert torch.equal(state["key_q_segments"][0], first_segment)
    assert state["flushed_tokens"] == 2


def test_window_without_overflow_contract():
    """TODO 3 boundary: when the cache has not exceeded the window, no quantized prefix should be fabricated."""
    key = torch.randn(1, 1, 1, 4)
    value = torch.randn(1, 1, 1, 4)
    new_key = torch.randn(1, 1, 1, 4)
    new_value = torch.randn(1, 1, 1, 4)
    strategy = KVQuantizationStrategies()
    state = strategy.append_and_partition(None, key, value, residual_length=4)
    state = strategy.append_and_partition(state, new_key, new_value, residual_length=4)
    assert state["quantized_tokens"] == 0
    assert state["flushed_tokens"] == 0
    assert state["key_residual"].shape[-2] == 2


def test_restore_and_budget_contract():
    """Both states can be restored to finite values, and the scale metadata is counted in the byte ledger."""
    torch.manual_seed(0)
    key, value = torch.randn(1, 2, 7, 8), torch.randn(1, 2, 7, 8)
    result = KVQuantizationStrategies().compare(key, value)
    assert torch.isfinite(result["key_mse"]) and torch.isfinite(result["value_mse"])
    assert result["packed_quantized_bytes"] < result["raw_bytes"]
    assert result["packed_quantized_bytes"] < result["container_quantized_bytes"]


def test_zero_range_scale_is_finite():
    """TODO 1/2 boundary: all-zero K/V must not produce an infinite scale factor."""
    strategy = KVQuantizationStrategies()
    zeros = torch.zeros(1, 1, 3, 4)
    _, key_scale = strategy.quantize_key_per_channel(zeros)
    _, value_scale = strategy.quantize_value_per_token(zeros)
    assert torch.isfinite(key_scale).all() and torch.isfinite(value_scale).all()


def test_scale_formula_and_separate_packing():
    """The scale direction matches the formula, the bit count is derived from the code values, and K/V are rounded to whole bytes separately."""
    x = torch.tensor([[[[-14.0], [3.0]]]])
    strategy = KVQuantizationStrategies(qmax=7)
    _, scale = strategy.quantize_key_per_channel(x)
    torch.testing.assert_close(scale, torch.full_like(scale, 2.0))
    _, value_scale = strategy.quantize_value_per_token(torch.tensor([[[[3.0, -4.0]]]]))
    torch.testing.assert_close(value_scale, torch.full_like(value_scale, 4.0 / 7.0))
    for qmax, bits in ((1, 2), (7, 4), (127, 8)):
        row = KVQuantizationStrategies(qmax=qmax).compare(torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1))
        assert row['code_bits'] == bits and row['packing_implemented'] is False
        assert row['packed_quantized_bytes'] == 2 + 8
        wide = torch.ones(1, 1, 1, 8)
        row = KVQuantizationStrategies(qmax=qmax).compare(wide, wide)
        assert row['packed_quantized_bytes'] == 2 * bits + 36


def test_full_read_order_and_owned_residual_storage():
    """Multiple read rounds preserve the historical order; the tail does not reference the large buffer from before the flush and keeps no gradient graph."""
    strategy = KVQuantizationStrategies()
    full_key = torch.arange(1, 13, dtype=torch.float32).reshape(1, 1, 6, 2).requires_grad_()
    full_value = -full_key.detach()
    state = None
    for start, end in ((0, 3), (3, 4), (4, 6)):
        state = strategy.append_and_partition(state, full_key[..., start:end, :], full_value[..., start:end, :], 2)
    key, value = strategy.read_state(state)
    expected_key = torch.cat([strategy.restore(q, s) for q, s in zip(state['key_q_segments'], state['key_scale_segments'])] + [full_key[..., -2:, :].detach()], dim=-2)
    expected_value = torch.cat([strategy.restore(q, s) for q, s in zip(state['value_q_segments'], state['value_scale_segments'])] + [full_value[..., -2:, :]], dim=-2)
    torch.testing.assert_close(key, expected_key)
    torch.testing.assert_close(value, expected_value)
    assert key.shape[-2] == state['total_tokens'] == 6 and not key.requires_grad
    offset = 0
    for segment, scale in zip(state['key_q_segments'], state['key_scale_segments']):
        length = segment.shape[-2]
        original = full_key.detach()[..., offset:offset + length, :]
        assert bool(((key[..., offset:offset + length, :] - original).abs() <= scale / 2 + 1e-6).all())
        offset += length
    assert torch.equal(key[..., -2:, :], full_key[..., -2:, :])
    for name in ('key_residual', 'value_residual'):
        tail = state[name]
        assert tail.untyped_storage().nbytes() == tail.numel() * tail.element_size()
    ledger = strategy.state_bytes(state)
    assert ledger['physical_storage_bytes'] == ledger['logical_state_bytes']
    assert ledger['minimum_packed_state_bytes'] <= ledger['logical_state_bytes']
    full_key.detach().fill_(999)
    assert torch.equal(strategy.read_state(state)[0], key)


def test_recovery_error_bounds_and_small_segment_metadata():
    """The restoration error of different shapes is bounded by half a scale; a small segment does not guarantee capacity savings."""
    torch.manual_seed(3)
    strategy = KVQuantizationStrategies()
    for shape in ((1, 1, 1, 3), (2, 3, 5, 7)):
        x = torch.randn(shape)
        for quantize in (strategy.quantize_key_per_channel, strategy.quantize_value_per_token):
            codes, scale = quantize(x)
            assert bool(((strategy.restore(codes, scale) - x).abs() <= scale / 2 + 1e-6).all())
    x = torch.ones(1, 1, 1, 1)
    row = strategy.compare(x, x)
    assert row['container_quantized_bytes'] > row['raw_bytes']


def test_invalid_inputs_and_cache_identity():
    """Reject invalid code values, inputs, and windows, as well as continued use of state across configurations or shapes."""
    strategy = KVQuantizationStrategies()
    x = torch.ones(1, 1, 3, 2)
    state = strategy.append_and_partition(None, x, x, 2)
    calls = [lambda: KVQuantizationStrategies(qmax=0), lambda: KVQuantizationStrategies(qmax=128),
             lambda: KVQuantizationStrategies(eps=float('nan')),
             lambda: strategy.compare(torch.empty(1, 1, 0, 2), torch.empty(1, 1, 0, 2)),
             lambda: strategy.compare(torch.full_like(x, float('nan')), x),
             lambda: strategy.append_and_partition(None, x, x, 1.5),
             lambda: strategy.append_and_partition(state, x.double(), x.double(), 2),
             lambda: strategy.append_and_partition(state, x, x, 3),
             lambda: KVQuantizationStrategies(qmax=3).append_and_partition(state, x, x, 2)]
    for call in calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError('invalid input or incompatible cache must fail')


def run_kv_strategy_tests():
    """Summarize the twelve groups of tests for K/V quantization on different axes, appended state, and window boundaries."""
    for test in (test_key_per_channel_scale_shape, test_value_per_token_scale_shape,
                 test_append_state_contract, test_residual_window_partition_contract,
                 test_previous_quantized_segments_are_not_rewritten,
                 test_window_without_overflow_contract,
                 test_restore_and_budget_contract, test_zero_range_scale_is_finite,
                 test_scale_formula_and_separate_packing, test_full_read_order_and_owned_residual_storage,
                 test_recovery_error_bounds_and_small_segment_metadata, test_invalid_inputs_and_cache_identity):
        test()
    print("✅ KV Cache 策略测试通过：量化轴、追加状态、窗口边界与字节账本均已验证。")


run_kv_strategy_tests()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you run into difficulties, scroll down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
class KVQuantizationStrategies:
    """Simulate symmetric quantization on different axes plus incremental segmentation; this does not reproduce the complete KIVI or HQQ.

    The input shape is [batch, heads, tokens, head_dim]. Key aggregates its range along the token dimension,
    and V aggregates its range along `head_dim`; the latest token is kept in the high-precision residual window.
    """

    def __init__(self, qmax: int = 7, eps: float = 1e-8):
        # qmax=7 represents the teaching numeric range of signed 4-bit; the tensor is still stored in an int8 container.
        if type(qmax) is not int or not 1 <= qmax <= 127:
            raise ValueError('qmax must be an integer in [1, 127] for the INT8 container.')
        if not isfinite(eps) or not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max:
            raise ValueError('eps must be finite and within the positive normal FP32 range.')
        self.qmax = qmax
        self.code_bits = qmax.bit_length() + 1
        self.eps = eps

    @staticmethod
    def _validate_tensor(x, *, allow_empty=False):
        """Check the single-layer cache shape and the finite input required by the FP32 teaching computation."""
        if x.ndim != 4 or any(x.shape[d] <= 0 for d in (0, 1, 3)) or (not allow_empty and x.shape[-2] == 0):
            raise ValueError('cache must have nonempty [batch, heads, tokens, head_dim] dimensions.')
        if not x.is_floating_point() or not bool(torch.isfinite(x.float()).all()):
            raise ValueError('cache input must be floating point and finite in FP32.')

    def _validate_pair(self, key, value, *, allow_empty=False):
        """K/V use the same shape, device, and high-precision dtype."""
        self._validate_tensor(key, allow_empty=allow_empty)
        self._validate_tensor(value, allow_empty=allow_empty)
        if key.shape != value.shape or key.device != value.device or key.dtype != value.dtype:
            raise ValueError('K/V must share shape, device and dtype.')

    def _validate_state(self, state):
        """One state must keep its quantization configuration, paired segments, and token ledger."""
        if not isinstance(state, dict) or state.get('quantization_config') != (self.qmax, self.eps):
            raise ValueError('state quantization configuration does not match this strategy.')
        self._validate_pair(state['key_residual'], state['value_residual'], allow_empty=True)
        counts = [len(state[name]) for name in ('key_q_segments', 'key_scale_segments', 'value_q_segments', 'value_scale_segments')]
        if len(set(counts)) != 1:
            raise ValueError('quantized segments and scales must be paired.')
        key_tokens = sum(t.shape[-2] for t in state['key_q_segments'])
        value_tokens = sum(t.shape[-2] for t in state['value_q_segments'])
        if key_tokens != value_tokens or state.get('total_tokens') != key_tokens + state['key_residual'].shape[-2]:
            raise ValueError('state token ledger is inconsistent.')

    def _quantize(self, x: torch.Tensor, scale: torch.Tensor):
        """Divide by the restoration scale to generate signed code values; low-bit packing is not performed."""
        return torch.clamp(torch.round(x.float() / scale), -self.qmax, self.qmax).to(torch.int8)

    def restore(self, quantized: torch.Tensor, scale: torch.Tensor):
        """Restore the floating-point approximation with a scale factor compatible with the quantization axis."""
        if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
            raise ValueError('restore scale must be finite and positive.')
        return quantized.to(scale.dtype) * scale

    def quantize_key_per_channel(self, key: torch.Tensor):
        """Estimate the range of each channel along the token dimension to obtain a [..., 1, head_dim] scale factor."""
        self._validate_tensor(key)
        # TODO 1 (Key quantization axis): aggregate absmax along the token dimension with keepdim, then generate a broadcastable scale factor.
        # Note: the scale factor of an all-zero channel must still be finite; do not aggregate along head_dim.
        # key_absmax = ???  # Aggregate along the token dimension with keepdim.
        # key_scale = ???   # absmax/qmax with a positive lower bound; restoration multiplies by this scale.
        # key_q = ???       # INT8 Key quantized codes.
        key_absmax = key.float().abs().amax(dim=-2, keepdim=True)
        key_scale = (key_absmax / self.qmax).clamp_min(self.eps)
        key_q = self._quantize(key, key_scale)
        return key_q, key_scale

    def quantize_value_per_token(self, value: torch.Tensor):
        """Aggregate the range of each token along head_dim to obtain a [..., tokens, 1] scale factor."""
        self._validate_tensor(value)
        # TODO 2 (V quantization axis): aggregate absmax along head_dim with keepdim, then generate a broadcastable scale factor.
        # Note: keep an independent scale factor for each token; do not aggregate along the token dimension.
        # value_absmax = ???  # Aggregate along head_dim with keepdim.
        # value_scale = ???   # absmax/qmax of each token, with a positive lower bound.
        # value_q = ???       # INT8 V quantized codes.
        value_absmax = value.float().abs().amax(dim=-1, keepdim=True)
        value_scale = (value_absmax / self.qmax).clamp_min(self.eps)
        value_q = self._quantize(value, value_scale)
        return value_q, value_scale

    def append_and_partition(self, state: dict | None, new_key: torch.Tensor,
                             new_value: torch.Tensor, residual_length: int):
        """Append new state, and quantize only the old tokens that overflow the high-precision window in this round."""
        if type(residual_length) is not int or residual_length <= 0:
            raise ValueError('residual_length must be a positive integer.')
        self._validate_pair(new_key, new_value)
        new_key, new_value = new_key.detach(), new_value.detach()
        if state is not None:
            self._validate_state(state)
            old = state['key_residual']
            if old.shape[:-2] + old.shape[-1:] != new_key.shape[:-2] + new_key.shape[-1:] or old.device != new_key.device or old.dtype != new_key.dtype:
                raise ValueError('cache batch, heads, head_dim, dtype and device must stay fixed.')
            if state['residual_length'] != residual_length:
                raise ValueError('residual_length must stay fixed within one cache.')

        if state is None:
            empty_shape = new_key.shape[:-2] + (0, new_key.shape[-1])
            state = {
                "key_q_segments": [], "key_scale_segments": [],
                "value_q_segments": [], "value_scale_segments": [],
                "key_residual": new_key.new_empty(empty_shape),
                "value_residual": new_value.new_empty(empty_shape),
            }

        key_residual_all = torch.cat((state["key_residual"], new_key), dim=-2)
        value_residual_all = torch.cat((state["value_residual"], new_value), dim=-2)
        # TODO 3 (window flush mechanism): compute only the number of old tokens that exceed residual_length in this round.
        flush_tokens = max(key_residual_all.shape[-2] - residual_length, 0)

        key_flush = key_residual_all[..., :flush_tokens, :]
        value_flush = value_residual_all[..., :flush_tokens, :]
        key_residual = key_residual_all[..., flush_tokens:, :].clone()
        value_residual = value_residual_all[..., flush_tokens:, :].clone()
        key_q_segments = list(state["key_q_segments"])
        key_scale_segments = list(state["key_scale_segments"])
        value_q_segments = list(state["value_q_segments"])
        value_scale_segments = list(state["value_scale_segments"])
        if flush_tokens:
            key_q, key_scale = self.quantize_key_per_channel(key_flush)
            value_q, value_scale = self.quantize_value_per_token(value_flush)
            key_q_segments.append(key_q)
            key_scale_segments.append(key_scale)
            value_q_segments.append(value_q)
            value_scale_segments.append(value_scale)

        quantized_tokens = sum(segment.shape[-2] for segment in key_q_segments)
        return {
            "key_q_segments": key_q_segments,
            "key_scale_segments": key_scale_segments,
            "value_q_segments": value_q_segments,
            "value_scale_segments": value_scale_segments,
            "key_residual": key_residual,
            "value_residual": value_residual,
            "quantization_config": (self.qmax, self.eps),
            "residual_length": residual_length,
            "flushed_tokens": flush_tokens,
            "quantized_tokens": quantized_tokens,
            "total_tokens": quantized_tokens + key_residual.shape[-2],
        }

    def read_state(self, state):
        """Restore the entire prefix in append order and concatenate the tail; the temporary complete floating-point K/V is not counted in the persistent ledger."""
        self._validate_state(state)
        keys = [self.restore(q, scale) for q, scale in zip(state['key_q_segments'], state['key_scale_segments'])]
        values = [self.restore(q, scale) for q, scale in zip(state['value_q_segments'], state['value_scale_segments'])]
        return (torch.cat(keys + [state['key_residual'].float()], dim=-2),
                torch.cat(values + [state['value_residual'].float()], dim=-2))

    def state_bytes(self, state):
        """Account for the tensors, metadata, and independent underlying storage of the current state; Python objects and allocator caches are not included."""
        self._validate_state(state)
        codes = state['key_q_segments'] + state['value_q_segments']
        scales = state['key_scale_segments'] + state['value_scale_segments']
        residuals = [state['key_residual'], state['value_residual']]
        tensors = codes + scales + residuals
        storage_bytes = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            storage_bytes[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
        metadata_bytes = sum(t.numel() * t.element_size() for t in scales)
        residual_bytes = sum(t.numel() * t.element_size() for t in residuals)
        code_bytes = sum(t.numel() * t.element_size() for t in codes)
        return {'code_bits': self.code_bits, 'metadata_bytes': metadata_bytes,
                'residual_bytes': residual_bytes, 'container_code_bytes': code_bytes,
                'logical_state_bytes': code_bytes + metadata_bytes + residual_bytes,
                'physical_storage_bytes': sum(storage_bytes.values()),
                'minimum_packed_state_bytes': sum((t.numel() * self.code_bits + 7) // 8 for t in codes) + metadata_bytes + residual_bytes}

    def compare(self, key: torch.Tensor, value: torch.Tensor):
        """Return the shapes, bytes, and restoration error of the two quantized states."""
        self._validate_pair(key, value)
        key_q, key_scale = self.quantize_key_per_channel(key)
        value_q, value_scale = self.quantize_value_per_token(value)
        key_restored = self.restore(key_q, key_scale)
        value_restored = self.restore(value_q, value_scale)
        return {
            "key_scale_shape": tuple(key_scale.shape),
            "value_scale_shape": tuple(value_scale.shape),
            "key_mse": torch.mean((key.float() - key_restored) ** 2),
            "value_mse": torch.mean((value.float() - value_restored) ** 2),
            "code_bits": self.code_bits,
            "packing_implemented": False,
            "raw_bytes": key.numel() * key.element_size() + value.numel() * value.element_size(),
            "container_quantized_bytes": (key_q.numel() * key_q.element_size()
                                          + value_q.numel() * value_q.element_size()
                                          + key_scale.numel() * key_scale.element_size()
                                          + value_scale.numel() * value_scale.element_size()),
            "packed_quantized_bytes": (((key_q.numel() * self.code_bits + 7) // 8)
                                       + ((value_q.numel() * self.code_bits + 7) // 8)
                                       + key_scale.numel() * key_scale.element_size()
                                       + value_scale.numel() * value_scale.element_size()),
        }

```

### Analysis

#### TODO 1: Quantize Key per channel

- Key aggregates its range along the token dimension, so each head-dimension channel keeps an independent scale factor.
- The answer produces a restoration scale of shape `[..., 1, head_dim]`; encoding divides by it, and restoration multiplies by it. Shape, formula, all-zero input, and half-scale error assertions jointly check the quantization axis.

#### TODO 2: Quantize Value per token

- Value aggregates its range along the head dimension, so each token keeps an independent scale factor.
- The answer produces a scale factor of shape `[..., tokens, 1]`; the shape, all-zero input, and restoration error tests prove that each token is independent.

#### TODO 3: Flush state that overflows the high-precision window

- Each round flushes only the old tokens by which the high-precision tail exceeds the residual window; existing quantized segments must not be rewritten, and the total token count must be conserved.
- The answer computes the overflow amount of this round and appends a new segment; the consecutive append, no-overflow, and old-segment preservation tests prove that the lifecycle invariants hold; the full read test checks the order, and the independent tail storage keeps the slice from continuing to occupy the complete buffer.

<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Below, the Step 4 state machine and the Transformers `QuantizedCache` share two K/V appends and the same residual limit. The two paths segment at different times: the teaching implementation flushes the oldest tokens after crossing the limit, whereas the HQQ path establishes a quantized base segment from the first update and keeps subsequently added tokens in the residual segment; therefore the check verifies the shared lifecycle invariants and does not require the scales or restored values to be equal. HQQ restores and re-quantizes the complete prefix when the residual segment reaches the threshold, which differs from the teaching path that keeps old segments; the current check covers two appends of shared input and does not yet cover that threshold rewrite.

| Checked item | Step 4 teaching implementation | Mature framework CPU path | Shared input and passing condition |
|:---|:---|:---|:---|
| Token conservation | `append_and_partition` aggregates quantized segments and the high-precision tail | Transformers `QuantizedCache.get_seq_length` | append 3 then 2 tokens; both paths finally record 5 tokens |
| Quantized base segment and residual segment | flush the oldest tokens after crossing the limit, and keep the latest fixed window | HQQ establishes a quantized base segment on the first update, and subsequently added tokens enter the residual segment | use the same two appends; both paths finally hold quantized state and high-precision residual state at the same time |
| Residual segment and restoration result | the high-precision tail length does not exceed the limit | HQQ `keys` / `values` hold the current residual segment, and `update` returns the restored complete state | residual lengths are both at most 4; the restored K/V shapes on both sides cover all tokens and the values are finite; the latest high-precision tail keeps the input values |

```python
import importlib.metadata

from transformers import LlamaConfig, QuantizedCache


def check_kv_cache_framework_conformance():
    """Compare the append lifecycle invariants of the teaching state machine and the Transformers HQQ cache."""
    torch.manual_seed(2)
    residual_length = 4
    key_first = torch.randn(1, 2, 3, 8)
    value_first = torch.randn_like(key_first)
    key_second = torch.randn(1, 2, 2, 8)
    value_second = torch.randn_like(key_second)

    local = KVQuantizationStrategies()
    local_state = local.append_and_partition(
        None, key_first, value_first, residual_length
    )
    local_quantized_before = sum(segment.shape[-2] for segment in local_state["key_q_segments"])
    local_state = local.append_and_partition(
        local_state, key_second, value_second, residual_length
    )
    local_quantized_after = sum(segment.shape[-2] for segment in local_state["key_q_segments"])
    local_key, local_value = local.read_state(local_state)
    local_residual = local_state["key_residual"].shape[-2]
    local_total = local_quantized_after + local_residual

    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=64,
    )
    framework_cache = QuantizedCache(
        backend="hqq", config=config, nbits=4,
        axis_key=1, axis_value=1, q_group_size=8,
        residual_length=residual_length,
    )
    framework_cache.update(key_first, value_first, 0)
    framework_layer = framework_cache.layers[0]
    framework_quantized_before = hasattr(framework_layer, "_quantized_keys")
    restored_key, restored_value = framework_cache.update(
        key_second, value_second, 0
    )
    framework_quantized_after = hasattr(framework_layer, "_quantized_keys")
    framework_residual = framework_layer.keys.shape[-2]

    checks = {
        "local_tokens_are_conserved": local_total == 5,
        "framework_tokens_are_conserved": framework_cache.get_seq_length() == 5,
        "local_crosses_quantization_threshold": local_quantized_before == 0 and local_quantized_after > 0,
        "framework_has_quantized_base": framework_quantized_before and framework_quantized_after,
        "framework_keeps_new_tokens_as_residual": framework_residual == key_second.shape[-2],
        "both_residuals_are_bounded": local_residual <= residual_length and framework_residual <= residual_length,
        "framework_restore_shape_is_complete": restored_key.shape == restored_value.shape == (1, 2, 5, 8),
        "local_restore_shape_is_complete": local_key.shape == local_value.shape == (1, 2, 5, 8),
        "local_restore_is_finite": bool(torch.isfinite(local_key).all() and torch.isfinite(local_value).all()),
        "local_latest_tail_is_unchanged": bool(torch.equal(local_key[..., -2:, :], key_second) and torch.equal(local_value[..., -2:, :], value_second)),
        "framework_latest_tail_is_unchanged": bool(torch.equal(restored_key[..., -2:, :], key_second) and torch.equal(restored_value[..., -2:, :], value_second)),
        "framework_restore_is_finite": bool(torch.isfinite(restored_key).all() and torch.isfinite(restored_value).all()),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"框架一致性核对失败：{failed}")
    return {
        "status": "passed",
        "check_kind": "shared_input_lifecycle_invariants",
        "quantization_algorithm_equivalence_claimed": False,
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "hqq": importlib.metadata.version("hqq"),
        },
        "checks": checks,
        "partition_observation": {
            "teaching_residual_tokens": local_residual,
            "transformers_residual_tokens": framework_residual,
        },
    }


framework_check = check_kv_cache_framework_conformance()
framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — compare floating-point and quantized KV Cache with Transformers

The CPU problems use symmetric quantization on different axes with incremental segmentation; the GPU experiment runs the real Transformers `DynamicCache` and `QuantizedCache` in pairs under the same model snapshot: the context matrix observes how capacity changes with length, and the residual window matrix compares the whole-segment generation cost under different windows. The current matrix does not record flush events one by one.

| Learning question | Already confirmed on CPU | To confirm on GPU |
|---|---|---|
| When cache quantization is worth enabling | quantization axes, appended state, residual window, and capacity ledger | incremental peak, fixed-trajectory quality, generation cost, and residual-window differences of the real cache path |

### 5.1 Fixed environment, model, and cache candidate matrix

This experiment uses `Q-CUDA-MECHANISM`. On the first run, complete the [quantization mechanism GPU environment Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cuda-mechanism-quickstart); in an existing environment, run the Profile preflight and then start JupyterLab. HQQ only provides the Transformers cache quantization mechanism and does not represent the vLLM or SGLang Serving backend.

The capacity matrix fixes the residual window and changes only the context length; the window matrix fixes the context and generation length and changes only the residual window. The current candidate selects `axis=1` for both K and V of HQQ; this is the configuration of this experiment, not a claim that HQQ supports only this axis. This matrix compares the capacity, quality, and generation cost of a same-axis cache; it does not compare whether a strategy with different K/V axes is better. When changing the model, matrix, or cache bit width, use a new run label and workload version.

| Configuration layer | Fixed scope in this section | Modification rule |
|---|---|---|
| Environment | `Q-CUDA-MECHANISM`; Transformers + HQQ; a single NVIDIA GPU | do not mix with vLLM/SGLang environments |
| Model and input | `Qwen/Qwen2.5-0.5B-Instruct`; fixed prompt extended to the target length | create a new run record after the model or prompt changes |
| Capacity matrix | 512 / 2048 / 4096 tokens; generate 64 tokens; residual window fixed at 128 | change only the context length and cache implementation each time |
| Window matrix | 512-token context; generate 128 tokens; residual window 16 / 32 / 64 | change only the cache implementation and residual window each time |
| Candidate configuration | HQQ 4-bit; group size 64; both K/V use `axis=1` | produces only same-axis HQQ cache evidence, and does not replace a KIVI implementation with different axes |
| Measurement metrics | incremental peak, average generation milliseconds/token, fixed-trajectory NLL, Top-k overlap rate, generation divergence | do not interpret the whole-segment average time as TTFT or TPOT |
| Admission thresholds | mean NLL delta ≤ 0.50; mean Top-5 overlap ≥ 0.60; latency ratio ≤ 2.00 | NLL ratio and greedy agreement rate are diagnostic only |
| Result asset | paired matrix JSON | formal re-measurement uses a unique `RUN_LABEL` |


```python
# 5.1 Defines only the model, cache strategies, and measurement scope; by default it does not download the model or occupy the GPU.
import os
from pathlib import Path

# Learner entry point: a normal re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run: only registers the plan; switch to real_gpu after confirming the environment.
RUN_LABEL = "default18"  # Default default18; formal re-measurement should use a unique label to avoid overwriting old results.

# Model source: main is automatically resolved in 5.2 to the immutable commit used by this run.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Single-GPU mechanism baseline; old results must not be merged after changing the model.
MODEL_REVISION = "main"  # May be a branch, tag, or commit hash.
HF_HUB_CACHE = os.getenv("HF_HUB_CACHE")  # Optional model cache environment variable; the default directory is used when unset.
MODEL_CACHE_DIR = Path(HF_HUB_CACHE) if HF_HUB_CACHE else None  # Cache path passed to the model loader.
LOCAL_FILES_ONLY = False  # The first run allows downloads; set to True when the model is already cached and an offline re-measurement is needed.

# Fixed experiment identity: increment the version when the protocol changes; do not encode the version into a stable ID.
ENVIRONMENT_PROFILE = "Q-CUDA-MECHANISM"  # The Profile preflight of the same name must pass before running.
WORKLOAD_ID = "quant-kv-runtime"  # Paired matrix of the floating-point cache and the quantized cache.
WORKLOAD_VERSION = "v5"  # v5 uses absolute NLL delta admission and selects candidates by absolute memory savings.

# Workload and candidate matrix: increment WORKLOAD_VERSION when changing the following content.
PROMPT = "Explain why KV Cache grows with context length."  # Repeat the tokenization result to construct an exact context length.
CONTEXT_LENGTHS = (512, 2048, 4096)  # Capacity matrix: advance from a short context to the range where cache capacity starts to dominate.
CONTEXT_MATRIX_NEW_TOKENS = 64  # The capacity matrix fixes the generation length and compares only context growth.
FIXED_RESIDUAL_LENGTH = 128  # The capacity matrix fixes the high-precision residual window.
WINDOW_CONTEXT_LENGTH = 512  # The window matrix fixes the context to avoid confounding with the capacity variable.
WINDOW_MATRIX_NEW_TOKENS = 128  # Must be larger than the largest residual window so that window flushes really occur.
MODEL_DTYPE = "bfloat16"  # Keep the same floating-point baseline as the other real-model experiments in the quantization topic.
CACHE_BACKEND = "hqq"  # Quantized execution backend supported by Transformers QuantizedCache.
KV_NBITS = 4  # Target bit width of the historical K/V.
Q_GROUP_SIZE = 64  # HQQ quantization group size; a new workload version is required after changing it.
RESIDUAL_LENGTHS = (16, 32, 64)  # The window matrix covers multiple flushes, fewer flushes, and boundary flushes.
WARMUP_STEPS = 1  # Number of warmup runs before formal timing for each cache candidate.
REPEAT_STEPS = 3  # Number of repeated generations for each cache candidate.
QUALITY_TOKENS = 16  # Continuation length used for fixed-trajectory quality evaluation.
TOP_K = 5  # Compare the set overlap rate of the top K tokens in the candidate distribution at each step.
MAX_MEAN_NLL_DELTA = 0.50  # Maximum allowed delta of the candidate mean NLL minus the floating-point baseline mean NLL.
MIN_TOPK_OVERLAP = 0.60  # Minimum mean overlap rate of the per-step Top-k sets between the candidate and the floating-point baseline.
MAX_LATENCY_RATIO = 2.00  # The candidate's whole-segment generation time is at most 2x the floating-point baseline; not a strict TPOT threshold.
SEED = 42  # Fix greedy generation and input construction.

OUTPUT_RELATIVE_PATH = (  # Repository-relative result path written by 5.2.
    f"benchmarks/results/54_transformers_quantized_cache_matrix_{RUN_LABEL}.json"
)

```

### 5.2 Run the paired floating-point / quantized cache experiment

The real run reuses the same model. The capacity matrix fixes the residual window and changes the context length, while comparing NLL and Top-k on a fixed continuation; the window matrix fixes the context and generates 128 tokens, so that the three windows 16 / 32 / 64 cause different numbers of state flushes. HQQ uses `axis=1` for K/V; dependency or backend failures are written to JSON and are not recorded as quantization gains.


```python
# 5.2 Runs the paired experiment with the real Transformers cache implementations and saves re-measurable JSON.
from tools.notebook_runtime import package_version, resolve_model_commit
from tools.project_runtime import resolve_project_root

import hashlib
import importlib.metadata
import json
import platform
import statistics
import time

import torch
import torch.nn.functional as F

REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH


def synchronize():
    """Synchronize the device at CUDA timing boundaries so that only asynchronous submission time is not measured."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


result = {
    "schema_version": "quantization-mechanism-gpu/v7",
    "chapter": "54",
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "environment_profile": ENVIRONMENT_PROFILE,
    "framework": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": package_version("transformers"),
        "hqq": package_version("hqq"),
    },
    "hardware": {
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    },
    "workload": {
        "workload_id": WORKLOAD_ID,
        "workload_version": WORKLOAD_VERSION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "resolved_model_commit": None,
        "revision_resolution_source": None,
        "cache_dir": str(MODEL_CACHE_DIR) if MODEL_CACHE_DIR else None,
        "context_lengths": list(CONTEXT_LENGTHS),
        "context_matrix_new_tokens": CONTEXT_MATRIX_NEW_TOKENS,
        "fixed_residual_length": FIXED_RESIDUAL_LENGTH,
        "window_context_length": WINDOW_CONTEXT_LENGTH,
        "window_matrix_new_tokens": WINDOW_MATRIX_NEW_TOKENS,
        "model_dtype": MODEL_DTYPE,
        "residual_lengths": list(RESIDUAL_LENGTHS),
        "warmup_steps": WARMUP_STEPS,
        "repeat_steps": REPEAT_STEPS,
        "quality_tokens": QUALITY_TOKENS,
        "top_k": TOP_K,
        "max_mean_nll_delta": MAX_MEAN_NLL_DELTA,
        "min_topk_overlap": MIN_TOPK_OVERLAP,
        "max_latency_ratio": MAX_LATENCY_RATIO,
        "seed": SEED,
        "run_label": RUN_LABEL,
        "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
    },
    "baseline": {"name": "dynamic_cache"},
    "candidate_family": {
        "name": "quantized_cache",
        "backend": CACHE_BACKEND,
        "nbits": KV_NBITS,
        "q_group_size": Q_GROUP_SIZE,
        "residual_lengths": list(RESIDUAL_LENGTHS),
    },
    "measurement_matrix": [],
    "mechanism_metrics": {},
    "failure": None,
    "evidence_level": "environment_preflight",
    "decision": "ready_to_measure",
}

if RUN_MODE == "real_gpu":
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu 但 CUDA 不可用")

        from transformers import AutoModelForCausalLM, AutoTokenizer

        resolved_commit, resolution_source = resolve_model_commit(
            MODEL_ID, MODEL_REVISION, MODEL_CACHE_DIR, LOCAL_FILES_ONLY
        )
        result["workload"]["resolved_model_commit"] = resolved_commit
        result["workload"]["revision_resolution_source"] = resolution_source
        model_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[MODEL_DTYPE]

        torch.manual_seed(SEED)
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=resolved_commit, cache_dir=MODEL_CACHE_DIR,
            local_files_only=LOCAL_FILES_ONLY, use_fast=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=resolved_commit,
            cache_dir=MODEL_CACHE_DIR,
            local_files_only=LOCAL_FILES_ONLY,
            dtype=model_dtype,
        ).to("cuda").eval()

        def build_input_ids(token_count):
            """Construct a context of exact length from real text tokens."""
            token_ids = tokenizer(PROMPT, add_special_tokens=False)["input_ids"]
            if not token_ids:
                token_ids = [tokenizer.eos_token_id]
            repeated = (token_ids * ((token_count + len(token_ids) - 1) // len(token_ids)))[:token_count]
            return torch.tensor([repeated], device="cuda", dtype=torch.long)

        def run_cache(input_ids, cache_implementation, max_new_tokens, cache_config=None):
            """Measure the incremental memory, synchronized latency, and output tokens of one cache implementation."""
            attention_mask = torch.ones_like(input_ids)
            base_generate_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "min_new_tokens": max_new_tokens,
                "do_sample": False,
                "use_cache": True,
                "cache_implementation": cache_implementation,
                "pad_token_id": tokenizer.eos_token_id,
            }
            expected_cache_config = dict(cache_config) if cache_config is not None else None

            def generate_once():
                """Copy the cache configuration for a single generation to isolate in-place modification by Transformers."""
                call_kwargs = dict(base_generate_kwargs)
                if expected_cache_config is not None:
                    call_kwargs["cache_config"] = dict(expected_cache_config)
                return model.generate(**call_kwargs)

            with torch.inference_mode():
                for _ in range(WARMUP_STEPS):
                    generate_once()

                torch.cuda.empty_cache()
                synchronize()
                base_allocated = torch.cuda.memory_allocated()
                base_reserved = torch.cuda.memory_reserved()
                torch.cuda.reset_peak_memory_stats()
                timings_ms = []
                generated = None
                for _ in range(REPEAT_STEPS):
                    synchronize()
                    started = time.perf_counter()
                    generated = generate_once()
                    synchronize()
                    timings_ms.append((time.perf_counter() - started) * 1000.0)

            if cache_config is not None and cache_config != expected_cache_config:
                raise RuntimeError("cache_config 在生成过程中发生了原地修改")

            generated_tokens = generated[:, input_ids.shape[1]:].detach().cpu()
            return {
                "median_latency_ms": statistics.median(timings_ms),
                "min_latency_ms": min(timings_ms),
                "generated_tokens": int(generated_tokens.shape[1]),
                "generation_ms_per_token": statistics.median(timings_ms) / max(1, generated_tokens.shape[1]),
                "base_allocated_bytes": int(base_allocated),
                "base_reserved_bytes": int(base_reserved),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "incremental_peak_allocated_bytes": int(
                    max(0, torch.cuda.max_memory_allocated() - base_allocated)
                ),
                "incremental_peak_reserved_bytes": int(
                    max(0, torch.cuda.max_memory_reserved() - base_reserved)
                ),
                "output_token_ids": generated_tokens.tolist(),
            }

        from transformers import DynamicCache, QuantizedCache

        axis = 1 if CACHE_BACKEND == "hqq" else 0

        def build_cache_config(residual_length):
            """Return a quantized cache configuration that can be passed independently to the generation or quality-evaluation path."""
            return {
                "backend": CACHE_BACKEND,
                "nbits": KV_NBITS,
                "axis_key": axis,
                "axis_value": axis,
                "q_group_size": Q_GROUP_SIZE,
                "residual_length": residual_length,
            }

        def evaluate_fixed_continuation(input_ids, continuation_ids, cache_implementation, cache_config=None):
            """Compute the mean NLL and per-step Top-k on a fixed continuation to avoid accumulating generation divergence."""
            if cache_implementation == "dynamic":
                cache = DynamicCache(config=model.config)
            else:
                cache = QuantizedCache(config=model.config, **dict(cache_config))
            nll_sum = 0.0
            topk_token_ids = []
            with torch.inference_mode():
                outputs = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
                for step in range(continuation_ids.shape[1]):
                    logits = outputs.logits[:, -1, :].float()
                    target = continuation_ids[:, step]
                    nll_sum += float(F.cross_entropy(logits, target, reduction="sum").item())
                    topk_token_ids.append(logits.topk(TOP_K, dim=-1).indices[0].tolist())
                    if step + 1 < continuation_ids.shape[1]:
                        outputs = model(
                            input_ids=target[:, None],
                            past_key_values=outputs.past_key_values,
                            use_cache=True,
                        )
            return {
                "mean_nll": nll_sum / max(1, continuation_ids.shape[1]),
                "evaluated_tokens": int(continuation_ids.shape[1]),
                "topk_token_ids": topk_token_ids,
            }

        def compare_outputs(baseline_output, candidate_output):
            """Return a greedy generation divergence diagnostic; this metric is not used as the sole quality threshold."""
            width = max(1, min(len(baseline_output), len(candidate_output)))
            matches = [left == right for left, right in zip(baseline_output, candidate_output)]
            return {
                "greedy_output_exact_match": baseline_output == candidate_output,
                "token_agreement_rate": sum(matches) / width,
                "first_divergence_index": next(
                    (index for index, matched in enumerate(matches) if not matched), None
                ),
            }

        capacity_baselines = {}
        capacity_rows = []
        fixed_cache_config = build_cache_config(FIXED_RESIDUAL_LENGTH)
        for context_length in CONTEXT_LENGTHS:
            input_ids = build_input_ids(context_length)
            baseline_metrics = run_cache(
                input_ids, "dynamic", CONTEXT_MATRIX_NEW_TOKENS
            )
            baseline_output = baseline_metrics.pop("output_token_ids")[0]
            continuation = torch.tensor(
                [baseline_output[:QUALITY_TOKENS]], device="cuda", dtype=torch.long
            )
            baseline_quality = evaluate_fixed_continuation(
                input_ids, continuation, "dynamic"
            )
            baseline_topk = baseline_quality.pop("topk_token_ids")
            candidate_metrics = run_cache(
                input_ids, "quantized", CONTEXT_MATRIX_NEW_TOKENS, fixed_cache_config
            )
            candidate_output = candidate_metrics.pop("output_token_ids")[0]
            candidate_quality = evaluate_fixed_continuation(
                input_ids, continuation, "quantized", fixed_cache_config
            )
            candidate_topk = candidate_quality.pop("topk_token_ids")
            topk_overlap = statistics.mean(
                len(set(left) & set(right)) / TOP_K
                for left, right in zip(baseline_topk, candidate_topk)
            )
            nll_delta = candidate_quality["mean_nll"] - baseline_quality["mean_nll"]
            nll_ratio = candidate_quality["mean_nll"] / max(1e-9, baseline_quality["mean_nll"])
            peak_saved_bytes = (
                baseline_metrics["incremental_peak_allocated_bytes"]
                - candidate_metrics["incremental_peak_allocated_bytes"]
            )
            peak_reduction = 1.0 - (
                candidate_metrics["incremental_peak_allocated_bytes"]
                / max(1, baseline_metrics["incremental_peak_allocated_bytes"])
            )
            latency_ratio = candidate_metrics["median_latency_ms"] / max(
                1e-9, baseline_metrics["median_latency_ms"]
            )
            capacity_baselines[str(context_length)] = {
                "performance": baseline_metrics,
                "quality": baseline_quality,
            }
            capacity_rows.append({
                "matrix_role": "context_capacity",
                "context_length": context_length,
                "max_new_tokens": CONTEXT_MATRIX_NEW_TOKENS,
                "residual_length": FIXED_RESIDUAL_LENGTH,
                "nbits": KV_NBITS,
                "q_group_size": Q_GROUP_SIZE,
                "axis_key": axis,
                "axis_value": axis,
                "baseline": baseline_metrics,
                "candidate": candidate_metrics,
                "baseline_quality": baseline_quality,
                "candidate_quality": candidate_quality,
                "fixed_continuation_nll_delta": nll_delta,
                "fixed_continuation_nll_ratio": nll_ratio,
                "mean_topk_overlap": topk_overlap,
                "incremental_peak_saved_bytes": peak_saved_bytes,
                "incremental_peak_reduction_ratio": peak_reduction,
                "latency_ratio_candidate_over_baseline": latency_ratio,
                **compare_outputs(baseline_output, candidate_output),
            })
            del input_ids, continuation

        window_input_ids = build_input_ids(WINDOW_CONTEXT_LENGTH)
        window_baseline = run_cache(
            window_input_ids, "dynamic", WINDOW_MATRIX_NEW_TOKENS
        )
        window_baseline_output = window_baseline.pop("output_token_ids")[0]
        window_rows = []
        for residual_length in RESIDUAL_LENGTHS:
            cache_config = build_cache_config(residual_length)
            candidate_metrics = run_cache(
                window_input_ids, "quantized", WINDOW_MATRIX_NEW_TOKENS, cache_config
            )
            candidate_output = candidate_metrics.pop("output_token_ids")[0]
            window_rows.append({
                "matrix_role": "residual_window",
                "context_length": WINDOW_CONTEXT_LENGTH,
                "max_new_tokens": WINDOW_MATRIX_NEW_TOKENS,
                "residual_length": residual_length,
                "expected_decode_window_flushes": WINDOW_MATRIX_NEW_TOKENS // residual_length,
                "nbits": KV_NBITS,
                "q_group_size": Q_GROUP_SIZE,
                "axis_key": axis,
                "axis_value": axis,
                "baseline": window_baseline,
                "candidate": candidate_metrics,
                "incremental_peak_saved_bytes": (
                    window_baseline["incremental_peak_allocated_bytes"]
                    - candidate_metrics["incremental_peak_allocated_bytes"]
                ),
                "incremental_peak_reduction_ratio": 1.0 - (
                    candidate_metrics["incremental_peak_allocated_bytes"]
                    / max(1, window_baseline["incremental_peak_allocated_bytes"])
                ),
                "latency_ratio_candidate_over_baseline": (
                    candidate_metrics["median_latency_ms"]
                    / max(1e-9, window_baseline["median_latency_ms"])
                ),
                **compare_outputs(window_baseline_output, candidate_output),
            })
        del window_input_ids

        memory_reduction_onset = next((
            row["context_length"] for row in capacity_rows
            if row["incremental_peak_reduction_ratio"] > 0
        ), None)
        eligible_rows = [
            row for row in capacity_rows
            if row["incremental_peak_reduction_ratio"] > 0
            and row["fixed_continuation_nll_delta"] <= MAX_MEAN_NLL_DELTA
            and row["mean_topk_overlap"] >= MIN_TOPK_OVERLAP
            and row["latency_ratio_candidate_over_baseline"] <= MAX_LATENCY_RATIO
        ]
        eligible_crossover = next((row["context_length"] for row in eligible_rows), None)
        selected = max(eligible_rows, key=lambda row: row["incremental_peak_saved_bytes"], default=None)

        result.update({
            "baseline": {
                "name": "dynamic_cache",
                "capacity_by_context": capacity_baselines,
                "residual_window": window_baseline,
            },
            "measurement_matrix": capacity_rows + window_rows,
            "mechanism_metrics": {
                "memory_reduction_onset_context": memory_reduction_onset,
                "eligible_crossover_context": eligible_crossover,
                "backend_axis": axis,
                "eligible_candidate_count": len(eligible_rows),
                "selected_candidate": ({
                    "context_length": selected["context_length"],
                    "residual_length": selected["residual_length"],
                    "incremental_peak_saved_bytes": selected["incremental_peak_saved_bytes"],
                    "incremental_peak_reduction_ratio": selected["incremental_peak_reduction_ratio"],
                    "latency_ratio_candidate_over_baseline": selected["latency_ratio_candidate_over_baseline"],
                    "fixed_continuation_nll_delta": selected["fixed_continuation_nll_delta"],
                    "fixed_continuation_nll_ratio": selected["fixed_continuation_nll_ratio"],
                    "mean_topk_overlap": selected["mean_topk_overlap"],
                } if selected else None),
            },
            "evidence_level": "matched_transformers_quantized_cache_context_window_matrix",
            "decision": "accept_local_cache_candidate" if selected else "tune_cache_policy",
        })
        del model
        torch.cuda.empty_cache()
    except Exception as exc:
        result.update({
            "failure": {
                "stage": "cache_execution",
                "type": type(exc).__name__,
                "message": str(exc),
            },
            "evidence_level": "failed_real_gpu_attempt",
            "decision": "reject_until_cache_configuration_fixed",
        })

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print({
    "result_path": OUTPUT_PATH.relative_to(REPO_ROOT).as_posix(),
    "failure": result.get("failure"),
    "evidence_level": result.get("evidence_level"),
    "decision": result.get("decision"),
})

```

### 5.3 Read the paired experiment results

Result reading is separate from model execution. First use `matrix_role` to distinguish context capacity from the residual window, then review incremental memory, fixed-trajectory quality, generation divergence, failure reasons, and evidence level.


```python
# 5.3 Reads only the JSON saved by 5.2 and presents it in layers by run identity, paired matrix, and candidate decision.
if OUTPUT_PATH.exists():
    saved = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    workload = saved.get("workload", {})
    print("运行身份与决策")
    print({
        "run_label": saved.get("run_label"),
        "model_id": workload.get("model_id"),
        "resolved_model_commit": workload.get("resolved_model_commit"),
        "failure": saved.get("failure"),
        "evidence_level": saved.get("evidence_level"),
        "decision": saved.get("decision"),
    })
    rows = saved.get("measurement_matrix", [])
    print(f"\n缓存候选摘要（{len(rows)} 个）")
    for row in rows:
        print({
            "matrix_role": row.get("matrix_role"),
            "context_length": row.get("context_length"),
            "max_new_tokens": row.get("max_new_tokens"),
            "residual_length": row.get("residual_length"),
            "peak_saved_bytes": row.get("incremental_peak_saved_bytes"),
            "peak_reduction_ratio": row.get("incremental_peak_reduction_ratio"),
            "latency_ratio": row.get("latency_ratio_candidate_over_baseline"),
            "nll_delta": row.get("fixed_continuation_nll_delta"),
            "nll_ratio_diagnostic": row.get("fixed_continuation_nll_ratio"),
            "topk_overlap": row.get("mean_topk_overlap"),
            "token_agreement_rate": row.get("token_agreement_rate"),
            "first_divergence_index": row.get("first_divergence_index"),
        })
    print("\n容量起点、准入交叉点与候选决策")
    print(saved.get("mechanism_metrics", {}))
else:
    print(f"等待配对实验结果：{OUTPUT_PATH}")

```

### 5.4 Interpret capacity, cost, and output changes

The order of judgment is: first confirm the model commit and the real cache path, then check local quality with the absolute delta of fixed-trajectory NLL and the Top-k overlap rate, then compare the capacity benefit and generation cost, and finally compare the whole-segment generation time of different residual windows. The current matrix does not record flush events one by one, so the measured flush frequency cannot be computed directly from the window length. The NLL ratio and greedy token agreement rate are used only for diagnosis and do not participate in candidate admission.

`memory_reduction_onset_context` only indicates where a positive memory benefit is first observed; `eligible_crossover_context` additionally requires fixed-trajectory quality and latency to pass at the same time. The current results cover the cache mechanism path of Transformers + HQQ; vLLM/SGLang need to re-measure TPOT, concurrency capacity, and failure rate with the same model and request matrix.

`default18` completed six paired experiments on an RTX 5070 Ti Laptop 12 GiB. At 512 tokens, an incremental peak reduction of about 18.1% already appears; 2048 tokens saves about 17.3 MiB, increases latency by about 28.5%, shows a fixed-trajectory NLL delta of 0.375 and a Top-5 overlap rate of 0.70, and therefore becomes the local candidate ranked by saved bytes under the current thresholds. Although 4096 tokens saves about 34.5 MiB, its NLL delta rises to 0.973 and its Top-5 overlap rate falls to 0.55, failing quality admission, which shows that neither a longer context nor more memory savings alone can decide whether to accept a candidate.

The capacity here is the incremental peak of the generation process, not the resident bytes obtained by directly traversing the cache tensors; the timing includes prefill and generation, and the average after dividing by the number of generated tokens is not a standalone TPOT. The fixed trajectory has only 16 tokens and is taken from a single prompt, so it cannot replace an independent task set.

When the residual window grows from 16 to 64, the latency ratio drops from 1.60 to 1.25, while the incremental peak observed in this small-model experiment is approximately the same. The low greedy token agreement rate and the early divergence position continue to serve as risk diagnostics; the 2048-token candidate passes the current capacity, quality, and latency thresholds at the same time and can be re-measured in the target inference backend, but it still cannot prove that open-ended generation quality is equivalent or that deployment is viable.

| Observation item | Field to read | Local conclusion to form | Cannot be extrapolated to |
|---|---|---|---|
| Run identity | `resolved_model_commit`, `failure`, `evidence_level` | whether the quantized cache path of the fixed model snapshot was really entered | other Transformers/HQQ versions |
| Cache capacity benefit | `incremental_peak_saved_bytes`, `incremental_peak_reduction_ratio` | at which context the incremental peak starts to drop; after admission, sort by absolute savings | model-resident weights or whole-machine VRAM |
| Generation cost | `generation_ms_per_token`, `latency_ratio_candidate_over_baseline` | how much whole-segment average generation time the capacity benefit adds | strict TTFT, TPOT, and concurrency throughput |
| Fixed-trajectory quality | `fixed_continuation_nll_delta`, `mean_topk_overlap` | whether the candidate distribution passes admission under the same history | complete task quality and open-ended generation quality |
| Generation divergence | `token_agreement_rate`, `first_divergence_index` | where the greedy trajectory starts to separate | an independent quality threshold |
| Crossover and decision | `memory_reduction_onset_context`, `eligible_crossover_context`, `selected_candidate` | distinguish the start of memory savings from actually passing admission | Serving backend availability and production deployment |

## Related Reading

- [Transformers: KV Cache strategies](https://huggingface.co/docs/transformers/main/kv_cache)
- [KIVI original paper](https://arxiv.org/abs/2402.02750)
- [KIVI open-source implementation](https://github.com/jy-yuan/KIVI)
- [41. FP8 Runtime Low-Precision Paths](./41_FP8_Runtime_Low_Precision_Paths.md)
- [24. Prefix Cache Matching and Reuse](./24_Prefix_Cache_Matching_and_Reuse.md)
