# INF-EAGLE. Feature Drafter and Candidate Tree | 特征草稿器与候选树

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `inference optimization`, `speculative decoding`, `EAGLE`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-EAGLE_Feature_Drafter_and_Candidate_Tree.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

An independent small model re-encodes the context from tokens, repeating part of the work the target model has already done. EAGLE-style methods reuse the target model's hidden representations, use a lightweight drafter to extend candidates, and then have the target model verify them all at once. This section focuses on how multi-layer representations form the drafter input, how the candidate tree accumulates scores, and why only the consecutively accepted path can be committed after verification.

## Prerequisite Reading

- [23. Speculative Decoding](./23_Speculative_Decoding.md)
- [35. Native MTP](./35_Multi_Token_Decoding.md)
### Step 1: Where EAGLE sits in the speculative decoding chain

The EAGLE drafter does not replace the target model. The target model still defines the final output distribution; the drafter only uses the current token and hidden representations to propose subsequent candidates at lower cost. EAGLE-3 fuses multi-layer representations and predicts tokens directly, and the candidates still need to pass target-model verification before they can be committed to the output and KV state.

| Object | Source | Role | What it cannot replace |
| --- | --- | --- | --- |
| Current token / context | Committed sequence | Determines this round's drafting condition | Target-model semantics |
| Multi-layer hidden representation | Selected layers of the target model | Provides semantic features at different depths | Independent quality evaluation |
| EAGLE drafter | Lightweight weights paired with the verifier | Extends candidates autoregressively | Target verification |
| Candidate tree | Draft branches and cumulative scores | Increases the number of verifiable candidates in one round | The consecutive-acceptance constraint |

![The EAGLE mechanism chain from target representations to candidate verification](../public/02_PyTorch_Algorithms/inf_eagle_overview.svg)
### Step 2: Multi-layer representation fusion and lightweight drafting

Hidden representations from different layers contain information at different levels of abstraction. Before fusion, fix the layer set, tensor shapes, and normalization weights so that a layer does not dominate the drafter input merely because its numerical scale is larger. After the fused result enters the lightweight drafter, candidates are still extended step by step according to their own history, so the EAGLE draft path has an autoregressive dependency.

| Mechanism question | State that must be fixed | Wrong approach |
| --- | --- | --- |
| Which layers to fuse | Layer indices, hidden dimension, weights | Mixing representations with inconsistent shapes |
| How to control contribution | Non-negative fusion weights that sum to 1 | Treating scale as semantics after direct addition |
| How to extend candidates | Current draft token and draft state | Mistakenly writing all positions as independent of each other |
| How to compare schemes | The same verifier, input, and verification budget | Comparing raw speed across target models |
### Step 3: Candidate tree, cumulative scores, and consecutive verification

The candidate tree uses parent relationships to represent multiple possible subsequent tokens. A path score is the sum of the edge scores along the way and can be used to set verification priority; it is not the final acceptance conclusion. When the target model verifies a path, once a position is rejected, the suffix after that position cannot continue to be committed.

| State | Computation | Use |
| --- | --- | --- |
| Node cumulative score | Parent node cumulative score + current edge log-score | Candidate ranking |
| Candidate path | Backtracking from a node along parent to the root | Organizing verification inputs in a batch |
| Accepted prefix | Positions that pass consecutively from the start of the path | Committing tokens and KV state |
| First rejected position | The first position that fails verification | Triggering correction and the next round |

![EAGLE candidate tree scoring and consecutive verification](../public/02_PyTorch_Algorithms/inf_eagle_tree.svg)
### Step 4: Implement representation fusion and the candidate-tree ledger

This problem uses Python lists to represent multi-layer hidden features and records ordered by parent node to represent the candidate tree. Input validation and path backtracking are already given; you will complete the fusion coefficients, the per-dimension representation, and the parent-path cumulative score. The tests cover illegal weights, mismatched dimensions, branch accumulation, and the highest-scoring leaf path respectively.

| TODO / function | Mechanism completed by the learner | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `normalize_fusion_weights` | Normalize multi-layer representation weights | Weights are non-negative and their sum is positive; after normalization the sum is 1 | Normal, zero-sum, and negative weights |
| TODO 2 · `fuse_layer_features` | Fuse multi-layer hidden representations | The number of layers matches the number of weights; every layer has the same hidden size | A known weighted sum and a dimension mismatch |
| TODO 3 · `score_candidate_tree` | Accumulate candidate-tree path scores | Root branches start from 0; non-root nodes inherit the parent path score | Branch ordering, parent indices, and illegal trees |

```python
from typing import Dict, List, Sequence, Tuple

```


```python
def normalize_fusion_weights(weights: Sequence[float]) -> List[float]:
    """Normalize non-negative layer weights into fusion coefficients that sum to 1."""
    if not weights or any(weight < 0 for weight in weights):
        raise ValueError('weights 必须非空且非负')
    # TODO 1 (layer representation fusion): compute the positive weight sum and normalize each term.
    # total = ???  # Sum of the weights of all layers; it must be positive.
    if total <= 0:
        raise ValueError('权重总和必须为正')
    # normalized = ???  # Fusion coefficients with the same length as the input and a sum of 1.
    return normalized


def fuse_layer_features(
    layer_features: Sequence[Sequence[float]],
    weights: Sequence[float],
) -> List[float]:
    """Fuse hidden representations dimension by dimension according to layer weights; all layers share the hidden dimension."""
    if not layer_features or len(layer_features) != len(weights):
        raise ValueError('特征层数必须非零且与权重数相同')
    hidden_size = len(layer_features[0])
    if hidden_size == 0 or any(len(feature) != hidden_size for feature in layer_features):
        raise ValueError('所有层必须共享非零隐藏维度')
    normalized = normalize_fusion_weights(weights)
    # TODO 2 (drafter input): compute the cross-layer weighted sum for each hidden dimension.
    # fused = ???  # Cross-layer weighted sum for each hidden dimension.
    return fused


def score_candidate_tree(nodes: Sequence[Dict[str, float]]) -> Tuple[List[float], List[int]]:
    """Accumulate candidate-tree path scores and return the token path of the highest-scoring leaf node."""
    if not nodes:
        raise ValueError('候选树不能为空')
    scores: List[float] = []
    for index, node in enumerate(nodes):
        parent = int(node['parent'])
        if parent >= index or parent < -1:
            raise ValueError('parent 必须是 -1 或更早的节点')
        # TODO 3 (candidate tree): root branches start from 0, and the remaining nodes inherit the parent path score.
        # parent_score = ???  # 0 for the root node; the remaining nodes inherit the parent path cumulative score.
        scores.append(parent_score + float(node['log_score']))

    parent_nodes = {int(node['parent']) for node in nodes if int(node['parent']) >= 0}
    leaves = [index for index in range(len(nodes)) if index not in parent_nodes]
    best = max(leaves, key=lambda index: scores[index])
    path: List[int] = []
    while best != -1:
        path.append(int(nodes[best]['token']))
        best = int(nodes[best]['parent'])
    return scores, list(reversed(path))

```

### Tests

The tests check the fusion contract, the per-dimension result, and the parent-child accumulation of the candidate tree respectively, avoiding writing candidate ranking as final acceptance.

```python
def test_normalize_fusion_weights():
    """Weights should be normalized, and empty, negative, and zero-sum inputs should be rejected."""
    assert normalize_fusion_weights([1.0, 3.0]) == [0.25, 0.75]
    for invalid in ([], [0.0, 0.0], [1.0, -1.0]):
        try:
            normalize_fusion_weights(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f'非法权重未被拒绝：{invalid}')


def test_fuse_layer_features():
    """Multi-layer features should be fused dimension by dimension, and mismatched hidden dimensions should be rejected."""
    fused = fuse_layer_features([[2.0, 4.0], [6.0, 0.0]], [1.0, 3.0])
    assert all(abs(a - b) < 1e-9 for a, b in zip(fused, [5.0, 1.0]))
    try:
        fuse_layer_features([[1.0], [1.0, 2.0]], [0.5, 0.5])
    except ValueError:
        pass
    else:
        raise AssertionError('隐藏维度不一致时应失败')


def test_score_candidate_tree():
    """Candidate scores should include the parent path, and the best result should be backtracked from a leaf node."""
    nodes = [
        {'parent': -1, 'token': 10, 'log_score': -0.1},
        {'parent': 0, 'token': 11, 'log_score': -0.2},
        {'parent': 0, 'token': 12, 'log_score': -1.0},
        {'parent': 1, 'token': 13, 'log_score': -0.05},
    ]
    scores, path = score_candidate_tree(nodes)
    assert scores == [-0.1, -0.30000000000000004, -1.1, -0.35000000000000003]
    assert path == [10, 11, 13]


def test_candidate_tree_contract():
    """Empty trees, future parent nodes, and illegal parent indices should all be rejected."""
    invalid_cases = [
        [],
        [{'parent': 0, 'token': 1, 'log_score': -0.1}],
        [{'parent': -2, 'token': 1, 'log_score': -0.1}],
    ]
    for invalid in invalid_cases:
        try:
            score_candidate_tree(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('非法候选树拓扑应被拒绝')


test_normalize_fusion_weights()
test_fuse_layer_features()
test_score_candidate_tree()
test_candidate_tree_contract()
print('✅ EAGLE 表示融合与候选树测试通过')

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code and get the tests passing on your own first.<br>
> If you get stuck, scroll down to the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
# TODO 1: Normalize the multi-layer representation weights.
def normalize_fusion_weights(weights: Sequence[float]) -> List[float]:
    """Normalize non-negative layer weights into fusion coefficients that sum to 1."""
    if not weights or any(weight < 0 for weight in weights):
        raise ValueError('weights 必须非空且非负')
    total = float(sum(weights))
    if total <= 0:
        raise ValueError('权重总和必须为正')
    return [float(weight) / total for weight in weights]


# TODO 2: Fuse multi-layer hidden representations.
def fuse_layer_features(
    layer_features: Sequence[Sequence[float]],
    weights: Sequence[float],
) -> List[float]:
    """Fuse hidden representations dimension by dimension according to layer weights; all layers share the hidden dimension."""
    if not layer_features or len(layer_features) != len(weights):
        raise ValueError('特征层数必须非零且与权重数相同')
    hidden_size = len(layer_features[0])
    if hidden_size == 0 or any(len(feature) != hidden_size for feature in layer_features):
        raise ValueError('所有层必须共享非零隐藏维度')
    normalized = normalize_fusion_weights(weights)
    return [
        sum(normalized[layer] * float(layer_features[layer][dimension]) for layer in range(len(layer_features)))
        for dimension in range(hidden_size)
    ]


# TODO 3: Accumulate candidate-tree path scores.
def score_candidate_tree(nodes: Sequence[Dict[str, float]]) -> Tuple[List[float], List[int]]:
    """Accumulate candidate-tree path scores and return the token path of the highest-scoring leaf node."""
    if not nodes:
        raise ValueError('候选树不能为空')
    scores: List[float] = []
    for index, node in enumerate(nodes):
        parent = int(node['parent'])
        if parent >= index or parent < -1:
            raise ValueError('parent 必须是 -1 或更早的节点')
        parent_score = 0.0 if parent == -1 else scores[parent]
        scores.append(parent_score + float(node['log_score']))
    parent_nodes = {int(node['parent']) for node in nodes if int(node['parent']) >= 0}
    leaves = [index for index in range(len(nodes)) if index not in parent_nodes]
    best = max(leaves, key=lambda index: scores[index])
    path: List[int] = []
    while best != -1:
        path.append(int(nodes[best]['token']))
        best = int(nodes[best]['parent'])
    return scores, list(reversed(path))

```

### Analysis

**TODO 1: Fusion weights**

- Weights express only the relative contribution of different layers, so they must be non-negative, have a positive sum, and be normalized before fusion.

**TODO 2: Drafter input**

- All layers share the hidden dimension; each output dimension is the weighted sum of the multi-layer features at the same position.

**TODO 3: Candidate-tree scores**

- The node score contains the complete path from the root to the current node. Candidate ranking only determines the verification order and cannot replace the target model's acceptance decision.

The CPU tests verify only representation fusion, candidate-tree cumulative scores, and the consecutive-acceptance boundary. Real gains also require a paired target model and EAGLE drafter, immutable model versions, and a backend execution path.

### Step 5: GPU experiment plan — the EAGLE paired drafter

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether the hidden-representation drafter and the candidate tree can increase effective advancement | Representation fusion, candidate-tree cumulative scores, and consecutive verification | Whether the target model and drafter pairing holds, and the acceptance length, draft cost, TPOT, GPU memory, and output quality |

#### 5.1 Environment and fixed workload

For the first run, first complete the [inference optimization experiment Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart). EAGLE must use an explicitly paired target model and drafter; similar names cannot prove that the hidden representations, tokenizer, and weight versions are compatible.

| Configuration tier | Model and candidates | GPU memory and execution conditions | How to use |
| --- | --- | --- | --- |
| Single-card 12 GB conditional configuration | A quantized verifier from the same source as `Qwen/Qwen3-8B` + `RedHatAI/Qwen3-8B-speculator.eagle3` | batch 1, context 1024–2048, 2–3 candidates; the hidden layers and tokenization contract of the quantized verifier and the speculator must be verified first | An attemptable configuration that is not promised to fit in 12 GB; the BF16 8B pairing is not the default of this tier |
| Single-card 24 GB recommended configuration | Same-source quantized Qwen3-8B verifier + paired EAGLE-3 speculator | batch 1, context 1024–2048, 2–4 candidates; leave headroom for the KV Cache and workspace | Run target-only first, then EAGLE; after it passes, gradually expand the context or the candidate-tree budget |
| Extended configuration | BF16 verifier, long context, high concurrency, or a larger paired model | Preflight the peak GPU memory; use more GPU memory or multiple cards when a single card is insufficient | Register the model, quantization format, tree width and depth, and backend independently; do not mix with quantized results |

The current local 12 GB machine has not completed the official BF16 8B pairing verification, so the condition check runs by default. With 24 GB of GPU memory or a verified same-source quantized target model, you can fill in the paired model and backend to enter the real experiment; if the target-only path, the drafter loading, or the hidden-layer contract fails on any point, the failing stage should be saved and random tensors must not be used as a substitute.

| Configuration layer | Fixed convention of this experiment | Modification rule |
| --- | --- | --- |
| Paired assets | Target model + EAGLE drafter + immutable versions | The two must be a pairing that is publicly declared or confirmed by your own training |
| Candidate tree | Fixed tree width, tree depth, and verification budget | Increment the workload version after changing the tree structure |
| Comparison | Target model only → EAGLE | Fix the input, data type, generation length, quantization format, and execution backend |
| Result | Acceptance length, draft/verification cost, TPOT, GPU memory, quality | Formal re-measurement uses a unique `RUN_LABEL` |

For the officially servable EAGLE-3 pairing and long-format configuration, see the [Speculators serving tutorial](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/tutorials/serve_vllm/).


```python
RUN_MODE = 'asset_check'  # Default asset_check; run the real EAGLE benchmark once the assets are complete.
RUN_LABEL = 'rtx5070ti_eagle_asset_v1'  # Default asset-audit label; it does not mean a GPU benchmark has been completed.
PROFILE_ID = 'INF-CUDA-MECHANISM'  # Default single-GPU inference mechanism environment.
SEMANTIC_ID = 'INF-EAGLE'  # Stable mechanism identity.
WORKLOAD_ID = 'inf-eagle-feature-drafter'  # Stable workload identity.
WORKLOAD_VERSION = 'v1'  # Increment when the paired model or the tree budget changes.
RECOMMENDED_TARGET_MODEL_ID = 'Qwen/Qwen3-8B'  # Verifier of the official Speculators example.
RECOMMENDED_EAGLE_MODEL_ID = 'RedHatAI/Qwen3-8B-speculator.eagle3'  # Paired weights of the official example.
TARGET_MODEL_ID = ''  # Default empty; fill in the paired target model after confirming the running hardware.
TARGET_MODEL_REVISION = ''  # Default empty; fill in an immutable revision of the target model.
EAGLE_MODEL_ID = ''  # Default empty; fill in the paired EAGLE speculator.
EAGLE_MODEL_REVISION = ''  # Default empty; fill in an immutable revision of the speculator.
EAGLE_BACKEND = ''  # Default empty; the real EAGLE-3 path of vLLM + Speculators is recommended.
LOCAL_GPU_MEMORY_GB = 11.48  # GPU memory of the current reference device; insufficient to host the recommended BF16 8B pairing.
TREE_WIDTH = 4  # Default candidate tree width 4; increment the workload version after a change.
TREE_DEPTH = 4  # Default candidate tree depth 4; increment the workload version after a change.
OUTPUT_RELATIVE_PATH = f'02_PyTorch_Algorithms/benchmarks/results/inf_eagle_{RUN_LABEL}.json'

```

#### 5.2 Check the experiment conditions and save JSON

This cell checks whether the target model, the EAGLE drafter, and the execution backend are all in place. When the conditions are not met, a structured failure record is saved and no performance conclusion is produced.


```python
import importlib
from tools.project_runtime import resolve_project_root
import tools.speculative_mechanism_runtime as speculative_runtime
speculative_runtime = importlib.reload(speculative_runtime)
RESULT_PATH = resolve_project_root() / OUTPUT_RELATIVE_PATH
GPU_REPORT = speculative_runtime.build_asset_gate_result(
    semantic_id=SEMANTIC_ID, profile_id=PROFILE_ID, run_mode=RUN_MODE, run_label=RUN_LABEL,
    workload_id=WORKLOAD_ID, workload_version=WORKLOAD_VERSION, mechanism='eagle',
    required_assets=(
        {'name': 'target_model_id', 'value': TARGET_MODEL_ID},
        {'name': 'target_model_revision', 'value': TARGET_MODEL_REVISION},
        {'name': 'eagle_model_id', 'value': EAGLE_MODEL_ID},
        {'name': 'eagle_model_revision', 'value': EAGLE_MODEL_REVISION},
        {'name': 'eagle_backend', 'value': EAGLE_BACKEND},
    ), required_packages=('vllm', 'speculators'), output_path=RESULT_PATH,
    not_ready_decision='defer_to_multi_gpu',
    not_ready_message='推荐 EAGLE 配对与后端尚未满足；当前 12 GB 单卡不执行替代性探针。',
)
GPU_REPORT

```

#### 5.3 Read the results

Read the condition-check result. Performance evidence is formed only after the target model and drafter pairing, the backend path, and the GPU-memory conditions all pass, and the paired runs of target-only and EAGLE are completed.


```python
from tools.speculative_mechanism_runtime import read_mechanism_result
report = read_mechanism_result(RESULT_PATH)
{key: report.get(key) for key in ('semantic_id', 'workload', 'asset_gate', 'failure', 'evidence_level', 'decision')}

```

#### 5.4 Verification status and follow-up judgment

The current result only proves that the experiment conditions are not yet satisfied; it does not mean that EAGLE is ineffective. The recommended Qwen3-8B/EAGLE-3 BF16 pairing exceeds the verified range of the current 12 GB single card; you can continue comparing acceptance length, candidate-tree cost, TPOT, GPU memory, and output quality on a single 24 GB card, more GPU memory, or a verified quantized target-model path.

| Observation | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Paired assets | Model ID and immutable version | Recommended Qwen3-8B + RedHatAI EAGLE-3 | Re-check after obtaining the paired assets |
| Environment and backend | `vllm`, `speculators`, GPU memory | The current 12 GB single card has not verified the recommended BF16 combination | Use the 24 GB configuration or verify the quantized path |
| Candidate tree | Tree width, tree depth, verification budget | Default 4 × 4 | Comparable only after it is fixed |
| Performance evidence | Acceptance length, draft/verification cost, TPOT, GPU memory | Not measured | Fill in after a real paired run is completed |
| Current decision | `decision` | `defer_to_multi_gpu` | Keep the plan and wait until the execution conditions are met |

## Related Reading

- [EAGLE-3 paper](https://arxiv.org/abs/2503.01840)
- [Official EAGLE implementation](https://github.com/SafeAILab/EAGLE)
- [vLLM Speculators: algorithm selection](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/decision_guide/)
- [68. Speculative Decoding Benchmark](./68_Speculative_Decoding_Benchmark.md)