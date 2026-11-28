# Inference Service Delivery Project

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/05_Integrated_Projects_and_Decisions/01_Inference_Service/Inference_Service_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

This project fixes the model and short arithmetic requests, and compares two combined configurations in the same single-GPU environment: the baseline disables prefix caching and sets `max_num_seqs=4`, while the candidate enables caching and sets it to 8. In addition to latency, throughput, and memory, it also checks answer accuracy, response completeness, and text changes; the handoff checklist from Part 02 · 72 only adds source information and is not a runtime prerequisite.
## Project Execution
### 1. Configure This Run

Modify the configuration items below as needed; in-repository paths are resolved automatically by the project.

```python
RUN_LABEL = 'replace_with_unique_label'  # Unique label for this round of experiments; use a new value each round
RUN_STAGE = 'contract_check'  # contract_check only checks; measure starts the service and measures
ACTIVE_CANDIDATE = 'candidate'  # baseline or candidate; measure only one candidate at a time
DEPLOYMENT_HANDOFF = None  # Optional: repository-relative JSON path for 72; keep None when unused
```

### 2. Check the Environment, Model, and Optional Source

This project uses a fixed model directory cached on the local machine and performs measurements independently. If a 72 handoff checklist is provided, only its path and hash are recorded as a clue to the candidate source; the performance numbers in it do not replace this project's measurements.

```python
from pathlib import Path
import json
import subprocess
import sys
import yaml

from tools.project_runtime import resolve_project_root
from tools.inference_delivery_runtime import (
    build_delivery_record, compare_output_fidelity, evaluate_service_candidate, load_json_record, missing_candidate_results,
    normalized_backend_result, save_delivery_record,
    select_service_candidate, validate_delivery_config, validate_deployment_handoff,
)
from tools.inference_project_runtime import run_backend_benchmark, start_optional_vllm, stop_optional_vllm
from tools.model_runtime import resolve_model_snapshot

if RUN_STAGE not in {'contract_check', 'measure'}:
    raise ValueError(f'未知 RUN_STAGE：{RUN_STAGE}')
PROJECT_ROOT = resolve_project_root()
PROJECT_DIR = PROJECT_ROOT / '05_Integrated_Projects_and_Decisions/01_Inference_Service'
config_path = PROJECT_DIR / 'project_config.example.yaml'
config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
config['run_label'] = RUN_LABEL
config['active_candidate'] = ACTIVE_CANDIDATE
config.setdefault('inputs', {})['deployment_handoff'] = DEPLOYMENT_HANDOFF
config_errors = validate_delivery_config(config, allow_placeholder=RUN_STAGE == 'contract_check')
if RUN_STAGE == 'measure' and config_errors:
    raise ValueError('项目配置未完成：' + '; '.join(config_errors))
print({'run_stage': RUN_STAGE, 'config': str(config_path), 'config_errors': config_errors})

handoff_value = config.get('inputs', {}).get('deployment_handoff')
handoff_path = PROJECT_ROOT / handoff_value if handoff_value else None
handoff = None
handoff_check = None
if handoff_path and handoff_path.is_file():
    handoff = load_json_record(handoff_path)
    handoff_check = validate_deployment_handoff(handoff)
    print(handoff_check)
else:
    print({'optional_handoff': str(handoff_path) if handoff_path else None, 'status': 'not_provided' if not handoff_path else 'missing; independent measurement continues'})

workload_path = PROJECT_ROOT / config['workload']['path']
if not workload_path.is_file():
    raise FileNotFoundError(f'请求负载不存在：{workload_path}')
workload_rows = [json.loads(line) for line in workload_path.read_text(encoding='utf-8').splitlines() if line.strip()]
if not workload_rows or any(not isinstance(row, dict) or not isinstance(row.get('expected_answer'), (int, str)) or not isinstance(row.get('chat_template_kwargs'), dict) or row['chat_template_kwargs'].get('enable_thinking') is not False for row in workload_rows):
    raise ValueError('请求负载必须为每题提供标准答案，并关闭 Qwen3 思考输出以核对短答案完成度。')

resolved_models = {}
if RUN_STAGE == 'measure':
    subprocess.run([sys.executable, str(PROJECT_ROOT / 'tools/environment_preflight.py'), '--profile', 'INF-VLLM-011-CU128'], cwd=PROJECT_ROOT, check=True)
    for candidate_name, candidate_config in config['candidates'].items():
        candidate_cache = Path(candidate_config['cache_dir'])
        if not candidate_cache.is_absolute():
            candidate_cache = PROJECT_ROOT / candidate_cache
        resolved_models[candidate_name], _ = resolve_model_snapshot(
            candidate_config['model'], candidate_config['model_revision'],
            cache_dir=candidate_cache, allow_download=False,
        )
    print({'environment': 'passed', 'local_models': resolved_models, 'download_attempted': False})
```

### 3. Confirm the Candidates and Comparison Conditions

Both configurations use the same model snapshot, vLLM version, request set, and generation parameters; the baseline disables caching and limits the number of concurrent sequences, while the candidate enables caching and raises the concurrent sequence limit. The fixed workload contains repeated shared prefixes, and the request concurrency is fixed at 4.

| Metric | Predefined Check |
|:---|:---|
| Request success rate | Must be 100% |
| Answer accuracy, complete correctness rate | All standard answers are correct, and responses end with a normal stop |
| Format validity rate, truncation rate | `Answer: <integer>` format validity rate is 100%; truncation rate is 0 |
| Same-question answer repeat consistency | Repeated requests for the same arithmetic problem all parse to the same integer; used as stability evidence |
| Exact text match rate | Record text differences between baseline and candidate, descriptive only; does not determine answer quality on its own |
| TTFT P95, TPOT P95 | Expected not to regress noticeably under shared prefixes; also check the absolute SLO and the relative baseline threshold |
| Output throughput | Not below the configured threshold |
| GPU peak usage | Does not exceed the configuration limit; the record includes usage by other processes on the same GPU |

This is a comparison of the joint configuration of caching and the concurrency limit, and does not separate the respective benefit of the two settings.
### 4. Run a Candidate and Save the Results

Start only one candidate service at a time. After running, request-level outputs and GPU memory readings are collected automatically, and then the service is shut down; switch `active_candidate` before measuring the other candidate.

```python
active_name = config['active_candidate']
active = config['candidates'][active_name]
workload = config['workload']
active_output = PROJECT_ROOT / active['result_path'].format(run_label=config['run_label'])
if RUN_STAGE == 'measure':
    if active_output.exists():
        raise FileExistsError(f'候选结果已存在，请更换 run_label 或结果路径：{active_output}')
    server = log_handle = None
    log_path = PROJECT_ROOT / config['outputs']['directory'] / f"{active_name}_{config['run_label']}.server.log"
    try:
        server, log_handle, port, selected_dtype, model_path = start_optional_vllm(
            model_id=resolved_models[active_name], model_source='local', cache_dir=(PROJECT_ROOT / active['cache_dir']),
            dtype=active['dtype'], max_model_len=active['max_model_len'],
            gpu_memory_utilization=active['gpu_memory_utilization'], enforce_eager=active['enforce_eager'],
            served_model_name=active['served_model_name'],
            enable_prefix_caching=active['cache_policy'] == 'enabled',
            max_num_seqs=active['max_num_seqs'], scheduling_policy=active['scheduling_policy'], log_path=log_path,
        )
        active_report = run_backend_benchmark(
            project='part05-inference-service', base_url=f'http://127.0.0.1:{port}',
            model=active['served_model_name'], label=f"{active_name}_{config['run_label']}", output=active_output,
            workload=workload['path'], num_prompts=workload['num_prompts'],
            max_tokens=workload['max_tokens'], concurrency=workload['concurrency'],
            warmup=workload['warmup'], repeats=workload['repeats'], backend=active['backend'],
            dtype=selected_dtype, cache_policy=active['cache_policy'], role=active['role'],
            measure_device_peak_memory=True, include_requests=True,
        )
        active_report['service_execution'] = {
            'model_path': model_path, 'model_revision': active['model_revision'], 'model_source': 'local_cache',
            'enable_prefix_caching': active['cache_policy'] == 'enabled',
            'max_model_len': active['max_model_len'],
            'gpu_memory_utilization': active['gpu_memory_utilization'],
            'max_num_seqs': active['max_num_seqs'],
            'scheduling_policy': active['scheduling_policy'],
            'server_log': str(log_path),
        }
        active_output.write_text(json.dumps(active_report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print({'candidate': active_name, 'result_path': str(active_output), 'metrics': active_report['metrics'], 'service_execution': active_report['service_execution']})
    finally:
        if server is not None:
            stop_optional_vllm(server, log_handle)
else:
    print({'active_candidate': active_name, 'cache_policy': active['cache_policy'], 'output': str(active_output)})
```

### 5. Read the Evidence and Check the Candidates

All candidates must use the same frozen request protocol. Reject directly if the service fails, the model snapshot is inconsistent, or the baseline is unavailable; remain in `tune` when answer, completeness, memory, or SLO evidence is missing. Exact text differences are reported separately and do not replace the standard-answer check.

```python
results = {}
raw_results = {}
fidelity_scores = {}
for name, candidate in config['candidates'].items():
    path = PROJECT_ROOT / candidate['result_path'].format(run_label=config['run_label'])
    if not path.is_file():
        print({'candidate': name, 'missing_result': str(path)})
        continue
    raw_results[name] = load_json_record(path)
    results[name] = normalized_backend_result(raw_results[name])
    results[name]['service_execution'] = raw_results[name].get('service_execution')

baseline_names = [name for name, item in config['candidates'].items() if item['role'] == 'baseline']
baseline_name = baseline_names[0]
task_quality_keys = ('expected_answer_accuracy', 'valid_answer_format_rate', 'response_completion_rate', 'complete_correct_rate', 'truncated_response_rate', 'unique_answer_tasks', 'answer_repeat_consistency')
def task_quality_metrics(report):
    metrics = report.get('metrics', {})
    return {key: metrics.get(key) for key in task_quality_keys}
decisions = {}
selection = {'decision': 'tune', 'selected_candidate': None, 'accepted_candidates': []}
if baseline_name in results:
    baseline = results[baseline_name]
    baseline_task_quality = task_quality_metrics(raw_results[baseline_name])
    fidelity_scores[baseline_name] = 1.0 if raw_results[baseline_name].get('results') else None
    for name, result in results.items():
        fidelity = compare_output_fidelity(raw_results[baseline_name], raw_results[name])
        fidelity_scores[name] = fidelity['score']
        model_path = (raw_results[name].get('service_execution') or {}).get('model_path')
        baseline_model_path = (raw_results[baseline_name].get('service_execution') or {}).get('model_path')
        same_model_snapshot = bool(model_path) and model_path == baseline_model_path
        baseline_metrics = results[baseline_name].get('metrics', {})
        baseline_available = baseline_metrics.get('successful_requests', 0) > 0 and baseline_metrics.get('failed_requests', 0) == 0
        decisions[name] = evaluate_service_candidate(
            result, baseline, config['gates'],
            output_fidelity_score=fidelity_scores.get(name),
            baseline_output_fidelity_score=fidelity_scores.get(baseline_name),
            task_quality=task_quality_metrics(raw_results[name]),
            baseline_task_quality=baseline_task_quality,
            artifact_verified=same_model_snapshot, rollback_ready=baseline_available,
        )
        decisions[name]['output_fidelity'] = fidelity
    selection = select_service_candidate(decisions, results)
print({'candidate_decisions': decisions, 'selection': selection})
```

### 6. Register the Delivery Decision

Write the final record only when all candidates have results. The report retains answer and completeness metrics, exact text match rate, latency/throughput/memory, actual service settings, log locations, and the optional 72 source hash.

```python
if RUN_STAGE == 'measure':
    missing_candidates = missing_candidate_results(config['candidates'], results)
    if missing_candidates:
        print({'delivery_record': 'pending', 'missing_candidates': missing_candidates, 'next_action': '逐个测完剩余候选后再收口'})
    else:
        record = build_delivery_record(
            run_label=config['run_label'], handoff_path=handoff_path, workload=config['workload'],
            results=results, decisions=decisions, selection=selection,
        )
        output_path = PROJECT_ROOT / config['outputs']['directory'] / f"inference_service_delivery_{config['run_label']}.json"
        saved = save_delivery_record(output_path, record)
        print({'saved': str(saved), 'decision': record['decision'], 'selected_candidate': record['selected_candidate']})
else:
    print('contract_check 完成；填写配置并启动一个候选服务后再切换 measure。')
```

## Related Reading

- [69 · Prefix Caching Benchmark](../../02_PyTorch_Algorithms/69_Prefix_Caching_Benchmark.md): understand the local measurement on which this project's caching candidate is based.