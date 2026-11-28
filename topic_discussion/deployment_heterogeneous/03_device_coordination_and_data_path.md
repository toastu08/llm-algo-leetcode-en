# 03 Device Coordination and Data Path

A single request usually includes CPU-side parsing and tokenization, host-to-device data transfer, on-device model computation, KV state reads and writes, a possible device-to-device handoff, and streaming output. The key question for a heterogeneous system is whether each stage executes in a reasonable location and whether cross-device transfers are exposed on the end-to-end critical path.

![Device coordination: request, transfer, computation, state, and output](../../docs/public/topic_discussion/deployment_heterogeneous/device_coordination_path.svg)

| Object | Typical residency location | Main cost | Evidence to observe |
|:---|:---|:---|
| Request parsing, tokenization, business logic | CPU / host | queueing, CPU saturation, serial preparation | queue wait, CPU time, input length |
| Weights and intermediate workspace | GPU / accelerator | capacity, read/write bandwidth, kernel adaptation | resident/peak memory, kernel time |
| KV / input cache | accelerator memory or tiered cache | capacity, reads and writes, migration and hits | cache bytes, hit rate, TPOT |
| Input and state handoff | PCIe, NVLink, network, or shared memory | transfer bytes, synchronization and waiting | copy time, communication exposure time, failures |
| Result stream | host / network | first token, backpressure, connection occupancy | TTFT, streaming interval, disconnect rate |

## How object residency and transfer form a ledger

First confirm "where the data is", then confirm "how much the data moved", and only then explain "whether the movement is exposed as waiting". Seeing low CPU or GPU utilization alone does not directly mean the device is too slow; it may be preparation on the other side, synchronization, a cache miss, or a network transfer blocking the critical path.

For a stage, you can first record an approximate transfer ledger:

```text
transfer_bytes = input_bytes + state_bytes + output_bytes
copy_time ≈ transfer_bytes / effective_bandwidth
exposed_wait = max(0, copy_time - overlapped_compute_time)
```

This is not a precise performance model: protocol overhead, synchronization, queueing, fragmentation, and device implementation all change the real time. Its purpose is to help learners ask testable questions: does the transfer volume grow with batch, context, or KV handoff; does the copy overlap with computation; is the increase in end-to-end time really caused by exposed transfer.

| Observed symptom | Field to break down first | Possible next step |
|:---|:---|:---|
| First token is slow | CPU preparation, H2D, prefill, queue wait | Fix the input length and check whether preparation and transfer are serial |
| More long requests make it more unstable | KV bytes, cache hits, migration count, allocator | Check cache capacity and whether state moves frequently |
| Throughput does not grow with more devices | transfer bytes, communication time, overlap, pool utilization | Return to topology and tiering design; do not change model parameters first |

## When transfer is hidden by computation

Copying and computation can overlap, or the copy can appear directly on the critical path because of synchronization, queues, or state dependencies. The same transfer bytes affect end-to-end latency differently in the two cases.

![Copy overlaps with computation, or is exposed as request waiting](../../docs/public/topic_discussion/deployment_heterogeneous/copy_compute_overlap.svg)

## Which evidence can localize the data path

After the device, model artifact, runtime, and critical path have all passed the checks in [07 Accelerator and Runtime Compatibility](./07_accelerator_runtime_compatibility.md), establish the data path ledger for a single instance. Single-card host-to-device transfer only explains the local path; multi-card communication, prefill-decode state handoff, and heterogeneous resource routing still require communication and scaling evidence under the real topology.

## From the single-instance path to the service topology

Next, proceed to [04 Multi-Device and Service Tiers](./04_multi_device_and_service_tiers.md).
