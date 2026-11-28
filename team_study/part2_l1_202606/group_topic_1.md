# Top 10 Core Fundamentals of LLM Algorithm Systems

## 1. The Transformer Decoder Skeleton (Pre-Norm + RMSNorm + SwiGLU FFN)

Don't just read the papers; look at the actual code implementations of modern large models (Llama/Qwen). Focus on understanding:

· How the Pre-Norm structure (normalize first, then Attention/FFN) affects training stability, and what share of the computation the normalization layer accounts for at inference time.
· Compared with ReLU, SwiGLU adds one more linear layer, which directly raises the parameter count and FLOPs of the FFN part.
  Systems lens: FFN usually accounts for 2/3 of the model's total parameter count, and its compute density (arithmetic intensity) determines whether inference is compute-bound or bandwidth-bound.

## 2. Rotary Position Embedding (RoPE) and Its Extrapolation Mechanisms

RoPE is the position encoding scheme used by all current mainstream large models. Focus on:

· How it “injects” position information into Q and K through rotation matrices, and how high-frequency/low-frequency dimensions affect extrapolation to long texts.
· The principles of extrapolation methods such as YaRN.
  Systems lens: at long context (128K+), RoPE's vector computation is itself lightweight, but by influencing the attention distribution it directly determines the size and effective utilization of the KV Cache.

## 3. Multi-Head Attention (MHA) and Grouped-Query Attention (GQA)

GQA is the core optimization chosen by Llama 3/Qwen 2.5. Focus on comparing:

· The evolution from MHA (independent KV per head) → MQA (shared KV) → GQA (KV shared within groups).
· Working out by hand how GQA shrinks the KV Cache from num_heads * head_dim to num_kv_heads * head_dim.
  Systems lens: the decode phase is memory-bound, and GQA directly reduces the volume of KV Cache data read from HBM, which is the theoretical basis for the Prefill/Decode disaggregation optimizations done by frameworks such as vLLM.

## 4. FlashAttention's IO Awareness (Tiling + Recomputation)

Don't just take it as “fast”; understand why it is fast:

· Tiling cuts Q/K/V into small blocks and uses SRAM as a high-speed cache.
· Online Softmax + recomputation avoids storing the S/P intermediate matrix and reduces HBM accesses.
  Systems lens: FlashAttention is the textbook case of arithmetic intensity—it does not reduce FLOPs, but speeds things up by reducing the number of HBM reads and writes, and it is a model of algorithm-hardware co-design.

## 5. PagedAttention and KV Cache Management

This is the “soul” of vLLM. Focus on:

· Storing the KV Cache in pages and using block_table to map logical blocks to physical blocks (borrowing from the OS's paging management).
· Understanding the optimization headroom brought by memory fragmentation and shared prefixes (such as P-MoE).
  Systems lens: PagedAttention is the core data structure of the inference engine scheduler, and it determines whether Continuous Batching can run efficiently.

## 6. Continuous Batching

Compare it with traditional Static Batching (where release happens only after all requests finish):

· Continuous Batching allows requests to be added and removed dynamically token by token, so the GPU never goes idle.
· At each step, the scheduler decides which Waiting requests to add to the Running queue and which Running requests to preempt and swap out.
  Systems lens: this is the key shift of inference frameworks from “batch processing” to “streaming processing”, and it directly determines throughput under high concurrency.

## 7. Post-Training Quantization (GPTQ vs AWQ)

This is the direction you asked about in depth earlier:

· GPTQ: layer-by-layer quantization based on the Hessian matrix (input covariance), with stable accuracy at 4-bit.
· AWQ: identifies and protects the critical 1% of weights based on the activation distribution.
  Systems lens: quantization is a technique where “the amount of computation stays the same, but memory traffic is halved/reduced by 75%”. Its payoff shows up entirely in relieving the HBM bandwidth bottleneck—when you deploy an AWQ model with vLLM, the throughput gain is more tangible than the accuracy loss.

## 8. MoE (Mixture of Experts) Routing and Load Balancing

MoE is the core architecture of models such as DeepSeek. Focus on:

· How the router network assigns tokens to experts.
· Load balance loss—preventing all tokens from flooding to the same expert and leaving GPUs idle.
  Systems lens: at inference, MoE activates only part of the experts, so the total parameter count is large but the active parameter count is small. But the All-to-All communication overhead introduced by expert parallelism is enormous, and it needs high-speed interconnects such as NVLink for support.

## 9. Distributed Communication Primitives (All-Reduce / All-Gather) and Parallelism Strategies

You don't need to dig into the NCCL source code, but you should understand:

· All-Reduce: the core operation for synchronizing gradients in data parallelism (DP).
· All-Gather: the core operation for aggregating attention head outputs in tensor parallelism (TP).
· Communication/compute ratio: judging which parallelism strategy better suits the current hardware (TP has a large communication volume and suits NVLink; DP has a small communication volume and suits cross-machine setups).
  Systems lens: as large models move from a single card to multiple cards, communication scheduling becomes the new “bottleneck scheduling” problem.

## 10. DPO (Direct Preference Optimization)—the “Lightweight” Approach to Alignment

Compared with RLHF's reward model + PPO training, DPO optimizes preference-pair data in one step with a closed-form solution. Focus on:

· How DPO's loss function turns “preference ranking” into a differentiable training objective.
· It does not need a separate reward model, and its memory footprint is far lower than RLHF's.
  Systems lens: although DPO is lightweight, it introduces an implicit reward and places extremely high demands on gradient stability during training; in practice, exploding loss is a common problem—this is the tug-of-war between algorithm stability and engineering hyperparameter tuning.

## Classic Applications (Viewed Through a Systems Lens)

RAG (retrieval-augmented generation): as a P0-level application scenario, its systemic pain point is not the retrieval algorithm but the memory blow-up of the long-context KV Cache. When studying RAG, focus on how context compression and Rerank strategies reduce the amount of data fed into the model.

Agent (tool calling): as a P1-level scenario, an Agent repeatedly calling tools means a large number of short-sequence generation requests, which is a tremendous test of the inference scheduler's low-latency scheduling—here the value of Continuous Batching shows up precisely in “responding quickly to new requests”.

One Sentence to Tie It Together

Of these 10 points, once you learn GQA, FlashAttention, and PagedAttention thoroughly, you can see the basic optimization playbook of an inference engine (vLLM); once you learn quantization (GPTQ/AWQ) and MoE thoroughly, you can see the core ideas for reducing deployment costs; add distributed communication and DPO, and you have the rudiments of understanding the full chain of “training-alignment-deployment”.

RAG and Agent don't need to be studied as independent domains; treat them as a “source of requirements”—ask yourself in return: in this application scenario, which of the 10 knowledge points above are solving its performance bottleneck? This way of thinking is exactly the essence of what you want: “heavy on algorithm systems, light on applications”.