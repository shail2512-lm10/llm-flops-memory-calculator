# LLM FLOPs and Memory Calculator

A browser-based sizing workbench for decoder-only LLM training and inference. It starts from the formulas in `flops_memory.py` and makes the architecture choices explicit: MHA/MQA/GQA/MLA KV projection style, full/sliding/sparse/linear/SSM sequence mixers, RoPE, QK norm, RMSNorm/LayerNorm, dense GELU, SwiGLU, MoE routing, tied embeddings, optimizer state, training and serving weight formats, KV/state cache precision, activation checkpointing, distributed training parallelism, and GPU throughput.

Open `index.html` in a browser to use it.

The calculator reports:

- Stored and active parameters
- Forward FLOPs per token and per training microbatch
- Total training FLOPs for a token budget
- Training weight, serving weight, serving-batch KV cache, gradient, optimizer, and activation memory
- Rough GPU count and training time from selected hardware and MFU
- Hybrid layer ratios for mixes such as Mamba2 plus full attention, Gated DeltaNet plus sliding attention, or linear attention plus MLA.
- Per-GPU peak training memory with DP, TP, PP, CP/SP, EP, DDP, ZeRO-1/2/3, FSDP, optimizer/parameter offload, communication buckets, CUDA reserve, and fragmentation overhead.

The sequence mixer estimates are planning approximations. Full, sliding, gated softmax, and NSA-style sparse attention use Q/K/V/O projections plus an attended-token span. Linear attention, Gated DeltaNet, and Mamba2/Nemotron-H style layers use constant-size recurrent state cache estimates. Real runs vary with kernels, parallelism strategy, rematerialization policy, routing balance, communication, and framework overhead.

The distributed memory model is also approximate. It estimates per-GPU model state sharding, activation residency, forward/backward/optimizer-step peaks, communication work buffers, and reserved framework memory. It is meant for cluster planning and architecture comparison, not as a replacement for profiler traces from the exact framework, kernel stack, parallel schedule, and allocator settings used in a real run.

Architecture choices in the UI reflect the current decoder-only design space: RMSNorm, RoPE, SwiGLU, KV sharing through MQA/GQA, local or sliding attention windows, Native Sparse Attention, gated attention, gated/linear attention, Gated DeltaNet, MoE routing, MLA-style KV compression, and Mamba2/Nemotron-H hybrid SSM-attention models. Useful references include recent architecture surveys, DeepSeek NSA notes, NVIDIA cuDNN NSA docs, NVIDIA Gated DeltaNet notes, Kimi Linear notes, and NVIDIA Nemotron-H documentation.
