---
name: Benchmark Report
about: Submit reproducible Apple Silicon MLX roofline speedups and Zero-Perplexity parity results.
title: "[Benchmark]: "
labels: ["benchmark"]
assignees: []
---

## Hardware
- **Apple Silicon Chip**: (e.g., M1 Max / M2 Ultra / M3 Max / M4 Max)
- **GPU Cores**: (e.g., 40-core GPU)
- **Unified Memory (GB)**: (e.g., 128 GB)
- **Memory Bandwidth (GB/s)**: (e.g., 546 GB/s)

## Software Stack
- **macOS Version**:
- **Python Version**:
- **`mlx` Version**:
- **`mlx-lm` Version**:
- **`mlx-fast-inference` Version**:

## Model & Architecture
- **Model ID / Checkpoint**:
- **Architecture**: (Dense / MoE — specify total & active parameters)
- **Attention Mechanism**: (MHA / GQA / MLA — specify num_heads / num_kv_heads)
- **Quantization**: (`bits`, `group_size`, KV-cache dtype/bits)
- **Context Length**: (Prompt tokens + Generated tokens, batch size)
- **Benchmark Iterations**: (Warmup iterations / Measured iterations)

## Roofline & Performance Results
- **Theoretical Decode Roofline Ceiling (tok/s)**: (Calculated from `Bandwidth (GB/s) / Active Model Size (GB)`)

| Metric | Baseline | Optimized | Delta |
| :--- | ---: | ---: | ---: |
| **Prefill Throughput (tok/s)** | | | |
| **Decode Throughput (tok/s)** | | | |
| **Bandwidth Utilization (%)** | | | |
| **Peak Metal Memory (`mx.get_peak_memory()`, GB)** | | | |

## Optimization Applied
- **Kernel Escalation Tier**: (`standard MLX` / `mx.fast.*` / `mx.compile` / `mx.fast.metal_kernel` / `C++ Primitive`)
- **Summary of Change**:
- **`.gputrace` Findings** (if captured via `mx.metal.start_capture` / `stop_capture`):

## Zero-Perplexity Parity Gate

| Gate Metric | Threshold (Lossless) | Measured Value | Status |
| :--- | :--- | ---: | :---: |
| **`ΔPPL`** | `<= 0.001` | | PASS / FAIL |
| **`KL-div`** | `<= 1e-5` | | PASS / FAIL |
| **`max_abs_err` (Logits)** | Report verbatim | | |
| **Top-1 Token Match (%)** | `100%` (lossless) | | |
| **Top-5 Token Match (%)** | `100%` (lossless) | | |

> If submitting a lossy quantization trade-off, explicitly label it as **lossy** and note exact `bits` and `group_size`.

## Reproduction Command & Raw Output

```bash
# Exact isolated command(s) used, e.g. python3 -I skills/mlx-fast-inference/scripts/...
```

```json
// Paste raw JSON benchmark & parity output here
```
