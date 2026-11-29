---
name: mlx-fast-inference
description: >-
  Architecture-aware, zero-perplexity local LLM inference optimization for Apple Silicon and MLX (v0.31+).
  Inspects model config/graph (Dense/MoE, GQA/MLA, RoPE/YaRN, SwiGLU, quant), computes hardware memory-bandwidth roofline ceilings,
  eliminates MLX dispatch/copy/KV-cache bottlenecks, escalates cleanly from mx.fast.* and mx.compile to SIMD Metal kernels (MSL)
  with FP32 accumulation, and enforces fail-closed Zero-Perplexity (delta-PPL <= 0.001) and KL-divergence logit parity gates.
license: MIT
metadata:
  author: Yunus Emre Kara
  version: "1.0.1"
  repository: https://github.com/yunusemrejs/mlx-fast-inference
  homepage: https://github.com/yunusemrejs/mlx-fast-inference#readme
---

# mlx-fast-inference

Architecture-aware, fail-closed local LLM inference optimization engine for Apple Silicon and MLX (`v0.31+`). Treat every optimization as a hardware-grounded engineering experiment: measure the roofline first, remove graph/memory waste before writing Metal, and reject any change that shifts logits or perplexity.

## Hard Red Lines (Non-Negotiable)

1. **Inspect Architecture & Roofline First**: NEVER propose or write optimizations before running Phase 1 (`mlx_env_probe.py` + `mlx_arch_inspector.py`) to classify the model topology and calculate the hardware decode bandwidth ceiling.
2. **No Proof, No Custom Kernel**: Exhaust Stock MLX -> `mx.fast.*` -> `mx.compile` first. Author `mx.fast.metal_kernel` ONLY after profiling proves a bottleneck and built-in ops cannot eliminate the redundant memory pass.
3. **Static Hits Are Candidates, Not Proof**: `mlx_audit.py` reports *candidate* static findings. Confirm impact via interleaved A/B benchmarks or `.gputrace` before rewriting code.
4. **Fail-Closed Zero-Perplexity Gate ($\Delta\text{PPL} = 0$)**: Default mode is strictly lossless (`delta_ppl <= 0.001`, `KL-div <= 1e-5`, `Top-1/Top-5 >= 99.9%` with greedy exact match, zero NaN/Inf). NEVER silently apply lossy quantization, KV compression, or pruning without explicit user opt-in.
5. **MLX v0.31+ API Hygiene**: Always use top-level `mx.get_active_memory()`, `mx.get_peak_memory()`, `mx.get_cache_memory()`, `mx.reset_peak_memory()`, `mx.clear_cache()`, `mx.set_wired_limit()`, `mx.device_info()`, and `mx.synchronize()`. NEVER call legacy `mx.metal.*` memory helpers (removed/deprecated in MLX v0.31+; emit silent C++ stderr warnings invisible to Python `warnings`). Keep `mx.metal.is_available()`, `mx.metal.start_capture()`, and `mx.metal.stop_capture()`.
6. **Isolated Script Execution**: Always run bundled scripts via `python3 -I` (prevents CWD/`PYTHONPATH` shadowing; stdlib + optional `mlx`, zero `numpy` dependency). Never install global packages or mutate user virtualenvs without consent.

---

## 4-Phase Deterministic Optimization Workflow

Execute phases strictly in order. Do not skip Phase 1 or Phase 4.

### Phase 1: Architecture Introspection & Roofline Map

Probe the Apple Silicon GPU/UMA envelope, inspect the target model's `config.json` (and MLX model class), and calculate theoretical decode `tok/s` ceiling plus prefill vs decode arithmetic intensity.

```bash
python3 -I scripts/mlx_env_probe.py
python3 -I scripts/mlx_arch_inspector.py --config /path/to/config.json --context-len 4096
# Or inspect a model directory / built-in preset:
python3 -I scripts/mlx_arch_inspector.py --model-dir /path/to/model --baseline-tok-s 38.5
python3 -I scripts/mlx_arch_inspector.py --demo-arch llama3-8b
```

- Classify **Dense vs MoE** (active vs total experts), **MHA / GQA / MQA / MLA / Sliding Window / Hybrid SSM**, **RoPE / YaRN / NTK**, **SwiGLU / GeGLU**, **RMSNorm / QK-Norm**, **logit softcapping**, **tied embeddings**, and **quantization** (`affine` 3-tuple vs `mxfp4`/`mxfp8`/`nvfp4` 2-tuple).
- Compute decode ceiling: $\text{tok/s}_{\text{ceiling}} = \text{Memory Bandwidth} / (\text{Active Weight Bytes} + \text{KV Read Bytes})$.
- If measured Bandwidth Utilization is `< 45%`, the primary win is in Phase 2 (dispatch/copy/KV/paging), not custom Metal.

### Phase 2: Hardware–MLX Performance Gap Audit

Scan inference code for dispatch stalls, hidden copies, and UMA paging hazards; verify hot spots with timing or `.gputrace`.

```bash
python3 -I scripts/mlx_audit.py /path/to/inference_src [--strict]
```

Eliminate these high-impact gaps before touching MSL:
- **In-loop sync stalls**: Remove `mx.eval()`, `.item()`, `.tolist()`, and `np.array()` from token/layer loops; overlap decode steps with `mx.async_eval`.
- **O($N^2$) KV reallocation**: Replace per-token `mx.concatenate` KV growth with a pre-allocated **static slice-update KV cache**.
- **`mx.compile` retraces**: Stabilize input shapes, ranks, dtypes, and arity; bind mutable state via `inputs=state, outputs=state`; avoid `shapeless=True` with dynamic `reshape(...)` (use `flatten(0, 1)`).
- **Hidden copies & dtype traps**: Audit `ensure_row_contiguous=True` on strided inputs, replace `mx.array(2.0)` scalar promotion with Python scalars (`2.0`), eliminate `float64` (CPU-only on Metal), and use `.at[...]` for duplicate indexed writes.
- **16 GB UMA paging**: MLX defaults to `1.5x max_recommended_working_set_size` (swap hazard). On macOS >= 15.0, bound GPU residency via `mx.set_wired_limit()` strictly below `max_recommended_working_set_size` and `memory_size`.

### Phase 3: Architecture-Specific Lossless Escalation Ladder

Climb strictly one rung at a time while preserving $\Delta\text{PPL} = 0$:

1. **Tier 1 — Stock MLX & Built-In Fused Primitives**:
   - Use `mx.fast.rms_norm`, `mx.fast.layer_norm`, `mx.fast.rope`, and `mx.fast.scaled_dot_product_attention` (never pre-tile K/V for GQA/MQA; use lower-right `mask="causal"`).
   - Pair static KV cache + stable-signature `mx.compile` + `mx.async_eval` double-buffered token pipeline + chunked prefill.
2. **Tier 2 — Custom Fused Metal Kernels (`mx.fast.metal_kernel`)**:
   - Enter ONLY after baseline proof and exhausting Tier 1. Construct kernels once at module scope, use `compile_options={"math_mode": "safe"}`, remember `grid` = **total threads** (not CUDA blocks), respect rank-based scalar binding, guard bounds, pass `init_value=0` for accumulations, and enforce **FP32 accumulation** with 32-thread SIMD reductions (`simd_sum`, `simd_max`).
   - High-ROI lossless fusion targets: Residual+RMSNorm, SwiGLU/GeGLU, QK-Norm+RoPE, Logit Softcap, MoE Top-K Gate + Fused Gather, 4-bit/8-bit Fused Dequant-MatVec.
3. **Tier 3 — Lossless Algorithmic Acceleration** (breaks the single-token DRAM bandwidth wall):
   - Exact rejection-sampling **Speculative Decoding / Multi-Token Prediction (MTP)** and **Prompt Prefix Caching**.
4. **Tier 4 — Strict Opt-In Lossy Options (EXPLICIT USER REQUEST ONLY)**:
   - Mixed-precision quantization / KV-cache compression ONLY when requested. Always protect `embed_tokens`, `lm_head`, norms, first/last layers, router gates, and attention sinks; enforce Phase 4 `--mode lossy`.

### Phase 4: Fail-Closed Zero-Perplexity & Logit Parity Gate

Benchmark separated TTFT/prefill vs steady-state decode using warmup, explicit `mx.eval()` + `mx.synchronize()`, and thermal-resistant interleaved A/B rounds; then enforce the fail-closed quality gate.

```bash
python3 -I scripts/mlx_bench.py --mode compare --baseline mod:orig --candidate mod:opt --warmup 5 --iters 20 --rounds 5
python3 -I scripts/mlx_bench.py --mode synthetic --warmup 3 --iters 10
python3 -I scripts/mlx_quality_gate.py --mode lossless --ref-fn mod:orig --cand-fn mod:opt
python3 -I scripts/mlx_quality_gate.py --self-test
```

Reject and revert automatically if ANY check fails: `KL-div > 1e-5`, `Top-1 < 99.9%` or greedy mismatch, `Top-5 < 99.9%`, `delta_ppl > 0.001`, NaN/Inf, or edge-case failure (`batch=1` decode, non-contiguous tensor, prime seq len, long KV boundary, FP16/BF16 overflow, repeated-call zero-init check).

---

## Roofline Decision Matrix (When to Stop vs Escalate)

| Measured Bandwidth Util % | Primary Bottleneck Regime | Required Action |
|---|---|---|
| **`< 45%`** | Host dispatch stalls, KV reallocation, compile retraces, hidden copies, or macOS swap | Stay in **Phase 2** (`mlx_audit.py` + `.gputrace`). Do NOT write custom Metal yet. |
| **`45% – 70%`** | Unfused elementwise/norm passes, sub-optimal KV layout, or MoE routing overhead | Climb **Phase 3 Tier 1** (`mx.fast.*`, `mx.compile`), then **Tier 2** fused MSL if profiled. |
| **`70% – 85%+`** | Physical Apple Silicon DRAM bandwidth ceiling saturated | Stop single-token kernel tuning; apply **Tier 3** (Speculative Decoding / MTP, Prefix Cache). |
| **User requests smaller RAM** | Model + KV exceeds working-set envelope (e.g., 16 GB UMA) | Apply **Tier 4** ONLY with explicit opt-in, sensitive-layer protection, and `--mode lossy` gate. |

---

## Bundled Scripts (`python3 -I`, Stdlib + Optional MLX)

| Phase | Script | Purpose & Exit Contract |
|---|---|---|
| **1** | `python3 -I scripts/mlx_env_probe.py` | Probes Apple Silicon chip, UMA bandwidth, working set, MLX v0.31+ APIs, NAX, quant modes (`exit 0`). |
| **1** | `python3 -I scripts/mlx_arch_inspector.py` | Parses `config.json` / `--model-dir` / `--demo-arch`; outputs roofline ceiling & opportunity matrix (`exit 0`). |
| **2** | `python3 -I scripts/mlx_audit.py <path>` | AST/regex scan for 11 candidate MLX/CUDA/UMA hazards (`exit 1` under `--strict` on `high` findings). |
| **4** | `python3 -I scripts/mlx_bench.py` | Warmup + `mx.eval`/`mx.synchronize` + interleaved A/B rounds + memory telemetry (`exit 0`). |
| **4** | `python3 -I scripts/mlx_quality_gate.py` | Fail-closed parity & 6-case `--self-test` (4 MLX callable edge cases): `delta_ppl`, `KL-div`, `Top-1`/`Top-5`, NaN/Inf (`exit 1` on breach). |

---

## High-Impact Pitfalls Prevented by Default

- **CUDA `grid` vs MLX `grid`**: `mx.fast.metal_kernel` `grid` is **total threads** (`dispatchThreads`), NOT threadblocks; enforce `tg_dim <= grid_dim`, module-scope build, bounds guards, and `init_value=0` for accumulations.
- **Rank-Based Scalar Binding**: Python scalars and 0-d `mx.array` bind by value (`eps`); 1-d `mx.array([eps])` binds as pointer (`eps[0]`).
- **Silent Copies & Promotion**: Audit `ensure_row_contiguous=True` on strided views; replace `mx.array(2.0)` with weak scalar `2.0` to prevent silent `bf16`/`fp16` -> `fp32` blowup.
- **16 GB UMA Swap Trap**: Default MLX limit (`1.5x max_recommended_working_set_size`) allows SSD paging; cap residency with `mx.set_wired_limit()` (macOS >= 15.0) strictly below both working set and `memory_size`.

---

## When to Load Each Reference

Load ONLY the reference file needed for the active phase:

| Phase / Situation | Reference File | What You Get |
|---|---|---|
| Phase 1: Model config, roofline math, MoE/MLA/GQA/quant accounting | [references/architecture-introspection.md](references/architecture-introspection.md) | `config.json` checklist, exact byte/KV/FLOP formulas, Architecture -> Bottleneck -> Optimization Matrix |
| Phase 2 & Tier 1/3: Dispatch, KV cache, `mx.compile`, UMA/16 GB, M5 NAX | [references/hardware-mlx-roofline.md](references/hardware-mlx-roofline.md) | M1–M5 bandwidth table, `StaticKVCache` pattern, `mx.async_eval`, wired limit rules, SDPA & prefill/decode saturation |
| Phase 3 Tier 2: Writing or reviewing custom MSL / Metal kernels | [references/metal-kernels-and-msl.md](references/metal-kernels-and-msl.md) | 4-condition gate, MLX v0.32.4 `metal_kernel` API, CUDA->MLX trap table, SIMD/32KB/vectorized MSL, Residual+RMSNorm, SwiGLU, `@mx.custom_function` VJP |
| Phase 4: Benchmarking, logit/PPL parity, edge cases, `.gputrace` | [references/quality-and-profiling-gates.md](references/quality-and-profiling-gates.md) | Fail-closed thresholds, 6 built-in + 2 manual kernel edge checks, interleaved A/B contract, Xcode `.gputrace` capture runbook |

---

## Required Reporting Contract

After every optimization pass, report concisely:
1. **Architecture & Roofline**: Model topology, quant mode, active/KV bytes per token, hardware peak GB/s, theoretical decode ceiling, and before/after Bandwidth Utilization %.
2. **Evidence Separation**: Static candidates (`mlx_audit.py`) vs measured bottlenecks (benchmark / `.gputrace`).
3. **Applied Tier**: Exact escalation rung (Tier 1–4) and modified files/kernels.
4. **Benchmark Telemetry**: Shapes, dtypes, warmup/iters/rounds, hardware `device_info`, MLX/Python versions, TTFT vs decode tok/s (median, min, CV%), and active/peak/cache memory.
5. **Quality Gate Verdict**: `PASS` / `FAIL` with exact `delta_ppl`, `KL-div`, `Top-1`, `Top-5`, `max_abs_err`, and edge-case summary.
