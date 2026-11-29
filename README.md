# mlx-fast-inference

[![npm version](https://img.shields.io/npm/v/mlx-fast-inference?color=cb3837&label=npm)](https://www.npmjs.com/package/mlx-fast-inference)
[![npm downloads](https://img.shields.io/npm/dm/mlx-fast-inference?color=0ea5e9&label=downloads)](https://www.npmjs.com/package/mlx-fast-inference)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb.svg)](LICENSE)
[![CI](https://github.com/yunusemrejs/mlx-fast-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/yunusemrejs/mlx-fast-inference/actions/workflows/ci.yml)
[![Node >=18](https://img.shields.io/badge/node-%3E%3D18-339933.svg)](package.json)
[![MLX >=0.31](https://img.shields.io/badge/MLX-%3E%3D0.31-111827.svg)](https://github.com/ml-explore/mlx)

**`mlx-fast-inference` is a universal AI coding-agent skill and zero-dependency CLI for architecture-aware, lossless local LLM inference optimization on Apple Silicon and MLX (v0.31+).** It introspects model architectures against Unified Memory bandwidth rooflines, eliminates MLX dispatch, copy, and KV-cache bottlenecks before escalating cleanly to SIMD Metal (MSL) kernels, and enforces a fail-closed Zero-Perplexity gate (`ΔPPL <= 0.001`, `KL-div <= 1e-5`) across 9 major coding-agent harnesses.

---

## 30-Second Quick Install

Install via any of the four native distribution channels:

```bash
# 1. Universal zero-dependency npm CLI (auto-detects your installed harnesses)
npx mlx-fast-inference install

# 2. skills.sh open-standard registry
npx skills add yunusemrejs/mlx-fast-inference

# 3. Google Antigravity native plugin installer (run `/skills reload` inside Antigravity)
agy plugin install https://github.com/yunusemrejs/mlx-fast-inference
```

```text
# 4. Claude Code plugin marketplace (run inside Claude Code)
/plugin marketplace add yunusemrejs/mlx-fast-inference
```

Target any specific harness directly and verify the installation + Apple Silicon MLX probe:

```bash
# Target-specific one-liners
npx mlx-fast-inference install --target antigravity
npx mlx-fast-inference install --target claude
npx mlx-fast-inference install --target codex
npx mlx-fast-inference install --target opencode
npx mlx-fast-inference install --target cursor --cursor-rule
npx mlx-fast-inference install --target windsurf
npx mlx-fast-inference install --target gemini
npx mlx-fast-inference install --target copilot

# Verify skill frontmatter (<200 lines), installed paths, and Apple Silicon MLX telemetry
npx mlx-fast-inference doctor
```

> See [docs/HARNESS_SETUP.md](docs/HARNESS_SETUP.md) for project vs. global paths, `--legacy-agent`, `--cursor-rule`, `--mode symlink`, uninstall commands, and team Git workflows.

---

## The 4-Phase Engineering Engine

`mlx-fast-inference` enforces a deterministic, proof-first engineering loop so agents never write speculative kernels, break numerical accuracy, or misdiagnose memory-bandwidth ceilings.

```mermaid
flowchart LR
    P1["Phase 1: Introspect & Roofline<br/>mlx_env_probe.py + mlx_arch_inspector.py"]
    P2["Phase 2: Hardware-MLX Audit<br/>mlx_audit.py + .gputrace"]
    P3["Phase 3: Lossless Escalation<br/>Stock -> mx.fast.* -> mx.compile -> MSL"]
    P4["Phase 4: Fail-Closed Quality Gate<br/>mlx_bench.py + mlx_quality_gate.py"]
    PASS["Ship Verified Speedup<br/>ΔPPL <= 0.001 | KL <= 1e-5"]
    FAIL["Auto-Revert (exit 1)<br/>Fix Numerics / Precision"]

    P1 --> P2 --> P3 --> P4
    P4 -->|"All Gates Pass (exit 0)"| PASS
    P4 -->|"Any Breach / NaN (exit 1)"| FAIL
    FAIL --> P3
```

### Phase 1 — Architecture Introspection & Roofline Map
Probe the host Mac (chip, Unified Memory size, recommended working set, bandwidth tier, MLX version, M5 Neural Accelerator gating) and compute the exact theoretical decode ceiling from the target model's `config.json` before suggesting any code change:

```bash
python3 -I skills/mlx-fast-inference/scripts/mlx_env_probe.py
python3 -I skills/mlx-fast-inference/scripts/mlx_arch_inspector.py --config /path/to/model/config.json
# Or inspect a built-in architecture preset (llama3-8b | qwen3-30b-moe | deepseek-v3-mla | gemma3-27b)
python3 -I skills/mlx-fast-inference/scripts/mlx_arch_inspector.py --demo-arch deepseek-v3-mla --bits 4 --context-len 8192
```

### Phase 2 — Hardware–MLX Performance Gap Audit
Run isolated static analysis to flag **candidate** performance defects (sync-in-loop `mx.eval`/`.item()`, `mx.concatenate` KV reallocation, deprecated namespace usage, CUDA `grid` bugs, hidden contiguous copies, `shapeless=True` traps), then confirm real bottlenecks via profiling and `.gputrace` capture:

```bash
python3 -I skills/mlx-fast-inference/scripts/mlx_audit.py ./src --json
```

### Phase 3 — Architecture-Specific Lossless Escalation Ladder
Apply only mathematically lossless (`ΔPPL = 0`) optimizations in strict escalation order:
1. **Stock MLX & Fused Primitives**: `mx.fast.rms_norm`, `mx.fast.rope`, `mx.fast.scaled_dot_product_attention` (no K/V pre-tiling, lower-right `mask="causal"`), pre-allocated static slice-update KV cache, `mx.compile` with stable signatures, and `mx.async_eval` token pipelining.
2. **Custom Fused Metal Kernels (`mx.fast.metal_kernel`)**: Only after baseline profiling proves built-ins cannot saturate bandwidth—using 32-thread SIMD intrinsics (`simd_sum`, `simd_max`, `simd_shuffle_down`, `simdgroup_matrix`), 32 KB bank-conflict-free threadgroup memory, `float4`/`half4` vectorized loads, and mandatory FP32 accumulation.
3. **Lossless Algorithmic Acceleration**: Exact rejection-sampling Speculative Decoding / Multi-Token Prediction (MTP) and prompt prefix caching.
4. **Opt-In Lossy Paths (Strict User Consent Only)**: Mixed-precision quantization or KV compression that protects `embed_tokens`, `lm_head`, norms, first/last layers, and attention sinks—still gated by Phase 4.

### Phase 4 — Fail-Closed Zero-Perplexity & Logit Parity Gate
Benchmark prefill (TTFT) and steady-state decode separately using warmed-up, `mx.eval()` + `mx.synchronize()` bounded interleaved A/B rounds, then run the fail-closed quality gate (exits `1` on any threshold breach, NaN/Inf, or edge-case failure):

```bash
python3 -I skills/mlx-fast-inference/scripts/mlx_bench.py --mode synthetic --warmup 3 --iters 10
python3 -I skills/mlx-fast-inference/scripts/mlx_quality_gate.py --self-test
```

### Progressive-Disclosure Technical References
`skills/mlx-fast-inference/SKILL.md` stays strictly under 200 lines as a lean router, loading deep technical specifications on demand from `skills/mlx-fast-inference/references/`:
- [`architecture-introspection.md`](skills/mlx-fast-inference/references/architecture-introspection.md) — Config/graph classification (Dense, MoE, GQA/MLA, Hybrid SSM, RoPE/YaRN, quant modes) and roofline formulas.
- [`hardware-mlx-roofline.md`](skills/mlx-fast-inference/references/hardware-mlx-roofline.md) — Apple Silicon M1–M5 UMA bandwidth tiers, M5 NAX gating, `mx.compile`, static KV caches, and 16 GB wired-limit management.
- [`metal-kernels-and-msl.md`](skills/mlx-fast-inference/references/metal-kernels-and-msl.md) — CUDA-to-MLX traps, `mx.fast.metal_kernel` contracts, SIMD/32 KB/vectorized MSL patterns, and `@mx.custom_function` `.vjp` rules.
- [`quality-and-profiling-gates.md`](skills/mlx-fast-inference/references/quality-and-profiling-gates.md) — Fail-closed Zero-Perplexity thresholds, edge-case matrix, interleaved A/B benchmarking, and `.gputrace` runbooks.

---

## Reference Matrices

### 1. Supported 9 Harnesses, Install Commands, Project & Global Directory Paths

| # | Harness (`--target`) | Install Command | Project Path | Global Path | Native Channel / Notes |
|---|---|---|---|---|---|
| 1 | **Open Standard** (`agents`) | `npx mlx-fast-inference install --target agents` | `.agents/skills/mlx-fast-inference/` | `~/.agents/skills/mlx-fast-inference/` | Shared standard read by Antigravity, Codex, and OpenCode |
| 2 | **Google Antigravity** (`antigravity`) | `npx mlx-fast-inference install --target antigravity` | `.agents/skills/mlx-fast-inference/` | `~/.agents/skills/mlx-fast-inference/` | Also supports `agy plugin install https://github.com/yunusemrejs/mlx-fast-inference`, `--legacy-agent` (`.agent/skills/mlx-fast-inference/`), and `/skills reload` |
| 3 | **Claude Code** (`claude`) | `npx mlx-fast-inference install --target claude` | `.claude/skills/mlx-fast-inference/` | `~/.claude/skills/mlx-fast-inference/` | Also supports `/plugin marketplace add yunusemrejs/mlx-fast-inference` via `.claude-plugin/marketplace.json` |
| 4 | **OpenAI Codex** (`codex`) | `npx mlx-fast-inference install --target codex` | `.agents/skills/mlx-fast-inference/` | `~/.codex/skills/mlx-fast-inference/` | Validates required `name` + `description` YAML frontmatter |
| 5 | **OpenCode** (`opencode`) | `npx mlx-fast-inference install --target opencode` | `.opencode/skills/mlx-fast-inference/` | `~/.config/opencode/skills/mlx-fast-inference/` | Also discovers project `.agents/skills/` automatically |
| 6 | **Cursor** (`cursor`) | `npx mlx-fast-inference install --target cursor --cursor-rule` | `.cursor/skills/mlx-fast-inference/` | `~/.cursor/skills/mlx-fast-inference/` | Optional `--cursor-rule` writes `.cursor/rules/mlx-fast-inference.mdc` bridge |
| 7 | **Windsurf** (`windsurf`) | `npx mlx-fast-inference install --target windsurf` | `.windsurf/skills/mlx-fast-inference/` | `~/.codeium/windsurf/skills/mlx-fast-inference/` | Direct workspace and global Windsurf skill discovery |
| 8 | **Gemini CLI** (`gemini`) | `npx mlx-fast-inference install --target gemini` | `.gemini/skills/mlx-fast-inference/` | `~/.gemini/skills/mlx-fast-inference/` | Native Gemini CLI workspace & home skill folders |
| 9 | **GitHub Copilot** (`copilot`) | `npx mlx-fast-inference install --target copilot` | `.github/skills/mlx-fast-inference/` | `~/.copilot/skills/mlx-fast-inference/` | Supported by GitHub Copilot CLI and VS Code Copilot agent mode |

### 2. Architecture Component → Hardware Bottleneck → Lossless MLX/MSL Optimization

| Architecture Component | Primary Apple Silicon Bottleneck | Lossless MLX / MSL Optimization (`ΔPPL = 0`) |
|---|---|---|
| **GQA / MQA / MLA Attention** | Unnecessary K/V head duplication in UMA; small-token decode attention dispatch; MLA decompression traffic | Use `mx.fast.scaled_dot_product_attention` without pre-tiling K/V (`[B, N_kv, T_kv, D]`), lower-right `mask="causal"`, and compressed MLA latent KV storage (`kv_lora_rank + qk_rope_head_dim`) |
| **Mixture of Experts (MoE)** | Sparse router dispatch overhead, scattered expert gathers, redundant per-expert launches | Fuse Top-K gating + dispatch indices; use `mx.gather_qmm` / `mx.gather_mm` for batched active-expert execution and keep routing softmax in FP32 |
| **SwiGLU / GeGLU MLP** | 3–4 separate intermediate UMA read/write round-trips between gate, up-proj, activation, and multiply | Fuse `silu(gate) * up` / `gelu(gate) * up` via `mx.compile` first; escalate to single-pass `mx.fast.metal_kernel` with FP32 intermediate math when bandwidth-bound |
| **RoPE / YaRN / NTK Scaling** | Extra trigonometric recomputation and strided tensor copies across Q/K heads | Use `mx.fast.rope(x, dims, traditional=..., base=..., scale=..., offset=...)` (exact `base` XOR `freqs`) or fuse QK-Norm + RoPE in one pass |
| **Static KV-Cache** | `O(N²)` allocation and copy storms from per-token `mx.concatenate` across decode steps | Pre-allocate fixed `[B, N_kv, max_seq, D]` buffers (or stepped chunks) and update strictly via in-place slice assignment `cache[:, :, pos:pos+n, :] = k` |
| **4-bit / 8-bit Decode MatVec** | Unified Memory bandwidth saturation; separate dequantize-to-FP16 writeback doubling traffic | Use `mx.quantized_matmul` (`affine` 3-tuple `(w_q, scales, biases)` or `mxfp4`/`mxfp8`/`nvfp4` 2-tuple `(w_q, scales)`); escalate to `float4`/`half4` vectorized fused dequant-GEMV with `simd_sum` |
| **QK-Norm & Pre/Post RMSNorm** | Separate memory-bound reduction passes per block (`Residual + Norm`) and FP16 variance underflow | Prefer `mx.fast.rms_norm` / `mx.fast.layer_norm`; fuse `Residual + RMSNorm` via `mx.fast.metal_kernel` with `simd_sum` and FP32 variance accumulation |
| **Attention & Logit Softcapping** | Extra elementwise `tanh(x / cap) * cap` pass over full `[vocab_size]` logits (128K–256K elems) | Fuse softcapping inside `mx.compile` or final projection epilogue with FP32 `tanh` evaluation to prevent FP16 saturation distortion |

### 3. MLX Kernel Escalation Ladder & Fail-Closed Zero-Perplexity Gate Thresholds

| Stage / Gate | Mechanism or Metric | Mandatory Entry Rule / Fail-Closed Threshold | Action on Violation |
|---|---|---|---|
| **Level 1 — Stock MLX** | Vectorized ops, static KV cache, `mx.async_eval` pipeline | Default starting point after Phase 1 roofline map | Fix dispatch/copy bugs before escalating |
| **Level 2 — Built-in `mx.fast.*`** | `rms_norm`, `layer_norm`, `rope`, `scaled_dot_product_attention`, `quantized_matmul`, `gather_qmm` | Always prefer over custom kernels; never pre-tile GQA K/V | Replace manual Python implementations |
| **Level 3 — `mx.compile`** | Graph fusion with stable `(shape, rank, dtype, arity)` and explicit `inputs=state, outputs=state` | Verify zero retrace storms; avoid dynamic `reshape` under `shapeless=True` | Debug with `MLX_DISABLE_COMPILE=1` |
| **Level 4 — `mx.fast.metal_kernel`** | Custom MSL with SIMD intrinsics (`simd_sum`/`simd_max`), 32 KB padded shared mem, FP32 accumulators | **"No Proof, No Custom Kernel"**: all 4 hold—(1) built-ins insufficient, (2) profiled bottleneck, (3) edge-case tests pass, (4) maintainable | Reject speculative kernel; stay at Levels 1–3 |
| **Level 5 — C++ `Primitive`** | Native MLX C++ extension + custom VJP | Only when custom control flow or multi-pass scheduling exceeds `metal_kernel` | Keep isolated and benchmarked against Level 4 |
| **Zero-PPL Gate — Lossless (Default)** | `ΔPPL <= 0.001` · `KL-div <= 1e-5` · `max_abs_err <= 1e-3` · `Top-1 / Top-5 >= 99.9%` · `NaN/Inf == 0` | Tested on `batch=1`, non-contiguous inputs, prime seq lengths, long KV boundary, FP16/BF16 overflow, repeated calls | **Fail-closed (`exit 1`)**: reject & revert optimization |
| **Quality Gate — Lossy (Opt-In Only)** | Explicit `--mode lossy` (`ΔPPL <= 0.05`, `KL-div <= 1e-2` default, configurable) | Only when user explicitly opts in; must protect `embed_tokens`, `lm_head`, norms, first/last layers, attention sinks | **Fail-closed (`exit 1`)**: abort release on breach |

### 4. Critical LLM/CUDA & Hardware–MLX Pitfalls Prevented

| Pitfall | Silent Failure Mode | Enforced Prevention in `mlx-fast-inference` |
|---|---|---|
| **CUDA `grid` threads vs. blocks** | Passing `grid=(ceil(n/256), 1, 1)` to `mx.fast.metal_kernel` launches **256× too few threads** silently (`dispatchThreads` expects total threads) | `mlx_audit.py` (`CUDA_GRID_SEMANTICS_RISK`) flags `//` and `ceil(` in `grid=`; enforces `grid=(n, 1, 1)` and `threadgroup <= grid` |
| **Scalar binding by rank** | Subscripting a 0-d `mx.array(3.0)` or Python float (`scale[0]`) fails MSL compilation; 1-d `mx.array([3.0])` binds as pointer | Explicit rank-binding contract verified on MLX 0.32.4: Python/0-d binds by value (`scale`), 1-d binds by pointer (`scale[0]`) |
| **`ensure_row_contiguous=True` silent copy** | Default `ensure_row_contiguous=True` secretly copies transposed/strided tensors before kernel launch, erasing fusion gains | `mlx_audit.py` (`METAL_KERNEL_CONTIGUOUS_DEFAULT`) flags omitted flag; strided kernels set `ensure_row_contiguous=False` + `elem_to_loc(...)` |
| **`mx.compile` retrace & `shapeless=True`** | Retraces every step on changing decode sequence lengths; `shapeless=True` silently bakes shape-dependent `reshape` logic | Keep static padded shapes/buckets, declare `inputs=state, outputs=state`, prefer `x.flatten(0, 1)` over dynamic `reshape` |
| **Per-token `mx.concatenate` KV reallocation** | Copies entire growing K/V history on every generated token (`O(N²)` UMA traffic & allocator fragmentation) | `mlx_audit.py` (`KV_CONCAT_REALLOC`) flags concat in loops; enforces pre-allocated static slice-update KV buffers |
| **Legacy `mx.metal` memory namespace** | Deprecated `mx.metal` memory/device helpers emit C++ stderr notices invisible to Python `warnings.catch_warnings()` and break forward compatibility | Enforces top-level `mx.get_active_memory()`, `mx.get_peak_memory()`, `mx.get_cache_memory()`, `mx.reset_peak_memory()`, `mx.clear_cache()`, `mx.set_wired_limit()`, `mx.device_info()` |
| **1.5× default UMA working-set swap trap** | MLX defaults its memory limit to `1.5× max_recommended_working_set_size`, triggering silent macOS swap thrashing and hangs on 16 GB Macs | Probes `max_recommended_working_set_size` and enforces conservative `mx.set_wired_limit()` (macOS `>= 15.0`, strictly `< memory_size`) |
| **Uninitialized Metal output buffers** | `mx.fast.metal_kernel` outputs contain arbitrary residual VRAM garbage on `+=` accumulations or conditional writes | Requires `init_value=0` for accumulators/partial writes and validates with all-zero inputs + repeated invocations |
| **FP16 / BF16 reduction overflow** | Accumulating RMSNorm variance, softmax sums, or long GEMV dot products in `half`/`bfloat16` overflows or drifts (`ΔPPL > 0.001`) | Mandates FP32 (`float`) accumulation inside reductions, `compile_options={"math_mode": "safe"}`, and FP16/BF16 overflow tests in `mlx_quality_gate.py` |

---

## CLI Command Reference

Zero runtime npm dependencies (`dependencies: {}`, Node.js `>=18`).

```bash
npx mlx-fast-inference detect [--scope project|global|both] [--json]
npx mlx-fast-inference install [--target auto|all|agents|antigravity|claude|codex|opencode|cursor|windsurf|gemini|copilot] \
                               [--scope project|global] [--mode copy|symlink] \
                               [--force] [--dry-run] [--legacy-agent] [--cursor-rule] [--json]
npx mlx-fast-inference doctor [--scope project|global|both] [--json]
npx mlx-fast-inference list   [--scope project|global|both] [--json]
npx mlx-fast-inference uninstall [--target ...] [--scope project|global] [--dry-run] [--legacy-agent] [--cursor-rule] [--json]
```

---

## Developer FAQ

### 1. How is the architecture-specific Apple Silicon decode roofline ceiling calculated?
Single-stream autoregressive decode is memory-bandwidth bound, so the theoretical upper bound is $\text{tok/s}_{\max} = \frac{\text{UMA Bandwidth (B/s)}}{\text{Active Weight Bytes} + \text{KV Read Bytes}}$. `mlx_arch_inspector.py` accounts for quantized weight packing plus per-group scale/bias overhead (`affine` 3-tuple vs. `mxfp4`/`mxfp8`/`nvfp4` 2-tuple), active MoE expert subsets, MLA compressed KV latents, and sliding-window caps to report exact Bandwidth Utilization %.

### 2. How does the Zero-Perplexity Gate guarantee lossless speedups (`ΔPPL <= 0.001`, FP32 accumulation)?
`mlx_quality_gate.py` evaluates reference vs. candidate logits in FP64/FP32 log-softmax and exits `1` (fail-closed) if `ΔPPL > 0.001`, `KL-div > 1e-5`, `max_abs_err > 1e-3`, `Top-1/Top-5 < 99.9%`, or any `NaN`/`Inf` appears. Every custom Metal reduction enforces FP32 accumulation with `compile_options={"math_mode": "safe"}` and is tested against `batch=1`, non-contiguous tensors, prime sequence lengths, KV boundaries, and FP16/BF16 overflow inputs.

### 3. Why does porting CUDA `grid` dimensions to `mx.fast.metal_kernel` fail silently in MLX?
CUDA `<<<blocks, threads>>>` specifies the number of threadblocks, whereas MLX's `mx.fast.metal_kernel` uses Metal `dispatchThreads` semantics where `grid` is the **total number of threads** and every `threadgroup` dimension must be `<=` its corresponding `grid` dimension. Passing `grid=(ceil(n/256), 1, 1)` launches 256× too few threads without raising an error, leaving most of the output buffer uninitialized; pass `grid=(n, 1, 1)` with an explicit `if (i < n)` bounds guard in MSL.

### 4. How do I prevent OOM and macOS swap thrashing on 16 GB Unified Memory Macs?
By default MLX sets its memory limit to `1.5× max_recommended_working_set_size`, which lets peak allocations spill into macOS compressed swap and collapse decode throughput. Run `mlx_env_probe.py` to inspect `mx.device_info()["max_recommended_working_set_size"]`, pin active weights strictly below `memory_size` with `mx.set_wired_limit(...)` (macOS `>= 15.0`), track `mx.get_active_memory()` vs. `mx.get_cache_memory()` / `mx.get_peak_memory()`, and replace dynamic `mx.concatenate` KV caches with fixed pre-allocated buffers.

### 5. How do I capture and inspect a `.gputrace` for MLX Metal kernels?
Launch Python with `MTL_CAPTURE_ENABLED=1` on macOS with full Xcode installed, point `mx.metal.start_capture("/tmp/trace.gputrace")` at a non-existing path, run a warmed-up step followed by `mx.eval(...)` + `mx.synchronize()`, and call `mx.metal.stop_capture()`. Open the resulting `.gputrace` in Xcode GPU Debugger to inspect shader occupancy, ALU vs. memory-bandwidth stalls, and command-buffer bubbles; note that stock PyPI wheels omit `MLX_METAL_DEBUG=ON`, so labeled shader names require a source build.

### 6. Can I install `mlx-fast-inference` simultaneously across Antigravity, Claude Code, and Codex?
Yes—run `npx mlx-fast-inference install --target antigravity,claude,codex` (or `--target all`). At project scope, `bin/cli.mjs` automatically deduplicates overlapping targets so `agents`, `antigravity`, and `codex` share one clean `.agents/skills/mlx-fast-inference/` directory while Claude Code receives `.claude/skills/mlx-fast-inference/`, and existing installs are protected unless `--force` is passed.

### 7. Why does `ensure_row_contiguous=True` or `mx.compile(..., shapeless=True)` silently hurt performance or correctness?
`mx.fast.metal_kernel` defaults to `ensure_row_contiguous=True`, which inserts a hidden full-tensor copy whenever a transposed or sliced input arrives—often costing more bandwidth than the fused kernel saves; set `ensure_row_contiguous=False` and index via MLX's generated `elem_to_loc(elem, inp_shape, inp_strides, inp_ndim)`. Similarly, `mx.compile(..., shapeless=True)` avoids shape retraces but silently bakes shape-dependent Python control flow and dynamic `reshape` math at trace time, so prefer `x.flatten(0, 1)` and verify with `MLX_DISABLE_COMPILE=1`.

### 8. How does `mlx_arch_inspector.py` handle MoE and MLA (DeepSeek-style) architectures differently from Dense GQA?
For **Dense GQA**, every parameter in all layers is read per decode token while KV traffic scales with `2 * num_layers * num_key_value_heads * head_dim * dtype_bytes`. For **MoE**, `mlx_arch_inspector.py` separates total parameters from per-token active parameters (`shared_experts + num_experts_per_tok / num_experts` across MoE layers) so the roofline ceiling reflects true active memory traffic; for **MLA**, it computes compressed latent KV bytes (`kv_lora_rank + qk_rope_head_dim`) instead of full multi-head K/V expansion.

---

## Reference Synthesis & Acknowledgments

`mlx-fast-inference` synthesizes verified engineering practices from four open-source repositories and Apple's official Metal GPU specification, each credited accurately for its exact scope:

- **[`sealad886/sealad886-codex-marketplace`](https://github.com/sealad886/sealad886-codex-marketplace)** — Progressive-disclosure router design (`SKILL.md` + `references/`), separation of static candidate vs. measured findings, TTFT vs. decode split, the 4-condition "No Proof, No Custom Kernel" gate, isolated `python3 -I` execution, `.venv` `.absolute()` path safety, and symlink-safe bounded file scanning.
- **[`alpharomercoma/mlx-agentic-development`](https://github.com/alpharomercoma/mlx-agentic-development)** — CUDA-to-MLX `metal_kernel` binding rules (`grid` = total threads, rank-based scalar binding, uninitialized outputs, explicit bounds guards), MLX core semantics (weak scalar promotion, `float64` CPU-only, `.at[...]`), quantization mode return arities (`affine` 3-tuple vs. `mxfp4`/`mxfp8`/`nvfp4` 2-tuple), 1.5× working-set swap warning, M5 NAX gating, `.gputrace` workflow, and interleaved A/B benchmark reporting.
- **[`cavit99/mlx-LLM-cheatsheet`](https://github.com/cavit99/mlx-LLM-cheatsheet)** — 5-level MLX kernel escalation ladder, `mx.compile` retrace and `shapeless=True` rules, `ensure_row_contiguous=True` silent-copy warning with `elem_to_loc` strided indexing, and `mlx-lm` `batch_generate` / `ArraysCache`+`KVCache` semantics.
- **[`jpmcdonald/math-on-metal`](https://github.com/jpmcdonald/math-on-metal)** — MSL-vs-CUDA qualifier mapping (`device`, `constant`, `threadgroup`, `thread`, `threadgroup_barrier`), bounds guards, `threadgroup` tree reductions and atomics, `half` storage with `float32` compute, lazy evaluation, and unified memory chunking.
- **Apple Metal Shading Language (MSL) Specification** — 32-thread SIMD-group intrinsics (`simd_sum`, `simd_max`, `simd_shuffle_down`, `simdgroup_matrix<T, 8, 8>`), 32 KB threadgroup shared-memory bank-conflict padding (e.g., `[32][33]`), and 128-bit `float4`/`half4` vectorized loads with fused on-the-fly dequantization.

---

## Citation, Docs & License

- **Machine-Readable AI Context**: [`llms.txt`](llms.txt) · [`llms-full.txt`](llms-full.txt)
- **Setup & Release Guides**: [`docs/HARNESS_SETUP.md`](docs/HARNESS_SETUP.md) · [`docs/RELEASE_AND_SEO_CHECKLIST.md`](docs/RELEASE_AND_SEO_CHECKLIST.md)
- **Citation**: Metadata is provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@software{kara2026mlxfastinference,
  author  = {Kara, Yunus Emre},
  title   = {mlx-fast-inference},
  version = {1.0.0},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/yunusemrejs/mlx-fast-inference}
}
```

**License**: [MIT](LICENSE) — `MIT © 2026 Yunus Emre Kara` ([`@yunusemrejs`](https://github.com/yunusemrejs))
