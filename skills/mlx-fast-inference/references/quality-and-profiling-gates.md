# Zero-Perplexity Quality Gates, Benchmarking & `.gputrace` Profiling

An inference speedup that shifts greedy tokens, leaks NaNs at long context, or silently inflates perplexity is a defect. Phase 4 enforces **fail-closed parity gates**, **thermally resistant interleaved benchmarks**, and **hardware-level `.gputrace` inspection**.

---

## 1. Fail-Closed Zero-Perplexity Gate Contract

`scripts/mlx_quality_gate.py` is **fail-closed**: it exits `0` ONLY when **every** numeric threshold, NaN/Inf audit, shape check, and edge-case assertion passes, and exits `1` (triggering immediate revert) on any violation.

### Threshold Matrix (`lossless` vs `lossy_opt_in`)

| Metric | Default `--mode lossless` ($\Delta\text{PPL} = 0$) | Explicit `--mode lossy` (`"mode": "lossy_opt_in"`) | Fail-Closed Action |
|---|---|---|---|
| **$\Delta\text{PPL}$** (`abs(cand - ref)`) | `<= 0.001` | Configurable (default `<= 0.05`) | `exit 1` -> revert |
| **KL Divergence** $D_{\text{KL}}(P_{\text{ref}} \| Q_{\text{cand}})$ | `<= 1e-5` | Configurable (default `<= 1e-2`) | `exit 1` -> revert |
| **Top-1 Agreement** | `>= 99.9%` (greedy exact match reported) | Reported & gated (`--min-top1`) | `exit 1` -> revert |
| **Top-5 Agreement** | `>= 99.9%` | Reported & gated (`--min-top5`) | `exit 1` -> revert |
| **Max Abs Error** (`max_abs_err`) | `<= 1e-3` *(adjust only for raw BF16 hidden states; never relax for FP32 logits)* | Reported | `exit 1` -> revert |
| **NaN / Inf Audit** (`nan_inf_detected`) | `False` (strict zero tolerance) | `False` (strict zero tolerance) | `exit 1` -> revert |

### Numerically Stable Metric Definitions
Always compute log-probabilities and divergence in **FP64 / FP32** (never FP16/BF16):
- **Log-Softmax**: $\log p_i = (z_i - m) - \log \sum_j \exp(z_j - m)$ where $m = \max_j z_j$.
- **KL Divergence**: $D_{\text{KL}}(P_{\text{ref}} \| Q_{\text{cand}}) = \sum_i p_i (\log p_i - \log q_i)$.
- **Perplexity**: $\text{PPL} = \exp\left(\frac{1}{N}\sum_{t=1}^{N} -\log p(y_t \mid x_{<t})\right)$, with $\Delta\text{PPL} = |\text{PPL}_{\text{cand}} - \text{PPL}_{\text{ref}}|$.

### Sensitive-Layer Protection Policy (Opt-In Lossy Mode ONLY)
If the user explicitly requests lossy quantization or low-bit KV compression (`--mode lossy`):
1. **Protect sensitive layers** at FP16/BF16 (or >= 8-bit): `embed_tokens`, `lm_head`, RMSNorm/LayerNorm weights, first transformer block, last transformer block, MoE router gates, and attention sink projections.
2. **Quantization Fidelity Check**: Validate `mx.quantize` + `mx.quantized_matmul` against dequantized FP32 matmul using **relative Frobenius error** $\|Y_{\text{qmm}} - Y_{\text{ref}}\|_F / \|Y_{\text{ref}}\|_F$ *(R2 `measure_quant_error.py`)* rather than naive fixed elementwise tolerances.
3. **Mandatory Gate**: Even in opt-in lossy mode, `mlx_quality_gate.py --mode lossy` remains fail-closed (`exit 1` on breach).

---

## 2. Mandatory Edge-Case Verification Matrix

Standard square, power-of-two unit tests miss almost all real Metal kernel and KV-cache bugs. `mlx_quality_gate.py --self-test` runs **6 built-in automated checks** (1-arg `--ref-fn`/`--cand-fn` callable mode runs **4 MLX edge cases**, or 2 in pure-Python fallback), and custom Metal / quantized ops require **2 additional manual/kernel checks** (#7–#8):

| # | Edge Case | Runner | Representative Shape / Setup | What Bug It Catches |
|---|---|---|---|---|
| 1 | **`batch1_decode`** | `--self-test` + callable | `(1, 1, hidden)` | Broken broadcast assumptions, degenerate grid dims (`tg_dim > grid_dim`) |
| 2 | **`non_contiguous_transposed`** | `--self-test` + callable | `mx.transpose(x, (0, 2, 1))`, sliced view | Broken stride indexing when `ensure_row_contiguous=False` or silent copy regressions |
| 3 | **`prime_unaligned_seq13_hidden131`** | `--self-test` + callable | `seq_len = 13`, `hidden = 131` | Missing `if (idx < N)` bounds checks, wrong SIMD mask on partial 32-lane tails |
| 4 | **`long_context_kv_slice_boundary`** | `--self-test` | Growing `offset` crossing chunk boundary (`255 -> 257`) | Misaligned lower-right causal mask, static cache slice-update off-by-one errors |
| 5 | **`fp16_large_magnitude_fp32_accum`** | `--self-test` + callable | Activations near `±500.0` in FP16 (`500^2 > 65504`) | Missing FP32 accumulation in RMSNorm/Softmax/dot reductions causing `inf`/`nan` |
| 6 | **`negative_fail_closed_perturbation`** | `--self-test` | Inject known logit perturbation (`+2.5` on top token) | Proves the quality gate itself returns `verdict: "FAIL"` and `exit 1` (never vacuous pass) |
| 7 | **All-Zero Input & Repeated Calls** | Manual / kernel test | 2 consecutive calls: random input, then `mx.zeros(...)` | Uninitialized Metal output buffers (missing `init_value=0` leaves stale DRAM values) |
| 8 | **Quantized Relative Frobenius Check** | Manual / quant test | `affine` (3-tuple) & `mxfp4`/`mxfp8`/`nvfp4` (2-tuple) | Wrong tuple unpacking, group-size mismatch, scale/bias corruption |

### Running `mlx_quality_gate.py`
```bash
# Built-in 6-case self-test (live MLX GPU checks when mlx is installed, stdlib fallback on Linux CI)
python3 -I scripts/mlx_quality_gate.py --self-test

# Compare two Python callables across the callable edge-case suite (4 MLX / 2 pure-Python cases)
python3 -I scripts/mlx_quality_gate.py --mode lossless --ref-fn my_mod:orig_fn --cand-fn my_mod:opt_fn --dtype float16

# Compare saved logit .json/.npy/.npz/.safetensors arrays + target token IDs or precomputed perplexities
python3 -I scripts/mlx_quality_gate.py --mode lossless --ref-logits ref.json --cand-logits cand.json --targets targets.json
python3 -I scripts/mlx_quality_gate.py --mode lossless --ref-ppl 6.4120 --cand-ppl 6.4124
```

---

## 3. Rigorous Benchmarking Methodology & Reporting Contract

### A. Mandatory Measurement Rules *(synthesized from R1, R2, R3)*
1. **Separate Prefill (TTFT) from Steady-State Decode**: Never average prompt evaluation and decode into a single "tokens/sec" number — prefill is compute-bound while decode is memory-bandwidth-bound.
2. **Warm Up Before Timing**: Run at least `3–5` unmeasured warmup iterations so Metal shader JIT compilation, `mx.compile` tracing, allocator cache warming, and GPU frequency ramp finish before the clock starts.
3. **Explicit Completion Boundary**: Call `mx.eval(out)` followed by `mx.synchronize()` immediately before starting AND immediately before stopping `time.perf_counter()`. **Never** use dummy-array barriers like `mx.eval(mx.array([0]))`.
4. **Interleaved A/B Rounds (Thermal Throttling Defense)**: Fanless MacBook Airs and thin MacBook Pros throttle clocks under sustained load. Running 50 iterations of Baseline followed by 50 iterations of Candidate systematically biases the second run slower. Always run **interleaved A/B rounds** (`A, B, A, B, ...` alternating order per round) and report **median**, **min**, **p95**, and **CV%** (coefficient of variation; treat `CV > 5%` as noisy and re-measure on a cool machine).
5. **Memory Telemetry Hygiene**: Call `mx.reset_peak_memory()` before the timed section and record top-level `mx.get_active_memory()`, `mx.get_peak_memory()`, and `mx.get_cache_memory()`. Never call legacy `mx.metal.*` memory helpers.

### B. Running `mlx_bench.py`
```bash
# Built-in synthetic Metal GPU sanity benchmark (TTFT + decode tok/s + roofline utilization + memory)
python3 -I scripts/mlx_bench.py --mode synthetic --warmup 3 --iters 10

# Interleaved A/B comparison of baseline vs candidate callables
python3 -I scripts/mlx_bench.py --mode compare \
  --baseline my_mod:orig_step --candidate my_mod:opt_step \
  --shape 1,2048,2048 --dtype float16 --warmup 5 --iters 20 --rounds 5 \
  --active-weight-bytes 4600000000 --kv-read-bytes 540000000

# Single callable profiling with optional macOS >= 15.0 wired-limit guard
python3 -I scripts/mlx_bench.py --mode callable --fn my_mod:opt_step --wired-limit-gb 10.5
```

### C. Benchmark Reporting Contract
Every performance claim MUST include all fields below (automatically emitted as JSON by `mlx_bench.py`):
- **Workload**: Model / op name, quantization (`bits`, `group_size`, `mode`), prompt length, decode length, tensor `shape`, `dtype`.
- **Execution Setup**: `warmup`, `iters`, `rounds`, explicit `mx.eval + mx.synchronize` confirmation, optional `wired_limit_bytes`.
- **Environment**: `mx.device_info()` (`architecture`, `memory_size`, `max_recommended_working_set_size`), macOS version, MLX version, Python version.
- **Timing & Roofline**: TTFT (ms), steady-state decode `tok/s` (median, min, p95, CV%), speedup ratio (interleaved A/B), theoretical decode ceiling, and **Bandwidth Utilization %**.
- **Memory & Parity**: Active, Peak, and Cache memory (MB/GB) + `mlx_quality_gate.py` verdict (`PASS`/`FAIL`).

---

## 4. Metal `.gputrace` Capture & Profiling Runbook

When Phase 2 static audit passes yet Bandwidth Utilization stays `< 65%`, capture a Metal GPU trace to inspect exact command buffers, dispatch gaps, and hardware counters *(R1, R2, R3)*.

### Preconditions
1. **Full Xcode** installed (Xcode Command Line Tools alone cannot open `.gputrace` files or inspect GPU counters).
2. **Environment variable**: Export `MTL_CAPTURE_ENABLED=1` **before** launching Python.
3. **Non-existing target path**: The `.gputrace` output directory MUST NOT already exist (Metal capture fails immediately if the path exists).

### Minimal Capture Script
*(Note: `mx.metal.start_capture` and `mx.metal.stop_capture` are **NOT** deprecated in MLX v0.31+/v0.32.4.)*

```bash
rm -rf /tmp/mlx_decode.gputrace
MTL_CAPTURE_ENABLED=1 python3 -I capture_decode.py
open /tmp/mlx_decode.gputrace
```

```python
import mlx.core as mx

def capture_step(fn, *args, trace_path="/tmp/mlx_decode.gputrace"):
    # 1. Warm up OUTSIDE capture so JIT/compile noise is excluded
    for _ in range(3):
        out = fn(*args)
        mx.eval(out)
    mx.synchronize()

    # 2. Capture exactly 1–2 steady-state decode steps
    mx.metal.start_capture(trace_path)
    out = fn(*args)
    mx.eval(out)
    mx.synchronize()
    mx.metal.stop_capture()
```

### What to Inspect Inside Xcode Metal Debugger
1. **Timeline Gaps**: White space between consecutive Metal encoders indicates Python host overhead, in-loop `mx.eval()` stalls, or `mx.compile` retracing.
2. **Kernel Launch Count per Token**: Count total dispatches per transformer layer — excessive tiny elementwise dispatches point to missing `mx.compile` or Tier 2 fusion (`Residual+RMSNorm`, `SwiGLU`).
3. **GPU Counters (Memory Bandwidth & Occupancy)**: Check DRAM/LLC Read+Write GB/s against your chip's roofline table, SIMD utilization, ALU vs memory stall ratios, and threadgroup memory spills.
4. **PyPI Wheel vs Source Build Caveat**: Standard PyPI `mlx` wheels are compiled **without** `MLX_METAL_DEBUG=ON`, so Metal shaders appear with generic/unlabeled source metadata in Xcode. When source-level MSL shader attribution is required, build MLX from source with `CMAKE_ARGS="-DMLX_METAL_DEBUG=ON"`.

---

## 5. Reference Synthesis & Attribution

Engineering rules in this skill synthesize verified patterns from four open-source MLX references plus Apple's official specification:
- **R1 (`sealad886/sealad886-codex-marketplace`)**: Progressive disclosure router, static-candidate vs verified-bottleneck separation, "no proof, no custom kernel" 4-condition gate, `python3 -I` isolated symlink-safe scripts, TTFT vs decode separation.
- **R2 (`alpharomercoma/mlx-agentic-development`)**: CUDA-to-MLX traps (`grid` = total threads, rank-based scalar binding, uninitialized outputs, bounds guards), 1.5× default UMA limit & `mx.set_wired_limit`, M5 NAX gating, quantization mode arity & relative Frobenius error, interleaved A/B reporting contract.
- **R3 (`cavit99/mlx-LLM-cheatsheet`)**: 5-level Kernel Escalation Ladder, `mx.compile` retrace/state/`shapeless=True` rules, `ensure_row_contiguous=True` hidden-copy trap, `@mx.custom_function` VJP templates, top-level MLX v0.31+ memory APIs, `.gputrace` capture workflow.
- **R4 (`jpmcdonald/math-on-metal`)**: MSL-vs-CUDA qualifier mapping, bounds guards, `threadgroup` tree reductions + barriers, atomics, `half` storage with `float32` compute, lazy eval & unified memory fundamentals.
- **Apple Metal Shading Language (MSL) Specification** *(live-verified against MLX v0.32.4 compilation)*: 32-thread SIMD-group intrinsics (`simd_sum`, `simd_max`, `simd_shuffle_down`, `simdgroup_matrix<T, 8, 8>`), 32 KB `threadgroup` memory bank-conflict padding (`[32][33]`), and 128-bit `float4`/`half4` vectorized loads with fused on-the-fly dequantization.
