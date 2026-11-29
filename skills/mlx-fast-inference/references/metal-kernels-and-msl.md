# Custom Metal Kernels (`mx.fast.metal_kernel`) & Apple Silicon MSL Guide

Custom Metal Shading Language (MSL) kernels unlock the last 15–35% of memory-bandwidth utilization when unfused elementwise or reduction passes bounce large intermediate tensors through Unified Memory. However, poorly written Metal kernels silently corrupt outputs (CUDA `grid` traps, uninitialized buffers, FP16 overflow) or run slower than stock MLX / M5 NAX. Follow the strict proof gate and MSL rules below.

---

## 1. The "No Proof, No Custom Kernel" 4-Condition Gate

Never author a custom `mx.fast.metal_kernel` unless **ALL FOUR** conditions hold simultaneously *(synthesized from R1 `sealad886/sealad886-codex-marketplace` and R2 `alpharomercoma/mlx-agentic-development`)*:

1. **Stock MLX & `mx.fast.*` Exhausted**: Standard MLX ops, `mx.fast.*` fused primitives, and stable-signature `mx.compile` cannot express the computation without extra global memory read/write passes.
2. **Measured Bottleneck Proof**: Interleaved A/B timing (`mlx_bench.py`) or Xcode `.gputrace` proves the target op accounts for a significant fraction of wall time or memory traffic.
3. **Full Correctness Harness Exists**: Parity checks (`mlx_quality_gate.py`) cover representative shapes & dtypes, including non-multiples of 32 / threadgroup width, `batch=1` decode, non-contiguous inputs, all-zero repeated calls, and FP16/BF16 large-magnitude overflow.
4. **Justified Maintenance Burden**: Measured speedup on interleaved A/B rounds justifies maintaining raw MSL across MLX and macOS updates.

---

## 2. 5-Level Kernel Escalation Ladder

Always stop at the lowest level that meets the roofline target *(adapted from R3 `cavit99/mlx-LLM-cheatsheet`)*:

| Level | Mechanism | When to Use |
|---|---|---|
| **1** | **Stock MLX Vector Ops** | Fix layout, static KV cache, weak scalar promotion, `mx.async_eval` first |
| **2** | **`mx.fast.*` Built-In Primitives** | `rms_norm`, `layer_norm`, `rope`, `scaled_dot_product_attention`, `cross_entropy`, `gated_delta_update` |
| **3** | **`mx.compile`** | Elementwise/broadcast fusion (SwiGLU, softcap, residual chains) with stable signatures |
| **4** | **`mx.fast.metal_kernel`** (+ `@mx.custom_function`) | Multi-pass reductions or memory-bound fusions (`Residual+RMSNorm`, `QK-Norm+RoPE`, `SwiGLU`, MoE gate, custom dequant-MatVec) |
| **5** | **C++ MLX `Primitive` Extension** | Only when custom dynamic dispatch, multi-kernel graphs, or native C++ VJP/JVP integration is strictly required |

---

## 3. Verified MLX v0.31+ / v0.32.4 `mx.fast.metal_kernel` Contract

Live-inspected signature on `mlx==0.32.4`:

```python
kernel = mx.fast.metal_kernel(
    name="my_fused_op",
    input_names=["x", "w", "eps"],
    output_names=["out"],
    source=BODY_ONLY_MSL_STRING,       # Body ONLY — MLX generates [[kernel]] signature!
    header="#include <metal_stdlib>\nusing namespace metal;\n",
    ensure_row_contiguous=True,        # Set False + elem_to_loc(...) for strided inputs
    atomic_outputs=False,              # Set True ONLY when writing via device atomic_*
    compile_options={"math_mode": "safe"},  # "safe" (default) | "relaxed" | "fast"
)
```

- **`compile_options={"math_mode": ...}`**:
  - `"safe"` *(default & mandatory for softmax/attention/reductions)*: Preserves strict IEEE semantics such as `exp(-inf) == 0.0` and NaN/Inf propagation.
  - `"relaxed"` / `"fast"`: May reorder floating-point ops or break `-inf` masking — NEVER enable without passing `mlx_quality_gate.py` across overflow & mask edge cases.
- **Call-site arguments**:
  ```python
  outputs = kernel(
      inputs=[x, w, eps],
      template=[("T", x.dtype)],       # Specializes C++ template typename T
      grid=(total_threads_x, total_threads_y, 1),
      threadgroup=(tg_x, tg_y, 1),     # Every dim MUST satisfy tg_dim <= grid_dim
      output_shapes=[x.shape],
      output_dtypes=[x.dtype],
      init_value=0,                    # Mandatory if kernel accumulates (+=) or conditionally writes
      verbose=False,                   # Set True during dev to print generated MSL signature!
  )
  ```

---

## 4. CUDA-to-MLX & MSL Trap Table

| # | CUDA Habit / Pitfall | Exact MLX / MSL Behavior | Safe Rule |
|---|---|---|---|
| 1 | Writing `[[kernel]] void fn(...)` in `source` | MLX wraps `source` in its own generated signature; writing a signature breaks compilation *(R2)* | Put **function body only** in `source`; put helper functions/headers in `header` |
| 2 | Creating `metal_kernel(...)` inside `def forward` | Rebuilds / re-JITs Metal pipeline repeatedly *(R2)* | Construct every `metal_kernel` **once at module scope** |
| 3 | `grid = (ceil(N / 256), 1, 1)` (CUDA blocks) | MLX `grid` is **total THREADS** (`dispatchThreads`), NOT threadblocks — launches 256× too few threads silently! *(R2)* | Pass `grid=(N, 1, 1)` (or `((N + tg - 1) // tg * tg, 1, 1)` for uniform threadgroups) |
| 4 | `threadgroup=(256, 1, 1)` when `grid=(64, 1, 1)` | Invalid launch configuration (`tg_dim > grid_dim`) *(R2)* | Clamp `tg_x = min(256, grid_x)` so every `tg_dim <= grid_dim` |
| 5 | Subscripting 0-d scalar inputs (`eps[0]`) | Scalar binding is **by RANK** (live-verified MLX 0.32.4): Python scalar (`1e-5`) and 0-d `mx.array(1e-5)` bind **by value** (`eps`); 1-d `mx.array([1e-5])` binds **as pointer** (`eps[0]`) *(R2)* | Pass scalars as Python float/int or 0-d `mx.array` and read `eps` directly (no `[0]`) |
| 6 | Assuming zero-initialized output buffers | MLX output buffers contain **arbitrary recycled DRAM garbage** *(R2)* | Pass `init_value=0` for `+=` or masked writes; test with all-zero inputs & repeated calls |
| 7 | Omitting bounds guards | Metal has **no GPU bounds checking** — OOB access causes silent memory corruption, never `IndexError` *(R2, R4)* | Always guard `if (idx >= N) return;` (for reductions, ensure ALL lanes hit `threadgroup_barrier`!) |
| 8 | Leaving `ensure_row_contiguous=True` on strided views | Silently copies non-contiguous inputs before launch, erasing fusion gains *(R3)* | Set `ensure_row_contiguous=False` and index via `elem_to_loc(idx, x_shape, x_strides, x_ndim)` (inspect with `verbose=True`) |
| 9 | Emitting CUDA tokens (`__global__`, `__shared__`, `blockIdx`, `threadIdx`, `__syncthreads`) | Compile failure in MSL *(R4)* | Use MSL address spaces (`device`, `constant`, `threadgroup`, `thread`), `thread_position_in_grid`, `thread_position_in_threadgroup`, `threadgroup_position_in_grid`, `threadgroup_barrier(mem_flags::mem_threadgroup)`, `atomic_fetch_add_explicit(..., memory_order_relaxed)` |

---

## 5. Apple Silicon MSL Microarchitecture Rules

*(SIMD-group intrinsics, 32 KB threadgroup bank-conflict padding, `simdgroup_matrix`, and `float4`/`half4` vectorized dequantization are grounded in the **Apple Metal Shading Language (MSL) Specification** and live-verified against MLX v0.32.4 compilation; `half` storage / `float32` compute and `threadgroup` barriers are also covered in R4 `jpmcdonald/math-on-metal`.)*

### A. 32-Thread SIMD-Groups (Zero-Barrier Register Reductions)
Apple Silicon GPUs execute threads in **32-thread SIMD-groups** (`threads_per_simdgroup == 32`). Built-in register intrinsics exchange values across all 32 lanes with **zero `threadgroup` memory traffic and zero barriers**:
- `simd_sum(float val)` — horizontal sum across all 32 lanes.
- `simd_max(float val)` / `simd_min(float val)` — horizontal max/min (essential for numerically stable Softmax).
- `simd_shuffle_down(float val, ushort delta)` — register shift for tree reductions or prefix scans.
- Built-in attributes inside `mx.fast.metal_kernel` (accessible via Metal built-ins or `thread_position_in_threadgroup`): `lane = thread_index_in_simdgroup` (`0..31`), `sg = simdgroup_index_in_threadgroup` (`0..31`).

**Two-Stage Threadgroup Reduction Pattern** (for row reductions with `tg_size = 256` = 8 SIMD-groups):
1. Each thread accumulates its strided elements in a **`float` (FP32) register**.
2. Call `val = simd_sum(val)` within each 32-thread SIMD-group.
3. Lane 0 of each SIMD-group writes to `threadgroup float scratch[32]`.
4. One `threadgroup_barrier(mem_flags::mem_threadgroup)` (ALL threads in threadgroup must reach it!).
5. SIMD-group 0 loads the 8 partial sums and runs a final `simd_sum(...)`, then writes the scalar result to `scratch[0]` followed by a second barrier.

### B. 32 KB `threadgroup` Memory & Bank-Conflict Padding
- Every Apple Silicon threadgroup has **32 KB** of fast on-chip `threadgroup` memory (shared across active threadgroups on a core — keeping usage `<= 8–16 KB` improves GPU occupancy).
- Memory is organized into 32 banks (4-byte stride). When transposing or reading columns from a 2D tile (`tile[32][32]`), 32 lanes hit the same bank simultaneously (32-way conflict).
- **Fix**: Pad the inner dimension by 1 element: `threadgroup float tile[32][33];` to eliminate bank conflicts completely.

### C. `simdgroup_matrix<T, 8, 8>` & 128-Bit Vectorized Loads (`float4` / `half4` / `uint4`)
- For compute-bound matrix tiles, use Apple's hardware `simdgroup_matrix<T, 8, 8>` (`simdgroup_load`, `simdgroup_multiply_accumulate`, `simdgroup_store`) with FP32 accumulators (`simdgroup_matrix<float, 8, 8>`).
- For **memory-bandwidth-bound decode GEMV** and elementwise ops:
  - **Coalesce global loads**: Adjacent lanes (`lane` and `lane + 1`) must access contiguous memory addresses.
  - **128-bit vectorized loads**: Load `float4` (16 B), `half4` (8 B), or packed `uint4` (16 B = thirty-two 4-bit weights) per instruction to saturate Apple Silicon's wide UMA memory bus.
  - **Fused On-The-Fly Dequantization**: Unpack quantized nibbles/bytes in registers, multiply by group `scale` + `bias`, and immediately FMA (`fma(w, x, acc)`) into an **FP32 accumulator** — never materialize dequantized weight matrices in DRAM.

### D. Mandatory FP32 Accumulation Invariant ($\Delta\text{PPL} \le 0.001$)
`float16` overflows at `65504` (`half(256.0) * half(256.0) == inf`), and `bfloat16` has only 7 mantissa bits (catastrophic rounding drift across 4096-element sums). **Every reduction** (RMSNorm variance, Softmax exp-sum, dot product, quantized MatVec) MUST cast inputs to `float`, accumulate in `float`, and cast back to `T` only at the final store.

---

## 6. Production MLX / MSL Kernel Patterns

### Pattern A: Fused Residual-Add + RMSNorm (FP32 Accumulation + SIMD Reduction)
Eliminates one full read+write pass of `[B, T, H]` residual activations per transformer sub-layer (saves 2 passes/layer on Pre-Norm and 4 passes/layer on Gemma-2/3 Pre+Post Norm):

```python
import mlx.core as mx

_RESIDUAL_RMS_NORM_SRC = r"""
    constexpr uint SIMD_WIDTH = 32;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint tg_size = threads_per_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint n_sg = (tg_size + SIMD_WIDTH - 1) / SIMD_WIDTH;

    uint base = row * H;
    float sum_sq = 0.0f;

    // Pass 1: Fuse residual addition + FP32 sum-of-squares accumulation
    for (uint i = tid; i < H; i += tg_size) {
        T res_val = T(float(x[base + i]) + float(residual[base + i]));
        updated_res[base + i] = res_val;
        float fval = float(res_val);
        sum_sq = fma(fval, fval, sum_sq);
    }

    // Two-stage reduction: register simd_sum -> threadgroup scratch
    threadgroup float scratch[32];
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) {
        scratch[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float partial = (lane < n_sg) ? scratch[lane] : 0.0f;
        float total = simd_sum(partial);
        if (lane == 0) {
            scratch[0] = rsqrt(total / float(H) + float(eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = scratch[0];

    // Pass 2: Normalize using updated residual and scale by weight
    for (uint i = tid; i < H; i += tg_size) {
        float val = float(updated_res[base + i]);
        out[base + i] = T(val * inv_rms * float(weight[i]));
    }
"""

# Construct ONCE at module scope
_RESIDUAL_RMS_NORM_KERNEL = mx.fast.metal_kernel(
    name="fused_residual_rms_norm",
    input_names=["x", "residual", "weight", "eps", "H"],
    output_names=["out", "updated_res"],
    source=_RESIDUAL_RMS_NORM_SRC,
    ensure_row_contiguous=True,
    compile_options={"math_mode": "safe"},
)

def fused_residual_rms_norm(
    x: mx.array, residual: mx.array, weight: mx.array, eps: float = 1e-6
) -> tuple[mx.array, mx.array]:
    orig_shape = x.shape
    h = orig_shape[-1]
    rows = x.size // h
    tg = min(256, max(32, ((h + 31) // 32) * 32))
    out, updated_res = _RESIDUAL_RMS_NORM_KERNEL(
        inputs=[x, residual, weight, mx.array(eps, dtype=mx.float32), mx.array(h, dtype=mx.uint32)],
        template=[("T", x.dtype)],
        grid=(rows * tg, 1, 1),   # TOTAL threads = rows * tg (NOT rows!)
        threadgroup=(tg, 1, 1),
        output_shapes=[orig_shape, orig_shape],
        output_dtypes=[x.dtype, x.dtype],
    )
    return out, updated_res
```

### Pattern B: Fused SwiGLU (`silu(gate) * up`) Kernel (FP32 Compute)
Avoids materializing separate `sigmoid(gate)`, `silu(gate)`, and product tensors in DRAM:

```python
import mlx.core as mx

_SWIGLU_SRC = r"""
    uint idx = thread_position_in_grid.x;
    if (idx >= N) return;
    float g = float(gate[idx]);
    float u = float(up[idx]);
    // Numerically stable FP32 SiLU: g / (1 + exp(-g))
    float silu_g = g / (1.0f + exp(-g));
    out[idx] = T(silu_g * u);
"""

_SWIGLU_KERNEL = mx.fast.metal_kernel(
    name="fused_swiglu",
    input_names=["gate", "up", "N"],
    output_names=["out"],
    source=_SWIGLU_SRC,
    ensure_row_contiguous=True,
    compile_options={"math_mode": "safe"},
)

def fused_swiglu(gate: mx.array, up: mx.array) -> mx.array:
    n = gate.size
    tg = min(256, max(1, n))
    grid_x = ((n + tg - 1) // tg) * tg
    return _SWIGLU_KERNEL(
        inputs=[gate, up, mx.array(n, dtype=mx.uint32)],
        template=[("T", gate.dtype)],
        grid=(grid_x, 1, 1),      # Total threads >= n; bounds guarded inside kernel
        threadgroup=(tg, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[gate.dtype],
    )[0]
```

### Pattern C: `@mx.custom_function` + `.vjp` Wrapper (Live-Verified MLX v0.32.4 Signature)
If a custom Metal kernel must participate in `mx.grad` / `mx.value_and_grad`, wrap it with `@mx.custom_function`. It MUST be a **pure function** (captured arrays receive no gradients).

> **CRITICAL LIVE-VERIFIED MLX v0.32.4 GOTCHA**:
> - For **single-input / single-output** functions, `.vjp(primals, cotangent, output)` receives **raw `mx.array`s** (NOT 1-tuples!) and MUST return a **single `mx.array`**.
> - For **multi-input** functions, `primals` is a **tuple** of `mx.array`s and `.vjp` MUST return a **tuple** of gradients matching `primals`.

```python
import mlx.core as mx

# 1. Single-input / single-output: primals, cotangent, output are RAW mx.array!
@mx.custom_function
def custom_silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)

@custom_silu.vjp
def custom_silu_vjp(x: mx.array, cotangent: mx.array, output: mx.array) -> mx.array:
    s = mx.sigmoid(x)
    return cotangent * (s + output * (1.0 - s))  # Returns raw mx.array

# 2. Multi-input: primals is a TUPLE and return value is a TUPLE!
@mx.custom_function
def custom_swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return fused_swiglu(gate, up)

@custom_swiglu.vjp
def custom_swiglu_vjp(primals, cotangent, output):
    gate, up = primals
    s = mx.sigmoid(gate)
    silu_g = gate * s
    d_gate = cotangent * up * (s + silu_g * (1.0 - s))
    d_up = cotangent * silu_g
    return (d_gate, d_up)  # Returns tuple matching primals
```
