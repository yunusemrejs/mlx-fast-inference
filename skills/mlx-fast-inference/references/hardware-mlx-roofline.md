# Apple Silicon Hardware, UMA & MLX Performance Gap Playbook

Most sub-optimal MLX inference runs lose 30–70% of achievable throughput to **host synchronization bubbles, `mx.compile` retraces, hidden contiguous copies, O($N^2$) KV-cache reallocations, dtype promotion blowups, or macOS swap thrashing** — not to missing custom Metal kernels. Close every hardware–MLX gap here (Phase 2 & Tier 1/3) before authoring MSL.

---

## 1. Apple Silicon UMA Memory Bandwidth Table (M1–M5 Families)

Single-token autoregressive decode is bounded by peak Unified Memory Architecture (UMA) bandwidth. Use these Apple-specified memory bandwidths (auto-detected by `python3 -I scripts/mlx_env_probe.py`):

| Silicon Family | Base | Pro | Max | Ultra |
|---|---|---|---|---|
| **M1** | 68.25 GB/s | 200 GB/s | 400 GB/s | 800 GB/s |
| **M2** | 100 GB/s | 200 GB/s | 400 GB/s | 800 GB/s |
| **M3** | 100 GB/s | 150 GB/s | 300 GB/s (30c) / 400 GB/s (40c) | 819 GB/s |
| **M4** | 120 GB/s | 273 GB/s | 410 GB/s (32c) / 546 GB/s (40c) | — |
| **M5** | 153 GB/s | 307 GB/s | 460 GB/s (32c) / 614 GB/s (40c) | — |

> Real-world sustainable MLX decode bandwidth typically tops out at **~75–88%** of theoretical peak due to DRAM refresh, cache coherence, and dispatch overhead.

### M5 Neural Accelerators (NAX) Gating
- On Apple M5 GPUs, MLX implicitly dispatches **Neural Accelerators (NAX)** inside `mx.matmul`, `mx.addmm`, `mx.quantized_matmul`, and `mx.fast.scaled_dot_product_attention` — no custom flag is required.
- NAX hardware dispatch is gated on **BOTH** conditions simultaneously (verified via `mlx_env_probe.py`):
  1. `macOS >= 26.2`
  2. GPU architecture generation `>= 17` (`>= 18` if `mx.device_info()["architecture"]` ends with `'p'`).
- **Implication**: On M5 systems with NAX active, NEVER replace `mx.quantized_matmul` or `mx.fast.scaled_dot_product_attention` with hand-written scalar Metal kernels unless interleaved A/B benchmarks prove a win; custom MSL can inadvertently bypass NAX acceleration.

---

## 2. Graph & Dispatch Gaps (Lazy Evaluation & `mx.compile`)

### A. Eliminate In-Loop CPU–GPU Sync Bubbles
MLX builds a lazy computation graph and only dispatches Metal command buffers when evaluated. Calling `mx.eval(...)`, `.item()`, `.tolist()`, or `np.array(...)` inside per-layer or naive per-token loops drains the GPU command queue and leaves the GPU idle while Python executes.

**Production Fix — Double-Buffered Token Pipeline with `mx.async_eval`**:
Overlap Metal graph execution for token $t+1$ with CPU token extraction/detokenization for token $t$:

```python
import mlx.core as mx

def generate_tokens(model, prompt_tokens: mx.array, cache, max_tokens: int):
    # 1. Prefill once (chunked if prompt is long)
    logits = model(prompt_tokens[None, :], cache=cache)
    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.async_eval(next_tok)  # Kick off GPU work asynchronously

    for _ in range(max_tokens):
        # 2. Enqueue token t+1 graph BEFORE reading token t on CPU
        curr_tok = next_tok
        logits = model(curr_tok[:, None], cache=cache)
        next_tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.async_eval(next_tok)

        # 3. Only now materialize curr_tok while GPU is already computing next_tok
        token_id = curr_tok.item()
        yield token_id
```

> **Never synchronize inside transformer layers** (no `mx.eval` per block, no `.item()` for debug logging in hot loops).

### B. `mx.compile` Retrace & State Hygiene
`mx.compile` fuses elementwise/broadcast sequences into single Metal kernels, cutting memory round-trips — but silent retracing destroys performance:

1. **Retrace Triggers**: `mx.compile` retraces whenever **shape, rank (`ndim`), `dtype`, or input arity** changes. Growing a dynamic KV cache shape on every token forces a full retrace every step! Pair `mx.compile` with a static slice-update KV cache (Section 3B).
2. **Mutable State Capture**: Any array captured from outer scope is **frozen as a compile-time constant**. Always declare mutable model state, KV caches, and RNG state explicitly:
   ```python
   state = [model.state, cache_state, mx.random.state]

   @mx.compile(inputs=state, outputs=state)
   def decode_step(token_id: mx.array) -> mx.array:
       return sample_step(model, token_id, cache)
   ```
3. **Compile the Outermost Function**: Transforming (`mx.grad`, `mx.vmap`) a compiled function does **not** compile the transform itself; wrap the outermost step instead.
4. **`shapeless=True` Traps**: `mx.compile(..., shapeless=True)` avoids shape retraces, but **silently bakes shape-dependent Python branches and dynamic `reshape` arithmetic** computed during the first trace:
   - **Bad**: `x.reshape(x.shape[0] * x.shape[1], -1)` (bakes initial `x.shape[0] * x.shape[1]`!)
   - **Good**: `x.flatten(0, 1)` (shape-polymorphic op).
5. **Debugging Compile Discrepancies**: Isolate suspected compilation bugs immediately with `mx.disable_compile()` or environment variable `MLX_DISABLE_COMPILE=1` before running `mlx_quality_gate.py`.

---

## 3. Hidden Memory Copies, Layout & Dtype Traps

### A. `ensure_row_contiguous=True` Silent Copy Penalty
`mx.fast.metal_kernel(..., ensure_row_contiguous=True)` (the default) silently allocates and copies any non-contiguous or transposed input before launching the kernel. On Q/K/V head transposes or sliced buffers, that hidden copy can cost more bandwidth than the entire fused op saves. Either keep inputs contiguous upstream or set `ensure_row_contiguous=False` and index via `elem_to_loc(...)` (see [metal-kernels-and-msl.md](metal-kernels-and-msl.md)).

### B. Per-Token `mx.concatenate` KV Reallocation vs Static Slice-Update KV Cache
Appending keys/values via `k_cache = mx.concatenate([k_cache, k_new], axis=2)` copies the entire KV history on every single decode token — **$O(N^2)$ memory traffic** and allocator churn!

**Production Pattern — Chunked Pre-Allocated `StaticKVCache`** ($O(1)$ per decode step, stable shape for `mx.compile`):

```python
import mlx.core as mx

class StaticKVCache:
    def __init__(self, step: int = 256):
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self.step: int = step

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        # keys, values shape: [B, N_kv, T_new, D]
        prev = self.offset
        t_new = keys.shape[2]
        if self.keys is None or (prev + t_new) > self.keys.shape[2]:
            b, n_kv, _, d = keys.shape
            n_steps = (self.step + t_new - 1) // self.step
            alloc_t = n_steps * self.step
            new_k = mx.zeros((b, n_kv, alloc_t, d), dtype=keys.dtype)
            new_v = mx.zeros((b, n_kv, alloc_t, d), dtype=values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += t_new
        self.keys[..., prev:self.offset, :] = keys
        self.values[..., prev:self.offset, :] = values
        return self.keys[..., :self.offset, :], self.values[..., :self.offset, :]
```

> For **Sliding Window** layers, maintain a fixed ring buffer of length `sliding_window` so KV memory never grows beyond the window. For **Hybrid SSM** layers, use a fixed-size `ArraysCache` alongside `StaticKVCache`.

### C. Weak Scalar Dtype Promotion & Core MLX Semantics
- **Weak Scalar Promotion Trap**:
  - `x_bf16 * 2.0` -> stays **`bfloat16`** (Python float uses weak promotion).
  - `x_bf16 * mx.array(2.0)` -> promotes to **`float32`** (default scalar array dtype is `float32`), causing a silent **2× memory and bandwidth regression** across downstream ops! Always use Python scalars or explicitly cast `mx.array(2.0, dtype=x.dtype)`.
- **`float64` Is CPU-Only on Metal**: Apple Silicon Metal GPUs do not natively execute `mx.float64`; requesting `float64` forces CPU stream execution or raises unsupported GPU errors. Use `mx.float32` for high-precision GPU accumulation.
- **No `.to(device)`**: MLX uses unified memory without host/device transfers; select compute stream per op with `stream=mx.gpu` or `stream=mx.cpu`.
- **Channels-Last Convolutions**: MLX convolutions expect `NLC`, `NHWC`, or `NDHWC` (not PyTorch `NCHW`).
- **Slices Are Copies, Duplicate Writes Need `.at[...]`**: Slicing creates a copy (not an in-place view). Duplicate indexed writes (`x[idx] += v`) are nondeterministic on GPU — use `x = x.at[idx].add(v)`.
- **Indexing & Factory Nuances**: Boolean mask *selection* (`x[x > 0]`) is unsupported (boolean *assignment* works); there is no `mx.full_like` (use `mx.full(x.shape, val, dtype=x.dtype)`).

---

## 4. Unified Memory (UMA) & Wired Limit Strategy (Critical on 16 GB Macs)

### A. The Default 1.5× Swap Hazard
By default, MLX sets its GPU memory limit to **1.5× `max_recommended_working_set_size`**. On a 16 GiB Mac (for example, M1 Pro where `memory_size = 16 GiB` and `max_recommended_working_set_size ≈ 11.84 GiB`), 1.5× equals ~17.76 GiB — **exceeding physical RAM**. When a model + KV cache crosses physical working set limits, macOS silently pages Metal allocations to SSD, collapsing decode speed from ~40 tok/s to < 1 tok/s or freezing the machine.

### B. `mx.set_wired_limit` & Top-Level Memory Telemetry (MLX v0.31+)
Always use **top-level `mx.*` memory APIs** — never legacy `mx.metal.*` memory helpers (deprecated in MLX v0.31+; they emit silent C++ stderr notices invisible to Python `warnings.catch_warnings()`):

```python
import mlx.core as mx

info = mx.device_info()
max_ws = int(info["max_recommended_working_set_size"])
total_ram = int(info["memory_size"])

# macOS >= 15.0: wire GPU memory strictly below both max_recommended_working_set_size and total_ram
safe_wired_limit = min(int(max_ws * 0.90), total_ram - 2 * 1024**3)
old_limit = mx.set_wired_limit(safe_wired_limit)

mx.reset_peak_memory()
# ... run inference ...
active_b = mx.get_active_memory()   # Live arrays ONLY (excludes allocator cache!)
cache_b = mx.get_cache_memory()     # Reusable MLX buffer pool
peak_b = mx.get_peak_memory()       # Peak active bytes since reset
```

- **Key distinction**: `mx.get_active_memory()` excludes `mx.get_cache_memory()`. Total Metal footprint is `active + cache`.
- **Cache clearing discipline**: Call `mx.clear_cache()` ONLY at phase boundaries (e.g., unloading a model, between huge prefill batches, or before benchmarking); NEVER call `mx.clear_cache()` inside a decode loop (forces Metal buffer reallocation every token).
- **16 GB Mac Working-Set Budget Rule**:
  $$\text{Resident Weights} + \text{Max Static KV Cache} + \text{Chunked Prefill Scratch} \le 0.90 \times \text{max\_recommended\_working\_set\_size}$$
  If a model's total resident size exceeds this envelope, shorten context length, use chunked prefill, or ask the user before considering opt-in lower-bit quantization.

---

## 5. Prefill vs Decode Saturation & Lossless Algorithmic Levers

### A. Prefill (Compute-Bound)
- **Chunked Prefill**: Split long prompts ($> 2048$ tokens) into 512–2048 token chunks evaluated sequentially into `StaticKVCache`. Keeps peak attention/MLP activation scratch bounded on 16 GB UMA while keeping GEMMs compute-saturated.
- **Built-In Fused SDPA (`mx.fast.scaled_dot_product_attention`)**:
  ```python
  out = mx.fast.scaled_dot_product_attention(
      q, k, v,
      scale=head_dim ** -0.5,
      mask="causal",      # Lower-right aligned! Native KV-cache friendly
      sinks=None,         # Optional attention sink logits (MLX v0.31+)
      force_fused=False,
  )
  ```
  - Shapes: `q: [B, N_q, T_q, D]`, `k, v: [B, N_kv, T_kv, D]`.
  - **Do NOT pre-tile K/V** for GQA or MQA (`mx.repeat` destroys KV bandwidth savings — SDPA handles GQA head mapping natively).
  - `mask="causal"` uses **lower-right alignment**, matching decode and chunked prefill against a longer `T_kv` cache automatically.
  - Softmax always accumulates in internal `float32`.

### B. Decode (Memory-Bandwidth-Bound) & Breaking the Single-Token Ceiling
Once Bandwidth Utilization reaches **70–85%** using Tier 1/Tier 2 lossless fusion, single-token decode hits the physical DRAM ceiling. Only **lossless algorithmic methods (Tier 3)** can exceed $\text{Bandwidth} / \text{Model Bytes}$ with $\Delta\text{PPL} = 0$:

1. **Speculative Decoding / Multi-Token Prediction (MTP)**: A fast draft model (or native MTP heads) proposes $K$ tokens; the target model verifies all $K+1$ positions in a single batched forward pass (shifting decode toward higher arithmetic intensity). Exact rejection sampling mathematically guarantees the **exact target distribution** ($\Delta\text{PPL} = 0$).
2. **Prompt Prefix Caching**: Save and reuse the evaluated `StaticKVCache` (and `ArraysCache` for hybrid SSM models) for shared system prompts or multi-turn prefixes, eliminating repeated prefill work.
   - *`mlx-lm` ecosystem note*: `batch_generate` expects lists of token IDs (not raw strings); avoid yanked `mlx-lm==0.31.0` which raised `ZeroDivisionError` on `batch_generate(..., max_tokens=1)`.

---

## 6. Static Audit (`mlx_audit.py`) -> Runtime Verification Map

Run `python3 -I scripts/mlx_audit.py <path> [--strict]` to flag candidate static hazards, then confirm each hit experimentally:

| `mlx_audit.py` Rule ID | Severity | Candidate Hazard | Runtime Verification & Fix |
|---|---|---|---|
| `SYNC_IN_LOOP` | `high` | `mx.eval`/`.item()`/`.tolist()`/`np.array()` in loop | Profile CPU gap in `.gputrace`; refactor to `mx.async_eval` pipeline |
| `KV_CONCAT_REALLOC` | `high` | `mx.concatenate` in decode/cache update | Measure latency vs context length; switch to `StaticKVCache` |
| `DEPRECATED_METAL_MEMORY_API` | `high` | Legacy `mx.metal.*` memory/device helper | Replace with top-level `mx.*` memory/device calls |
| `CUDA_GRID_SEMANTICS_RISK` | `high` | `metal_kernel` `grid=` uses `//` or `ceil(` | Check `grid` = total threads (`dispatchThreads`), not blocks |
| `BENCHMARK_MISSING_SYNC` | `high` | Timing `perf_counter()` without `mx.synchronize()` | Add `mx.eval(out); mx.synchronize()` at start & end of timer |
| `METAL_KERNEL_IN_FUNCTION` | `medium` | `mx.fast.metal_kernel` built inside `def` | Hoist kernel construction to module scope (compile once) |
| `METAL_KERNEL_CONTIGUOUS_DEFAULT` | `medium` | `metal_kernel` omits `ensure_row_contiguous` | Check input strides; pass `False` + `elem_to_loc` if strided |
| `COMPILE_SHAPELESS_RESHAPE` | `medium` | `mx.compile(shapeless=True)` + `.reshape(` | Replace dynamic `.reshape(` with `.flatten(0, 1)` or static shapes |
| `FLOAT64_ON_GPU` | `medium` | `mx.float64` on Apple Silicon GPU | Replace with `mx.float32` for Metal execution |
| `DUMMY_SYNC_ANTIPATTERN` | `medium` | `mx.eval(mx.array(...))` fake barrier | Replace with explicit `mx.eval(target)` + `mx.synchronize()` |
| `SCALAR_ARRAY_PROMOTION` | `low` | `mx.array(float_lit)` in FP16/BF16 math | Use Python scalar (`2.0`) or explicit `dtype=x.dtype` |
