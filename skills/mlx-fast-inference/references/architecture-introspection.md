# Architecture Introspection & Roofline Modeling

Every LLM architecture stresses Apple Silicon's Unified Memory Architecture (UMA) differently. A 30B sparse MoE (3B active), a DeepSeek-style MLA model, a Gemma-3 sliding-window softcapped model, and a dense Llama-3 GQA model have radically different decode ceilings and optimization levers. **Never optimize blind** — always inspect `config.json`, model class definitions, and quantization metadata first.

---

## 1. Phase 1 Commands

Always invoke the bundled inspection scripts in isolated mode (`python3 -I`):

```bash
# 1. Probe Apple Silicon chip, UMA size, recommended working set, MLX version, NAX & quant support
python3 -I scripts/mlx_env_probe.py

# 2. Inspect a local Hugging Face / MLX config.json or model directory
python3 -I scripts/mlx_arch_inspector.py --config /path/to/config.json --context-len 4096 --batch-size 1
python3 -I scripts/mlx_arch_inspector.py --model-dir /path/to/model --baseline-tok-s 42.0

# 3. Override quantization or hardware bandwidth for what-if modeling
python3 -I scripts/mlx_arch_inspector.py --config config.json --bits 4 --group-size 64 --quant-mode affine --bandwidth-gbps 200

# 4. Run against built-in reference presets (llama3-8b, qwen3-30b-moe, deepseek-v3-mla, gemma3-27b)
python3 -I scripts/mlx_arch_inspector.py --demo-arch qwen3-30b-moe --context-len 8192
```

---

## 2. Complete `config.json` & MLX Model-Class Inspection Checklist

Inspect every dimension below from `config.json` and the model's `mlx_lm` / custom `nn.Module` forward pass:

### A. Backbone Topology: Dense vs Sparse MoE
- **Config keys**: `model_type`, `architectures`, `num_hidden_layers`, `hidden_size`, `intermediate_size`, `num_local_experts` / `num_experts` / `n_routed_experts`, `num_experts_per_tok` (top-$k$), `n_shared_experts`, `moe_intermediate_size`, `first_k_dense_replace`, `decoder_sparse_step`.
- **Why it matters**:
  - **Resident RAM** scales with **total parameters** (all experts must fit in UMA without macOS swap).
  - **Decode token bandwidth** scales with **active parameters** (`num_experts_per_tok` routed experts + shared experts + attention + router gate).
  - Sparse MoE adds router top-$k$ gating overhead and scattered expert weight loads; check whether the model uses `mx.gather_qmm` / `mx.gather_mm` instead of looping over experts in Python.

### B. Attention & Sequence Mixing
- **Config keys**: `num_attention_heads` ($N_q$), `num_key_value_heads` ($N_{\text{kv}}$), `head_dim`, `kv_lora_rank`, `q_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`, `sliding_window`, `sliding_window_pattern`, `layer_types`, `ssm_state_size`, `mamba_*`.
- **Classification**:
  - **MHA**: $N_{\text{kv}} = N_q$ (heavy KV cache bandwidth at long context).
  - **GQA**: $1 < N_{\text{kv}} < N_q$ (do NOT pre-tile K/V before `mx.fast.scaled_dot_product_attention`).
  - **MQA**: $N_{\text{kv}} = 1$ (minimal KV read, high decode arithmetic intensity in attention).
  - **MLA (Multi-Head Latent Attention)**: Stores compressed latent vectors of width `kv_lora_rank + qk_rope_head_dim` instead of full K/V heads; check whether K/V up-projection matrices are absorbed into Q/O projections during decode to avoid materializing full heads.
  - **Sliding Window / Local-Global Hybrid**: Sliding layers cap effective KV reads at $\min(L, W_{\text{sliding}})$; global layers read full $L$. Verify the KV cache uses rotating ring buffers for sliding layers rather than unbounded growth.
  - **Hybrid SSM-Attention (Mamba / Gated DeltaNet / Jamba)**: SSM layers carry fixed-size recurrent state (constant memory with context length) and benefit from `mx.fast.gated_delta_update` (available in MLX v0.32.4+) and `ArraysCache` mixed with `KVCache`.

### C. Positional Encoding
- **Config keys**: `rope_theta`, `rope_scaling` (`type` / `rope_type`: `linear`, `dynamic`, `yarn`, `llama3`, `longrope`), `partial_rotary_factor`, `max_position_embeddings`.
- **MLX contract (`mx.fast.rope`)**:
  ```python
  mx.fast.rope(a, dims, *, traditional, base, scale, offset, freqs=None, stream=None)
  ```
  - Expects `(B, *, T, D)`.
  - **Exactly one** of `base` or `freqs` must be `None` (passing both raises an error). Use `freqs` for non-uniform YaRN / Llama-3 frequency tables.
  - `offset` accepts either an `int` or a per-batch `mx.array` vector (crucial for batched decode with staggered prompt lengths).

### D. MLP, Gating & Normalization
- **Config keys**: `hidden_act` (`silu`, `gelu`, `gelu_pytorch_tanh`), `rms_norm_eps` / `layer_norm_eps`, `qk_norm` / `use_qk_norm`, `query_pre_attn_scalar`.
- **Patterns to detect**:
  - **SwiGLU** (`silu(gate_proj(x)) * up_proj(x)`) and **GeGLU** (`gelu(gate_proj(x)) * up_proj(x)`): Standard MLX emits separate elementwise kernels; prime candidates for `mx.compile` or fused Metal kernel when profiling confirms memory-bound elementwise overhead.
  - **Pre-Norm vs Pre+Post Norm** (Gemma-2/3): Doubles RMSNorm kernel launches per layer; Residual-Add + RMSNorm fusion halves intermediate residual writes.
  - **QK-Norm** (Qwen3, Gemma-3): Applies RMSNorm to Q and K per head immediately before RoPE; check for redundant reshape/transpose copies between norm and `mx.fast.rope`.

### E. Output Head, Softcapping & Vocabulary
- **Config keys**: `vocab_size`, `tie_word_embeddings`, `attn_logit_softcapping`, `final_logit_softcapping`.
- **Why it matters**:
  - Models with large vocabularies (`vocab_size >= 128_000` to `256_000`) spend a substantial fraction of decode memory traffic in `lm_head` (`hidden_size x vocab_size`), especially when `lm_head` is kept in FP16/BF16 or higher bits.
  - If `tie_word_embeddings: true`, `embed_tokens` and `lm_head` share weights in RAM (do not double-count resident bytes, though decode still streams the `lm_head` weight matrix).
  - Softcapping (`cap * tanh(logits / cap)`) on full-vocabulary logits or attention scores creates extra full-tensor passes unless fused.

### F. Quantization Configuration (Verified on MLX v0.32.4)
- **Config keys**: `quantization` / `quantization_config` (`bits`, `group_size`, `mode`).
- **MLX `mx.quantize` / `mx.quantized_matmul` modes and return arities**:

| Mode | Default `group_size` | Supported `bits` | `mx.quantize` Return Arity | Scale / Bias Metadata | `mx.dequantize` Default Dtype |
|---|---|---|---|---|---|
| `affine` | `64` | `2, 3, 4, 5, 6, 8` | **3-tuple**: `(w_q, scales, biases)` | FP16/BF16 scale (2 B) + bias (2 B) per group | `float32` |
| `mxfp4` | `32` | `4` | **2-tuple**: `(w_q, scales)` | 1-byte E8M0 scale per 32 weights (no bias) | `bfloat16` |
| `mxfp8` | `32` | `8` | **2-tuple**: `(w_q, scales)` | 1-byte E8M0 scale per 32 weights (no bias) | `bfloat16` |
| `nvfp4` | `16` | `4` | **2-tuple**: `(w_q, scales)` | 1-byte FP8 scale per 16 weights + tensor `global_scale` | `bfloat16` |

> **Pitfall**: Unpacking `mx.quantize(w, mode="mxfp4")` as a 3-tuple fails; `mxfp4`, `mxfp8`, and `nvfp4` omit `biases`. Sensitive weights (`embed_tokens`, `lm_head`, norms, router gates) are often unquantized or 8-bit even inside a 4-bit checkpoint — inspect layer predicates before computing active bytes.

---

## 3. Exact Roofline Mathematics & Byte Accounting

### A. Effective Bytes per Parameter
For an unquantized tensor in FP16/BF16, $b_{\text{eff}} = 2.0\text{ B/param}$ (FP32: $4.0\text{ B/param}$).
For a quantized weight tensor with bit-width $b$ and group size $g$:

- **`affine` (FP16/BF16 scales & biases)**:
  $$b_{\text{eff}} = \frac{b}{8} + \frac{2 + 2}{g}$$
  *Example (`bits=4, group_size=64`)*: $0.5 + 4/64 = 0.5625\text{ B/param}$ ($4.50$ effective bits/param).
  *Example (`bits=4, group_size=128`)*: $0.5 + 4/128 = 0.53125\text{ B/param}$ ($4.25$ effective bits/param).
- **`mxfp4` / `mxfp8` (`group_size=32`, 1-byte scale, no bias)**:
  $$b_{\text{eff}} = \frac{b}{8} + \frac{1}{32}$$
  *Example (`mxfp4`)*: $0.5 + 0.03125 = 0.53125\text{ B/param}$ ($4.25$ effective bits/param).
- **`nvfp4` (`group_size=16`, 1-byte scale, no bias)**:
  $$b_{\text{eff}} = \frac{4}{8} + \frac{1}{16} = 0.5625\text{ B/param}$$

### B. Active Weight Bytes Read per Decode Step ($B = 1$)
Every single autoregressive decode step reads all active linear projection weights + `lm_head` + norm weights once from unified memory:

$$\text{Active Weight Bytes} = P_{\text{active,quant}} \cdot b_{\text{eff}} + P_{\text{active,fp}} \cdot b_{\text{fp}}$$

- **Dense models**: $P_{\text{active}} \approx P_{\text{total}} - P_{\text{embed}}$ (the embedding lookup reads only 1 row of `hidden_size` elements, whereas `lm_head` reads the full `hidden_size x vocab_size` matrix).
- **Sparse MoE models**: Per MoE layer, only $k = \text{num\_experts\_per\_tok}$ routed experts + `n_shared_experts` + router gate + attention projections are read per token (for $B=1$; at larger batch sizes $B > 1$, the expected number of distinct active experts grows toward $E \cdot (1 - (1 - k/E)^B)$).

### C. KV-Cache Read Bytes per Decode Step
At batch size $B$, context length $L$, and KV element size $b_{\text{kv}}$ (`fp16`/`bf16` = 2 B, `fp8`/`q8` = 1 B + scale overhead, `q4` = 0.5 B + scale overhead):

- **Standard MHA / GQA / MQA** (across $N_{\text{global}}$ full-attention layers and $N_{\text{sw}}$ sliding-window layers of window $W$):
  $$\text{KV Read Bytes} = B \cdot 2 \cdot N_{\text{kv}} \cdot d_{\text{head}} \cdot b_{\text{kv}} \cdot \left(N_{\text{global}} \cdot L + N_{\text{sw}} \cdot \min(L, W)\right)$$
- **MLA (Compressed Latent KV Cache)**:
  $$\text{KV Read Bytes} = B \cdot N_{\text{layers}} \cdot \left(d_{\text{kv\_lora}} + d_{\text{qk\_rope}}\right) \cdot L \cdot b_{\text{kv}}$$
  *(MLA reads a single compressed latent + decoupled RoPE key per token rather than separate K and V head tensors.)*

### D. Theoretical Decode Ceiling & Bandwidth Utilization %
Single-token decode ($B=1$) has an arithmetic intensity of only ~2–4 FLOPs/byte, well below Apple Silicon's GPU compute ridge point (~30–80 FLOPs/byte). Decode is therefore **strictly memory-bandwidth bound**:

$$\text{tok/s}_{\text{ceiling}} = \frac{\text{Peak Memory Bandwidth (B/s)}}{\text{Active Weight Bytes} + \text{KV Read Bytes}}$$

$$\text{Bandwidth Utilization \%} = \frac{\text{Measured tok/s}}{\text{tok/s}_{\text{ceiling}}} \times 100\%$$

#### Worked Roofline Examples ($L = 4096$, $B = 1$, FP16 KV Cache)

| Model | Active Weights (Q4 affine `gs=64` + FP16 head/norms) | KV Read @ 4K ctx | Total Bytes / Token | M1 Pro (200 GB/s) Ceiling | M4 Max 40c (546 GB/s) Ceiling |
|---|---|---|---|---|---|
| **Llama-3 8B (GQA 32q/8kv)** | ~4.60 GB | ~0.54 GB | ~5.14 GB | **~38.9 tok/s** | **~106.2 tok/s** |
| **Qwen3 30B-A3B MoE (3B active)** | ~1.95 GB | ~0.39 GB | ~2.34 GB | **~85.5 tok/s** | **~233.3 tok/s** |
| **DeepSeek-V3 MLA (37B active, Q4)** | ~21.2 GB | ~0.14 GB | ~21.34 GB | *(exceeds 16 GB RAM)* | **~25.6 tok/s** |

> **Diagnostic Interpretation of Bandwidth Utilization %**:
> - **`< 45%`**: Severe MLX software bottleneck (sync stalls, `mx.concatenate` KV reallocation, compile retraces, hidden contiguous copies, or macOS swap). Stay in **Phase 2** — custom Metal kernels will not fix host stalls.
> - **`45% – 70%`**: Core matmuls are running well, but elementwise ops, unaligned KV reads, or MoE dispatch overhead waste bandwidth. Apply **Phase 3 Tier 1 & Tier 2** fusion.
> - **`70% – 85%+`**: Approaching Apple Silicon's sustainable DRAM efficiency wall (real-world peak is typically ~80–88% of spec). Only **Phase 3 Tier 3** lossless algorithmic methods (Speculative Decoding / MTP, Prefix Caching) can push past the single-token ceiling without changing model quality.

### E. Prefill (Compute-Bound) vs Decode (Memory-Bound) Split
Prefill processes $T_p$ prompt tokens simultaneously, amortizing weight reads across all $T_p$ tokens:

$$\text{FLOPs}_{\text{prefill}} \approx 2 \cdot P_{\text{active}} \cdot T_p + 4 \cdot N_{\text{layers}} \cdot N_q \cdot d_{\text{head}} \cdot T_p^2$$

$$\text{AI}_{\text{prefill}} = \frac{\text{FLOPs}_{\text{prefill}}}{\text{Active Weight Bytes} + \text{Activation \& KV Write Bytes}}$$

- For typical prompts ($T_p \ge 128$), $\text{AI}_{\text{prefill}}$ crosses the GPU ridge point and becomes **compute-bound** (dominated by GEMM throughput, M5 NAX acceleration, and fused Flash/SDPA attention).
- At very long prompts ($T_p \ge 16\text{K}$), the quadratic $O(T_p^2)$ attention term and activation memory dominate — use **chunked prefill** (512–2048 token chunks) to cap peak UMA usage.

---

## 4. Architecture Component -> Hardware Bottleneck -> Lossless Optimization Matrix

| Architecture Component | Hardware Bottleneck | Lossless MLX / MSL Optimization ($\Delta\text{PPL} = 0$) | Escalation Tier |
|---|---|---|---|
| **Dense GQA / MQA Attention** | Redundant K/V head expansion copies; O($N^2$) KV cache growth | `mx.fast.scaled_dot_product_attention(..., mask="causal")` without pre-tiling K/V + pre-allocated `StaticKVCache` | Tier 1 |
| **DeepSeek-Style MLA** | Materializing full K/V heads during decode wastes bandwidth & RAM | Cache compressed latent (`kv_lora_rank + qk_rope_head_dim`) and absorb K/V up-projections into Q/O matmuls for decode | Tier 1 |
| **Sparse MoE (Top-K)** | Python per-expert loops cause launch overhead & poor GPU occupancy | Vectorized `mx.gather_qmm` / `mx.gather_mm`; fuse Top-K softmax gate + index sort if profiling proves dispatch overhead | Tier 1 -> Tier 2 |
| **Sliding Window / Hybrid SSM** | Allocating full-context KV cache for local or recurrent layers | Rotating ring KV cache (`size = sliding_window`); `ArraysCache` + `mx.fast.gated_delta_update` for recurrent/SSM layers | Tier 1 |
| **RoPE / YaRN / NTK** | Unfused sin/cos broadcasts + concat + multiply passes | `mx.fast.rope` with precomputed `freqs` (YaRN/Llama3) and per-batch `offset` array; fuse QK-Norm+RoPE only if profiled | Tier 1 -> Tier 2 |
| **SwiGLU / GeGLU MLP** | 3–4 elementwise DRAM passes on large `intermediate_size` activations | `mx.compile` over MLP block; escalate to FP32-accumulated fused SwiGLU/GeGLU `mx.fast.metal_kernel` if bandwidth-bound | Tier 1 -> Tier 2 |
| **Pre/Post RMSNorm & QK-Norm** | Extra full-activation residual read/write per norm (2× in Gemma-2/3) | `mx.fast.rms_norm`; escalate to Fused Residual-Add + RMSNorm Metal kernel with FP32 `simd_sum` reduction | Tier 1 -> Tier 2 |
| **Logit / Attn Softcapping** | Extra full-vocab `tanh(x / cap) * cap` DRAM pass | Fuse into `mx.compile` epilogue or custom Metal epilogue with FP32 math | Tier 1 -> Tier 2 |
| **Large Vocab / Untied `lm_head`** | Streaming FP16 `[hidden, 128k–256k]` matrix dominates small-model decode | Keep exact weights; use `mx.async_eval` pipeline + Speculative Decoding / MTP to amortize `lm_head` across $K$ tokens | Tier 1 -> Tier 3 |
| **4-bit / 8-bit Quantized Projections** | Separate dequantize + matmul doubles weight memory traffic | Native `mx.quantized_matmul` (leverages fused Metal & M5 NAX); custom `float4`/`half4` fused dequant-MatVec only if format unsupported | Tier 1 -> Tier 2 |
| **Single-Token Decode Ceiling** | Bandwidth utilization already `>= 75%`; DRAM physically saturated | Exact rejection-sampling **Speculative Decoding / MTP** and **Prompt Prefix Caching** (strictly lossless) | Tier 3 |

---

## 5. Interpreting `mlx_arch_inspector.py` Output

The inspector outputs structured JSON with top-level keys:
- `schema_version`: Output schema version identifier.
- `architecture`: Detected family, Dense vs MoE counts, attention type, RoPE scaling, MLP activation, norm layout, softcapping, and quantization tuple mode.
- `parameters`: Exact parameter breakdown across embeddings, attention/MLA projections, active vs total MLP/MoE experts, norms, and `lm_head`.
- `roofline`: Hardware bandwidth (auto-probed or overridden), weight & KV byte accounting (`total_model_storage_bytes`, `active_weight_bytes_per_decode_step`, `kv_bytes_per_token`, `kv_read_bytes_per_step`), `ceiling_decode_tok_s`, `prefill_total_flops`, `prefill_tflops`, decode vs prefill arithmetic intensity, and `bandwidth_utilization_pct` (when `--baseline-tok-s` is provided).
- `opportunity_matrix`: Prioritized, architecture-specific optimization actions tagged with `priority`, `phase`, `component`, `bottleneck`, `optimization`, and `expected_delta_ppl`.

Use the `opportunity_matrix` directly to plan Phase 2 and Phase 3 rather than applying generic checklists.
