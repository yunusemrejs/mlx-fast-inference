#!/usr/bin/env python3
"""LLM architecture introspection and Apple Silicon roofline calculator.

Parses Hugging Face / MLX `config.json` files (or built-in reference presets),
classifies architecture components (Dense vs MoE, MHA/GQA/MQA/MLA, Sliding Window,
Hybrid SSM-Attention, RoPE/YaRN, SwiGLU/GeGLU, QK-Norm, Logit Softcap, Quantization),
computes rigorous active-parameter, KV-cache, and memory-bandwidth decode roofline
ceilings, and outputs an architecture-tailored lossless optimization opportunity matrix.

Run in isolated mode:
    python3 -I scripts/mlx_arch_inspector.py --config /path/to/config.json
    python3 -I scripts/mlx_arch_inspector.py --demo-arch llama3-8b

Author: Yunus Emre Kara
License: MIT
"""

from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
from typing import Any

MAX_SOURCE_BYTES = 2 * 1024 * 1024  # 2 MiB bounded read ceiling
GIB = 1024 * 1024 * 1024
MIB = 1024 * 1024

APPLE_SILICON_BANDWIDTH_GBS: dict[str, tuple[float, str]] = {
    "Apple M1": (68.25, "lookup_table"),
    "Apple M1 Pro": (200.0, "lookup_table"),
    "Apple M1 Max": (400.0, "lookup_table"),
    "Apple M1 Ultra": (800.0, "lookup_table"),
    "Apple M2": (100.0, "lookup_table"),
    "Apple M2 Pro": (200.0, "lookup_table"),
    "Apple M2 Max": (400.0, "lookup_table"),
    "Apple M2 Ultra": (800.0, "lookup_table"),
    "Apple M3": (100.0, "lookup_table"),
    "Apple M3 Pro": (150.0, "lookup_table"),
    "Apple M3 Max": (400.0, "lookup_table"),
    "Apple M3 Ultra": (819.0, "lookup_table"),
    "Apple M4": (120.0, "lookup_table"),
    "Apple M4 Pro": (273.0, "lookup_table"),
    "Apple M4 Max": (546.0, "lookup_table"),
    "Apple M5": (153.6, "lookup_table"),
    "Apple M5 Pro": (307.2, "estimated"),
    "Apple M5 Max": (614.4, "estimated"),
}

KV_DTYPE_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "q8": 1.0 + (4.0 / 64.0),  # 8-bit affine + fp16 scale/bias per 64 elements
    "q4": 0.5 + (4.0 / 64.0),  # 4-bit affine + fp16 scale/bias per 64 elements
}

DEMO_ARCHITECTURES: dict[str, dict[str, Any]] = {
    "llama3-8b": {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 14336,
        "vocab_size": 128256,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "max_position_embeddings": 8192,
        "tie_word_embeddings": False,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    },
    "qwen3-30b-moe": {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "hidden_size": 2048,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 6144,
        "moe_intermediate_size": 768,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "vocab_size": 151936,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "qk_norm": True,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": False,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    },
    "deepseek-v3-mla": {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "hidden_size": 7168,
        "num_hidden_layers": 61,
        "first_k_dense_replace": 3,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "n_shared_experts": 1,
        "vocab_size": 129280,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 4096,
        },
        "max_position_embeddings": 163840,
        "tie_word_embeddings": False,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    },
    "gemma3-27b": {
        "model_type": "gemma3_text",
        "architectures": ["Gemma3ForCausalLM"],
        "hidden_size": 5376,
        "num_hidden_layers": 62,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "head_dim": 128,
        "intermediate_size": 21504,
        "vocab_size": 262208,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "sliding_window": 1024,
        "sliding_window_pattern": 6,
        "qk_norm": True,
        "final_logit_softcapping": 30.0,
        "max_position_embeddings": 131072,
        "tie_word_embeddings": True,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    },
}


def _read_regular_file_bounded(path: Path, max_bytes: int = MAX_SOURCE_BYTES) -> str:
    """Safely open a regular file with O_NOFOLLOW and bounded read size."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing to follow symlinked file: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Path is not a regular file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(
                f"File exceeds bounded read limit ({st.st_size} > {max_bytes} bytes): {path}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"File grew past bounded read limit ({max_bytes} bytes): {path}")
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(fd)


def _load_config_from_model_dir(model_dir: Path) -> tuple[dict[str, Any], str]:
    """Load config.json from a non-symlink model directory using dir_fd + O_NOFOLLOW."""
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(str(model_dir), dir_flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing to follow symlinked model directory: {model_dir}") from exc
        raise
    try:
        file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open("config.json", file_flags, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"Refusing to follow symlinked config.json in {model_dir}") from exc
            raise FileNotFoundError(f"config.json not found in {model_dir}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"config.json is not a regular file in {model_dir}")
            if st.st_size > MAX_SOURCE_BYTES:
                raise ValueError(
                    f"config.json exceeds {MAX_SOURCE_BYTES} bytes in {model_dir}"
                )
            data = os.read(fd, MAX_SOURCE_BYTES + 1)
            if len(data) > MAX_SOURCE_BYTES:
                raise ValueError(f"config.json exceeds {MAX_SOURCE_BYTES} bytes in {model_dir}")
            return json.loads(data.decode("utf-8")), str(model_dir / "config.json")
        finally:
            os.close(fd)
    finally:
        os.close(dir_fd)


def _auto_probe_local_hardware() -> dict[str, Any]:
    """Auto-detect local Apple Silicon bandwidth and unified memory via sysctl."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return {
            "chip": None,
            "unified_memory_bytes": None,
            "bandwidth_gbps": 200.0,
            "bandwidth_source": "default_fallback",
        }

    def _sysctl(key: str) -> str | None:
        try:
            proc = subprocess.run(
                ["sysctl", "-n", key],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None
        except (OSError, subprocess.SubprocessError):
            return None

    chip = _sysctl("machdep.cpu.brand_string")
    mem_raw = _sysctl("hw.memsize")
    mem_bytes = int(mem_raw) if mem_raw and mem_raw.isdigit() else None

    gpu_cores: int | None = None
    try:
        sp = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=6.0,
            check=False,
        )
        if sp.returncode == 0 and sp.stdout.strip():
            payload = json.loads(sp.stdout)
            for item in payload.get("SPDisplaysDataType", []):
                if isinstance(item, dict) and item.get("sppci_cores"):
                    gpu_cores = int(str(item["sppci_cores"]).strip())
                    break
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        pass

    bw = 200.0
    source = "default_fallback"
    if chip:
        match = re.search(r"\b(Apple\s+M\d+(?:\s+(?:Pro|Max|Ultra))?)\b", chip, re.IGNORECASE)
        if match:
            normalized = " ".join(
                t.capitalize() if t.lower() in {"apple", "pro", "max", "ultra"} else t.upper()
                for t in match.group(1).split()
            )
            if normalized == "Apple M3 Max" and gpu_cores is not None and gpu_cores <= 30:
                bw, source = 300.0, "lookup_table"
            elif normalized == "Apple M4 Max" and gpu_cores is not None and gpu_cores <= 32:
                bw, source = 410.0, "lookup_table"
            elif normalized in APPLE_SILICON_BANDWIDTH_GBS:
                bw, source = APPLE_SILICON_BANDWIDTH_GBS[normalized]

    return {
        "chip": chip,
        "unified_memory_bytes": mem_bytes,
        "bandwidth_gbps": bw,
        "bandwidth_source": source,
    }


def _effective_weight_bytes_per_param(
    bits: int,
    group_size: int,
    quant_mode: str,
) -> float:
    """Compute exact bytes per parameter including per-group scale/bias metadata."""
    if quant_mode == "none" or bits >= 16:
        return bits / 8.0
    if quant_mode == "affine":
        # fp16/bf16 scale (2B) + fp16/bf16 bias (2B) per group_size weights
        return (bits / 8.0) + (4.0 / max(group_size, 1))
    if quant_mode == "mxfp4":
        # 4-bit weights + 1B E8M0 shared exponent per 32 elements (no bias)
        gs = group_size if group_size > 0 else 32
        return (4.0 / 8.0) + (1.0 / gs)
    if quant_mode == "mxfp8":
        # 8-bit weights + 1B E8M0 shared exponent per 32 elements (no bias)
        gs = group_size if group_size > 0 else 32
        return (8.0 / 8.0) + (1.0 / gs)
    if quant_mode == "nvfp4":
        # 4-bit weights + 1B E4M3 scale per 16 elements (+ negligible tensor-level fp32 scale)
        gs = group_size if group_size > 0 else 16
        return (4.0 / 8.0) + (1.0 / gs)
    return bits / 8.0


def _unwrap_text_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Unwrap multimodal configs where language model fields live in text_config."""
    if isinstance(raw_cfg.get("text_config"), dict):
        merged = dict(raw_cfg)
        text_cfg = raw_cfg["text_config"]
        for key, val in text_cfg.items():
            merged[key] = val
        # Preserve top-level quantization metadata if absent from text_config
        if "quantization" not in merged and "quantization" in raw_cfg:
            merged["quantization"] = raw_cfg["quantization"]
        return merged
    return dict(raw_cfg)


def _extract_quantization(
    cfg: dict[str, Any],
    bits_override: int | None,
    group_size_override: int | None,
    mode_override: str | None,
) -> dict[str, Any]:
    q_cfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if not isinstance(q_cfg, dict):
        q_cfg = {}

    detected_bits = q_cfg.get("bits")
    detected_gs = q_cfg.get("group_size")
    detected_mode = q_cfg.get("mode") or q_cfg.get("quant_method")

    if mode_override == "none":
        mode = "none"
        bits = bits_override if bits_override is not None else 16
        group_size = 0
    else:
        if mode_override is not None:
            mode = mode_override
        elif isinstance(detected_mode, str) and detected_mode.lower() in {"affine", "mxfp4", "mxfp8", "nvfp4"}:
            mode = detected_mode.lower()
        elif detected_bits is not None and int(detected_bits) < 16:
            mode = "affine"
        elif bits_override is not None and bits_override < 16:
            mode = "affine"
        else:
            mode = "none"

        default_mode_bits = {"affine": 4, "mxfp4": 4, "mxfp8": 8, "nvfp4": 4, "none": 16}
        default_mode_gs = {"affine": 64, "mxfp4": 32, "mxfp8": 32, "nvfp4": 16, "none": 0}

        bits = int(
            bits_override
            if bits_override is not None
            else (detected_bits if detected_bits is not None else default_mode_bits[mode])
        )
        group_size = int(
            group_size_override
            if group_size_override is not None
            else (detected_gs if detected_gs is not None else default_mode_gs[mode])
        )
        if bits >= 16:
            mode = "none"
            group_size = 0

    eff_bpp = _effective_weight_bytes_per_param(bits, group_size, mode)
    return {
        "mode": mode,
        "bits": bits,
        "group_size": group_size,
        "effective_bytes_per_param": round(eff_bpp, 6),
        "is_quantized": mode != "none" and bits < 16,
    }


def _build_opportunity_matrix(
    arch: dict[str, Any],
    roofline: dict[str, Any],
    quant: dict[str, Any],
    hardware: dict[str, Any],
) -> list[dict[str, Any]]:
    """Generate a prioritized, architecture-specific lossless optimization matrix."""
    opportunities: list[dict[str, Any]] = []
    priority = 1

    def add(
        phase: str,
        component: str,
        bottleneck: str,
        optimization: str,
        rationale: str,
        expected_delta_ppl: str = "0.000 (lossless)",
    ) -> None:
        nonlocal priority
        opportunities.append(
            {
                "priority": priority,
                "phase": phase,
                "component": component,
                "bottleneck": bottleneck,
                "optimization": optimization,
                "expected_delta_ppl": expected_delta_ppl,
                "rationale": rationale,
            }
        )
        priority += 1

    # 1. Quantized MatVec / Gather QMM (primary decode bandwidth bottleneck)
    if arch["moe"]["is_moe"]:
        if quant["is_quantized"]:
            add(
                phase="Phase 3 (L1 -> L2)",
                component="MoE Expert Projections",
                bottleneck="Memory-bandwidth-bound sparse expert GEMV + scattered weight loads",
                optimization=(
                    f"Use mx.gather_qmm (mode={quant['mode']}, bits={quant['bits']}, "
                    f"gs={quant['group_size']}) with Top-K routing fusion"
                ),
                rationale=(
                    f"{arch['moe']['num_experts_per_tok']}/{arch['moe']['num_routed_experts']} "
                    f"experts active per token across {arch['moe']['moe_layers']} MoE layers; "
                    "fused gather-dequant avoids materializing expert buffers."
                ),
            )
        else:
            add(
                phase="Phase 3 (L1 -> L2)",
                component="MoE Expert Projections",
                bottleneck="Memory-bandwidth-bound sparse expert GEMV",
                optimization="Use mx.gather_mm with fused Top-K gate/softmax kernel",
                rationale=(
                    f"Eliminates per-expert Python dispatch loops across "
                    f"{arch['moe']['moe_layers']} MoE layers."
                ),
            )
    elif quant["is_quantized"]:
        add(
            phase="Phase 3 (L1 -> L2)",
            component="Quantized Linear Projections",
            bottleneck="Decode memory bandwidth saturation during GEMV",
            optimization=(
                f"Use mx.quantized_matmul (mode={quant['mode']}, bits={quant['bits']}, "
                f"gs={quant['group_size']}) + vectorized half4/float4 fused dequant if profiled hot"
            ),
            rationale=(
                f"Decode arithmetic intensity is {roofline['decode_arithmetic_intensity_flops_per_byte']} "
                "FLOPs/byte (strictly memory-bound); on-the-fly dequant avoids extra DRAM traffic."
            ),
        )

    # 2. Attention & KV-Cache architecture-specific optimizations
    attn_type = arch["attention"]["type"]
    if attn_type == "MLA":
        add(
            phase="Phase 2 -> Phase 3 (L1/L2)",
            component="Multi-Head Latent Attention (MLA)",
            bottleneck="KV expansion memory traffic if decompressing latent per decode token",
            optimization=(
                "Keep compressed KV latent cache (kv_lora_rank + qk_rope_head_dim) and "
                "absorb W_UK/W_UV into Q/O projections during decode"
            ),
            rationale=(
                f"Stores {arch['attention']['mla_latent_dim']} dims/layer/token instead of "
                f"full {2 * arch['attention']['num_attention_heads'] * arch['attention']['head_dim']} "
                "expanded K+V dims."
            ),
        )
    elif attn_type in {"GQA", "MQA"}:
        add(
            phase="Phase 3 (L1)",
            component=f"{attn_type} Attention",
            bottleneck="Redundant K/V head duplication & memory bandwidth waste",
            optimization=(
                "Call mx.fast.scaled_dot_product_attention(..., mask='causal') directly on "
                "unexpanded K/V heads without pre-tiling"
            ),
            rationale=(
                f"Native MLX SDPA handles {arch['attention']['num_attention_heads']}:{arch['attention']['num_key_value_heads']} "
                "head broadcast internally in FP32 softmax with lower-right causal alignment."
            ),
        )

    if arch["attention"]["sliding_window"] is not None:
        add(
            phase="Phase 2 -> Phase 3 (L1)",
            component="Sliding-Window KV Cache",
            bottleneck="Unbounded KV cache growth on local-window layers",
            optimization=(
                f"Use fixed-capacity ring/rotating static slice-update KV buffer "
                f"(window={arch['attention']['sliding_window']}) for local layers"
            ),
            rationale=(
                f"{arch['attention']['sliding_window_layers']} of {arch['dimensions']['num_hidden_layers']} "
                "layers cap KV reads at sliding_window tokens, cutting long-context decode bandwidth."
            ),
        )
    else:
        add(
            phase="Phase 2 -> Phase 3 (L1)",
            component="KV Cache Management",
            bottleneck="O(T^2) allocation & copy overhead from per-token mx.concatenate",
            optimization="Pre-allocate static stepped KV cache tensors updated via slice assignment",
            rationale=(
                f"KV cache reads reach {roofline['kv_read_mb_per_step']:.2f} MB/step at "
                f"context_len={roofline['context_len']}; static slices prevent buffer reallocation."
            ),
        )

    # 3. Hybrid SSM-Attention
    if arch["attention"]["is_hybrid_ssm"]:
        add(
            phase="Phase 3 (L1)",
            component="Hybrid SSM / Recurrent Layers",
            bottleneck="Separate state management and eager op dispatch in recurrent updates",
            optimization=(
                "Use mlx.core.fast.gated_delta_update (when applicable) and static ArraysCache "
                "alongside KVCache with mx.compile(inputs=state, outputs=state)"
            ),
            rationale=(
                f"{arch['attention']['ssm_layers']} SSM layers carry O(1) state independent of context length."
            ),
        )

    # 4. Normalization & QK-Norm + RoPE fusion
    if arch["normalization"]["qk_norm"]:
        add(
            phase="Phase 3 (L1 -> L2)",
            component="QK-Norm + RoPE",
            bottleneck="Back-to-back memory-bound elementwise passes on Q/K heads",
            optimization=(
                "Use mx.fast.rms_norm + mx.fast.rope first; if profiled >5% step time, "
                "fuse QK-RMSNorm + RoPE in one mx.fast.metal_kernel with FP32 variance accumulation"
            ),
            rationale="Eliminates intermediate Q/K tensor DRAM round-trip before SDPA.",
        )
    else:
        add(
            phase="Phase 3 (L1 -> L2)",
            component=f"{arch['normalization']['type']} + Residual & {arch['positional']['type']}",
            bottleneck="Memory-bound elementwise normalization and rotary embedding dispatches",
            optimization=(
                "Use mx.fast.rms_norm and mx.fast.rope; consider fused Residual+RMSNorm "
                "Metal kernel (SIMD-group reduction in FP32) only after profiling proof"
            ),
            rationale="Cuts 2x hidden-state DRAM round-trips per residual block.",
        )

    # 5. Gated MLP Activation (SwiGLU / GeGLU)
    if arch["mlp"]["type"] in {"SwiGLU", "GeGLU"}:
        add(
            phase="Phase 3 (L1 -> L2)",
            component=f"{arch['mlp']['type']} MLP Activation",
            bottleneck="Separate gate activation and elementwise multiply DRAM traffic",
            optimization=(
                f"Compile {arch['mlp']['type']} with mx.compile (static signature); escalate to "
                f"fused {arch['mlp']['type']} Metal kernel (FP32 sigmoid/tanh) only if profiled hot"
            ),
            rationale=(
                f"Intermediate dim {arch['dimensions']['intermediate_size']} creates large "
                "transient activation buffers during prefill and batched decode."
            ),
        )

    # 6. Logit Softcapping (Gemma-2 / Gemma-3)
    if arch["special_features"]["attn_logit_softcapping"] or arch["special_features"]["final_logit_softcapping"]:
        caps = []
        if arch["special_features"]["attn_logit_softcapping"]:
            caps.append(f"attn={arch['special_features']['attn_logit_softcapping']}")
        if arch["special_features"]["final_logit_softcapping"]:
            caps.append(f"final={arch['special_features']['final_logit_softcapping']}")
        add(
            phase="Phase 3 (L1 -> L2)",
            component="Logit Softcapping",
            bottleneck="Extra vocab-sized/score-sized tanh scaling pass over DRAM",
            optimization=(
                f"Compile cap * tanh(x / cap) ({', '.join(caps)}) in FP32 via mx.compile; "
                "fuse final logit softcap if vocab_size pass dominates decode tail latency"
            ),
            rationale=(
                f"Vocab size {arch['dimensions']['vocab_size']} makes final softcap a "
                "significant bandwidth pass per token."
            ),
        )

    # 7. Pipeline & Unified Memory Safety (16 GB UMA guard)
    add(
        phase="Phase 2 -> Phase 3 (L1)",
        component="Decode Graph & Token Pipelining",
        bottleneck="Per-token GPU pipeline stalls and Python dispatch latency",
        optimization=(
            "Overlap token N+1 graph submission with token N sampling via mx.async_eval; "
            "remove in-loop mx.eval/.item() barriers"
        ),
        rationale="Hides CPU-to-Metal command-buffer submission latency between decode steps.",
    )

    mem_bytes = hardware.get("unified_memory_bytes")
    storage_bytes = roofline["total_model_storage_bytes"]
    if mem_bytes and storage_bytes > mem_bytes * 0.65:
        add(
            phase="Phase 2 (UMA Guard)",
            component="Unified Memory & Paging Budget",
            bottleneck=(
                f"Model footprint ({storage_bytes / GIB:.2f} GiB) exceeds 65% of host UMA "
                f"({mem_bytes / GIB:.2f} GiB) — high macOS swap risk"
            ),
            optimization=(
                "Pin safe mx.set_wired_limit() strictly below max_recommended_working_set_size, "
                "call mx.clear_cache() between prompts, and cap KV cache length"
            ),
            rationale="Default MLX 1.5x working-set memory limit triggers silent macOS swap thrashing.",
        )

    return opportunities


def inspect_architecture(
    raw_cfg: dict[str, Any],
    *,
    source_label: str,
    bits_override: int | None = None,
    group_size_override: int | None = None,
    quant_mode_override: str | None = None,
    context_len: int = 2048,
    prompt_len: int = 512,
    batch_size: int = 1,
    kv_dtype: str = "fp16",
    bandwidth_gbps: float | None = None,
    baseline_tok_s: float | None = None,
) -> dict[str, Any]:
    """Classify LLM architecture and compute exact roofline & optimization matrix."""
    cfg = _unwrap_text_config(raw_cfg)

    model_type = str(cfg.get("model_type") or "unknown")
    architectures = cfg.get("architectures") or []
    hidden_size = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model") or 4096)
    num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers") or 32)
    num_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 32)
    num_kv_heads = int(cfg.get("num_key_value_heads") or cfg.get("num_kv_heads") or num_heads)
    head_dim = int(cfg.get("head_dim") or (hidden_size // max(num_heads, 1)))
    intermediate_size = int(cfg.get("intermediate_size") or cfg.get("n_inner") or (hidden_size * 4))
    vocab_size = int(cfg.get("vocab_size") or 32000)
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

    # --- MoE classification ---
    num_experts = int(
        cfg.get("num_local_experts")
        or cfg.get("num_experts")
        or cfg.get("n_routed_experts")
        or 0
    )
    num_experts_per_tok = int(
        cfg.get("num_experts_per_tok")
        or cfg.get("num_selected_experts")
        or (1 if num_experts > 1 else 0)
    )
    is_moe = num_experts > 1
    first_k_dense = int(cfg.get("first_k_dense_replace") or 0)
    moe_layer_freq = int(cfg.get("moe_layer_freq") or cfg.get("decoder_sparse_step") or 1)
    if is_moe:
        moe_layers = sum(
            1
            for idx in range(num_layers)
            if idx >= first_k_dense and (idx % max(moe_layer_freq, 1) == 0)
        )
        dense_layers = num_layers - moe_layers
    else:
        moe_layers = 0
        dense_layers = num_layers

    moe_intermediate_size = int(
        cfg.get("moe_intermediate_size") or intermediate_size
    )
    n_shared_experts = int(cfg.get("n_shared_experts") or 0)
    shared_expert_intermediate = int(
        cfg.get("shared_expert_intermediate_size")
        or (n_shared_experts * moe_intermediate_size if n_shared_experts > 0 else 0)
    )

    # --- Hybrid SSM-Attention detection ---
    layer_types = cfg.get("layer_types")
    has_ssm_keys = any(
        k in cfg for k in ("ssm_state_size", "mamba_d_state", "mamba_expand", "state_size")
    )
    ssm_layers = 0
    attn_layers = num_layers
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        ssm_layers = sum(
            1
            for lt in layer_types
            if isinstance(lt, str) and any(tok in lt.lower() for tok in ("mamba", "ssm", "recurrent", "linear"))
        )
        attn_layers = num_layers - ssm_layers
    elif has_ssm_keys:
        attn_layer_period = int(cfg.get("attn_layer_period") or 0)
        if attn_layer_period > 0:
            attn_layers = max(1, num_layers // attn_layer_period)
            ssm_layers = num_layers - attn_layers
        elif "mamba" in model_type.lower() and "jamba" not in model_type.lower():
            attn_layers = 0
            ssm_layers = num_layers
    is_hybrid_ssm = ssm_layers > 0

    # --- Attention classification (MLA, MQA, GQA, MHA, Sliding Window) ---
    kv_lora_rank = cfg.get("kv_lora_rank")
    q_lora_rank = cfg.get("q_lora_rank")
    is_mla = kv_lora_rank is not None and int(kv_lora_rank) > 0
    qk_nope_head_dim = int(cfg.get("qk_nope_head_dim") or head_dim)
    qk_rope_head_dim = int(cfg.get("qk_rope_head_dim") or 0)
    v_head_dim = int(cfg.get("v_head_dim") or head_dim)

    if is_mla:
        attn_type = "MLA"
    elif attn_layers == 0:
        attn_type = "SSM-Only"
    elif num_kv_heads == 1 and num_heads > 1:
        attn_type = "MQA"
    elif num_kv_heads < num_heads:
        attn_type = "GQA"
    else:
        attn_type = "MHA"

    sliding_window = cfg.get("sliding_window")
    sliding_window_val = int(sliding_window) if isinstance(sliding_window, int) and sliding_window > 0 else None
    sliding_window_pattern = int(cfg.get("sliding_window_pattern") or 0)

    if sliding_window_val is not None and attn_layers > 0:
        if isinstance(layer_types, list) and len(layer_types) == num_layers:
            sliding_layers = sum(
                1 for lt in layer_types if isinstance(lt, str) and "sliding" in lt.lower()
            )
            global_attn_layers = max(0, attn_layers - sliding_layers)
        elif sliding_window_pattern > 1:
            # Gemma-3 pattern: every Nth layer is global full attention, others use sliding window
            global_attn_layers = attn_layers // sliding_window_pattern
            sliding_layers = attn_layers - global_attn_layers
        else:
            sliding_layers = attn_layers
            global_attn_layers = 0
    else:
        sliding_layers = 0
        global_attn_layers = attn_layers

    # --- Positional encoding ---
    rope_scaling = cfg.get("rope_scaling")
    rope_theta = cfg.get("rope_theta")
    partial_rotary_factor = float(cfg.get("partial_rotary_factor") or 1.0)
    pos_type = "RoPE"
    if isinstance(rope_scaling, dict):
        rs_type = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").lower()
        if "yarn" in rs_type:
            pos_type = "YaRN"
        elif "llama3" in rs_type:
            pos_type = "RoPE (Llama3)"
        elif "dynamic" in rs_type or "ntk" in rs_type:
            pos_type = "RoPE (NTK)"
        elif "linear" in rs_type:
            pos_type = "RoPE (Linear)"
        elif rs_type:
            pos_type = f"RoPE ({rs_type})"
    elif "gpt2" in model_type.lower() or "opt" in model_type.lower():
        pos_type = "Learned Absolute"
    elif cfg.get("alibi") or "bloom" in model_type.lower():
        pos_type = "ALiBi"

    # --- MLP & Activation ---
    raw_act = str(cfg.get("hidden_act") or cfg.get("hidden_activation") or "silu").lower()
    is_non_gated = model_type.lower() in {"gpt2", "gpt_neox", "opt", "bloom", "phi", "falcon"}
    if not is_non_gated and raw_act in {"silu", "swish"}:
        mlp_type = "SwiGLU"
        mlp_matrices = 3
    elif not is_non_gated and "gelu" in raw_act:
        mlp_type = "GeGLU"
        mlp_matrices = 3
    else:
        mlp_type = "Standard MLP"
        mlp_matrices = 2

    # --- Normalization ---
    uses_layer_norm = (
        "layer_norm_eps" in cfg
        and "rms_norm_eps" not in cfg
        and model_type.lower() in {"gpt2", "gpt_neox", "opt", "bloom", "falcon", "phi"}
    )
    norm_type = "LayerNorm" if uses_layer_norm else "RMSNorm"
    pre_post_norm = model_type.lower().startswith("gemma")
    qk_norm = bool(
        cfg.get("qk_norm")
        or cfg.get("use_qk_norm")
        or cfg.get("qk_layernorm")
        or model_type.lower() in {"qwen3", "qwen3_moe", "gemma3", "gemma3_text"}
    )

    # --- Special features ---
    attn_softcap = cfg.get("attn_logit_softcapping")
    final_softcap = cfg.get("final_logit_softcapping")

    # --- Quantization ---
    quant = _extract_quantization(cfg, bits_override, group_size_override, quant_mode_override)

    # --- Exact Parameter Calculation ---
    embed_params = vocab_size * hidden_size
    lm_head_storage_params = 0 if tie_word_embeddings else (vocab_size * hidden_size)
    lm_head_decode_read_params = vocab_size * hidden_size

    if is_mla:
        kv_rank = int(kv_lora_rank)
        q_head_total = qk_nope_head_dim + qk_rope_head_dim
        if q_lora_rank is not None and int(q_lora_rank) > 0:
            q_rank = int(q_lora_rank)
            q_proj_params = (hidden_size * q_rank) + (q_rank * num_heads * q_head_total)
            mla_norm_params = q_rank + kv_rank
        else:
            q_proj_params = hidden_size * num_heads * q_head_total
            mla_norm_params = kv_rank
        kv_down_params = hidden_size * (kv_rank + qk_rope_head_dim)
        kv_up_params = kv_rank * num_heads * (qk_nope_head_dim + v_head_dim)
        o_proj_params = (num_heads * v_head_dim) * hidden_size
        attn_params_per_layer = q_proj_params + kv_down_params + kv_up_params + o_proj_params
        attn_norm_extras_per_layer = mla_norm_params
    else:
        q_proj_params = hidden_size * (num_heads * head_dim)
        k_proj_params = hidden_size * (num_kv_heads * head_dim)
        v_proj_params = hidden_size * (num_kv_heads * head_dim)
        o_proj_params = (num_heads * head_dim) * hidden_size
        attn_params_per_layer = q_proj_params + k_proj_params + v_proj_params + o_proj_params
        attn_norm_extras_per_layer = (2 * head_dim) if qk_norm else 0

    # Approximate SSM layer linear parameters for Hybrid SSM-Attention models
    ssm_expand = int(cfg.get("mamba_expand") or 2)
    ssm_inner = hidden_size * ssm_expand
    ssm_params_per_layer = (3 * hidden_size * ssm_inner) if is_hybrid_ssm else 0

    dense_mlp_params_per_layer = mlp_matrices * hidden_size * intermediate_size
    if is_moe:
        router_params_per_layer = hidden_size * num_experts
        one_expert_params = mlp_matrices * hidden_size * moe_intermediate_size
        shared_mlp_params = (
            mlp_matrices * hidden_size * shared_expert_intermediate
            if shared_expert_intermediate > 0
            else 0
        )
        moe_active_mlp_per_layer = (
            router_params_per_layer
            + (num_experts_per_tok * one_expert_params)
            + shared_mlp_params
        )
        moe_total_mlp_per_layer = (
            router_params_per_layer
            + (num_experts * one_expert_params)
            + shared_mlp_params
        )
    else:
        moe_active_mlp_per_layer = 0
        moe_total_mlp_per_layer = 0

    norms_per_layer = (4 if pre_post_norm else 2) * hidden_size + attn_norm_extras_per_layer
    total_norm_params = (num_layers * norms_per_layer) + hidden_size

    active_transformer_linear_params = (
        (attn_layers * attn_params_per_layer)
        + (ssm_layers * ssm_params_per_layer)
        + (dense_layers * dense_mlp_params_per_layer)
        + (moe_layers * moe_active_mlp_per_layer)
    )
    total_transformer_linear_params = (
        (attn_layers * attn_params_per_layer)
        + (ssm_layers * ssm_params_per_layer)
        + (dense_layers * dense_mlp_params_per_layer)
        + (moe_layers * moe_total_mlp_per_layer)
    )

    active_params = active_transformer_linear_params + total_norm_params + lm_head_decode_read_params
    total_params = (
        total_transformer_linear_params
        + total_norm_params
        + embed_params
        + lm_head_storage_params
    )

    # --- Exact Weight Memory Footprint & Active Decode Read Bytes ---
    bpp_linear = quant["effective_bytes_per_param"]
    # Norms always remain FP16/BF16 (2 B/param)
    norm_bytes = total_norm_params * 2.0
    # In affine MLX quantization, embed/lm_head are typically quantized too; in fp4 microscaling
    # modes (mxfp4/nvfp4) or unquantized models, lm_head/embeddings commonly stay fp16/bf16.
    if quant["mode"] == "affine":
        bpp_vocab = bpp_linear
    else:
        bpp_vocab = 2.0

    # Per decode token: embedding lookup reads only 1 row (batch_size * hidden_size * bpp_vocab),
    # whereas lm_head streams the entire [vocab_size, hidden_size] matrix once per step.
    active_linear_bytes = active_transformer_linear_params * bpp_linear
    lm_head_read_bytes = lm_head_decode_read_params * bpp_vocab
    embed_lookup_bytes = batch_size * hidden_size * bpp_vocab
    active_weight_bytes = int(round(active_linear_bytes + lm_head_read_bytes + norm_bytes + embed_lookup_bytes))

    total_storage_bytes = int(
        round(
            (total_transformer_linear_params * bpp_linear)
            + ((embed_params + lm_head_storage_params) * bpp_vocab)
            + norm_bytes
        )
    )

    # --- Exact KV-Cache Bytes ---
    kv_bpe = KV_DTYPE_BYTES[kv_dtype]
    if is_mla:
        mla_latent_dim = int(kv_lora_rank) + qk_rope_head_dim
        kv_bytes_per_token_per_layer = mla_latent_dim * kv_bpe
    else:
        mla_latent_dim = None
        kv_bytes_per_token_per_layer = 2 * num_kv_heads * head_dim * kv_bpe

    kv_bytes_per_token_all_layers = kv_bytes_per_token_per_layer * attn_layers
    global_ctx = max(1, context_len)
    sliding_ctx = min(global_ctx, sliding_window_val) if sliding_window_val is not None else global_ctx

    kv_read_bytes_per_seq = int(
        round(
            (global_attn_layers * global_ctx * kv_bytes_per_token_per_layer)
            + (sliding_layers * sliding_ctx * kv_bytes_per_token_per_layer)
        )
    )
    kv_read_bytes_total = kv_read_bytes_per_seq * batch_size

    # --- Hardware Bandwidth & Roofline Ceilings ---
    hw = _auto_probe_local_hardware()
    if bandwidth_gbps is not None:
        bw_gbps = float(bandwidth_gbps)
        bw_source = "cli_override"
    else:
        bw_gbps = float(hw["bandwidth_gbps"])
        bw_source = str(hw["bandwidth_source"])

    bw_bytes_per_s = bw_gbps * 1e9
    total_decode_bytes_per_step = active_weight_bytes + kv_read_bytes_total

    ceiling_decode_tok_s_per_seq = bw_bytes_per_s / max(total_decode_bytes_per_step, 1)
    ceiling_decode_tok_s_total = ceiling_decode_tok_s_per_seq * batch_size

    # FLOPs estimates (2 * params * tokens for linear projections + attention QK^T and AV)
    decode_linear_flops = 2.0 * (active_transformer_linear_params + lm_head_decode_read_params) * batch_size
    if is_mla:
        attn_head_flops_dim = (qk_nope_head_dim + qk_rope_head_dim) + v_head_dim
    else:
        attn_head_flops_dim = 2 * head_dim
    decode_attn_flops = (
        2.0
        * batch_size
        * num_heads
        * attn_head_flops_dim
        * ((global_attn_layers * global_ctx) + (sliding_layers * sliding_ctx))
    )
    decode_flops_per_step = decode_linear_flops + decode_attn_flops
    decode_ai = decode_flops_per_step / max(total_decode_bytes_per_step, 1)

    prefill_tokens = max(1, prompt_len)
    prefill_linear_flops = (
        2.0
        * (active_transformer_linear_params + lm_head_decode_read_params)
        * prefill_tokens
        * batch_size
    )
    # Causal self-attention performs ~0.5 * T^2 score/value dot products per global layer
    prefill_global_attn_pairs = 0.5 * prefill_tokens * prefill_tokens
    sliding_eff = min(prefill_tokens, sliding_window_val) if sliding_window_val else prefill_tokens
    prefill_sliding_attn_pairs = prefill_tokens * sliding_eff - 0.5 * sliding_eff * sliding_eff
    prefill_attn_flops = (
        2.0
        * batch_size
        * num_heads
        * attn_head_flops_dim
        * (
            (global_attn_layers * prefill_global_attn_pairs)
            + (sliding_layers * max(prefill_sliding_attn_pairs, 0.0))
        )
    )
    prefill_total_flops = prefill_linear_flops + prefill_attn_flops
    prefill_kv_write_bytes = int(round(kv_bytes_per_token_all_layers * prefill_tokens * batch_size))
    prefill_bytes = active_weight_bytes + prefill_kv_write_bytes
    prefill_ai = prefill_total_flops / max(prefill_bytes, 1)

    bw_util_pct: float | None = None
    headroom_multiplier: float | None = None
    if baseline_tok_s is not None and baseline_tok_s > 0:
        bw_util_pct = round((baseline_tok_s / ceiling_decode_tok_s_per_seq) * 100.0, 2)
        headroom_multiplier = round(ceiling_decode_tok_s_per_seq / baseline_tok_s, 2)

    architecture_summary = {
        "source": source_label,
        "model_type": model_type,
        "architectures": architectures,
        "dimensions": {
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
            "intermediate_size": intermediate_size,
            "vocab_size": vocab_size,
            "max_position_embeddings": cfg.get("max_position_embeddings"),
        },
        "moe": {
            "is_moe": is_moe,
            "num_routed_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "n_shared_experts": n_shared_experts,
            "moe_intermediate_size": moe_intermediate_size if is_moe else None,
            "dense_layers": dense_layers,
            "moe_layers": moe_layers,
        },
        "attention": {
            "type": attn_type,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "gqa_ratio": round(num_heads / max(num_kv_heads, 1), 2),
            "head_dim": head_dim,
            "attn_layers": attn_layers,
            "sliding_window": sliding_window_val,
            "sliding_window_layers": sliding_layers,
            "global_attn_layers": global_attn_layers,
            "is_mla": is_mla,
            "kv_lora_rank": int(kv_lora_rank) if is_mla else None,
            "q_lora_rank": int(q_lora_rank) if is_mla and q_lora_rank is not None else None,
            "mla_latent_dim": mla_latent_dim,
            "is_hybrid_ssm": is_hybrid_ssm,
            "ssm_layers": ssm_layers,
        },
        "positional": {
            "type": pos_type,
            "rope_theta": rope_theta,
            "partial_rotary_factor": partial_rotary_factor,
            "rope_scaling": rope_scaling,
        },
        "mlp": {
            "type": mlp_type,
            "activation": raw_act,
            "gated": mlp_matrices == 3,
        },
        "normalization": {
            "type": norm_type,
            "pre_post_norm": pre_post_norm,
            "qk_norm": qk_norm,
        },
        "special_features": {
            "attn_logit_softcapping": attn_softcap,
            "final_logit_softcapping": final_softcap,
            "tie_word_embeddings": tie_word_embeddings,
        },
        "quantization": quant,
    }

    parameters_summary = {
        "active_params": active_params,
        "active_params_billions": round(active_params / 1e9, 4),
        "total_params": total_params,
        "total_params_billions": round(total_params / 1e9, 4),
        "breakdown": {
            "embeddings": embed_params,
            "lm_head_storage": lm_head_storage_params,
            "lm_head_decode_read": lm_head_decode_read_params,
            "attention_per_layer": attn_params_per_layer,
            "dense_mlp_per_layer": dense_mlp_params_per_layer,
            "moe_active_mlp_per_layer": moe_active_mlp_per_layer,
            "moe_total_mlp_per_layer": moe_total_mlp_per_layer,
            "norms_total": total_norm_params,
        },
    }

    roofline_summary = {
        "hardware_chip": hw.get("chip"),
        "bandwidth_gbps": bw_gbps,
        "bandwidth_source": bw_source,
        "context_len": context_len,
        "prompt_len": prompt_len,
        "batch_size": batch_size,
        "kv_dtype": kv_dtype,
        "total_model_storage_bytes": total_storage_bytes,
        "total_model_storage_gb": round(total_storage_bytes / GIB, 3),
        "active_weight_bytes_per_decode_step": active_weight_bytes,
        "active_weight_gb_per_decode_step": round(active_weight_bytes / GIB, 3),
        "kv_bytes_per_token": int(round(kv_bytes_per_token_all_layers)),
        "kv_read_bytes_per_step": kv_read_bytes_total,
        "kv_read_mb_per_step": round(kv_read_bytes_total / MIB, 3),
        "total_decode_bytes_per_step": total_decode_bytes_per_step,
        "ceiling_decode_tok_s": round(ceiling_decode_tok_s_per_seq, 2),
        "ceiling_decode_tok_s_total": round(ceiling_decode_tok_s_total, 2),
        "decode_flops_per_step": int(round(decode_flops_per_step)),
        "decode_arithmetic_intensity_flops_per_byte": round(decode_ai, 3),
        "prefill_total_flops": int(round(prefill_total_flops)),
        "prefill_tflops": round(prefill_total_flops / 1e12, 4),
        "prefill_arithmetic_intensity_flops_per_byte": round(prefill_ai, 2),
        "decode_regime": "memory_bandwidth_bound" if decode_ai < 40.0 else "compute_bound",
        "prefill_regime": "compute_bound" if prefill_ai >= 40.0 else "memory_bandwidth_bound",
        "baseline_tok_s": baseline_tok_s,
        "bandwidth_utilization_pct": bw_util_pct,
        "theoretical_headroom_multiplier": headroom_multiplier,
    }

    opportunities = _build_opportunity_matrix(architecture_summary, roofline_summary, quant, hw)

    return {
        "schema_version": "1.0.0",
        "architecture": architecture_summary,
        "parameters": parameters_summary,
        "roofline": roofline_summary,
        "opportunity_matrix": opportunities,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mlx_arch_inspector.py",
        description="Inspect LLM architecture config.json and compute Apple Silicon roofline ceilings.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", metavar="PATH", help="Path to Hugging Face / MLX config.json.")
    src.add_argument(
        "--model-dir",
        metavar="PATH",
        help="Path to local model directory containing config.json.",
    )
    src.add_argument(
        "--demo-arch",
        choices=sorted(DEMO_ARCHITECTURES.keys()),
        help="Inspect a built-in reference architecture preset.",
    )

    parser.add_argument("--bits", type=int, default=None, help="Override quantization bit-width (e.g. 4, 8, 16).")
    parser.add_argument("--group-size", type=int, default=None, help="Override quantization group size (e.g. 64, 32, 16).")
    parser.add_argument(
        "--quant-mode",
        choices=("affine", "mxfp4", "mxfp8", "nvfp4", "none"),
        default=None,
        help="Override quantization mode.",
    )
    parser.add_argument("--context-len", type=int, default=2048, help="Decode KV context length (default: 2048).")
    parser.add_argument("--prompt-len", type=int, default=512, help="Prefill prompt token count (default: 512).")
    parser.add_argument("--batch-size", type=int, default=1, help="Active batch size (default: 1).")
    parser.add_argument(
        "--kv-dtype",
        choices=tuple(KV_DTYPE_BYTES.keys()),
        default="fp16",
        help="KV cache precision (default: fp16).",
    )
    parser.add_argument(
        "--bandwidth-gbps",
        type=float,
        default=None,
        help="Override memory bandwidth in GB/s (auto-probed on Apple Silicon if omitted).",
    )
    parser.add_argument(
        "--baseline-tok-s",
        type=float,
        default=None,
        help="Measured baseline decode tokens/sec to compute bandwidth utilization %%.",
    )
    parser.add_argument("--compact", action="store_true", help="Emit single-line compact JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.context_len <= 0 or args.prompt_len <= 0 or args.batch_size <= 0:
        print(
            json.dumps({"error": "--context-len, --prompt-len, and --batch-size must be positive integers"}),
            file=sys.stderr,
        )
        return 1
    if args.bandwidth_gbps is not None and args.bandwidth_gbps <= 0:
        print(json.dumps({"error": "--bandwidth-gbps must be positive"}), file=sys.stderr)
        return 1

    try:
        if args.demo_arch:
            raw_cfg = DEMO_ARCHITECTURES[args.demo_arch]
            source_label = f"demo:{args.demo_arch}"
        elif args.config:
            cfg_path = Path(args.config).expanduser().absolute()
            raw_cfg = json.loads(_read_regular_file_bounded(cfg_path))
            source_label = str(cfg_path)
        else:
            model_dir = Path(args.model_dir).expanduser().absolute()
            raw_cfg, source_label = _load_config_from_model_dir(model_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1

    if not isinstance(raw_cfg, dict):
        print(json.dumps({"error": "Configuration JSON must be an object"}), file=sys.stderr)
        return 1

    report = inspect_architecture(
        raw_cfg,
        source_label=source_label,
        bits_override=args.bits,
        group_size_override=args.group_size,
        quant_mode_override=args.quant_mode,
        context_len=args.context_len,
        prompt_len=args.prompt_len,
        batch_size=args.batch_size,
        kv_dtype=args.kv_dtype,
        bandwidth_gbps=args.bandwidth_gbps,
        baseline_tok_s=args.baseline_tok_s,
    )

    if args.compact:
        print(json.dumps(report, separators=(",", ":")))
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
