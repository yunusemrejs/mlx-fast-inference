#!/usr/bin/env python3
"""Fail-closed Zero-Perplexity and logit-parity quality gate for MLX optimizations.

Verifies numerical parity between reference and optimized inference outputs using
numerically stable FP64 log-softmax, KL-divergence, max/mean absolute error,
Top-1 / Top-5 agreement, NaN/Inf detection, perplexity delta (delta-PPL), and
representative edge cases (batch=1 decode, non-contiguous/transposed inputs,
prime/unaligned dimensions, long-context KV slice boundaries, FP16/BF16 overflow
accumulation, and negative fail-closed perturbation verification).

Exits 0 ONLY when every required threshold and edge case passes; exits 1 on ANY
failure, NaN/Inf, shape mismatch, or breached threshold.

Run in isolated mode:
    python3 -I scripts/mlx_quality_gate.py --self-test
    python3 -I scripts/mlx_quality_gate.py --ref-logits ref.json --cand-logits cand.json --targets targets.json
    python3 -I scripts/mlx_quality_gate.py --ref-ppl 6.4120 --cand-ppl 6.4124

Author: Yunus Emre Kara
License: MIT
"""

from __future__ import annotations

import argparse
import errno
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import stat
import sys
from typing import Any, Callable

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except Exception:
    mx = None

MAX_SOURCE_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap for serialized logit fixtures

LOSSLESS_DEFAULTS = {
    "max_delta_ppl": 0.001,
    "max_kl": 1e-5,
    "max_abs_err": 1e-3,
    "min_top1": 0.999,
    "min_top5": 0.999,
}

LOSSY_DEFAULTS = {
    "max_delta_ppl": 0.05,
    "max_kl": 1e-2,
    "max_abs_err": 0.5,
    "min_top1": 0.95,
    "min_top5": 0.98,
}


def _read_regular_file_bounded(path: Path, max_bytes: int = MAX_SOURCE_BYTES) -> bytes:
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
            raise ValueError(f"File exceeds bounded size ({st.st_size} > {max_bytes} bytes): {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"File grew beyond bounded size ({max_bytes} bytes): {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _to_nested_list(obj: Any) -> Any:
    """Convert MLX array or nested Python sequence into pure Python nested lists of floats."""
    if mx is not None and isinstance(obj, mx.array):
        arr = obj.astype(mx.float32)
        mx.eval(arr)
        return arr.tolist()
    if isinstance(obj, (list, tuple)):
        return [_to_nested_list(x) for x in obj]
    if isinstance(obj, (int, float)):
        return float(obj)
    raise TypeError(f"Unsupported tensor/logit element type: {type(obj).__name__}")


def _infer_shape(nested: Any) -> tuple[int, ...]:
    if isinstance(nested, list):
        if not nested:
            return (0,)
        first_shape = _infer_shape(nested[0])
        for item in nested[1:]:
            if _infer_shape(item) != first_shape:
                raise ValueError("Ragged tensor/logit rows detected")
        return (len(nested),) + first_shape
    return ()


def _flatten_to_rows(nested: Any) -> tuple[list[list[float]], tuple[int, ...]]:
    """Flatten arbitrary [..., V] nested numeric sequence into 2D [N_positions, V] rows."""
    shape = _infer_shape(nested)
    if not shape or 0 in shape:
        raise ValueError(f"Logits tensor must be non-empty, got shape {shape}")
    if len(shape) == 1:
        return [[float(v) for v in nested]], shape

    rows: list[list[float]] = []

    def _collect(node: Any, depth: int) -> None:
        if depth == len(shape) - 1:
            rows.append([float(v) for v in node])
            return
        for child in node:
            _collect(child, depth + 1)

    _collect(nested, 0)
    return rows, shape


def _load_tensor_file(path_str: str) -> Any:
    path = Path(path_str).expanduser().absolute()
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(_read_regular_file_bounded(path).decode("utf-8"))
        if isinstance(raw, dict):
            for key in ("logits", "data", "values", "targets"):
                if key in raw:
                    return raw[key]
            raise ValueError(f"JSON object in {path} lacks 'logits'/'data'/'targets' key")
        return raw
    if mx is not None and hasattr(mx, "load") and suffix in {".npy", ".npz", ".safetensors"}:
        # Validate non-symlink regular file before passing to mx.load
        st = os.lstat(str(path))
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular or symlinked tensor file: {path}")
        loaded = mx.load(str(path))
        if isinstance(loaded, dict):
            for key in ("logits", "targets", "arr_0"):
                if key in loaded:
                    return loaded[key]
            return next(iter(loaded.values()))
        return loaded
    raise ValueError(
        f"Unsupported file format '{suffix}' for {path} "
        "(use .json, or .npy/.safetensors with MLX installed)"
    )


def _flatten_targets(raw: Any) -> list[int]:
    out: list[int] = []

    def _walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        else:
            out.append(int(node))

    if mx is not None and isinstance(raw, mx.array):
        mx.eval(raw)
        raw = raw.tolist()
    _walk(raw)
    return out


def _log_softmax_fp64(row: list[float]) -> tuple[list[float], list[float]]:
    """Numerically stable FP64 log-softmax and softmax probabilities."""
    max_val = max(row)
    exps = [math.exp(v - max_val) for v in row]
    sum_exp = math.fsum(exps)
    log_sum = max_val + math.log(sum_exp)
    log_probs = [v - log_sum for v in row]
    probs = [e / sum_exp for e in exps]
    return log_probs, probs


def _topk_indices(row: list[float], k: int) -> list[int]:
    k_eff = min(k, len(row))
    # Deterministic tie-breaking by ascending index (-value, index)
    ranked = sorted(range(len(row)), key=lambda idx: (-row[idx], idx))
    return ranked[:k_eff]


def evaluate_logit_parity(
    ref_raw: Any,
    cand_raw: Any,
    *,
    targets: list[int] | None = None,
    thresholds: dict[str, float],
    ref_ppl_override: float | None = None,
    cand_ppl_override: float | None = None,
) -> dict[str, Any]:
    """Compute FP64 logit parity metrics and apply fail-closed threshold checks."""
    failures: list[str] = []

    try:
        ref_nested = _to_nested_list(ref_raw)
        cand_nested = _to_nested_list(cand_raw)
        ref_rows, ref_shape = _flatten_to_rows(ref_nested)
        cand_rows, cand_shape = _flatten_to_rows(cand_nested)
    except Exception as exc:
        return {
            "verdict": "FAIL",
            "metrics": {"nan_inf_detected": False},
            "failures": [f"Invalid logits input: {type(exc).__name__}: {exc}"],
        }

    if ref_shape != cand_shape:
        return {
            "verdict": "FAIL",
            "metrics": {
                "ref_shape": list(ref_shape),
                "cand_shape": list(cand_shape),
                "nan_inf_detected": False,
            },
            "failures": [f"Shape mismatch: reference {ref_shape} != candidate {cand_shape}"],
        }

    num_pos = len(ref_rows)
    vocab = len(ref_rows[0])

    # 1. NaN / Inf scan (fail-closed immediately)
    nan_inf_detected = False
    for r_row, c_row in zip(ref_rows, cand_rows):
        for rv, cv in zip(r_row, c_row):
            if not math.isfinite(rv) or not math.isfinite(cv):
                nan_inf_detected = True
                break
        if nan_inf_detected:
            break

    if nan_inf_detected:
        return {
            "verdict": "FAIL",
            "metrics": {
                "shape": list(ref_shape),
                "num_positions": num_pos,
                "vocab_size": vocab,
                "nan_inf_detected": True,
            },
            "failures": ["NaN or Inf detected in reference or candidate logits (fail-closed)"],
        }

    # 2. Exact FP64 metrics across every token position
    max_abs_err = 0.0
    sum_abs_err = 0.0
    total_elems = num_pos * vocab

    kl_values: list[float] = []
    top1_matches = 0
    top5_matches = 0

    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    use_targets = targets is not None
    if use_targets and len(targets) != num_pos:
        return {
            "verdict": "FAIL",
            "metrics": {
                "shape": list(ref_shape),
                "num_positions": num_pos,
                "target_count": len(targets),
                "nan_inf_detected": False,
            },
            "failures": [f"Target length mismatch: {len(targets)} targets for {num_pos} logit positions"],
        }

    k5 = min(5, vocab)
    for pos_idx, (r_row, c_row) in enumerate(zip(ref_rows, cand_rows)):
        for rv, cv in zip(r_row, c_row):
            diff = abs(rv - cv)
            if diff > max_abs_err:
                max_abs_err = diff
            sum_abs_err += diff

        log_p, p = _log_softmax_fp64(r_row)
        log_q, _ = _log_softmax_fp64(c_row)

        kl = math.fsum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, log_p, log_q))
        if kl < 0.0 and kl > -1e-12:
            kl = 0.0
        kl_values.append(kl)

        r_top = _topk_indices(r_row, k5)
        c_top = _topk_indices(c_row, k5)
        if r_top[0] == c_top[0]:
            top1_matches += 1
        # Top-5 agreement: fraction of reference top-k tokens present in candidate top-k
        overlap = len(set(r_top) & set(c_top)) / float(k5)
        if overlap == 1.0:
            top5_matches += 1

        if use_targets and targets is not None:
            tid = targets[pos_idx]
            if tid < 0 or tid >= vocab:
                return {
                    "verdict": "FAIL",
                    "metrics": {"nan_inf_detected": False},
                    "failures": [f"Target token ID {tid} out of vocab range [0, {vocab})"],
                }
            ref_nll_sum += -log_p[tid]
            cand_nll_sum += -log_q[tid]

    mean_abs_err = sum_abs_err / max(total_elems, 1)
    mean_kl = math.fsum(kl_values) / max(num_pos, 1)
    max_kl_val = max(kl_values) if kl_values else 0.0
    top1_rate = top1_matches / float(num_pos)
    top5_rate = top5_matches / float(num_pos)

    ref_ppl: float | None = ref_ppl_override
    cand_ppl: float | None = cand_ppl_override
    delta_ppl: float | None = None
    if use_targets:
        ref_ppl = math.exp(ref_nll_sum / num_pos)
        cand_ppl = math.exp(cand_nll_sum / num_pos)
    if ref_ppl is not None and cand_ppl is not None:
        if not (math.isfinite(ref_ppl) and math.isfinite(cand_ppl)):
            failures.append("Non-finite perplexity value detected")
        else:
            delta_ppl = abs(cand_ppl - ref_ppl)

    # 3. Fail-closed threshold evaluation
    if mean_kl > thresholds["max_kl"]:
        failures.append(f"mean_kl ({mean_kl:.3e}) > max_kl ({thresholds['max_kl']:.3e})")
    if max_abs_err > thresholds["max_abs_err"]:
        failures.append(
            f"max_abs_err ({max_abs_err:.3e}) > max_abs_err threshold ({thresholds['max_abs_err']:.3e})"
        )
    if top1_rate < thresholds["min_top1"]:
        failures.append(f"top1_match_rate ({top1_rate:.6f}) < min_top1 ({thresholds['min_top1']:.6f})")
    if top5_rate < thresholds["min_top5"]:
        failures.append(f"top5_match_rate ({top5_rate:.6f}) < min_top5 ({thresholds['min_top5']:.6f})")
    if delta_ppl is not None and delta_ppl > thresholds["max_delta_ppl"]:
        failures.append(
            f"delta_ppl ({delta_ppl:.6f}) > max_delta_ppl ({thresholds['max_delta_ppl']:.6f})"
        )

    metrics = {
        "shape": list(ref_shape),
        "num_positions": num_pos,
        "vocab_size": vocab,
        "nan_inf_detected": False,
        "max_abs_err": float(f"{max_abs_err:.6e}"),
        "mean_abs_err": float(f"{mean_abs_err:.6e}"),
        "mean_kl_divergence": float(f"{mean_kl:.6e}"),
        "max_kl_divergence": float(f"{max_kl_val:.6e}"),
        "top1_match_rate": round(top1_rate, 6),
        "greedy_top1_exact_match": top1_matches == num_pos,
        "top5_match_rate": round(top5_rate, 6),
        "ref_ppl": round(ref_ppl, 6) if ref_ppl is not None else None,
        "cand_ppl": round(cand_ppl, 6) if cand_ppl is not None else None,
        "delta_ppl": round(delta_ppl, 6) if delta_ppl is not None else None,
    }

    return {
        "verdict": "PASS" if not failures else "FAIL",
        "metrics": metrics,
        "failures": failures,
    }


def _evaluate_ppl_only(
    ref_ppl: float,
    cand_ppl: float,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    failures: list[str] = []
    if not (math.isfinite(ref_ppl) and math.isfinite(cand_ppl)) or ref_ppl <= 0 or cand_ppl <= 0:
        return {
            "verdict": "FAIL",
            "metrics": {
                "ref_ppl": ref_ppl,
                "cand_ppl": cand_ppl,
                "delta_ppl": None,
                "nan_inf_detected": not (math.isfinite(ref_ppl) and math.isfinite(cand_ppl)),
            },
            "failures": ["Perplexity values must be finite positive numbers"],
        }
    delta = abs(cand_ppl - ref_ppl)
    if delta > thresholds["max_delta_ppl"]:
        failures.append(f"delta_ppl ({delta:.6f}) > max_delta_ppl ({thresholds['max_delta_ppl']:.6f})")
    return {
        "verdict": "PASS" if not failures else "FAIL",
        "metrics": {
            "ref_ppl": round(ref_ppl, 6),
            "cand_ppl": round(cand_ppl, 6),
            "delta_ppl": round(delta, 6),
            "nan_inf_detected": False,
        },
        "failures": failures,
    }


def _load_callable(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(f"Callable spec must be MODULE:FUNC or FILE.py:FUNC, got {spec!r}")
    mod_ref, func_name = spec.rsplit(":", 1)
    if mod_ref.endswith(".py") or "/" in mod_ref:
        file_path = Path(mod_ref).expanduser().absolute()
        if not file_path.is_file():
            raise FileNotFoundError(f"Python file not found: {file_path}")
        mod_spec = importlib.util.spec_from_file_location("_mlx_qgate_target", str(file_path))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Unable to load module spec from {file_path}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_ref)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise TypeError(f"Target '{func_name}' in '{mod_ref}' is not callable")
    return fn


def _resolve_mlx_dtype(dtype_name: str) -> Any:
    assert mx is not None
    return {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}[dtype_name]


# ---------------------------------------------------------------------------
# Self-test edge cases (live Metal GPU when MLX installed; pure-Python fallback)
# ---------------------------------------------------------------------------

def _pure_py_rms_norm_proj(
    x_3d: list[list[list[float]]],
    weight: list[float],
    proj_w: list[list[float]],
    eps: float = 1e-5,
) -> list[list[list[float]]]:
    """Reference FP64/FP32 RMSNorm + linear projection to logits."""
    out: list[list[list[float]]] = []
    vocab = len(proj_w)
    hidden = len(weight)
    for batch_seq in x_3d:
        seq_out: list[list[float]] = []
        for vec in batch_seq:
            # FP64 accumulation avoids FP16 square overflow on large-magnitude inputs
            mean_sq = math.fsum(v * v for v in vec) / float(hidden)
            inv_rms = 1.0 / math.sqrt(mean_sq + eps)
            normed = [v * inv_rms * w for v, w in zip(vec, weight)]
            logits = [math.fsum(normed[j] * proj_w[v_idx][j] for j in range(hidden)) for v_idx in range(vocab)]
            seq_out.append(logits)
        out.append(seq_out)
    return out


def _run_self_test_mlx(dtype_name: str, thresholds: dict[str, float]) -> dict[str, Any]:
    """Run all 6 verification edge cases live on Apple Silicon Metal via MLX."""
    assert mx is not None
    dtype = _resolve_mlx_dtype(dtype_name)
    mx.random.seed(42)

    edge_results: list[dict[str, Any]] = []
    all_passed = True

    def ref_rms_proj(x: Any, norm_w: Any, lm_w: Any, eps: float = 1e-5) -> Any:
        # Reference RMSNorm matching layer output dtype contract with strict FP32 accumulation
        x32 = x.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + eps)
        normed = (x32 * inv).astype(dtype) * norm_w
        return mx.matmul(normed.astype(mx.float32), lm_w.astype(mx.float32).T)

    def cand_rms_proj(x: Any, norm_w: Any, lm_w: Any, eps: float = 1e-5) -> Any:
        # Fused mx.fast.rms_norm in target dtype + FP32 logit projection
        normed = mx.fast.rms_norm(x, norm_w, eps)
        return mx.matmul(normed.astype(mx.float32), lm_w.astype(mx.float32).T)

    def pick_realistic_targets(logits_arr: Any) -> list[int]:
        # Choose greedy top-1 token per position (realistic trained-model PPL regime)
        argm = mx.argmax(logits_arr, axis=-1)
        mx.eval(argm)
        return _flatten_targets(argm)

    # Edge Case 1: batch_size=1 decode shape
    h1, v1 = 128, 64
    x1 = mx.random.normal((1, 1, h1), dtype=dtype)
    nw1 = mx.ones((h1,), dtype=dtype)
    lw1 = mx.random.normal((v1, h1), dtype=dtype) * (1.0 / math.sqrt(h1))
    r1 = ref_rms_proj(x1, nw1, lw1)
    c1 = cand_rms_proj(x1, nw1, lw1)
    t1 = pick_realistic_targets(r1)
    res1 = evaluate_logit_parity(r1, c1, targets=t1, thresholds=thresholds)
    edge_results.append({"name": "batch1_decode", "expected": "PASS", **res1})
    all_passed = all_passed and (res1["verdict"] == "PASS")

    # Edge Case 2: Non-contiguous / transposed tensor input
    x2_base = mx.random.normal((2, h1, 5), dtype=dtype)
    x2 = mx.transpose(x2_base, (0, 2, 1))  # non-contiguous [2, 5, h1]
    r2 = ref_rms_proj(x2, nw1, lw1)
    c2 = cand_rms_proj(x2, nw1, lw1)
    res2 = evaluate_logit_parity(r2, c2, targets=pick_realistic_targets(r2), thresholds=thresholds)
    edge_results.append({"name": "non_contiguous_transposed", "expected": "PASS", **res2})
    all_passed = all_passed and (res2["verdict"] == "PASS")

    # Edge Case 3: Prime / unaligned sequence length and hidden dimension (seq=13, hidden=131)
    h3, v3 = 131, 67
    x3 = mx.random.normal((1, 13, h3), dtype=dtype)
    nw3 = mx.ones((h3,), dtype=dtype)
    lw3 = mx.random.normal((v3, h3), dtype=dtype) * (1.0 / math.sqrt(h3))
    r3 = ref_rms_proj(x3, nw3, lw3)
    c3 = cand_rms_proj(x3, nw3, lw3)
    res3 = evaluate_logit_parity(r3, c3, targets=pick_realistic_targets(r3), thresholds=thresholds)
    edge_results.append({"name": "prime_unaligned_seq13_hidden131", "expected": "PASS", **res3})
    all_passed = all_passed and (res3["verdict"] == "PASS")

    # Edge Case 4: Long-context KV slice boundary simulation (static stepped slice vs concat)
    step, total_ctx, n_heads, head_dim = 64, 137, 4, 32
    q_dec = mx.random.normal((1, n_heads, 1, head_dim), dtype=dtype)
    k_chunks = [mx.random.normal((1, n_heads, 1, head_dim), dtype=dtype) for _ in range(total_ctx)]
    v_chunks = [mx.random.normal((1, n_heads, 1, head_dim), dtype=dtype) for _ in range(total_ctx)]

    # Reference full concatenation
    k_ref = mx.concatenate(k_chunks, axis=2)
    v_ref = mx.concatenate(v_chunks, axis=2)

    # Candidate pre-allocated static stepped KV buffer (capacity rounded to multiple of step)
    cap = ((total_ctx + step - 1) // step) * step
    k_buf = mx.zeros((1, n_heads, cap, head_dim), dtype=dtype)
    v_buf = mx.zeros((1, n_heads, cap, head_dim), dtype=dtype)
    k_buf[:, :, :total_ctx, :] = k_ref
    v_buf[:, :, :total_ctx, :] = v_ref

    scale = 1.0 / math.sqrt(head_dim)
    out_ref = mx.fast.scaled_dot_product_attention(q_dec, k_ref, v_ref, scale=scale)
    out_cand = mx.fast.scaled_dot_product_attention(
        q_dec, k_buf[:, :, :total_ctx, :], v_buf[:, :, :total_ctx, :], scale=scale
    )
    # Project attention output to vocab logits to test through the full logit parity gate
    proj_kv = mx.random.normal((v1, n_heads * head_dim), dtype=mx.float32) * (1.0 / math.sqrt(n_heads * head_dim))
    logits_ref4 = mx.matmul(out_ref.reshape(1, 1, -1).astype(mx.float32), proj_kv.T)
    logits_cand4 = mx.matmul(out_cand.reshape(1, 1, -1).astype(mx.float32), proj_kv.T)
    res4 = evaluate_logit_parity(
        logits_ref4, logits_cand4, targets=pick_realistic_targets(logits_ref4), thresholds=thresholds
    )
    edge_results.append({"name": "long_context_kv_slice_boundary", "expected": "PASS", **res4})
    all_passed = all_passed and (res4["verdict"] == "PASS")

    # Edge Case 5: FP16/BF16 large-magnitude overflow test (values ~500.0; 500^2 > 65504 FP16 max)
    # Verifies FP32 accumulation avoids NaN/Inf overflow while preserving parity.
    x5 = mx.random.normal((1, 4, h1), dtype=dtype) * 500.0
    r5 = ref_rms_proj(x5, nw1, lw1)
    c5 = cand_rms_proj(x5, nw1, lw1)
    res5 = evaluate_logit_parity(r5, c5, targets=pick_realistic_targets(r5), thresholds=thresholds)
    edge_results.append({"name": "fp16_large_magnitude_fp32_accum", "expected": "PASS", **res5})
    all_passed = all_passed and (res5["verdict"] == "PASS")

    # Edge Case 6: Negative fail-closed check (injected logit perturbation MUST produce verdict == FAIL)
    perturb = mx.zeros_like(c1)
    perturb = perturb.at[0, 0, 0].add(2.5)
    c6_bad = c1 + perturb
    res6 = evaluate_logit_parity(r1, c6_bad, targets=t1, thresholds=thresholds)
    neg_ok = res6["verdict"] == "FAIL"
    edge_results.append(
        {
            "name": "negative_fail_closed_perturbation",
            "expected": "FAIL",
            "gate_rejected_bad_candidate": neg_ok,
            **res6,
        }
    )
    all_passed = all_passed and neg_ok

    return {
        "backend": "mlx",
        "mlx_version": getattr(mx, "__version__", None),
        "dtype": dtype_name,
        "verdict": "PASS" if all_passed else "FAIL",
        "edge_cases": edge_results,
    }


def _run_self_test_python(dtype_name: str, thresholds: dict[str, float]) -> dict[str, Any]:
    """Pure-Python self-test fallback for CI environments without MLX installed."""
    rng = random.Random(42)

    def rand_3d(b: int, t: int, h: int, scale: float = 1.0) -> list[list[list[float]]]:
        return [[[rng.gauss(0.0, scale) for _ in range(h)] for _ in range(t)] for _ in range(b)]

    def rand_proj(vocab: int, h: int) -> list[list[float]]:
        s = 1.0 / math.sqrt(h)
        return [[rng.gauss(0.0, s) for _ in range(h)] for _ in range(vocab)]

    edge_results: list[dict[str, Any]] = []
    all_passed = True

    # 1. batch_size=1 decode
    h1, v1 = 32, 24
    w1 = [1.0] * h1
    p1 = rand_proj(v1, h1)
    x1 = rand_3d(1, 1, h1)
    r1 = _pure_py_rms_norm_proj(x1, w1, p1)
    c1 = _pure_py_rms_norm_proj(x1, w1, p1)
    res1 = evaluate_logit_parity(r1, c1, targets=[2], thresholds=thresholds)
    edge_results.append({"name": "batch1_decode", "expected": "PASS", **res1})
    all_passed = all_passed and (res1["verdict"] == "PASS")

    # 2. Non-contiguous / transposed tensor input
    raw2 = rand_3d(2, h1, 4)
    x2_t = [[[raw2[b][j][t] for j in range(h1)] for t in range(4)] for b in range(2)]
    r2 = _pure_py_rms_norm_proj(x2_t, w1, p1)
    c2 = _pure_py_rms_norm_proj(x2_t, w1, p1)
    res2 = evaluate_logit_parity(r2, c2, targets=[i % v1 for i in range(8)], thresholds=thresholds)
    edge_results.append({"name": "non_contiguous_transposed", "expected": "PASS", **res2})
    all_passed = all_passed and (res2["verdict"] == "PASS")

    # 3. Prime / unaligned shape (seq_len=13, hidden=131)
    h3, v3 = 131, 29
    w3 = [1.0] * h3
    p3 = rand_proj(v3, h3)
    x3 = rand_3d(1, 13, h3)
    r3 = _pure_py_rms_norm_proj(x3, w3, p3)
    c3 = _pure_py_rms_norm_proj(x3, w3, p3)
    res3 = evaluate_logit_parity(r3, c3, targets=[i % v3 for i in range(13)], thresholds=thresholds)
    edge_results.append({"name": "prime_unaligned_seq13_hidden131", "expected": "PASS", **res3})
    all_passed = all_passed and (res3["verdict"] == "PASS")

    # 4. Long-context KV slice boundary simulation
    step, ctx, hd = 32, 71, 16
    cap = ((ctx + step - 1) // step) * step
    q = [rng.gauss(0.0, 1.0) for _ in range(hd)]
    k_list = [[rng.gauss(0.0, 1.0) for _ in range(hd)] for _ in range(ctx)]
    k_buf = [[0.0] * hd for _ in range(cap)]
    for i in range(ctx):
        k_buf[i] = list(k_list[i])
    scale = 1.0 / math.sqrt(hd)
    scores_ref = [[math.fsum(q[d] * k_list[t][d] for d in range(hd)) * scale for t in range(ctx)]]
    scores_cand = [[math.fsum(q[d] * k_buf[t][d] for d in range(hd)) * scale for t in range(ctx)]]
    res4 = evaluate_logit_parity(scores_ref, scores_cand, targets=[0], thresholds=thresholds)
    edge_results.append({"name": "long_context_kv_slice_boundary", "expected": "PASS", **res4})
    all_passed = all_passed and (res4["verdict"] == "PASS")

    # 5. Large-magnitude overflow test (values ~500.0; verifies FP64/FP32 accumulation finite)
    x5 = rand_3d(1, 4, h1, scale=500.0)
    r5 = _pure_py_rms_norm_proj(x5, w1, p1)
    c5 = _pure_py_rms_norm_proj(x5, w1, p1)
    res5 = evaluate_logit_parity(r5, c5, targets=[0, 1, 2, 3], thresholds=thresholds)
    edge_results.append({"name": "fp16_large_magnitude_fp32_accum", "expected": "PASS", **res5})
    all_passed = all_passed and (res5["verdict"] == "PASS")

    # 6. Negative fail-closed check (injected logit perturbation MUST fail)
    c6_bad = [[[v + (2.5 if idx == 0 else 0.0) for idx, v in enumerate(row)] for row in b] for b in c1]
    res6 = evaluate_logit_parity(r1, c6_bad, targets=[2], thresholds=thresholds)
    neg_ok = res6["verdict"] == "FAIL"
    edge_results.append(
        {
            "name": "negative_fail_closed_perturbation",
            "expected": "FAIL",
            "gate_rejected_bad_candidate": neg_ok,
            **res6,
        }
    )
    all_passed = all_passed and neg_ok

    return {
        "backend": "pure_python",
        "mlx_version": None,
        "dtype": dtype_name,
        "verdict": "PASS" if all_passed else "FAIL",
        "edge_cases": edge_results,
    }


def _run_callable_gate(
    ref_spec: str,
    cand_spec: str,
    dtype_name: str,
    thresholds: dict[str, float],
    targets: list[int] | None,
) -> dict[str, Any]:
    ref_fn = _load_callable(ref_spec)
    cand_fn = _load_callable(cand_spec)

    sig = inspect.signature(ref_fn)
    positional_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    ]

    if not positional_params:
        r_out = ref_fn()
        c_out = cand_fn()
        res = evaluate_logit_parity(r_out, c_out, targets=targets, thresholds=thresholds)
        return {
            "backend": "mlx" if mx is not None else "pure_python",
            "ref_fn": ref_spec,
            "cand_fn": cand_spec,
            **res,
        }

    # Generate representative edge-case tensors for 1-arg callables
    cases: list[tuple[str, Any]] = []
    if mx is not None:
        dtype = _resolve_mlx_dtype(dtype_name)
        mx.random.seed(42)
        cases.append(("batch1_decode", mx.random.normal((1, 1, 128), dtype=dtype)))
        cases.append(("non_contiguous_transposed", mx.transpose(mx.random.normal((2, 128, 5), dtype=dtype), (0, 2, 1))))
        cases.append(("prime_unaligned_seq13_hidden131", mx.random.normal((1, 13, 131), dtype=dtype)))
        cases.append(("fp16_large_magnitude", mx.random.normal((1, 4, 128), dtype=dtype) * 500.0))
    else:
        rng = random.Random(42)
        cases.append(("batch1_decode", [[[rng.gauss(0.0, 1.0) for _ in range(32)]]]))
        cases.append(("prime_unaligned_seq13", [[[rng.gauss(0.0, 1.0) for _ in range(32)] for _ in range(13)]]))

    edge_results: list[dict[str, Any]] = []
    all_passed = True
    for name, inp in cases:
        r_out = ref_fn(inp)
        c_out = cand_fn(inp)
        res = evaluate_logit_parity(r_out, c_out, thresholds=thresholds)
        edge_results.append({"name": name, "expected": "PASS", **res})
        all_passed = all_passed and (res["verdict"] == "PASS")

    return {
        "backend": "mlx" if mx is not None else "pure_python",
        "ref_fn": ref_spec,
        "cand_fn": cand_spec,
        "verdict": "PASS" if all_passed else "FAIL",
        "edge_cases": edge_results,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mlx_quality_gate.py",
        description="Fail-closed Zero-Perplexity (delta-PPL) and logit-parity quality gate for MLX.",
    )
    parser.add_argument(
        "--mode",
        choices=("lossless", "lossy"),
        default="lossless",
        help="Quality gate strictness mode (default: lossless; lossy requires explicit opt-in).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in 6-case verification suite including negative fail-closed perturbation test.",
    )
    parser.add_argument("--ref-logits", metavar="PATH", default=None, help="Path to reference logits (.json/.npy/.safetensors).")
    parser.add_argument("--cand-logits", metavar="PATH", default=None, help="Path to candidate logits (.json/.npy/.safetensors).")
    parser.add_argument("--ref-fn", metavar="MODULE:FUNC", default=None, help="Reference callable MODULE:FUNC or FILE.py:FUNC.")
    parser.add_argument("--cand-fn", metavar="MODULE:FUNC", default=None, help="Candidate callable MODULE:FUNC or FILE.py:FUNC.")
    parser.add_argument("--targets", metavar="PATH", default=None, help="Path to target token IDs (.json/.npy) for PPL computation.")
    parser.add_argument("--ref-ppl", type=float, default=None, help="Precomputed reference perplexity.")
    parser.add_argument("--cand-ppl", type=float, default=None, help="Precomputed candidate perplexity.")

    parser.add_argument("--max-delta-ppl", type=float, default=None, help="Maximum allowed |cand_ppl - ref_ppl|.")
    parser.add_argument("--max-kl", type=float, default=None, help="Maximum allowed mean KL divergence.")
    parser.add_argument("--max-abs-err", type=float, default=None, help="Maximum allowed absolute logit error.")
    parser.add_argument("--min-top1", type=float, default=None, help="Minimum required greedy Top-1 match rate.")
    parser.add_argument("--min-top5", type=float, default=None, help="Minimum required Top-5 match rate.")
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
        help="Working dtype for --self-test and callable inputs (default: float16).",
    )
    parser.add_argument("--compact", action="store_true", help="Emit single-line compact JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    base_thresholds = dict(LOSSLESS_DEFAULTS if args.mode == "lossless" else LOSSY_DEFAULTS)
    if args.max_delta_ppl is not None:
        base_thresholds["max_delta_ppl"] = args.max_delta_ppl
    if args.max_kl is not None:
        base_thresholds["max_kl"] = args.max_kl
    if args.max_abs_err is not None:
        base_thresholds["max_abs_err"] = args.max_abs_err
    if args.min_top1 is not None:
        base_thresholds["min_top1"] = args.min_top1
    if args.min_top5 is not None:
        base_thresholds["min_top5"] = args.min_top5

    mode_tag = "lossless" if args.mode == "lossless" else "lossy_opt_in"

    try:
        targets = _flatten_targets(_load_tensor_file(args.targets)) if args.targets else None

        if args.self_test:
            if mx is not None:
                body = _run_self_test_mlx(args.dtype, base_thresholds)
            else:
                body = _run_self_test_python(args.dtype, base_thresholds)
        elif args.ref_logits or args.cand_logits:
            if not (args.ref_logits and args.cand_logits):
                raise ValueError("Both --ref-logits and --cand-logits must be provided together")
            ref_data = _load_tensor_file(args.ref_logits)
            cand_data = _load_tensor_file(args.cand_logits)
            body = evaluate_logit_parity(
                ref_data,
                cand_data,
                targets=targets,
                thresholds=base_thresholds,
                ref_ppl_override=args.ref_ppl,
                cand_ppl_override=args.cand_ppl,
            )
            body["backend"] = "mlx" if mx is not None else "pure_python"
        elif args.ref_fn or args.cand_fn:
            if not (args.ref_fn and args.cand_fn):
                raise ValueError("Both --ref-fn and --cand-fn must be provided together")
            body = _run_callable_gate(args.ref_fn, args.cand_fn, args.dtype, base_thresholds, targets)
        elif args.ref_ppl is not None or args.cand_ppl is not None:
            if args.ref_ppl is None or args.cand_ppl is None:
                raise ValueError("Both --ref-ppl and --cand-ppl must be provided together")
            body = _evaluate_ppl_only(args.ref_ppl, args.cand_ppl, base_thresholds)
            body["backend"] = "pure_python"
        else:
            raise ValueError(
                "Specify one evaluation input: --self-test, --ref-logits/--cand-logits, "
                "--ref-fn/--cand-fn, or --ref-ppl/--cand-ppl"
            )
    except Exception as exc:
        err_payload = {
            "schema_version": "1.0.0",
            "mode": mode_tag,
            "fail_closed": True,
            "verdict": "FAIL",
            "thresholds": base_thresholds,
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(err_payload, indent=None if args.compact else 2))
        return 1

    report = {
        "schema_version": "1.0.0",
        "mode": mode_tag,
        "fail_closed": True,
        "thresholds": base_thresholds,
        **body,
    }
    if args.compact:
        print(json.dumps(report, separators=(",", ":")))
    else:
        print(json.dumps(report, indent=2))

    return 0 if report.get("verdict") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
