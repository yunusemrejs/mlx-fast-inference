#!/usr/bin/env python3
"""Thermal-resistant MLX inference and kernel benchmark harness.

Implements explicit MLX synchronization boundaries (mx.eval + mx.synchronize),
warmup isolation, interleaved A/B rounds to resist Apple Silicon thermal drift,
memory telemetry via top-level mx.* APIs, optional wired-limit safety guardrails,
and roofline bandwidth utilization reporting.

Run in isolated mode:
    python3 -I scripts/mlx_bench.py --mode synthetic --warmup 2 --iters 5
    python3 -I scripts/mlx_bench.py --mode compare --rounds 5 --iters 10

Author: Yunus Emre Kara
License: MIT
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except Exception:
    mx = None

GIB = 1024 * 1024 * 1024
MIB = 1024 * 1024

APPLE_SILICON_BANDWIDTH_GBS: dict[str, float] = {
    "Apple M1": 68.25,
    "Apple M1 Pro": 200.0,
    "Apple M1 Max": 400.0,
    "Apple M1 Ultra": 800.0,
    "Apple M2": 100.0,
    "Apple M2 Pro": 200.0,
    "Apple M2 Max": 400.0,
    "Apple M2 Ultra": 800.0,
    "Apple M3": 100.0,
    "Apple M3 Pro": 150.0,
    "Apple M3 Max": 400.0,
    "Apple M3 Ultra": 819.0,
    "Apple M4": 120.0,
    "Apple M4 Pro": 273.0,
    "Apple M4 Max": 546.0,
    "Apple M5": 153.6,
    "Apple M5 Pro": 307.2,
    "Apple M5 Max": 614.4,
}


def _detect_local_chip_and_bandwidth() -> tuple[str | None, float | None, str]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None, None, "unknown"
    chip = None
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            chip = proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        chip = None

    if not chip:
        return None, None, "unknown"

    match = re.search(r"\b(Apple\s+M\d+(?:\s+(?:Pro|Max|Ultra))?)\b", chip, re.IGNORECASE)
    if not match:
        return chip, None, "unknown"
    normalized = " ".join(
        t.capitalize() if t.lower() in {"apple", "pro", "max", "ultra"} else t.upper()
        for t in match.group(1).split()
    )
    bw = APPLE_SILICON_BANDWIDTH_GBS.get(normalized)
    return chip, bw, ("lookup_table" if bw is not None else "unknown")


def _parse_shape(shape_str: str) -> tuple[int, ...]:
    parts = [p.strip() for p in shape_str.split(",") if p.strip()]
    if not parts:
        raise ValueError("Shape must contain at least one positive integer")
    dims: list[int] = []
    for part in parts:
        val = int(part)
        if val <= 0:
            raise ValueError(f"Shape dimension must be > 0, got {val}")
        dims.append(val)
    return tuple(dims)


def _resolve_mlx_dtype(dtype_name: str) -> tuple[Any, int]:
    if mx is None:
        raise RuntimeError("mlx is not available")
    table = {
        "float16": (mx.float16, 2),
        "bfloat16": (mx.bfloat16, 2),
        "float32": (mx.float32, 4),
    }
    if dtype_name not in table:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return table[dtype_name]


def _sync_result(result: Any) -> None:
    """Force full MLX graph evaluation and GPU completion."""
    if mx is None:
        return
    if result is not None:
        if isinstance(result, (tuple, list)):
            arrays = [item for item in result if isinstance(item, mx.array)]
            if arrays:
                mx.eval(*arrays)
        elif isinstance(result, dict):
            arrays = [item for item in result.values() if isinstance(item, mx.array)]
            if arrays:
                mx.eval(*arrays)
        elif isinstance(result, mx.array):
            mx.eval(result)
    mx.synchronize()


def _summarize_timings_ms(samples_ms: list[float]) -> dict[str, Any]:
    if not samples_ms:
        return {
            "count": 0,
            "min_ms": None,
            "median_ms": None,
            "mean_ms": None,
            "p95_ms": None,
            "max_ms": None,
            "stdev_ms": None,
            "cv_pct": None,
        }
    ordered = sorted(samples_ms)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    mean_v = statistics.fmean(ordered)
    stdev_v = statistics.stdev(ordered) if n >= 2 else 0.0
    cv_pct = (stdev_v / mean_v * 100.0) if mean_v > 0 else 0.0
    return {
        "count": n,
        "min_ms": round(ordered[0], 4),
        "median_ms": round(statistics.median(ordered), 4),
        "mean_ms": round(mean_v, 4),
        "p95_ms": round(ordered[p95_idx], 4),
        "max_ms": round(ordered[-1], 4),
        "stdev_ms": round(stdev_v, 4),
        "cv_pct": round(cv_pct, 2),
    }


def _load_callable(spec: str) -> Callable[..., Any]:
    """Load MODULE:FUNC or /path/to/file.py:FUNC without resolving venv symlinks."""
    if ":" not in spec:
        raise ValueError(f"Callable spec must be MODULE:FUNC or FILE.py:FUNC, got {spec!r}")
    mod_ref, func_name = spec.rsplit(":", 1)
    if not mod_ref or not func_name:
        raise ValueError(f"Invalid callable spec: {spec!r}")

    if mod_ref.endswith(".py") or "/" in mod_ref:
        file_path = Path(mod_ref).expanduser().absolute()
        if not file_path.is_file():
            raise FileNotFoundError(f"Python file not found: {file_path}")
        mod_name = f"_mlx_bench_target_{abs(hash(str(file_path)))}"
        mod_spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load module spec from {file_path}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_ref)

    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise TypeError(f"Target '{func_name}' in '{mod_ref}' is not callable")
    return fn


def _bind_callable_input(
    fn: Callable[..., Any],
    shared_input: Any | None,
    shape: tuple[int, ...],
    dtype_name: str,
) -> tuple[Callable[[], Any], Any | None]:
    """Bind a pre-evaluated input tensor if fn expects 1 required positional arg."""
    required_pos = 0
    try:
        sig = inspect.signature(fn)
        required_pos = sum(
            1
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        )
    except (ValueError, TypeError):
        required_pos = 0

    if required_pos == 0:
        return fn, shared_input
    if required_pos == 1:
        assert mx is not None
        if shared_input is None:
            dtype, _ = _resolve_mlx_dtype(dtype_name)
            shared_input = mx.random.normal(shape, dtype=dtype)
            mx.eval(shared_input)
            mx.synchronize()
        bound_x = shared_input
        return (lambda _fn=fn, _x=bound_x: _fn(_x)), shared_input
    raise ValueError(
        f"Benchmark callable must accept 0 or 1 required positional arguments, got {required_pos}"
    )


def _time_callable(fn: Callable[[], Any], warmup: int, iters: int) -> list[float]:
    """Run warmup steps followed by synchronized timed iterations (milliseconds)."""
    for _ in range(warmup):
        _sync_result(fn())

    samples_ms: list[float] = []
    if mx is not None:
        mx.synchronize()
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        _sync_result(out)
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000.0)
    return samples_ms


def _run_interleaved_ab(
    baseline_fn: Callable[[], Any],
    candidate_fn: Callable[[], Any],
    warmup: int,
    iters: int,
    rounds: int,
) -> dict[str, Any]:
    """Interleave A/B execution rounds (alternating A->B and B->A) to defeat thermal drift."""
    for _ in range(warmup):
        _sync_result(baseline_fn())
        _sync_result(candidate_fn())

    base_samples: list[float] = []
    cand_samples: list[float] = []
    round_summaries: list[dict[str, Any]] = []

    if mx is not None:
        mx.synchronize()

    for rnd in range(rounds):
        order = ("baseline_first" if rnd % 2 == 0 else "candidate_first")
        r_base: list[float] = []
        r_cand: list[float] = []

        sequence = (
            [("baseline", baseline_fn, r_base), ("candidate", candidate_fn, r_cand)]
            if order == "baseline_first"
            else [("candidate", candidate_fn, r_cand), ("baseline", baseline_fn, r_base)]
        )

        for _, fn, bucket in sequence:
            for _ in range(iters):
                t0 = time.perf_counter()
                out = fn()
                _sync_result(out)
                t1 = time.perf_counter()
                bucket.append((t1 - t0) * 1000.0)

        base_samples.extend(r_base)
        cand_samples.extend(r_cand)
        b_med = statistics.median(r_base)
        c_med = statistics.median(r_cand)
        round_summaries.append(
            {
                "round": rnd + 1,
                "order": order,
                "baseline_median_ms": round(b_med, 4),
                "candidate_median_ms": round(c_med, 4),
                "round_speedup": round(b_med / c_med, 4) if c_med > 0 else None,
            }
        )

    base_stats = _summarize_timings_ms(base_samples)
    cand_stats = _summarize_timings_ms(cand_samples)
    b_med_all = base_stats["median_ms"]
    c_med_all = cand_stats["median_ms"]
    speedup = round(b_med_all / c_med_all, 4) if (b_med_all and c_med_all and c_med_all > 0) else None
    delta_pct = round(((b_med_all - c_med_all) / b_med_all) * 100.0, 2) if (b_med_all and c_med_all) else None

    thermal_warning = bool(
        (base_stats["cv_pct"] is not None and base_stats["cv_pct"] > 5.0)
        or (cand_stats["cv_pct"] is not None and cand_stats["cv_pct"] > 5.0)
    )

    return {
        "rounds": rounds,
        "iters_per_round": iters,
        "interleave_pattern": "AB / BA alternating",
        "baseline": base_stats,
        "candidate": cand_stats,
        "speedup_ratio": speedup,
        "latency_reduction_pct": delta_pct,
        "thermal_variance_warning": thermal_warning,
        "round_breakdown": round_summaries,
    }


def _apply_wired_limit_guard(wired_limit_gb: float | None) -> tuple[int | None, int | None, str | None]:
    """Validate and apply mx.set_wired_limit strictly below working set and RAM limits."""
    if wired_limit_gb is None:
        return None, None, None
    if mx is None:
        return None, None, "mlx is not available; cannot apply --wired-limit-gb"
    if wired_limit_gb <= 0:
        return None, None, "--wired-limit-gb must be strictly positive"

    req_bytes = int(wired_limit_gb * GIB)
    dev_info = mx.device_info() if hasattr(mx, "device_info") else {}
    max_rec = dev_info.get("max_recommended_working_set_size")
    mem_size = dev_info.get("memory_size")

    if isinstance(max_rec, int) and max_rec > 0 and req_bytes >= max_rec:
        return (
            None,
            None,
            f"Refused --wired-limit-gb={wired_limit_gb}: requested {req_bytes} B >= "
            f"max_recommended_working_set_size ({max_rec} B / {max_rec / GIB:.2f} GiB)",
        )
    if isinstance(mem_size, int) and mem_size > 0 and req_bytes >= mem_size:
        return (
            None,
            None,
            f"Refused --wired-limit-gb={wired_limit_gb}: requested {req_bytes} B >= "
            f"device memory_size ({mem_size} B / {mem_size / GIB:.2f} GiB)",
        )
    if not hasattr(mx, "set_wired_limit"):
        return None, None, "mx.set_wired_limit is not available in this MLX build"

    prev = mx.set_wired_limit(req_bytes)
    return req_bytes, int(prev) if isinstance(prev, int) else 0, None


def _run_synthetic_suite(
    shape: tuple[int, ...],
    dtype_name: str,
    warmup: int,
    iters: int,
    prompt_tokens: int,
    decode_tokens: int,
    active_weight_bytes_override: int | None,
    kv_read_bytes_override: int | None,
    bandwidth_gbps: float | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run live MLX Metal prefill (GEMM) and decode (RMSNorm + MatVec) benchmarks."""
    assert mx is not None
    dtype, bpe = _resolve_mlx_dtype(dtype_name)

    if len(shape) == 3:
        batch, k_dim, n_dim = shape
    elif len(shape) == 2:
        batch, k_dim, n_dim = 1, shape[0], shape[1]
    else:
        batch, k_dim, n_dim = 1, shape[0], shape[0]

    # Allocate synthetic weights in nn.Linear row-major [N, K] layout (coalesced GEMV reads).
    # Use a bank of 8 projection matrices for decode so weight streaming dominates launch overhead.
    decode_layers = 8
    w_prefill = mx.random.normal((n_dim, k_dim), dtype=dtype) * 0.02
    norm_w = mx.ones((k_dim,), dtype=dtype)
    x_prefill = mx.random.normal((batch, prompt_tokens, k_dim), dtype=dtype)

    w_decode_bank = [mx.random.normal((n_dim, k_dim), dtype=dtype) * 0.02 for _ in range(decode_layers)]
    x_decode = mx.random.normal((batch, 1, k_dim), dtype=dtype)

    mx.eval(w_prefill, norm_w, x_prefill, x_decode, *w_decode_bank)
    mx.synchronize()

    def prefill_step() -> Any:
        h = mx.fast.rms_norm(x_prefill, norm_w, 1e-5)
        return mx.matmul(h, w_prefill.T)

    def decode_step() -> Any:
        h = x_decode
        for w_mat in w_decode_bank:
            h_norm = mx.fast.rms_norm(h, norm_w, 1e-5)
            h = mx.matmul(h_norm, w_mat.T)
            if n_dim != k_dim:
                h = x_decode
        return h

    prefill_ms = _time_callable(prefill_step, warmup=warmup, iters=iters)
    prefill_stats = _summarize_timings_ms(prefill_ms)

    # Measure steady-state decode over decode_tokens steps (executed per timed sample)
    decode_step_ms_samples = _time_callable(decode_step, warmup=warmup, iters=iters)
    decode_stats = _summarize_timings_ms(decode_step_ms_samples)

    # Compute synthetic decode sequence total time estimate for decode_tokens
    dec_med_ms = decode_stats["median_ms"] or 0.0
    prefill_med_ms = prefill_stats["median_ms"] or 0.0

    prefill_tok_s = (
        round((batch * prompt_tokens) / (prefill_med_ms / 1000.0), 2)
        if prefill_med_ms > 0
        else None
    )
    decode_tok_s = (
        round(batch / (dec_med_ms / 1000.0), 2)
        if dec_med_ms > 0
        else None
    )

    measured_active_bytes = (
        active_weight_bytes_override
        if active_weight_bytes_override is not None
        else (decode_layers * k_dim * n_dim * bpe)
    )
    kv_bytes = kv_read_bytes_override if kv_read_bytes_override is not None else 0
    total_step_bytes = measured_active_bytes + kv_bytes

    achieved_bw_gbs = (
        round((total_step_bytes / (dec_med_ms / 1000.0)) / 1e9, 2)
        if dec_med_ms > 0
        else None
    )
    theoretical_ceiling_tok_s = (
        round((bandwidth_gbps * 1e9) / max(total_step_bytes, 1), 2)
        if bandwidth_gbps
        else None
    )
    bw_util_pct = (
        round((achieved_bw_gbs / bandwidth_gbps) * 100.0, 2)
        if (achieved_bw_gbs is not None and bandwidth_gbps and bandwidth_gbps > 0)
        else None
    )

    results = {
        "prefill": {
            "workload": f"mx.fast.rms_norm + mx.matmul([{batch}, {prompt_tokens}, {k_dim}] x [{k_dim}, {n_dim}])",
            "prompt_tokens": prompt_tokens,
            "ttft_ms": prefill_stats,
            "prefill_tok_s": prefill_tok_s,
        },
        "decode": {
            "workload": f"{decode_layers}x (mx.fast.rms_norm + matvec [{batch}, 1, {k_dim}] x [{k_dim}, {n_dim}])",
            "decode_tokens_projection": decode_tokens,
            "step_ms": decode_stats,
            "decode_tok_s": decode_tok_s,
            "projected_decode_total_ms": round(dec_med_ms * decode_tokens, 2),
        },
    }

    roofline = {
        "active_weight_bytes": measured_active_bytes,
        "kv_read_bytes": kv_bytes,
        "total_decode_step_bytes": total_step_bytes,
        "hardware_bandwidth_gbps": bandwidth_gbps,
        "achieved_bandwidth_gbs": achieved_bw_gbs,
        "theoretical_ceiling_tok_s": theoretical_ceiling_tok_s,
        "bandwidth_utilization_pct": bw_util_pct,
    }
    return results, roofline


def _build_default_compare_pair(shape: tuple[int, ...], dtype_name: str) -> tuple[Callable[[], Any], Callable[[], Any], str, str]:
    """Built-in A/B comparison: manual unfused RMSNorm vs fused mx.fast.rms_norm."""
    assert mx is not None
    dtype, _ = _resolve_mlx_dtype(dtype_name)
    x = mx.random.normal(shape, dtype=dtype)
    w = mx.ones((shape[-1],), dtype=dtype)
    mx.eval(x, w)
    mx.synchronize()

    def baseline_unfused() -> Any:
        x_f32 = x.astype(mx.float32)
        var = mx.mean(x_f32 * x_f32, axis=-1, keepdims=True)
        normed = x_f32 * mx.rsqrt(var + 1e-5)
        return normed.astype(dtype) * w

    def candidate_fused() -> Any:
        return mx.fast.rms_norm(x, w, 1e-5)

    return baseline_unfused, candidate_fused, "builtin:unfused_rms_norm", "builtin:mx.fast.rms_norm"


def _memory_telemetry() -> dict[str, Any]:
    if mx is None:
        return {"active_bytes": None, "peak_bytes": None, "cache_bytes": None, "peak_mb": None}
    active = mx.get_active_memory() if hasattr(mx, "get_active_memory") else None
    peak = mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else None
    cache = mx.get_cache_memory() if hasattr(mx, "get_cache_memory") else None
    return {
        "active_bytes": active,
        "peak_bytes": peak,
        "cache_bytes": cache,
        "active_mb": round(active / MIB, 2) if isinstance(active, int) else None,
        "peak_mb": round(peak / MIB, 2) if isinstance(peak, int) else None,
        "cache_mb": round(cache / MIB, 2) if isinstance(cache, int) else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mlx_bench.py",
        description="Thermal-resistant MLX GPU benchmark harness with explicit sync and roofline telemetry.",
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "callable", "compare"),
        default="synthetic",
        help="Benchmark mode (default: synthetic).",
    )
    parser.add_argument("--fn", default=None, help="Callable target MODULE:FUNC or FILE.py:FUNC (for --mode callable).")
    parser.add_argument("--baseline", default=None, help="Baseline MODULE:FUNC (for --mode compare).")
    parser.add_argument("--candidate", default=None, help="Candidate MODULE:FUNC (for --mode compare).")
    parser.add_argument("--shape", default="1,2048,2048", help="Comma-separated tensor shape (default: 1,2048,2048).")
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
        help="Tensor dtype (default: float16).",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations before timing (default: 5).")
    parser.add_argument("--iters", type=int, default=20, help="Timed iterations per run/round (default: 20).")
    parser.add_argument("--rounds", type=int, default=5, help="Interleaved A/B rounds in compare mode (default: 5).")
    parser.add_argument("--prompt-tokens", type=int, default=512, help="Prefill prompt tokens in synthetic mode (default: 512).")
    parser.add_argument("--decode-tokens", type=int, default=128, help="Decode token projection count (default: 128).")
    parser.add_argument("--active-weight-bytes", type=int, default=None, help="Override active weight bytes for roofline math.")
    parser.add_argument("--kv-read-bytes", type=int, default=None, help="Override KV read bytes per step for roofline math.")
    parser.add_argument("--bandwidth-gbps", type=float, default=None, help="Override hardware memory bandwidth in GB/s.")
    parser.add_argument(
        "--wired-limit-gb",
        type=float,
        default=None,
        help="Optional mx.set_wired_limit() in GiB (strictly < max_recommended_working_set_size).",
    )
    parser.add_argument("--compact", action="store_true", help="Emit single-line compact JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.warmup < 0 or args.iters <= 0 or args.rounds <= 0:
        print(json.dumps({"error": "--warmup must be >= 0; --iters and --rounds must be > 0"}), file=sys.stderr)
        return 1
    if args.prompt_tokens <= 0 or args.decode_tokens <= 0:
        print(json.dumps({"error": "--prompt-tokens and --decode-tokens must be > 0"}), file=sys.stderr)
        return 1

    try:
        shape = _parse_shape(args.shape)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    if mx is None:
        payload = {
            "schema_version": "1.0.0",
            "mode": args.mode,
            "mlx_available": False,
            "error": "mlx.core is not importable in this Python environment; GPU benchmark requires Apple Silicon + MLX.",
        }
        print(json.dumps(payload, indent=None if args.compact else 2))
        return 1

    chip, detected_bw, bw_source = _detect_local_chip_and_bandwidth()
    bw_gbps = float(args.bandwidth_gbps) if args.bandwidth_gbps is not None else detected_bw
    if args.bandwidth_gbps is not None:
        bw_source = "cli_override"

    wired_bytes, prev_wired, wired_err = _apply_wired_limit_guard(args.wired_limit_gb)
    if wired_err is not None:
        print(json.dumps({"error": wired_err}), file=sys.stderr)
        return 1

    try:
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

        dev_info = mx.device_info() if hasattr(mx, "device_info") else None
        roofline: dict[str, Any] | None = None
        results: dict[str, Any]

        if args.mode == "synthetic":
            results, roofline = _run_synthetic_suite(
                shape=shape,
                dtype_name=args.dtype,
                warmup=args.warmup,
                iters=args.iters,
                prompt_tokens=args.prompt_tokens,
                decode_tokens=args.decode_tokens,
                active_weight_bytes_override=args.active_weight_bytes,
                kv_read_bytes_override=args.kv_read_bytes,
                bandwidth_gbps=bw_gbps,
            )
        elif args.mode == "callable":
            if not args.fn:
                print(json.dumps({"error": "--fn MODULE:FUNC is required for --mode callable"}), file=sys.stderr)
                return 1
            raw_fn = _load_callable(args.fn)
            fn, _ = _bind_callable_input(raw_fn, None, shape, args.dtype)
            samples = _time_callable(fn, warmup=args.warmup, iters=args.iters)
            stats = _summarize_timings_ms(samples)
            results = {
                "target": args.fn,
                "timings": stats,
            }
            if args.active_weight_bytes is not None and stats["median_ms"]:
                kv_b = args.kv_read_bytes or 0
                total_b = args.active_weight_bytes + kv_b
                achieved = round((total_b / (stats["median_ms"] / 1000.0)) / 1e9, 2)
                roofline = {
                    "active_weight_bytes": args.active_weight_bytes,
                    "kv_read_bytes": kv_b,
                    "total_decode_step_bytes": total_b,
                    "hardware_bandwidth_gbps": bw_gbps,
                    "achieved_bandwidth_gbs": achieved,
                    "theoretical_ceiling_tok_s": (
                        round((bw_gbps * 1e9) / max(total_b, 1), 2) if bw_gbps else None
                    ),
                    "bandwidth_utilization_pct": round((achieved / bw_gbps) * 100.0, 2) if bw_gbps else None,
                }
        else:
            if args.baseline and args.candidate:
                raw_base = _load_callable(args.baseline)
                raw_cand = _load_callable(args.candidate)
                base_fn, shared_x = _bind_callable_input(raw_base, None, shape, args.dtype)
                cand_fn, _ = _bind_callable_input(raw_cand, shared_x, shape, args.dtype)
                base_label, cand_label = args.baseline, args.candidate
            elif not args.baseline and not args.candidate:
                base_fn, cand_fn, base_label, cand_label = _build_default_compare_pair(shape, args.dtype)
            else:
                print(
                    json.dumps({"error": "Specify both --baseline and --candidate (or neither for built-in A/B demo)"}),
                    file=sys.stderr,
                )
                return 1
            comp = _run_interleaved_ab(
                base_fn,
                cand_fn,
                warmup=args.warmup,
                iters=args.iters,
                rounds=args.rounds,
            )
            results = {
                "baseline_target": base_label,
                "candidate_target": cand_label,
                "comparison": comp,
            }
            if args.active_weight_bytes is not None:
                kv_b = args.kv_read_bytes or 0
                total_b = args.active_weight_bytes + kv_b
                b_med = comp["baseline"]["median_ms"]
                c_med = comp["candidate"]["median_ms"]
                b_bw = round((total_b / (b_med / 1000.0)) / 1e9, 2) if b_med else None
                c_bw = round((total_b / (c_med / 1000.0)) / 1e9, 2) if c_med else None
                roofline = {
                    "active_weight_bytes": args.active_weight_bytes,
                    "kv_read_bytes": kv_b,
                    "total_decode_step_bytes": total_b,
                    "hardware_bandwidth_gbps": bw_gbps,
                    "theoretical_ceiling_tok_s": (
                        round((bw_gbps * 1e9) / max(total_b, 1), 2) if bw_gbps else None
                    ),
                    "baseline_achieved_bandwidth_gbs": b_bw,
                    "baseline_bandwidth_utilization_pct": (
                        round((b_bw / bw_gbps) * 100.0, 2) if (b_bw is not None and bw_gbps) else None
                    ),
                    "candidate_achieved_bandwidth_gbs": c_bw,
                    "candidate_bandwidth_utilization_pct": (
                        round((c_bw / bw_gbps) * 100.0, 2) if (c_bw is not None and bw_gbps) else None
                    ),
                }

        mem = _memory_telemetry()

        report: dict[str, Any] = {
            "schema_version": "1.0.0",
            "mode": args.mode,
            "benchmark_contract": {
                "sync_boundary": "mx.eval(output) + mx.synchronize()",
                "warmup_iters": args.warmup,
                "timed_iters": args.iters,
                "rounds": args.rounds if args.mode == "compare" else 1,
                "shape": list(shape),
                "dtype": args.dtype,
                "wired_limit_bytes": wired_bytes,
            },
            "hardware": {
                "chip": chip or (dev_info.get("device_name") if isinstance(dev_info, dict) else None),
                "device_info": dev_info,
                "bandwidth_gbps": bw_gbps,
                "bandwidth_source": bw_source,
            },
            "runtime": {
                "python_version": platform.python_version(),
                "mlx_version": getattr(mx, "__version__", None),
                "default_device": str(mx.default_device()),
            },
            "results": results,
            "roofline": roofline,
            "memory": mem,
        }

        if args.compact:
            print(json.dumps(report, separators=(",", ":")))
        else:
            print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    finally:
        if prev_wired is not None and mx is not None and hasattr(mx, "set_wired_limit"):
            try:
                mx.set_wired_limit(prev_wired)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
