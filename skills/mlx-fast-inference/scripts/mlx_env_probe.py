#!/usr/bin/env python3
"""Apple Silicon hardware and MLX runtime environment probe.

Collects macOS hardware specs (chip, core counts, unified memory, memory bandwidth),
MLX runtime capabilities (top-level memory APIs, mx.fast.* primitives, quantization
modes, Neural Accelerator / NAX gating, wired-limit safety ceiling), and optional
virtual-environment inspection without external dependencies.

Run in isolated mode:
    python3 -I scripts/mlx_env_probe.py [--compact] [--check-venv PATH]

Author: Yunus Emre Kara
License: MIT
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except Exception:
    mx = None


# Official / documented Apple Silicon unified memory bandwidth table (GB/s).
# For chips with binned memory bus widths (M3 Max, M4 Max, M5 Max), GPU core count
# disambiguates the lower-bus vs full-bus SKU when system_profiler reports sppci_cores.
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

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str | None:
    """Run a read-only system probe command safely with timeout."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return out if out else None


def _sysctl_str(key: str) -> str | None:
    return _run_cmd(["sysctl", "-n", key], timeout=3.0)


def _sysctl_int(key: str) -> int | None:
    raw = _sysctl_str(key)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_version_tuple(version_str: str | None) -> tuple[int, ...] | None:
    if not version_str:
        return None
    parts: list[int] = []
    for token in version_str.strip().split("."):
        match = re.match(r"^(\d+)", token)
        if not match:
            break
        parts.append(int(match.group(1)))
    return tuple(parts) if parts else None


def _probe_display_gpu() -> dict[str, Any]:
    """Query GPU core count and Metal family support from system_profiler on macOS."""
    result: dict[str, Any] = {
        "gpu_name": None,
        "gpu_cores": None,
        "metal_support": None,
    }
    raw = _run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout=8.0)
    if not raw:
        return result
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return result
    displays = payload.get("SPDisplaysDataType")
    if not isinstance(displays, list):
        return result
    for entry in displays:
        if not isinstance(entry, dict):
            continue
        name = entry.get("_name") or entry.get("sppci_model")
        if name and result["gpu_name"] is None:
            result["gpu_name"] = str(name)
        cores_raw = entry.get("sppci_cores")
        if cores_raw is not None and result["gpu_cores"] is None:
            try:
                result["gpu_cores"] = int(str(cores_raw).strip())
            except ValueError:
                pass
        metal = entry.get("spdisplays_mtlgpufamilysupport")
        if metal and result["metal_support"] is None:
            result["metal_support"] = str(metal)
    return result


def lookup_apple_silicon_bandwidth(
    chip_name: str | None,
    gpu_cores: int | None = None,
) -> tuple[float | None, str, str | None]:
    """Return (bandwidth_gbs, source, notes) for an Apple Silicon chip."""
    if not chip_name:
        return None, "unknown", None

    # Normalize chip string like "Apple M3 Max" from brand strings
    match = re.search(r"\b(Apple\s+M\d+(?:\s+(?:Pro|Max|Ultra))?)\b", chip_name, re.IGNORECASE)
    if not match:
        return None, "unknown", f"Unrecognized chip string: {chip_name}"

    normalized = " ".join(
        token.capitalize() if token.lower() in {"apple", "pro", "max", "ultra"} else token.upper()
        for token in match.group(1).split()
    )

    # Disambiguate binned memory-bus Max variants when GPU core count is available.
    if normalized == "Apple M3 Max" and gpu_cores is not None and gpu_cores <= 30:
        return 300.0, "lookup_table", "Binned 30-core GPU M3 Max (300 GB/s bus)"
    if normalized == "Apple M4 Max" and gpu_cores is not None and gpu_cores <= 32:
        return 410.0, "lookup_table", "Binned 32-core GPU M4 Max (410 GB/s bus)"
    if normalized == "Apple M5 Max" and gpu_cores is not None and gpu_cores <= 32:
        return 460.8, "estimated", "Binned 32-core GPU M5 Max estimate (460.8 GB/s bus)"

    if normalized in APPLE_SILICON_BANDWIDTH_GBS:
        bw, source = APPLE_SILICON_BANDWIDTH_GBS[normalized]
        note = None
        if normalized in {"Apple M3 Max", "Apple M4 Max", "Apple M5 Max"} and gpu_cores is None:
            note = f"Assuming full memory-bus {normalized}; pass --bandwidth-gbps if binned SKU"
        return bw, source, note

    # Future Apple Silicon M-series fallback heuristic
    gen_match = re.search(r"Apple M(\d+)(?:\s+(Pro|Max|Ultra))?", normalized)
    if gen_match:
        tier = (gen_match.group(2) or "Base").lower()
        tier_default = {"base": 150.0, "pro": 300.0, "max": 600.0, "ultra": 1000.0}.get(tier, 150.0)
        return tier_default, "estimated", f"Estimated bandwidth for newer chip {normalized}"

    return None, "unknown", None


def _parse_gpu_arch(arch_str: str | None) -> tuple[int | None, str | None]:
    """Parse Apple GPU architecture string such as 'applegpu_g13s' -> (13, 's')."""
    if not arch_str:
        return None, None
    match = re.search(r"g(\d+)([a-z]*)$", arch_str.strip().lower())
    if not match:
        return None, None
    return int(match.group(1)), match.group(2) or ""


def _evaluate_nax_support(
    macos_tuple: tuple[int, ...] | None,
    gpu_arch: str | None,
) -> tuple[bool, str]:
    """Check M5 Neural Accelerator (NAX) eligibility per MLX gating rules.

    Requires BOTH macOS >= 26.2 AND GPU architecture gen >= 17 (>= 18 if arch ends in 'p').
    """
    gen, suffix = _parse_gpu_arch(gpu_arch)
    if macos_tuple is None:
        return False, "Unavailable: not running on macOS"
    major = macos_tuple[0] if len(macos_tuple) >= 1 else 0
    minor = macos_tuple[1] if len(macos_tuple) >= 2 else 0
    os_ok = (major, minor) >= (26, 2)
    if gen is None:
        return False, f"Unavailable: could not parse GPU architecture ({gpu_arch!r})"
    min_gen = 18 if suffix == "p" else 17
    gen_ok = gen >= min_gen
    if os_ok and gen_ok:
        return True, f"Supported: macOS {major}.{minor} >= 26.2 and GPU gen {gen}{suffix} >= {min_gen}"
    reasons: list[str] = []
    if not os_ok:
        reasons.append(f"macOS {major}.{minor} < 26.2")
    if not gen_ok:
        reasons.append(f"GPU arch {gpu_arch} (gen {gen}) < required gen {min_gen}")
    return False, "Unavailable: " + "; ".join(reasons)


def _probe_optional_package(module_name: str, dist_name: str | None = None) -> dict[str, Any]:
    spec = None
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError, ModuleNotFoundError):
        spec = None
    if spec is None:
        return {"installed": False, "version": None}
    version = None
    pkg = dist_name or module_name.split(".")[0].replace("_", "-")
    for candidate in (pkg, module_name.split(".")[0]):
        try:
            version = importlib.metadata.version(candidate)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"installed": True, "version": version}


def _probe_quantization_modes() -> dict[str, Any]:
    """Probe MLX quantization mode support and return arities on a tiny tensor."""
    modes: dict[str, Any] = {}
    if mx is None or not hasattr(mx, "quantize"):
        for mode in ("affine", "mxfp4", "mxfp8", "nvfp4"):
            modes[mode] = {"supported": False, "return_arity": None}
        return modes

    # Tiny tensor divisible by 64 so affine(64), mxfp4(32), mxfp8(32), nvfp4(16) all apply.
    probe_w = mx.zeros((1, 64), dtype=mx.float16)
    mx.eval(probe_w)

    pending_eval: list[Any] = []
    for mode in ("affine", "mxfp4", "mxfp8", "nvfp4"):
        try:
            res = mx.quantize(probe_w, mode=mode)
            if isinstance(res, (tuple, list)):
                pending_eval.extend(res)
                arity = len(res)
            else:
                pending_eval.append(res)
                arity = 1
            modes[mode] = {"supported": True, "return_arity": arity}
        except Exception as exc:
            modes[mode] = {
                "supported": False,
                "return_arity": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    if pending_eval:
        mx.eval(*pending_eval)
    return modes


def _probe_mlx(macos_tuple: tuple[int, ...] | None, unified_mem_bytes: int | None) -> dict[str, Any]:
    """Probe MLX installation, Metal device properties, and API capabilities."""
    optional_packages = {
        "mlx.nn": _probe_optional_package("mlx.nn", "mlx"),
        "mlx_lm": _probe_optional_package("mlx_lm", "mlx-lm"),
        "mlx_vlm": _probe_optional_package("mlx_vlm", "mlx-vlm"),
        "numpy": _probe_optional_package("numpy", "numpy"),
    }

    if mx is None:
        return {
            "available": False,
            "version": None,
            "default_device": None,
            "metal_available": False,
            "device_info": None,
            "gpu_arch": None,
            "gpu_arch_gen": None,
            "gpu_arch_variant": None,
            "nax_supported": False,
            "nax_reason": "Unavailable: mlx is not importable in this Python environment",
            "wired_limit_supported": False,
            "recommended_wired_limit_bytes": None,
            "recommended_wired_limit_gb": None,
            "capabilities": {
                "fast_ops": {},
                "memory_apis": {},
                "quantization_modes": _probe_quantization_modes(),
            },
            "memory_snapshot": None,
            "optional_packages": optional_packages,
        }

    metal_available = False
    try:
        metal_available = bool(mx.metal.is_available())
    except Exception:
        metal_available = False

    dev_info_raw: dict[str, Any] = {}
    if hasattr(mx, "device_info"):
        try:
            info = mx.device_info()
            if isinstance(info, dict):
                dev_info_raw = {str(k): v for k, v in info.items()}
        except Exception:
            dev_info_raw = {}

    gpu_arch = dev_info_raw.get("architecture")
    gpu_gen, gpu_variant = _parse_gpu_arch(str(gpu_arch) if gpu_arch is not None else None)
    nax_supported, nax_reason = _evaluate_nax_support(
        macos_tuple,
        str(gpu_arch) if gpu_arch is not None else None,
    )

    mac_major = macos_tuple[0] if macos_tuple and len(macos_tuple) >= 1 else 0
    wired_supported = bool(
        metal_available and mac_major >= 15 and hasattr(mx, "set_wired_limit")
    )

    max_rec_ws = dev_info_raw.get("max_recommended_working_set_size")
    dev_mem_size = dev_info_raw.get("memory_size") or unified_mem_bytes

    rec_wired_bytes: int | None = None
    if isinstance(max_rec_ws, int) and max_rec_ws > 0:
        cap = int(max_rec_ws * 0.90)
        if isinstance(dev_mem_size, int) and dev_mem_size > 0:
            # Stay conservatively strictly below both max_recommended_working_set_size and memory_size
            cap = min(cap, int(dev_mem_size * 0.72), dev_mem_size - 256 * MIB)
        cap = min(cap, max_rec_ws - MIB)
        cap = max(0, (cap // MIB) * MIB)
        if cap > 0:
            rec_wired_bytes = cap

    fast_obj = getattr(mx, "fast", None)
    fast_names = (
        "rms_norm",
        "layer_norm",
        "rope",
        "scaled_dot_product_attention",
        "metal_kernel",
        "cross_entropy",
        "gated_delta_update",
    )
    fast_ops = {
        name: bool(fast_obj is not None and hasattr(fast_obj, name))
        for name in fast_names
    }

    top_level_names = (
        "get_active_memory",
        "get_peak_memory",
        "get_cache_memory",
        "reset_peak_memory",
        "clear_cache",
        "set_wired_limit",
        "set_memory_limit",
        "set_cache_limit",
        "get_memory_limit",
        "device_info",
        "synchronize",
        "async_eval",
        "compile",
        "quantize",
        "quantized_matmul",
        "gather_qmm",
        "gather_mm",
    )
    memory_apis = {name: bool(hasattr(mx, name)) for name in top_level_names}

    quant_modes = _probe_quantization_modes()

    mem_snapshot: dict[str, int | None] = {
        "active_bytes": mx.get_active_memory() if hasattr(mx, "get_active_memory") else None,
        "peak_bytes": mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else None,
        "cache_bytes": mx.get_cache_memory() if hasattr(mx, "get_cache_memory") else None,
    }

    default_device_str = None
    try:
        default_device_str = str(mx.default_device())
    except Exception:
        default_device_str = None

    return {
        "available": True,
        "version": getattr(mx, "__version__", None),
        "default_device": default_device_str,
        "metal_available": metal_available,
        "device_info": dev_info_raw or None,
        "gpu_arch": str(gpu_arch) if gpu_arch is not None else None,
        "gpu_arch_gen": gpu_gen,
        "gpu_arch_variant": gpu_variant,
        "nax_supported": nax_supported,
        "nax_reason": nax_reason,
        "wired_limit_supported": wired_supported,
        "recommended_wired_limit_bytes": rec_wired_bytes,
        "recommended_wired_limit_gb": round(rec_wired_bytes / GIB, 2) if rec_wired_bytes else None,
        "memory_safety_note": (
            "Default MLX memory limit can reach ~1.5x max_recommended_working_set_size, "
            "risking macOS swap thrashing on 16 GB UMA Macs; keep active + cache within "
            "recommended_wired_limit_bytes."
        ),
        "capabilities": {
            "fast_ops": fast_ops,
            "memory_apis": memory_apis,
            "quantization_modes": quant_modes,
        },
        "memory_snapshot": mem_snapshot,
        "optional_packages": optional_packages,
    }


def _check_venv(venv_path_str: str) -> dict[str, Any]:
    """Inspect a virtual environment preserving symlink identity via .absolute()."""
    # CRITICAL: Use .absolute(), NEVER .resolve(), so venv/bin/python3 retains pyvenv.cfg identity.
    venv_dir = Path(venv_path_str).expanduser().absolute()
    pyvenv_cfg = venv_dir / "pyvenv.cfg"

    candidates = [
        venv_dir / "bin" / "python3",
        venv_dir / "bin" / "python",
        venv_dir / "Scripts" / "python.exe",
    ]
    python_path: Path | None = None
    for cand in candidates:
        if os.path.lexists(cand):
            python_path = cand.absolute()
            break

    info: dict[str, Any] = {
        "requested_path": venv_path_str,
        "venv_path": str(venv_dir),
        "exists": venv_dir.is_dir(),
        "has_pyvenv_cfg": pyvenv_cfg.is_file(),
        "python_executable": str(python_path) if python_path else None,
        "python_is_symlink": bool(python_path and os.path.islink(python_path)),
        "probe_ok": False,
        "python_version": None,
        "sys_prefix": None,
        "mlx_available": False,
        "mlx_version": None,
        "error": None,
    }

    if not info["exists"]:
        info["error"] = "Virtual environment directory does not exist"
        return info
    if python_path is None:
        info["error"] = "No python3/python executable found inside virtual environment"
        return info

    snippet = (
        "import json, platform, sys; "
        "out = {'python_version': platform.python_version(), 'sys_prefix': sys.prefix, "
        "'mlx_available': False, 'mlx_version': None}; "
        "\ntry:\n import mlx.core as mx\n out['mlx_available'] = True\n "
        "out['mlx_version'] = getattr(mx, '__version__', None)\nexcept Exception:\n pass\n"
        "print(json.dumps(out))"
    )
    try:
        proc = subprocess.run(
            [str(python_path), "-I", "-c", snippet],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout.strip())
            info["probe_ok"] = True
            info["python_version"] = parsed.get("python_version")
            info["sys_prefix"] = parsed.get("sys_prefix")
            info["mlx_available"] = bool(parsed.get("mlx_available"))
            info["mlx_version"] = parsed.get("mlx_version")
        else:
            info["error"] = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"

    return info


def probe_environment(check_venv: str | None = None) -> dict[str, Any]:
    """Collect complete hardware, Python, and MLX environment diagnostics."""
    sys_name = platform.system()
    machine = platform.machine()
    is_macos = sys_name == "Darwin"
    is_apple_silicon = is_macos and machine == "arm64"

    macos_ver = platform.mac_ver()[0] if is_macos else None
    macos_tuple = _parse_version_tuple(macos_ver)

    cpu_brand = _sysctl_str("machdep.cpu.brand_string") if is_macos else (platform.processor() or None)
    hw_model = _sysctl_str("hw.model") if is_macos else None
    mem_bytes = _sysctl_int("hw.memsize") if is_macos else None
    perf_cores = _sysctl_int("hw.perflevel0.physicalcpu") if is_macos else None
    eff_cores = _sysctl_int("hw.perflevel1.physicalcpu") if is_macos else None

    gpu_probe = _probe_display_gpu() if is_macos else {
        "gpu_name": None,
        "gpu_cores": None,
        "metal_support": None,
    }

    mlx_info = _probe_mlx(macos_tuple, mem_bytes)

    # Prefer MLX device_info device_name if sysctl brand was absent
    dev_info = mlx_info.get("device_info") or {}
    chip = cpu_brand or dev_info.get("device_name") or gpu_probe.get("gpu_name")
    if mem_bytes is None and isinstance(dev_info.get("memory_size"), int):
        mem_bytes = dev_info["memory_size"]

    bw_gbs, bw_source, bw_notes = (
        lookup_apple_silicon_bandwidth(chip, gpu_probe.get("gpu_cores"))
        if is_apple_silicon
        else (None, "unknown", "Non-Apple Silicon host")
    )

    # Preserve symlink identity of current Python executable via .absolute()
    py_exec_abs = str(Path(sys.executable).absolute())

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "hardware": {
            "os": sys_name,
            "os_release": platform.release(),
            "macos_version": macos_ver or None,
            "macos_version_tuple": list(macos_tuple) if macos_tuple else None,
            "machine": machine,
            "is_apple_silicon": is_apple_silicon,
            "chip": chip,
            "cpu_brand": cpu_brand,
            "model": hw_model,
            "performance_cores": perf_cores,
            "efficiency_cores": eff_cores,
            "logical_cpus": os.cpu_count(),
            "gpu_cores": gpu_probe.get("gpu_cores"),
            "metal_support": gpu_probe.get("metal_support"),
            "unified_memory_bytes": mem_bytes,
            "unified_memory_gb": round(mem_bytes / GIB, 2) if mem_bytes else None,
            "memory_bandwidth_gbs": bw_gbs,
            "bandwidth_source": bw_source,
            "bandwidth_notes": bw_notes,
        },
        "python": {
            "executable": py_exec_abs,
            "version": platform.python_version(),
            "isolated_mode": bool(getattr(sys.flags, "isolated", False)),
            "prefix": sys.prefix,
            "base_prefix": sys.base_prefix,
            "in_venv": sys.prefix != sys.base_prefix,
        },
        "mlx": mlx_info,
    }

    if check_venv is not None:
        report["venv_check"] = _check_venv(check_venv)

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mlx_env_probe.py",
        description="Probe Apple Silicon hardware specs, memory bandwidth, and MLX runtime capabilities.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON instead of pretty-printed output.",
    )
    parser.add_argument(
        "--check-venv",
        metavar="PATH",
        default=None,
        help="Inspect a target Python virtual environment without resolving symlinks.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = probe_environment(check_venv=args.check_venv)
    if args.compact:
        print(json.dumps(report, separators=(",", ":")))
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
