#!/usr/bin/env python3
"""Static performance and correctness auditor for MLX and Metal kernel Python code.

Performs symlink-safe, bounded AST and pattern analysis over Python source files
to flag candidate MLX/Metal performance pitfalls and correctness hazards. All
findings are explicitly labeled as candidate static findings that must be verified
via profiling or benchmarking before refactoring or authoring custom kernels.

Run in isolated mode:
    python3 -I scripts/mlx_audit.py PATH [PATH ...] [--json] [--strict] [--max-bytes INT]

Author: Yunus Emre Kara
License: MIT
"""

from __future__ import annotations

import argparse
import ast
import errno
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any

MAX_SOURCE_BYTES = 2 * 1024 * 1024  # 2 MiB bounded read ceiling

SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
    }
)

# Constructed dynamically from prefix + stems so no literal deprecated call strings appear in source.
_LEGACY_SUBMOD = "metal"
_LEGACY_PREFIX_PARTS = ("mx", _LEGACY_SUBMOD)
_DEPRECATED_MEM_STEMS = (
    "get_active_memory",
    "get_peak_memory",
    "reset_peak_memory",
    "get_cache_memory",
    "clear_cache",
    "device_info",
    "set_memory_limit",
    "set_cache_limit",
    "set_wired_limit",
)
_DEPRECATED_MEM_STEM_SET = frozenset(_DEPRECATED_MEM_STEMS)
_DEPRECATED_MEM_REGEX = re.compile(
    r"\b(?:mx|mlx\.core)\."
    + _LEGACY_SUBMOD
    + r"\.("
    + "|".join(_DEPRECATED_MEM_STEMS)
    + r")\b"
)

_TIMING_ATTRS = frozenset({"perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns", "time"})
_KV_HINT_TOKENS = ("kv", "cache", "decode", "step", "update", "append", "forward", "attn", "attention")


def _attr_chain(node: ast.AST) -> list[str]:
    """Return dotted attribute chain for Name/Attribute nodes, else empty list."""
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return []


def _is_mlx_prefix(chain: list[str]) -> bool:
    if not chain:
        return False
    if chain[0] == "mx":
        return True
    if len(chain) >= 2 and chain[0] == "mlx" and chain[1] == "core":
        return True
    return False


def _is_metal_kernel_ctor(call: ast.Call) -> bool:
    chain = _attr_chain(call.func)
    if not chain:
        return False
    if chain[-1] != "metal_kernel":
        return False
    return len(chain) == 1 or "fast" in chain or _is_mlx_prefix(chain)


def _node_contains_floor_div_or_ceil(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.FloorDiv):
            return True
        if isinstance(sub, ast.Call):
            chain = _attr_chain(sub.func)
            if chain and chain[-1] == "ceil":
                return True
    return False


def _is_float_literal_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, float)
    return False


def _is_mx_array_float_literal(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    chain = _attr_chain(node.func)
    if not (_is_mlx_prefix(chain) and chain[-1] == "array"):
        return False
    # Ignore explicit dtype kwarg (user intentionally chose dtype)
    for kw in node.keywords:
        if kw.arg == "dtype":
            return False
    return len(node.args) == 1 and _is_float_literal_expr(node.args[0])


def _is_dummy_array_ctor(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    chain = _attr_chain(node.func)
    return _is_mlx_prefix(chain) and chain[-1] in {"array", "zeros", "ones", "full"}


def _line_snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _read_regular_file_fd(fd: int, display_path: str, max_bytes: int) -> tuple[str | None, str | None]:
    """Read an already-opened fd safely after validating S_ISREG and byte bound."""
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "Not a regular file"
        if st.st_size > max_bytes:
            return None, f"Exceeds max-bytes limit ({st.st_size} > {max_bytes})"
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return None, f"Exceeded max-bytes limit while reading ({max_bytes})"
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", errors="replace"), None
    except OSError as exc:
        return None, f"Read error on {display_path}: {exc}"


def _collect_python_sources(
    targets: list[str],
    max_bytes: int,
) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Collect Python file contents safely without following symlinks."""
    sources: list[tuple[str, str]] = []
    skipped: list[dict[str, str]] = []
    visited_inodes: set[tuple[int, int]] = set()

    def scan_dir_fd(dir_fd: int, display_dir: Path) -> None:
        try:
            st = os.fstat(dir_fd)
        except OSError as exc:
            skipped.append({"path": str(display_dir), "reason": f"fstat failed: {exc}"})
            return
        inode_key = (st.st_dev, st.st_ino)
        if inode_key in visited_inodes:
            return
        visited_inodes.add(inode_key)

        try:
            entries = sorted(os.listdir(dir_fd))
        except OSError as exc:
            skipped.append({"path": str(display_dir), "reason": f"listdir failed: {exc}"})
            return

        for name in entries:
            child_display = display_dir / name
            try:
                lst = os.lstat(name, dir_fd=dir_fd)
            except OSError as exc:
                skipped.append({"path": str(child_display), "reason": f"lstat failed: {exc}"})
                continue

            if stat.S_ISLNK(lst.st_mode):
                skipped.append({"path": str(child_display), "reason": "Skipped symlink (O_NOFOLLOW policy)"})
                continue

            if stat.S_ISDIR(lst.st_mode):
                if name in SKIP_DIRS:
                    continue
                dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
                try:
                    sub_fd = os.open(name, dflags, dir_fd=dir_fd)
                except OSError as exc:
                    reason = "Skipped symlinked directory" if exc.errno == errno.ELOOP else f"Open dir failed: {exc}"
                    skipped.append({"path": str(child_display), "reason": reason})
                    continue
                try:
                    scan_dir_fd(sub_fd, child_display)
                finally:
                    os.close(sub_fd)
            elif stat.S_ISREG(lst.st_mode) and name.endswith(".py"):
                fflags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                try:
                    ffd = os.open(name, fflags, dir_fd=dir_fd)
                except OSError as exc:
                    reason = "Skipped symlinked file" if exc.errno == errno.ELOOP else f"Open file failed: {exc}"
                    skipped.append({"path": str(child_display), "reason": reason})
                    continue
                try:
                    text, err = _read_regular_file_fd(ffd, str(child_display), max_bytes)
                finally:
                    os.close(ffd)
                if err is not None:
                    skipped.append({"path": str(child_display), "reason": err})
                elif text is not None:
                    sources.append((str(child_display), text))

    for raw_target in targets:
        target_path = Path(raw_target).expanduser()
        try:
            lst = os.lstat(str(target_path))
        except OSError as exc:
            skipped.append({"path": str(target_path), "reason": f"Path inaccessible: {exc}"})
            continue

        if stat.S_ISLNK(lst.st_mode):
            skipped.append({"path": str(target_path), "reason": "Skipped symlink target (O_NOFOLLOW policy)"})
            continue

        if stat.S_ISDIR(lst.st_mode):
            dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
            try:
                dfd = os.open(str(target_path), dflags)
            except OSError as exc:
                skipped.append({"path": str(target_path), "reason": f"Open dir failed: {exc}"})
                continue
            try:
                scan_dir_fd(dfd, target_path)
            finally:
                os.close(dfd)
        elif stat.S_ISREG(lst.st_mode):
            fflags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            try:
                ffd = os.open(str(target_path), fflags)
            except OSError as exc:
                skipped.append({"path": str(target_path), "reason": f"Open file failed: {exc}"})
                continue
            try:
                text, err = _read_regular_file_fd(ffd, str(target_path), max_bytes)
            finally:
                os.close(ffd)
            if err is not None:
                skipped.append({"path": str(target_path), "reason": err})
            elif text is not None:
                sources.append((str(target_path), text))
        else:
            skipped.append({"path": str(target_path), "reason": "Not a regular file or directory"})

    return sources, skipped


class _MlxAuditVisitor(ast.NodeVisitor):
    """AST visitor implementing deterministic MLX/Metal static audit rules."""

    def __init__(self, file_path: str, source: str, tree: ast.Module) -> None:
        self.file_path = file_path
        self.source = source
        self.lines = source.splitlines()
        self.tree = tree
        self.findings: list[dict[str, Any]] = []
        self._seen: set[tuple[str, int]] = set()
        self._loop_depth = 0
        self._func_stack: list[str] = []
        self._uses_mlx = self._detect_mlx_import(tree)
        self._shapeless_compiled_funcs: set[str] = set()
        self._kernel_var_names: set[str] = set()

    @staticmethod
    def _detect_mlx_import(tree: ast.Module) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "mlx" or alias.name.startswith("mlx."):
                        return True
            elif isinstance(node, ast.ImportFrom):
                if node.module and (node.module == "mlx" or node.module.startswith("mlx.")):
                    return True
        return False

    def _add(
        self,
        rule_id: str,
        severity: str,
        lineno: int,
        message: str,
        remediation: str,
    ) -> None:
        key = (rule_id, lineno)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append(
            {
                "rule_id": rule_id,
                "severity": severity,
                "file": self.file_path,
                "line": lineno,
                "snippet": _line_snippet(self.lines, lineno),
                "message": message,
                "remediation": remediation,
            }
        )

    def _precollect_metadata(self) -> None:
        """Identify shapeless compiled functions and metal_kernel variable bindings."""
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if self._is_shapeless_compile_call(dec):
                        self._shapeless_compiled_funcs.add(node.name)
            elif isinstance(node, ast.Assign):
                if isinstance(node.value, ast.Call):
                    if _is_metal_kernel_ctor(node.value):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name):
                                self._kernel_var_names.add(tgt.id)
                    if self._is_shapeless_compile_call(node.value) and node.value.args:
                        arg0 = node.value.args[0]
                        if isinstance(arg0, ast.Name):
                            self._shapeless_compiled_funcs.add(arg0.id)

    @staticmethod
    def _is_shapeless_compile_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        chain = _attr_chain(node.func)
        if not (_is_mlx_prefix(chain) and chain[-1] == "compile"):
            return False
        for kw in node.keywords:
            if kw.arg == "shapeless" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                return True
        return False

    def run(self) -> list[dict[str, Any]]:
        self._precollect_metadata()
        self.visit(self.tree)
        self._check_benchmark_missing_sync()
        self._check_shapeless_reshape()
        self.findings.sort(key=lambda item: (item["line"], item["rule_id"]))
        return self.findings

    def _check_scope_timing_sync(self, scope_nodes: list[ast.stmt], scope_name: str) -> None:
        """Flag timing calls in a scope that uses MLX without mx.synchronize()."""
        if not self._uses_mlx:
            return
        timer_lines: list[int] = []
        has_sync = False

        def walk_shallow(node: ast.AST) -> None:
            nonlocal has_sync
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            if isinstance(node, ast.Call):
                chain = _attr_chain(node.func)
                if chain and chain[-1] in _TIMING_ATTRS:
                    if len(chain) == 1 or chain[0] == "time":
                        timer_lines.append(node.lineno)
                if chain and chain[-1] == "synchronize":
                    has_sync = True
            for child in ast.iter_child_nodes(node):
                walk_shallow(child)

        for stmt in scope_nodes:
            walk_shallow(stmt)

        if len(timer_lines) >= 2 and not has_sync:
            self._add(
                rule_id="BENCHMARK_MISSING_SYNC",
                severity="high",
                lineno=timer_lines[0],
                message=(
                    f"Timing calls in {scope_name} lack an explicit mx.synchronize() completion "
                    "boundary; MLX lazy execution will measure graph build time instead of GPU runtime."
                ),
                remediation="Call mx.eval(out) followed by mx.synchronize() before starting and stopping perf_counter().",
            )

    def _check_benchmark_missing_sync(self) -> None:
        self._check_scope_timing_sync(self.tree.body, "module scope")
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._check_scope_timing_sync(node.body, f"function '{node.name}'")

    def _check_shapeless_reshape(self) -> None:
        if not self._shapeless_compiled_funcs:
            # Also handle inline mx.compile(lambda ...: x.reshape(...), shapeless=True)
            for node in ast.walk(self.tree):
                if self._is_shapeless_compile_call(node) and isinstance(node, ast.Call):
                    for arg in node.args:
                        if isinstance(arg, ast.Lambda):
                            for sub in ast.walk(arg):
                                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "reshape":
                                    self._add(
                                        rule_id="COMPILE_SHAPELESS_RESHAPE",
                                        severity="medium",
                                        lineno=sub.lineno,
                                        message="mx.compile(..., shapeless=True) wraps a lambda calling .reshape(), which can bake traced dimensions.",
                                        remediation="Prefer .flatten(start, end) or compile with static shapes instead of shapeless=True.",
                                    )
            return

        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in self._shapeless_compiled_funcs:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "reshape":
                        self._add(
                            rule_id="COMPILE_SHAPELESS_RESHAPE",
                            severity="medium",
                            lineno=sub.lineno,
                            message=(
                                f"Function '{node.name}' uses mx.compile(..., shapeless=True) with .reshape(); "
                                "shape-dependent expressions are silently baked at first trace."
                            ),
                            remediation="Replace shape-computed .reshape() with x.flatten(...) or remove shapeless=True.",
                        )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        saved_loop_depth = self._loop_depth
        self._loop_depth = 0
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()
        self._loop_depth = saved_loop_depth

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        saved_loop_depth = self._loop_depth
        self._loop_depth = 0
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()
        self._loop_depth = saved_loop_depth

    def visit_For(self, node: ast.For) -> None:
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_While(self, node: ast.While) -> None:
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _attr_chain(node)

        # Rule 3: DEPRECATED_METAL_MEMORY_API
        if (
            len(chain) >= 3
            and chain[-2] == _LEGACY_SUBMOD
            and chain[-1] in _DEPRECATED_MEM_STEM_SET
            and _is_mlx_prefix(chain[:-2])
        ):
            stem = chain[-1]
            legacy_ns = ".".join(_LEGACY_PREFIX_PARTS)
            self._add(
                rule_id="DEPRECATED_METAL_MEMORY_API",
                severity="high",
                lineno=node.lineno,
                message=(
                    f"Deprecated {legacy_ns}.{stem}() call emits C++ stderr deprecation warnings in MLX v0.31+."
                ),
                remediation=f"Use top-level mx.{stem}() instead.",
            )

        # Rule 9: FLOAT64_ON_GPU
        if len(chain) >= 2 and chain[-1] == "float64" and _is_mlx_prefix(chain[:-1]):
            self._add(
                rule_id="FLOAT64_ON_GPU",
                severity="medium",
                lineno=node.lineno,
                message="mx.float64 is CPU-only on Apple Silicon Metal GPUs and triggers stream fallback or errors.",
                remediation="Use mx.float32 for GPU accumulation or explicitly pass stream=mx.cpu if FP64 is required.",
            )

        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        # Rule 10: SCALAR_ARRAY_PROMOTION
        if self._uses_mlx:
            for side in (node.left, node.right):
                if _is_mx_array_float_literal(side):
                    self._add(
                        rule_id="SCALAR_ARRAY_PROMOTION",
                        severity="low",
                        lineno=side.lineno,
                        message=(
                            "mx.array(<float literal>) defaults to float32 and promotes fp16/bf16 tensors "
                            "to float32 (2x memory and bandwidth regression)."
                        ),
                        remediation="Use a native Python float scalar (weak promotion preserves fp16/bf16) or pass explicit dtype=.",
                    )
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self._uses_mlx and _is_mx_array_float_literal(node.value):
            self._add(
                rule_id="SCALAR_ARRAY_PROMOTION",
                severity="low",
                lineno=node.value.lineno,
                message=(
                    "mx.array(<float literal>) in augmented assignment can promote fp16/bf16 tensors to float32."
                ),
                remediation="Use a native Python float scalar or explicit dtype matching the operand.",
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        chain = _attr_chain(node.func)

        # Rule 11: DUMMY_SYNC_ANTIPATTERN
        is_dummy_sync = False
        if _is_mlx_prefix(chain) and chain[-1] == "eval" and node.args:
            if all(_is_dummy_array_ctor(arg) for arg in node.args):
                is_dummy_sync = True
                self._add(
                    rule_id="DUMMY_SYNC_ANTIPATTERN",
                    severity="medium",
                    lineno=node.lineno,
                    message="mx.eval(mx.array(...)) used as a dummy synchronization barrier.",
                    remediation="Replace dummy array evaluation with mx.synchronize() (and mx.eval(real_output) for real work).",
                )

        # Rule 1: SYNC_IN_LOOP
        if self._loop_depth > 0 and not is_dummy_sync:
            is_mx_eval = _is_mlx_prefix(chain) and chain[-1] == "eval"
            is_host_pull = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"item", "tolist"}
                and self._uses_mlx
            )
            is_np_array = (
                len(chain) == 2
                and chain[0] in {"np", "numpy"}
                and chain[1] == "array"
                and self._uses_mlx
            )
            if is_mx_eval or is_host_pull or is_np_array:
                call_desc = ".".join(chain) if chain else (
                    f".{node.func.attr}()" if isinstance(node.func, ast.Attribute) else "sync"
                )
                self._add(
                    rule_id="SYNC_IN_LOOP",
                    severity="high",
                    lineno=node.lineno,
                    message=(
                        f"Host/GPU synchronization call '{call_desc}' inside a loop stalls Apple Silicon GPU pipelining."
                    ),
                    remediation=(
                        "Batch or pipeline graph submission using mx.async_eval() and materialize scalars outside the hot loop."
                    ),
                )

        # Rule 2: KV_CONCAT_REALLOC
        if _is_mlx_prefix(chain) and chain[-1] == "concatenate":
            cur_fn = self._func_stack[-1].lower() if self._func_stack else ""
            in_cache_fn = any(tok in cur_fn for tok in _KV_HINT_TOKENS)
            if self._loop_depth > 0 or in_cache_fn:
                self._add(
                    rule_id="KV_CONCAT_REALLOC",
                    severity="high",
                    lineno=node.lineno,
                    message=(
                        "mx.concatenate() inside a loop or cache-update function causes O(T^2) buffer "
                        "reallocation and memory copies during autoregressive decode."
                    ),
                    remediation=(
                        "Pre-allocate stepped static KV cache buffers and update via slice assignment "
                        "(keys[..., prev:offset, :] = new_k)."
                    ),
                )

        # Rules 5 & 6: METAL_KERNEL_IN_FUNCTION & METAL_KERNEL_CONTIGUOUS_DEFAULT
        if _is_metal_kernel_ctor(node):
            if self._func_stack:
                self._add(
                    rule_id="METAL_KERNEL_IN_FUNCTION",
                    severity="medium",
                    lineno=node.lineno,
                    message=(
                        f"mx.fast.metal_kernel() constructed inside function '{self._func_stack[-1]}' "
                        "risks repeated Metal shader compilation overhead."
                    ),
                    remediation="Construct and cache mx.fast.metal_kernel(...) once at module scope.",
                )
            has_contiguous_kw = any(kw.arg == "ensure_row_contiguous" for kw in node.keywords)
            if not has_contiguous_kw:
                self._add(
                    rule_id="METAL_KERNEL_CONTIGUOUS_DEFAULT",
                    severity="medium",
                    lineno=node.lineno,
                    message=(
                        "mx.fast.metal_kernel() omits ensure_row_contiguous; default True silently copies "
                        "strided/transposed inputs and can erase kernel speedups."
                    ),
                    remediation=(
                        "Explicitly set ensure_row_contiguous=False with elem_to_loc(...) indexing for "
                        "strided inputs, or set ensure_row_contiguous=True deliberately after profiling."
                    ),
                )

        # Rule 4: CUDA_GRID_SEMANTICS_RISK
        grid_kw = next((kw for kw in node.keywords if kw.arg == "grid"), None)
        if grid_kw is not None:
            is_kernel_dispatch = (
                _is_metal_kernel_ctor(node)
                or (isinstance(node.func, ast.Name) and node.func.id in self._kernel_var_names)
                or any(kw.arg == "threadgroup" for kw in node.keywords)
            )
            if is_kernel_dispatch and _node_contains_floor_div_or_ceil(grid_kw.value):
                self._add(
                    rule_id="CUDA_GRID_SEMANTICS_RISK",
                    severity="high",
                    lineno=grid_kw.value.lineno,
                    message=(
                        "Metal kernel grid= expression uses '//' or ceil(); in MLX, grid specifies "
                        "TOTAL threads (dispatchThreads), NOT CUDA threadblock counts."
                    ),
                    remediation=(
                        "Pass total thread count to grid=(N, 1, 1) rather than ceil(N / block_size), "
                        "and ensure each threadgroup dimension <= corresponding grid dimension."
                    ),
                )

        self.generic_visit(node)


def audit_source(file_path: str, source: str) -> list[dict[str, Any]]:
    """Run AST and regex fallback checks on a single Python source string."""
    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        findings: list[dict[str, Any]] = []
        lines = source.splitlines()
        legacy_ns = ".".join(_LEGACY_PREFIX_PARTS)
        for idx, line in enumerate(lines, start=1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            for match in _DEPRECATED_MEM_REGEX.finditer(line):
                stem = match.group(1)
                findings.append(
                    {
                        "rule_id": "DEPRECATED_METAL_MEMORY_API",
                        "severity": "high",
                        "file": file_path,
                        "line": idx,
                        "snippet": stripped,
                        "message": f"Deprecated {legacy_ns}.{stem}() call emits C++ stderr warnings in MLX v0.31+.",
                        "remediation": f"Use top-level mx.{stem}() instead.",
                    }
                )
        findings.append(
            {
                "rule_id": "SYNTAX_PARSE_WARNING",
                "severity": "low",
                "file": file_path,
                "line": exc.lineno or 1,
                "snippet": _line_snippet(lines, exc.lineno or 1),
                "message": f"AST parse failed ({exc.msg}); only regex rules were applied.",
                "remediation": "Fix Python syntax error so full AST auditing can run.",
            }
        )
        return findings

    visitor = _MlxAuditVisitor(file_path, source, tree)
    return visitor.run()


def run_audit(paths: list[str], max_bytes: int = MAX_SOURCE_BYTES) -> dict[str, Any]:
    """Audit one or more files/directories and return structured report."""
    sources, skipped = _collect_python_sources(paths, max_bytes=max_bytes)
    all_findings: list[dict[str, Any]] = []
    scanned_files: list[str] = []

    for fpath, content in sources:
        scanned_files.append(fpath)
        all_findings.extend(audit_source(fpath, content))

    counts = {"high": 0, "medium": 0, "low": 0}
    for item in all_findings:
        sev = item.get("severity", "low")
        if sev in counts:
            counts[sev] += 1

    return {
        "schema_version": "1.0.0",
        "classification": "candidate_static_findings",
        "notice": (
            "All entries below are candidate static findings only. Verify actual runtime "
            "impact via mlx_bench.py or Metal profiling (.gputrace) before refactoring or "
            "authoring custom Metal kernels."
        ),
        "max_source_bytes": max_bytes,
        "scanned_files": scanned_files,
        "skipped_paths": skipped,
        "summary": {
            "scanned_file_count": len(scanned_files),
            "skipped_path_count": len(skipped),
            "total_candidates": len(all_findings),
            "high": counts["high"],
            "medium": counts["medium"],
            "low": counts["low"],
        },
        "candidate_static_findings": all_findings,
    }


def _format_human_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    s = report["summary"]
    lines.append("MLX Static Performance Audit — CANDIDATE STATIC FINDINGS")
    lines.append(f"Notice: {report['notice']}")
    lines.append(
        f"Scanned: {s['scanned_file_count']} file(s) | Skipped: {s['skipped_path_count']} | "
        f"Candidates: {s['total_candidates']} (high={s['high']}, medium={s['medium']}, low={s['low']})"
    )

    findings = report["candidate_static_findings"]
    if not findings:
        lines.append("No candidate static findings detected.")
    else:
        lines.append("")
        for item in findings:
            lines.append(
                f"[{item['severity'].upper()}] {item['rule_id']} {item['file']}:{item['line']}"
            )
            if item["snippet"]:
                lines.append(f"  code: {item['snippet']}")
            lines.append(f"  why:  {item['message']}")
            lines.append(f"  fix:  {item['remediation']}")

    if report["skipped_paths"]:
        lines.append("")
        lines.append("Skipped paths:")
        for sk in report["skipped_paths"]:
            lines.append(f"  - {sk['path']}: {sk['reason']}")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mlx_audit.py",
        description="Static AST auditor for MLX and Metal kernel candidate performance/correctness issues.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="Python source file(s) or directory(ies) to audit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output instead of human-readable text.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any HIGH-severity candidate finding is detected.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_SOURCE_BYTES,
        help=f"Maximum bytes to read per source file (default: {MAX_SOURCE_BYTES}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_bytes <= 0:
        print(json.dumps({"error": "--max-bytes must be positive"}), file=sys.stderr)
        return 1

    report = run_audit(args.paths, max_bytes=args.max_bytes)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human_report(report))

    if args.strict and report["summary"]["high"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
