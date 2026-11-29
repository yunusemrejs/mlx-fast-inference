# Changelog

All notable changes to `mlx-fast-inference` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-11-30

### Fixed
- Normalized `package.json` `bin` entry to `"bin/cli.mjs"` so `npm publish` runs with zero `npm pkg fix` warnings.
- Documented local `--provenance=false` publish fallback in `docs/RELEASE_AND_SEO_CHECKLIST.md` while keeping GitHub Actions OIDC Provenance (`id-token: write`) as the primary automated release flow.

### Released
- Published via GitHub Actions with verified Sigstore OIDC npm provenance and GitHub Release `v1.0.1`.

## [1.0.0] - 2026-11-29

### Added

#### 4-Phase MLX Fast Inference Methodology (`skills/mlx-fast-inference/SKILL.md`)
- **Phase 1 — Architecture Introspection & Roofline Map**: Apple Silicon unified memory bandwidth ceiling computation, MLX v0.31+/v0.32+ capability probing, and model config introspection (Dense/MoE, MHA/GQA/MQA/MLA, RoPE/YaRN, SwiGLU/GeGLU, quantization).
- **Phase 2 — Hardware–MLX Performance Gap Audit**: Static anti-pattern auditing separating candidate vs. measured findings, lazy-graph sync hygiene, `mx.compile` retrace prevention, static slice-update KV caches, and unified memory wired-limit tuning.
- **Phase 3 — Architecture-Specific Lossless Escalation Ladder**: Strict MLX Kernel Escalation Path (`standard MLX -> mx.fast.* -> mx.compile -> mx.fast.metal_kernel -> C++ Primitive`), Apple GPU 32-thread SIMD-group primitives (`simd_sum`, `simd_max`, `simd_shuffle_down`, `simdgroup_matrix`), 32 KB threadgroup shared memory banking rules, vectorized `float4`/`half4` decode loads, `@mx.custom_function` + VJP, and lossless algorithmic acceleration (speculative decoding, prompt prefix caching).
- **Phase 4 — Fail-Closed Zero-Perplexity Parity Gate & Metal Profiling**: Mandatory quality gate (`ΔPPL <= 0.001`, `KL-div <= 1e-5`, greedy/top-k parity, FP32 accumulation) and `.gputrace` profiling via `mx.metal.start_capture` / `mx.metal.stop_capture`.

#### 4 Deep Technical Reference Guides (`skills/mlx-fast-inference/references/`)
- `architecture-introspection.md` — Model family taxonomy (Dense/MoE, GQA/MLA, SwiGLU, RoPE/YaRN) and bottleneck mapping.
- `hardware-mlx-roofline.md` — Apple Silicon unified memory bandwidth modeling, MLX v0.31+/v0.32+ API contracts, `mx.compile` retrace rules, and UMA wired-limit tuning.
- `metal-kernels-and-msl.md` — `mx.fast.metal_kernel` total-thread grid semantics, CUDA-to-MLX trap avoidance, 32-thread SIMD-group reductions, 32 KB threadgroup memory banking, vectorized loads, and `@mx.custom_function` + VJP.
- `quality-and-profiling-gates.md` — Fail-closed Zero-Perplexity parity thresholds, interleaved A/B benchmarking, and `.gputrace` capture workflows.

#### 5 Isolated Deterministic Python Scripts (`skills/mlx-fast-inference/scripts/`)
- `mlx_env_probe.py` — Apple Silicon hardware, memory bandwidth, and MLX capability JSON probe.
- `mlx_arch_inspector.py` — Model `config.json` & preset architecture classifier with theoretical decode roofline ceiling calculator.
- `mlx_audit.py` — Symlink-safe static anti-pattern auditor for MLX inference and Metal kernel codebases.
- `mlx_bench.py` — Warmup-guarded, interleaved A/B benchmark harness with roofline utilization and peak Metal memory telemetry.
- `mlx_quality_gate.py` — Fail-closed Zero-Perplexity (`ΔPPL <= 0.001`), KL-divergence (`<= 1e-5`), Top-1/Top-5 parity, and edge-case verifier.

#### Universal 9-Harness Zero-Dependency CLI (`bin/cli.mjs`)
- Node.js >= 18 ESM CLI (`npx mlx-fast-inference`) with strictly zero external dependencies (`dependencies: {}`).
- Full project and global installation support across 9 agent harnesses: `agents`, `antigravity` (including `--legacy-agent` and `/skills reload` guidance), `claude`, `codex`, `opencode`, `cursor` (with optional `--cursor-rule` `.mdc` bridge generator), `windsurf`, `gemini`, and `copilot`.
- Subcommands: `install`, `detect`, `doctor`, `list`, and `uninstall` with automatic path deduplication, overwrite protection (`--force`), `--dry-run`, `--mode copy|symlink`, and `--json` output.

#### Marketplace, GEO & Repository Infrastructure
- Claude Code marketplace manifest (`.claude-plugin/marketplace.json`) supporting `/plugin marketplace add yunusemrejs/mlx-fast-inference`.
- Generative Engine Optimization (GEO) discovery artifacts (`llms.txt`, `llms-full.txt`) and multi-harness setup documentation (`docs/HARNESS_SETUP.md`, `README.md`).
- Citation metadata (`CITATION.cff`), MIT license (`LICENSE`), contributor guide (`CONTRIBUTING.md`), GitHub issue/benchmark templates, and CI/Release GitHub Actions workflows with npm provenance publishing.

[1.0.1]: https://github.com/yunusemrejs/mlx-fast-inference/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/yunusemrejs/mlx-fast-inference/releases/tag/v1.0.0
