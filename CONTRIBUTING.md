# Contributing to `mlx-fast-inference`

Thank you for contributing to `mlx-fast-inference`. This repository ships a universal Agent Skill and zero-dependency CLI for Apple Silicon MLX LLM inference optimization. Because agents execute our instructions and scripts autonomously, every change is held to strict correctness, numerical parity, and portability invariants.

## Repository Layout

```text
mlx-fast-inference/
├── bin/cli.mjs                           # Zero-dependency Node >= 18 ESM installer & doctor CLI
├── skills/mlx-fast-inference/
│   ├── SKILL.md                          # Primary progressive-disclosure router (< 200 lines)
│   ├── references/                       # 4 deep technical reference guides
│   └── scripts/                          # 5 isolated (python3 -I) deterministic scripts
├── docs/HARNESS_SETUP.md                 # Per-harness setup and troubleshooting guide
├── .claude-plugin/marketplace.json       # Claude Code plugin marketplace manifest
├── llms.txt / llms-full.txt              # LLM/GEO discovery indexes
└── .github/                              # CI, npm provenance release, issue templates
```

## Non-Negotiable Engineering Invariants

Every Pull Request must preserve all six invariants below:

### 1. `SKILL.md` Size & Frontmatter Budget
- `skills/mlx-fast-inference/SKILL.md` **must remain strictly `< 200` lines**.
- Valid YAML frontmatter must include:
  - `name: mlx-fast-inference`
  - non-empty `description`
  - `license: MIT`
  - `author: Yunus Emre Kara` (top-level or under `metadata`)
- Place deep kernel recipes, roofline derivations, and checklists in `skills/mlx-fast-inference/references/` rather than bloating `SKILL.md`.

### 2. Zero-Perplexity Parity Evidence
No optimization claim, fused op, or custom Metal kernel is accepted without measured quality parity:
- **Lossless / Kernel Fusion Gate**: `ΔPPL <= 0.001` and `KL-div <= 1e-5` against the unmodified baseline, plus reported `max_abs_err` and Top-1 / Top-5 token agreement percentages.
- **Quantization / Lossy Trade-offs**: Must be explicitly labeled as lossy with measured `ΔPPL`, `KL-div`, and exact quantization parameters (`bits`, `group_size`, KV-cache dtype).

### 3. Reproducible Roofline Benchmark Contract
Any PR adding or updating performance claims or optimization guidance must attach benchmark measurements covering:
- **Hardware**: Apple Silicon chip, GPU core count, unified memory (GB), theoretical memory bandwidth (GB/s).
- **Software**: macOS version, Python version, `mlx` version, `mlx-lm` version.
- **Workload**: Model ID, architecture (Dense/MoE, MHA/GQA/MLA), quantization (`bits`, `group_size`), prompt/generation lengths, warmup and measured iterations.
- **Metrics**: Theoretical roofline ceiling (tok/s), baseline vs. optimized prefill & decode tok/s, bandwidth utilization %, and peak Metal memory via `mx.get_peak_memory()`.

Use the [Benchmark Report template](.github/ISSUE_TEMPLATE/benchmark_report.md) when submitting hardware results.

### 4. Isolated Python Scripts (`python3 -I`)
All scripts under `skills/mlx-fast-inference/scripts/` must:
- Execute cleanly under `python3 -I` (isolated mode; no reliance on user site-packages or `PYTHONPATH`).
- Support `--help` with exit code `0`.
- Degrade gracefully with structured JSON output when `mlx` or Apple Silicon hardware is unavailable (so Linux CI runners and non-MLX machines pass smoke checks cleanly).

### 5. Zero Deprecated MLX Memory APIs
Never call deprecated legacy `mx.metal` memory getters in scripts, examples, or runtime code. Always use the current MLX v0.31+ top-level APIs:
- `mx.get_active_memory()`
- `mx.get_peak_memory()`
- `mx.get_cache_memory()`
- `mx.device_info()`

### 6. Zero External CLI Dependencies
`bin/cli.mjs` and `package.json` must maintain `"dependencies": {}` using only Node.js `>= 18.0.0` built-in ESM modules (`node:fs`, `node:path`, `node:os`, `node:child_process`, `node:url`).

## Local Validation Workflow

Run all checks locally before opening a Pull Request:

```bash
# 1. Verify CLI syntax and zero-dependency behavior
npm run check:cli
node bin/cli.mjs --help
node bin/cli.mjs detect
node bin/cli.mjs install --target all --scope project --dry-run

# 2. Validate bundled SKILL.md (< 200 lines, YAML frontmatter) and run env probe
npm run check:skill

# 3. Compile-check and isolated-smoke-test all bundled Python scripts
npm run check:py
for f in skills/mlx-fast-inference/scripts/*.py; do
  python3 -I "$f" --help >/dev/null
done
python3 -I skills/mlx-fast-inference/scripts/mlx_env_probe.py

# 4. Verify npm publish payload
npm run pack:dry-run
```

## Pull Request Checklist

- [ ] `SKILL.md` is strictly `< 200` lines with valid required frontmatter.
- [ ] All local validation commands above pass cleanly.
- [ ] Zero deprecated MLX memory API calls introduced.
- [ ] Optimization/kernel PRs include before/after roofline benchmarks and Zero-Perplexity gate outputs (`ΔPPL <= 0.001`, `KL-div <= 1e-5`).
- [ ] `CHANGELOG.md` updated under an `[Unreleased]` section when adding user-visible changes.

## License

By contributing to `mlx-fast-inference`, you agree that your contributions will be licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Yunus Emre Kara`).
