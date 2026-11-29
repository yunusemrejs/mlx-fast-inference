# Release, Distribution & GEO/SEO Checklist — `mlx-fast-inference`

Actionable publication and discoverability runbook for `yunusemrejs/mlx-fast-inference` across GitHub, npm, `skills.sh`, `antigravityskills.com`, `awesome-mlx`, and AI search / GEO indexers.

---

## 1. Copy-Paste GitHub Repository Metadata

### Repository Description (`156 / 160` characters — verified `< 160`)

```text
Universal agent skill & CLI (Antigravity, Claude Code, Codex, OpenCode, Cursor) for zero-perplexity Apple Silicon MLX LLM roofline speedups & Metal kernels.
```

### Homepage URL

```text
https://github.com/yunusemrejs/mlx-fast-inference#readme
```

### Exact 20 GitHub Topics (Max Allowed by GitHub)

Copy-paste space/comma list for the GitHub **About → Topics** editor:

```text
mlx, apple-silicon, metal, metal-shading-language, msl, llm-inference, local-llm, zero-perplexity, roofline, gpu-profiling, gputrace, kv-cache, speculative-decoding, unified-memory, agent-skills, antigravity, claude-code, codex, opencode, cursor-rules
```

Or apply all 20 topics and metadata in one `gh` command:

```bash
gh repo edit yunusemrejs/mlx-fast-inference \
  --description "Universal agent skill & CLI (Antigravity, Claude Code, Codex, OpenCode, Cursor) for zero-perplexity Apple Silicon MLX LLM roofline speedups & Metal kernels." \
  --homepage "https://github.com/yunusemrejs/mlx-fast-inference#readme" \
  --add-topic mlx,apple-silicon,metal,metal-shading-language,msl,llm-inference,local-llm,zero-perplexity,roofline,gpu-profiling,gputrace,kv-cache,speculative-decoding,unified-memory,agent-skills,antigravity,claude-code,codex,opencode,cursor-rules
```

---

## 2. 1280×640 Social Preview (OG Image) Visual Layout Blueprint

Upload under **GitHub → Settings → General → Social preview** (export as PNG or WebP `< 1 MB`; render at `2560 × 1280` 2× Retina and downsample to `1280 × 640` for sharp monospace text).

### Canvas & Safe Zone
- **Dimensions**: `1280 × 640 px` (aspect ratio `2:1`)
- **Outer Safe Margin**: `64 px` on all sides (inner live frame `1152 × 512 px`)
- **Background**: Deep Silicon Obsidian `#0B0F17` with a subtle radial glow (`#0EA5E9` at `10%` opacity centered behind the right-hand Roofline gauge) and faint `24 px` blueprint grid lines (`#1E293B` at `25%` opacity).

### Color Palette

| Token | Hex | Usage |
|---|---|---|
| Canvas Background | `#0B0F17` | Primary dark frame |
| Elevated Card Surface | `#111827` | Terminal pill, Roofline gauge card, Phase cards (`1 px` border `#1F2937`) |
| Primary Text | `#F8FAFC` | Hero title, metric numerals |
| Secondary Text | `#94A3B8` | Subtitle, phase labels, harness strip text |
| Metal Electric Cyan | `#38BDF8` | Roofline ceiling curve, SIMD/MSL accent highlights |
| Zero-PPL Emerald | `#10B981` | `ΔPPL <= 0.001` fail-closed lock pill & PASS indicator |
| Bandwidth Amber | `#F59E0B` | Memory-bandwidth wall marker & baseline utilization bar |

### Typography Hierarchy
- **Eyebrow Pill**: `JetBrains Mono Medium`, `14 px`, uppercase, `+0.10em` tracking, `#38BDF8`
- **Hero Title**: `Inter ExtraBold` / `SF Pro Display Bold`, `64 px`, `-0.03em` tracking, `#F8FAFC`
- **Subtitle**: `Inter Medium`, `22 px`, line-height `1.35`, `#CBD5E1`
- **Terminal Command Pill**: `JetBrains Mono SemiBold`, `18 px`, `#F8FAFC` with `#10B981` `$` prompt prefix
- **Gauge / Pipeline Labels**: `JetBrains Mono Regular`, `13–15 px`, `#94A3B8`

### Zone Layout Wireframe (`1280 × 640`)

```text
+---------------------------------------------------------------------------------+
|  [64px safe margin]                                                             |
|  LEFT COLUMN (58% — 668px)              |  RIGHT COLUMN (42% — 460px)           |
|                                         |                                       |
|  [ APPLE SILICON • MLX v0.31+ • MIT ]   |  +---------------------------------+  |
|                                         |  | DECODE ROOFLINE SATURATION      |  |
|  mlx-fast-inference                     |  |  tok/s  /====== UMA Ceiling     |  |
|                                         |  |        /   [92% BW Utilized]    |  |
|  Architecture-Aware LLM Roofline        |  |       /  <-- Memory-Bound Zone  |  |
|  & Lossless Metal Kernel Skill          |  |  ____/_______________________   |  |
|                                         |  |  [PASS] ΔPPL <= 0.001 | KL<=1e-5|  |
|  +-----------------------------------+  |  +---------------------------------+  |
|  | $ npx mlx-fast-inference install  |  |                                       |
|  +-----------------------------------+  |  +---------------------------------+  |
|                                         |  | 4-PHASE ENGINE                  |  |
|  [Antigravity] [Claude Code] [Codex]    |  | 1. Introspect & Roofline Map    |  |
|  [OpenCode] [Cursor] [Windsurf]         |  | 2. Hardware-MLX Static Audit    |  |
|  [Gemini CLI] [Copilot] [skills.sh]     |  | 3. Lossless Escalation (MSL)    |  |
|                                         |  | 4. Fail-Closed Quality Gate     |  |
|  yunusemrejs/mlx-fast-inference         |  +---------------------------------+  |
+---------------------------------------------------------------------------------+
```

### Accessible Alt-Text (for GitHub, X/Twitter, LinkedIn, Blog Embeds)

```text
mlx-fast-inference: Universal AI coding-agent skill and zero-dependency CLI for architecture-aware Apple Silicon MLX LLM roofline optimization and lossless Metal Shading Language kernels with a fail-closed Zero-Perplexity gate (ΔPPL <= 0.001) across 9 harnesses including Antigravity, Claude Code, Codex, OpenCode, and Cursor.
```

---

## 3. Step-by-Step Publication Checklist

### Step 1 — Local Pre-Flight Validation (Must Pass 100%)

- [ ] Verify Node CLI syntax and zero runtime dependencies:
  ```bash
  npm run check:cli
  node -e 'const p = require("./package.json"); if (Object.keys(p.dependencies || {}).length) process.exit(1); console.log("deps: 0")'
  ```
- [ ] Validate bundled `SKILL.md` (`< 200` lines + valid YAML frontmatter) and environment probe:
  ```bash
  npm run check:skill
  ```
- [ ] Compile-check and smoke-test all 5 isolated Python scripts (`python3 -I`):
  ```bash
  npm run check:py
  python3 -I skills/mlx-fast-inference/scripts/mlx_env_probe.py >/dev/null
  python3 -I skills/mlx-fast-inference/scripts/mlx_arch_inspector.py --demo-arch llama3-8b >/dev/null
  python3 -I skills/mlx-fast-inference/scripts/mlx_audit.py skills/mlx-fast-inference/scripts --strict
  python3 -I skills/mlx-fast-inference/scripts/mlx_bench.py --mode synthetic --warmup 2 --iters 5 >/dev/null
  python3 -I skills/mlx-fast-inference/scripts/mlx_quality_gate.py --self-test
  ```
- [ ] Verify npm tarball contents (ensure only intended files ship, no `.git`/junk):
  ```bash
  npm run pack:dry-run
  ```
- [ ] Verify version parity across `package.json`, `.claude-plugin/marketplace.json`, `skills/mlx-fast-inference/SKILL.md`, `CITATION.cff`, and `CHANGELOG.md` (all `1.0.0`).

### Step 2 — GitHub Repository Publication (`yunusemrejs/mlx-fast-inference`)

- [ ] Push `main` branch to `https://github.com/yunusemrejs/mlx-fast-inference`.
- [ ] Confirm `.github/workflows/ci.yml` passes on both `ubuntu-latest` (Node 18 & 22) and `macos-15` (Apple Silicon probe).
- [ ] Apply the `< 160` char repository description, homepage URL, and exact 20 GitHub topics (Section 1 above).
- [ ] Upload the `1280 × 640` Social Preview OG image in **Settings → General → Social preview**.
- [ ] Enable **Discussions** (optional) and verify `CITATION.cff` renders the **"Cite this repository"** sidebar widget on GitHub.

### Step 3 — npm Package Publication (Provenance + OIDC Release Workflow)

Option A — **Automated Tag Release via `.github/workflows/release.yml` (Recommended)**:
- [ ] Configure npm Trusted Publishing (OIDC) or add an automation `NPM_TOKEN` repository secret in GitHub (`Settings → Secrets and variables → Actions`).
- [ ] Tag and push `v1.0.0` (must match `package.json` `"version"`):
  ```bash
  git tag -a v1.0.0 -m "Release v1.0.0: mlx-fast-inference"
  git push origin v1.0.0
  ```
- [ ] Confirm `.github/workflows/release.yml` runs pre-release checks, executes `npm publish --provenance --access public`, and creates the GitHub Release `v1.0.0`.

Option B — **Manual Local Publish (without OIDC provenance)**:
- [ ] Authenticate (`npm whoami`) and publish publicly (passing `--provenance=false` locally because `publishConfig.provenance: true` requires a CI OIDC provider such as GitHub Actions):
  ```bash
  npm publish --access public --provenance=false
  ```
- [ ] Post-publish smoke test from a clean temporary directory:
  ```bash
  npx mlx-fast-inference@latest --version
  npx mlx-fast-inference@latest install --target all --scope project --dry-run
  ```
- [ ] Verify `https://www.npmjs.com/package/mlx-fast-inference` displays the full README, provenance badge, zero dependencies, and `MIT` license.

### Step 4 — `skills.sh` Ecosystem Verification

- [ ] Test direct installation through `skills.sh`:
  ```bash
  npx skills add yunusemrejs/mlx-fast-inference
  ```
- [ ] Confirm `skills/mlx-fast-inference/SKILL.md` is discovered cleanly with intact `name`, `description`, `license`, and `metadata` frontmatter and that the package appears on `https://skills.sh`.

### Step 5 — `antigravityskills.com` & Antigravity Plugin Verification

- [ ] Test native Antigravity plugin installation:
  ```bash
  agy plugin install https://github.com/yunusemrejs/mlx-fast-inference
  ```
- [ ] Run `/skills reload` inside Antigravity and verify `mlx-fast-inference` appears in the active skills roster.
- [ ] Submit `https://github.com/yunusemrejs/mlx-fast-inference` to `antigravityskills.com` (category: **AI / ML Performance & Apple Silicon**, license: **MIT**, install command: `npx mlx-fast-inference install --target antigravity` / `agy plugin install https://github.com/yunusemrejs/mlx-fast-inference`).

### Step 6 — `awesome-mlx` Pull Request Submission

- [ ] Locate the target `awesome-mlx` repository, fork it, and add an alphabetically ordered single-line entry under **Tools / Optimization & Developer Workflows**:

```markdown
- [mlx-fast-inference](https://github.com/yunusemrejs/mlx-fast-inference) - Universal AI coding-agent skill & CLI for architecture-aware Apple Silicon MLX LLM roofline optimization, Metal/MSL kernels, and fail-closed Zero-Perplexity (`ΔPPL <= 0.001`) verification.
```

- [ ] Open a concise PR linking the live npm package, CI status, and MIT license.

### Step 7 — Post-Release GEO & AI-Search Indexing Verification

- [ ] Verify HTTP `200 OK` on raw AI-context endpoints:
  ```bash
  curl -fsSI https://raw.githubusercontent.com/yunusemrejs/mlx-fast-inference/main/llms.txt
  curl -fsSI https://raw.githubusercontent.com/yunusemrejs/mlx-fast-inference/main/llms-full.txt
  curl -fsSI https://raw.githubusercontent.com/yunusemrejs/mlx-fast-inference/main/skills/mlx-fast-inference/SKILL.md
  curl -fsSI https://raw.githubusercontent.com/yunusemrejs/mlx-fast-inference/main/CITATION.cff
  ```
- [ ] Verify GitHub Release `v1.0.0` is published (not draft/prerelease) and includes install snippets and changelog notes.
- [ ] Confirm all 4 README GEO tables, Mermaid diagram, and badges render cleanly on both GitHub (`https://github.com/yunusemrejs/mlx-fast-inference`) and npm (`https://www.npmjs.com/package/mlx-fast-inference`).
- [ ] Verify Claude Code marketplace import end-to-end:
  ```text
  /plugin marketplace add yunusemrejs/mlx-fast-inference
  ```
