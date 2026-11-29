# Harness Setup Guide — `mlx-fast-inference`

Complete installation, verification, reload, uninstallation, and team Git guide for all 9 supported AI coding-agent harnesses.

- **Package**: `mlx-fast-inference`
- **Repository**: `https://github.com/yunusemrejs/mlx-fast-inference`
- **Author & License**: `MIT © 2026 Yunus Emre Kara`

---

## Prerequisites

- **Node.js `>= 18.0.0`** (for the zero-dependency `npx mlx-fast-inference` installer CLI).
- **Python 3** (all bundled deterministic scripts execute with `python3 -I` using only Python stdlib + optional `mlx`; `numpy` is **not** required).
- **Apple Silicon + MLX `>= 0.31`** (recommended on macOS for live Metal benchmarking and quality gating; `mlx_env_probe.py`, `mlx_arch_inspector.py`, `mlx_audit.py`, and `mlx_quality_gate.py --self-test` also run cleanly in non-MLX CI environments).

---

## Universal CLI Quick Reference

```bash
# Detect installed harnesses and currently active mlx-fast-inference paths
npx mlx-fast-inference detect [--scope project|global|both] [--json]

# Install into auto-detected harnesses (default: --target auto --scope project --mode copy)
npx mlx-fast-inference install [--target auto|all|agents|antigravity|claude|codex|opencode|cursor|windsurf|gemini|copilot] \
                               [--scope project|global] [--mode copy|symlink] \
                               [--force] [--dry-run] [--legacy-agent] [--cursor-rule] [--json]

# Validate SKILL.md (<200 lines, YAML frontmatter) & run isolated mlx_env_probe.py
npx mlx-fast-inference doctor [--scope project|global|both] [--json]

# List bundled skill files and installed target directories
npx mlx-fast-inference list [--scope project|global|both] [--json]

# Safely remove only mlx-fast-inference directories (preserves parent folders and sibling skills)
npx mlx-fast-inference uninstall [--target auto|all|<list>] [--scope project|global] \
                                 [--dry-run] [--legacy-agent] [--cursor-rule] [--json]
```

> **Preview before writing**: Add `--dry-run` to any `install` or `uninstall` command to inspect exact destination paths without modifying disk. Existing installations are preserved unless `--force` is passed.

---

## Copy vs. Symlink Mode (`--mode copy` vs. `--mode symlink`)

| Mode | Behavior | Best For | Caveats |
|---|---|---|---|
| `--mode copy` *(default)* | Copies `SKILL.md`, `references/`, and `scripts/` cleanly into each target directory. | `npx mlx-fast-inference install`, team repositories committed to Git, isolated reproducible setups. | Run `install --force` to update to a newer package version. |
| `--mode symlink` | Creates a symlink pointing to the bundled `skills/mlx-fast-inference` source directory. | Contributors developing from a persistent local `git clone` or a global `npm i -g mlx-fast-inference` install. | **Avoid with ephemeral `npx` caches**: temporary `npx` directories can be purged later, leaving broken symlinks (`doctor` flags broken links). |

---

## All 9 Supported Harnesses (Step-by-Step)

### 1. Open Standard (`agents`) — Shared by Antigravity, Codex & OpenCode

- **Project path**: `.agents/skills/mlx-fast-inference/`
- **Global path**: `~/.agents/skills/mlx-fast-inference/`

```bash
# Project install (recommended for multi-tool teams)
npx mlx-fast-inference install --target agents --scope project

# Global install
npx mlx-fast-inference install --target agents --scope global

# Alternative via skills.sh open registry
npx skills add yunusemrejs/mlx-fast-inference

# Verify / Uninstall
npx mlx-fast-inference doctor --scope project
npx mlx-fast-inference uninstall --target agents --scope project
```

### 2. Google Antigravity (`antigravity`)

- **Project path**: `.agents/skills/mlx-fast-inference/` (or `.agent/skills/mlx-fast-inference/` with `--legacy-agent`)
- **Global path**: `~/.agents/skills/mlx-fast-inference/` (or `~/.agent/skills/mlx-fast-inference/` with `--legacy-agent`)

```bash
# Channel A: CLI project install (standard .agents/ root)
npx mlx-fast-inference install --target antigravity --scope project

# Channel A (legacy workspace root .agent/skills/mlx-fast-inference/)
npx mlx-fast-inference install --target antigravity --scope project --legacy-agent

# Channel A: Global install
npx mlx-fast-inference install --target antigravity --scope global

# Channel B: Native Antigravity plugin installer
agy plugin install https://github.com/yunusemrejs/mlx-fast-inference
```

- **Reload**: Run `/skills reload` inside Antigravity to refresh discovered skills immediately.
- **Verify**: `npx mlx-fast-inference doctor --scope both`
- **Uninstall**: `npx mlx-fast-inference uninstall --target antigravity --scope project` (add `--legacy-agent` if installed with `--legacy-agent`).

### 3. Claude Code (`claude`)

- **Project path**: `.claude/skills/mlx-fast-inference/`
- **Global path**: `~/.claude/skills/mlx-fast-inference/`

```bash
# Channel A: CLI project or global install
npx mlx-fast-inference install --target claude --scope project
npx mlx-fast-inference install --target claude --scope global
```

```text
# Channel B: Native Claude Code Marketplace (reads .claude-plugin/marketplace.json)
/plugin marketplace add yunusemrejs/mlx-fast-inference
```

- **Reload**: Start a new Claude Code session (or reload plugins/skills in the active session) so `.claude/skills/mlx-fast-inference/SKILL.md` is indexed.
- **Verify**: `npx mlx-fast-inference doctor --scope both`
- **Uninstall**: `npx mlx-fast-inference uninstall --target claude --scope project` (or `--scope global`).

### 4. OpenAI Codex (`codex`)

- **Project path**: `.agents/skills/mlx-fast-inference/`
- **Global path**: `~/.codex/skills/mlx-fast-inference/`
- **Requirement**: Codex requires valid `name` and `description` YAML frontmatter in `SKILL.md` (automatically verified by `npx mlx-fast-inference doctor`).

```bash
# Project install (writes to .agents/skills/mlx-fast-inference/)
npx mlx-fast-inference install --target codex --scope project

# Global install (writes to ~/.codex/skills/mlx-fast-inference/)
npx mlx-fast-inference install --target codex --scope global
```

- **Reload**: Start a fresh `codex` session in your workspace so the updated skill directory is loaded.
- **Verify**: `npx mlx-fast-inference doctor --scope both`
- **Uninstall**: `npx mlx-fast-inference uninstall --target codex --scope project` (or `--scope global`).

### 5. OpenCode (`opencode`)

- **Project path**: `.opencode/skills/mlx-fast-inference/` (OpenCode also reads `.agents/skills/` automatically)
- **Global path**: `~/.config/opencode/skills/mlx-fast-inference/`

```bash
# Project install
npx mlx-fast-inference install --target opencode --scope project

# Global install
npx mlx-fast-inference install --target opencode --scope global
```

- **Reload**: Restart your `opencode` session to pick up newly installed skills.
- **Verify**: `npx mlx-fast-inference doctor --scope both`
- **Uninstall**: `npx mlx-fast-inference uninstall --target opencode --scope project` (or `--scope global`).

### 6. Cursor (`cursor`)

- **Project path**: `.cursor/skills/mlx-fast-inference/`
- **Global path**: `~/.cursor/skills/mlx-fast-inference/`
- **Optional Rule Bridge (`--cursor-rule`)**: Writes `.cursor/rules/mlx-fast-inference.mdc` (project scope) or `~/.cursor/rules/mlx-fast-inference.mdc` (global scope) scoped to `globs: ["**/*.py", "**/*.metal"]` pointing directly at `SKILL.md`.

```bash
# Project install with .cursor/rules/mlx-fast-inference.mdc bridge (recommended)
npx mlx-fast-inference install --target cursor --scope project --cursor-rule

# Project install (skill folder only, without .mdc bridge)
npx mlx-fast-inference install --target cursor --scope project

# Global install (with optional --cursor-rule)
npx mlx-fast-inference install --target cursor --scope global --cursor-rule
```

- **Reload**: Reload Cursor Window (`Cmd+Shift+P` → `Developer: Reload Window`) or open a new Agent chat to pick up the new skill and `.mdc` rule.
- **Verify**: `npx mlx-fast-inference list --scope project` and `npx mlx-fast-inference doctor --scope project`
- **Uninstall**: `npx mlx-fast-inference uninstall --target cursor --scope project --cursor-rule`

### 7. Windsurf (`windsurf`)

- **Project path**: `.windsurf/skills/mlx-fast-inference/`
- **Global path**: `~/.codeium/windsurf/skills/mlx-fast-inference/`

```bash
# Project install
npx mlx-fast-inference install --target windsurf --scope project

# Global install
npx mlx-fast-inference install --target windsurf --scope global
```

- **Reload**: Reload the Windsurf window or start a new Cascade session so the workspace/global skill directory refreshes.
- **Verify**: `npx mlx-fast-inference doctor --scope both`
- **Uninstall**: `npx mlx-fast-inference uninstall --target windsurf --scope project` (or `--scope global`).

### 8. Gemini CLI (`gemini`)

- **Project path**: `.gemini/skills/mlx-fast-inference/`
- **Global path**: `~/.gemini/skills/mlx-fast-inference/`

```bash
# Project install
npx mlx-fast-inference install --target gemini --scope project

# Global install
npx mlx-fast-inference install --target gemini --scope global
```

- **Reload**: Restart `gemini` in your terminal to refresh discovered skills.
- **Verify**: `npx mlx-fast-inference doctor --scope both`
- **Uninstall**: `npx mlx-fast-inference uninstall --target gemini --scope project` (or `--scope global`).

### 9. GitHub Copilot CLI / VS Code (`copilot`)

- **Project path**: `.github/skills/mlx-fast-inference/`
- **Global path**: `~/.copilot/skills/mlx-fast-inference/`

```bash
# Project install (VS Code Copilot & repo-scoped Copilot CLI)
npx mlx-fast-inference install --target copilot --scope project

# Global install (user-level Copilot CLI)
npx mlx-fast-inference install --target copilot --scope global
```

- **Reload**: Reload VS Code (`Cmd+Shift+P` → `Developer: Reload Window`) or start a new GitHub Copilot CLI session.
- **Verify**: `npx mlx-fast-inference doctor --scope both`
- **Uninstall**: `npx mlx-fast-inference uninstall --target copilot --scope project` (or `--scope global`).

---

## Multi-Harness Concurrent Installation & Deduplication

You can install into multiple harnesses in one command:

```bash
# Install into Antigravity, Claude Code, Codex, and Cursor simultaneously
npx mlx-fast-inference install --target antigravity,claude,codex,cursor --scope project --cursor-rule

# Or install across every supported harness at once
npx mlx-fast-inference install --target all --scope project --cursor-rule
```

At `--scope project`, `agents`, `antigravity`, and `codex` resolve to the identical open-standard path `.agents/skills/mlx-fast-inference/`. The CLI automatically deduplicates shared destinations so files are written once cleanly without conflicting copies.

---

## Verification & Troubleshooting

Run these two diagnostic commands after installation:

```bash
npx mlx-fast-inference detect
npx mlx-fast-inference doctor
```

What `doctor` verifies:
1. Bundled and installed `SKILL.md` line count is strictly `< 200` lines and contains valid `name`, `description`, `license`, and `metadata` YAML frontmatter.
2. Installed symlinks (if `--mode symlink` was used) resolve cleanly without broken targets.
3. Host Apple Silicon hardware, Unified Memory (`max_recommended_working_set_size`), macOS version, and `mlx` availability via isolated `python3 -I skills/mlx-fast-inference/scripts/mlx_env_probe.py`.

Common troubleshooting checks:
- **MLX installed inside a project `.venv`, not system Python**: Pass `--check-venv .venv` to `mlx_env_probe.py` or invoke scripts with `.venv/bin/python -I`. Scripts use `.absolute()` (never `.resolve()`) so `.venv` symlink identity is preserved.
- **Overwrite blocked**: `install` refuses to overwrite existing `mlx-fast-inference` directories unless `--force` is provided.
- **Antigravity legacy workspace**: If an older repository still uses `.agent/skills/`, pass `--legacy-agent` to both `install` and `uninstall`.
- **Safe uninstall guarantee**: `uninstall` strictly validates that the target basename is `mlx-fast-inference` (or `mlx-fast-inference.mdc` with `--cursor-rule`) and never deletes parent `.agents/skills/`, `.claude/skills/`, or sibling skills.

---

## Team Git Best Practices

Choose one of two clean repository strategies so teammates stay aligned without harness folder sprawl:

### Strategy A — Commit One Shared Open-Standard Directory (Recommended for Teams)
Commit `.agents/skills/mlx-fast-inference/` once using `--mode copy`. Antigravity, Codex, and OpenCode discover it natively, and teammates on Claude Code, Cursor, Windsurf, Gemini CLI, or Copilot can either point to it or install their personal global copy:

```bash
npx mlx-fast-inference install --target agents --scope project --mode copy
git add .agents/skills/mlx-fast-inference
git commit -m "chore(skills): add mlx-fast-inference skill"
```

### Strategy B — Keep Skills Out of Git & Bootstrap via `package.json` / Makefile
If your team prefers keeping agent directories untracked, ignore project-local harness skill folders in `.gitignore` and provide a one-line setup command:

```gitignore
# Local agent skill installs (managed via npx mlx-fast-inference install)
.agents/skills/mlx-fast-inference/
.agent/skills/mlx-fast-inference/
.claude/skills/mlx-fast-inference/
.opencode/skills/mlx-fast-inference/
.cursor/skills/mlx-fast-inference/
.cursor/rules/mlx-fast-inference.mdc
.windsurf/skills/mlx-fast-inference/
.gemini/skills/mlx-fast-inference/
.github/skills/mlx-fast-inference/
```

Each developer then runs:

```bash
npx mlx-fast-inference install --target auto --scope project
```

Or installs once globally for every repository on their Mac:

```bash
npx mlx-fast-inference install --target auto --scope global
```
