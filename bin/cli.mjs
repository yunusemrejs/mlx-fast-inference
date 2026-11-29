#!/usr/bin/env node

import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PKG_ROOT = path.resolve(__dirname, "..");

const SKILL_NAME = "mlx-fast-inference";
const EXPECTED_LICENSE = "MIT";
const EXPECTED_AUTHOR = "Yunus Emre Kara";
const MAX_SKILL_LINES = 200;

const BUNDLED_SKILL_DIR = path.join(PKG_ROOT, "skills", SKILL_NAME);
const BUNDLED_SKILL_MD = path.join(BUNDLED_SKILL_DIR, "SKILL.md");
const BUNDLED_PROBE_SCRIPT = path.join(BUNDLED_SKILL_DIR, "scripts", "mlx_env_probe.py");
const CURSOR_RULE_FILENAME = `${SKILL_NAME}.mdc`;

function readPkgVersion() {
  try {
    const pkgPath = path.join(PKG_ROOT, "package.json");
    const parsed = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
    return typeof parsed.version === "string" ? parsed.version : "1.0.0";
  } catch {
    return "1.0.0";
  }
}

const PKG_VERSION = readPkgVersion();

const HARNESS_ORDER = [
  "agents",
  "antigravity",
  "claude",
  "codex",
  "opencode",
  "cursor",
  "windsurf",
  "gemini",
  "copilot",
];

const HARNESS_SPECS = {
  agents: {
    id: "agents",
    label: "Agents (Universal)",
    projectRel: (legacyAgent) => path.join(".agents", "skills", SKILL_NAME),
    globalRel: (legacyAgent) => path.join(".agents", "skills", SKILL_NAME),
    projectMarkers: [".agents"],
    globalMarkers: [".agents"],
    cliBins: [],
    postInstallNote: null,
  },
  antigravity: {
    id: "antigravity",
    label: "Antigravity",
    projectRel: (legacyAgent) =>
      path.join(legacyAgent ? ".agent" : ".agents", "skills", SKILL_NAME),
    globalRel: (legacyAgent) =>
      path.join(legacyAgent ? ".agent" : ".agents", "skills", SKILL_NAME),
    projectMarkers: [".agents", ".agent"],
    globalMarkers: [".agents", ".agent", path.join(".gemini", "antigravity")],
    cliBins: ["agy", "antigravity"],
    postInstallNote:
      "Antigravity: run `/skills reload` in Antigravity to refresh discovered skills.",
  },
  claude: {
    id: "claude",
    label: "Claude Code",
    projectRel: () => path.join(".claude", "skills", SKILL_NAME),
    globalRel: () => path.join(".claude", "skills", SKILL_NAME),
    projectMarkers: [".claude"],
    globalMarkers: [".claude"],
    cliBins: ["claude"],
    postInstallNote: null,
  },
  codex: {
    id: "codex",
    label: "Codex",
    projectRel: () => path.join(".agents", "skills", SKILL_NAME),
    globalRel: () => path.join(".codex", "skills", SKILL_NAME),
    projectMarkers: [".agents", ".codex"],
    globalMarkers: [".codex"],
    cliBins: ["codex"],
    postInstallNote: null,
  },
  opencode: {
    id: "opencode",
    label: "OpenCode",
    projectRel: () => path.join(".opencode", "skills", SKILL_NAME),
    globalRel: () => path.join(".config", "opencode", "skills", SKILL_NAME),
    projectMarkers: [".opencode"],
    globalMarkers: [path.join(".config", "opencode")],
    cliBins: ["opencode"],
    postInstallNote: null,
  },
  cursor: {
    id: "cursor",
    label: "Cursor",
    projectRel: () => path.join(".cursor", "skills", SKILL_NAME),
    globalRel: () => path.join(".cursor", "skills", SKILL_NAME),
    projectMarkers: [".cursor", ".cursorrules"],
    globalMarkers: [".cursor"],
    cliBins: ["cursor"],
    postInstallNote: null,
  },
  windsurf: {
    id: "windsurf",
    label: "Windsurf",
    projectRel: () => path.join(".windsurf", "skills", SKILL_NAME),
    globalRel: () => path.join(".codeium", "windsurf", "skills", SKILL_NAME),
    projectMarkers: [".windsurf", ".windsurfrules"],
    globalMarkers: [path.join(".codeium", "windsurf")],
    cliBins: ["windsurf"],
    postInstallNote: null,
  },
  gemini: {
    id: "gemini",
    label: "Gemini CLI",
    projectRel: () => path.join(".gemini", "skills", SKILL_NAME),
    globalRel: () => path.join(".gemini", "skills", SKILL_NAME),
    projectMarkers: [".gemini"],
    globalMarkers: [".gemini"],
    cliBins: ["gemini"],
    postInstallNote: null,
  },
  copilot: {
    id: "copilot",
    label: "GitHub Copilot",
    projectRel: () => path.join(".github", "skills", SKILL_NAME),
    globalRel: () => path.join(".copilot", "skills", SKILL_NAME),
    projectMarkers: [
      path.join(".github", "skills"),
      path.join(".github", "copilot-instructions.md"),
      path.join(".github", "agents"),
    ],
    globalMarkers: [".copilot"],
    cliBins: ["copilot", "gh-copilot"],
    postInstallNote: null,
  },
};

function getCursorRuleContent(scope) {
  const skillRef =
    scope === "global"
      ? "~/.cursor/skills/mlx-fast-inference/SKILL.md"
      : ".cursor/skills/mlx-fast-inference/SKILL.md";
  return `---
description: Zero-perplexity Apple Silicon MLX LLM inference optimization, Metal kernels, roofline profiling, and GPUTRACE debugging.
globs: ["**/*.py", "**/*.metal"]
alwaysApply: false
---

# ${SKILL_NAME}

Load and follow the full skill instructions in \`${skillRef}\` whenever optimizing Apple Silicon MLX LLM inference, authoring custom \`mx.fast.metal_kernel\` / MSL kernels, profiling unified memory roofline ceilings, tuning KV-cache quantization, or capturing \`.gputrace\` profiles.

Mandatory guardrails:
- Measure baseline throughput and peak memory first; enforce Zero-Perplexity parity (\`ΔPPL <= 0.001\`, \`KL-div <= 1e-5\`).
- Follow the MLX Kernel Escalation Path: \`standard MLX -> mx.fast.* -> mx.compile -> mx.fast.metal_kernel -> C++ Primitive\`.
- Run bundled deterministic Python utilities with \`python3 -I\`.
- Use current MLX top-level memory APIs (\`mx.get_active_memory()\`, \`mx.get_peak_memory()\`, \`mx.get_cache_memory()\`, \`mx.device_info()\`).
`;
}

function printHelp() {
  const text = `mlx-fast-inference v${PKG_VERSION}
Universal agent skill & zero-dependency CLI for Apple Silicon MLX LLM optimization.

USAGE:
  mlx-fast-inference <command> [options]

COMMANDS:
  install     Install the skill into one or more coding-agent harnesses
  detect      Detect installed agent harnesses and resolved skill paths
  doctor      Validate SKILL.md (<200 lines, frontmatter) and probe MLX environment
  list        List bundled skill files and installed harness targets
  uninstall   Safely remove installed mlx-fast-inference targets

OPTIONS:
  --target <list>     auto (default), all, or comma-separated harness names:
                      ${HARNESS_ORDER.join(", ")}
  --scope <scope>     install/uninstall: project (default) | global
                      detect/doctor/list: project | global | both (default)
  --mode <mode>       copy (default) | symlink  [install only]
  --force             Overwrite existing installed targets  [install only]
  --dry-run           Preview filesystem actions without modifying disk
  --legacy-agent      Use .agent/skills/mlx-fast-inference for Antigravity
  --cursor-rule       Write/remove .cursor/rules/mlx-fast-inference.mdc bridge
  --json              Emit machine-readable JSON output
  -v, --version       Print CLI version
  -h, --help          Show this help message

EXAMPLES:
  npx mlx-fast-inference detect
  npx mlx-fast-inference install
  npx mlx-fast-inference install --target claude,cursor --scope project --cursor-rule
  npx mlx-fast-inference install --target all --scope project --dry-run
  npx mlx-fast-inference doctor
  npx mlx-fast-inference uninstall --target auto --scope project
`;
  process.stdout.write(text);
}

function exitWithError(message, showHint = true) {
  process.stderr.write(`Error: ${message}\n`);
  if (showHint) {
    process.stderr.write("Run `mlx-fast-inference --help` for usage.\n");
  }
  process.exit(1);
}

function pathExistsLstat(targetPath) {
  try {
    fs.lstatSync(targetPath);
    return true;
  } catch {
    return false;
  }
}

function getInstallEntryInfo(targetPath) {
  try {
    const stat = fs.lstatSync(targetPath);
    if (stat.isSymbolicLink()) {
      let linkTarget = null;
      let broken = false;
      try {
        linkTarget = fs.readlinkSync(targetPath);
        fs.statSync(targetPath);
      } catch {
        broken = true;
      }
      return {
        installed: true,
        mode: "symlink",
        linkTarget,
        broken,
      };
    }
    if (stat.isDirectory()) {
      return {
        installed: true,
        mode: "copy",
        linkTarget: null,
        broken: false,
      };
    }
    return {
      installed: true,
      mode: "file",
      linkTarget: null,
      broken: false,
    };
  } catch {
    return {
      installed: false,
      mode: null,
      linkTarget: null,
      broken: false,
    };
  }
}

function findCliBinary(binName) {
  const pathEnv = process.env.PATH || "";
  const dirs = pathEnv.split(path.delimiter).filter(Boolean);
  const exts =
    process.platform === "win32"
      ? (process.env.PATHEXT || ".EXE;.CMD;.BAT").split(";")
      : [""];
  for (const dir of dirs) {
    for (const ext of exts) {
      const candidate = path.join(dir, `${binName}${ext}`);
      try {
        fs.accessSync(candidate, fs.constants.X_OK);
        const stat = fs.statSync(candidate);
        if (stat.isFile()) {
          return candidate;
        }
      } catch {
        // continue searching PATH
      }
    }
  }
  return null;
}

function resolveHarnessPath(harnessId, scope, cwd, home, legacyAgent) {
  const spec = HARNESS_SPECS[harnessId];
  if (scope === "project") {
    return path.resolve(cwd, spec.projectRel(legacyAgent));
  }
  return path.resolve(home, spec.globalRel(legacyAgent));
}

function resolveCursorRulePath(scope, cwd, home) {
  const base = scope === "global" ? home : cwd;
  return path.resolve(base, ".cursor", "rules", CURSOR_RULE_FILENAME);
}

function displayPath(absPath, cwd, home) {
  const relCwd = path.relative(cwd, absPath);
  if (relCwd && !relCwd.startsWith("..") && !path.isAbsolute(relCwd)) {
    return relCwd;
  }
  const relHome = path.relative(home, absPath);
  if (relHome && !relHome.startsWith("..") && !path.isAbsolute(relHome)) {
    return path.join("~", relHome);
  }
  return absPath;
}

function detectHarnesses(scope, cwd, home, legacyAgent) {
  const results = [];
  for (const id of HARNESS_ORDER) {
    const spec = HARNESS_SPECS[id];
    const baseDir = scope === "project" ? cwd : home;
    const markers = scope === "project" ? spec.projectMarkers : spec.globalMarkers;
    const matchedDirs = markers
      .map((m) => path.resolve(baseDir, m))
      .filter((p) => pathExistsLstat(p));
    const matchedBins = spec.cliBins
      .map((b) => ({ bin: b, resolved: findCliBinary(b) }))
      .filter((item) => Boolean(item.resolved));
    const destPath = resolveHarnessPath(id, scope, cwd, home, legacyAgent);
    const installInfo = getInstallEntryInfo(destPath);

    results.push({
      harness: id,
      label: spec.label,
      scope,
      dirFound: matchedDirs.length > 0,
      matchedDirs: matchedDirs.map((p) => displayPath(p, cwd, home)),
      cliFound: matchedBins.length > 0,
      matchedClis: matchedBins.map((b) => b.bin),
      detected:
        scope === "project"
          ? matchedDirs.length > 0
          : matchedDirs.length > 0 || matchedBins.length > 0,
      installed: installInfo.installed,
      installMode: installInfo.mode,
      brokenSymlink: installInfo.broken,
      path: destPath,
      displayPath: displayPath(destPath, cwd, home),
    });
  }
  return results;
}

function parseTargetsArg(rawTarget) {
  if (rawTarget === undefined || rawTarget === null) {
    return { kind: "auto", targets: [] };
  }
  const trimmed = String(rawTarget).trim();
  if (!trimmed) {
    exitWithError("--target cannot be empty.");
  }
  const parts = trimmed
    .split(",")
    .map((p) => p.trim().toLowerCase())
    .filter((p) => p.length > 0);
  if (parts.length === 0) {
    exitWithError("--target cannot be empty.");
  }
  if (parts.includes("auto") || parts.includes("all")) {
    if (parts.length > 1) {
      exitWithError(
        `--target "${rawTarget}" cannot combine "auto" or "all" with explicit harness names.`
      );
    }
    return { kind: parts[0], targets: parts[0] === "all" ? [...HARNESS_ORDER] : [] };
  }

  const invalid = parts.filter((p) => !Object.prototype.hasOwnProperty.call(HARNESS_SPECS, p));
  if (invalid.length > 0) {
    exitWithError(
      `Unknown target(s): ${invalid.join(", ")}. Valid targets: auto, all, ${HARNESS_ORDER.join(", ")}.`
    );
  }
  // Preserve order, deduplicate repeated names
  return { kind: "explicit", targets: [...new Set(parts)] };
}

function parseCliArgs(argv) {
  if (argv.length === 0) {
    return { command: "help", options: {} };
  }

  const first = argv[0];
  if (first === "-h" || first === "--help" || first === "help") {
    return { command: "help", options: {} };
  }
  if (first === "-v" || first === "--version" || first === "version") {
    return { command: "version", options: {} };
  }

  const VALID_COMMANDS = new Set(["install", "detect", "doctor", "list", "uninstall"]);
  if (first.startsWith("-")) {
    exitWithError(`Unknown option "${first}". Expected a command first.`);
  }
  if (!VALID_COMMANDS.has(first)) {
    exitWithError(
      `Unknown command "${first}". Valid commands: install, detect, doctor, list, uninstall.`
    );
  }

  const command = first;
  const ALLOWED_FLAGS = {
    install: new Set([
      "--target",
      "--scope",
      "--mode",
      "--force",
      "--dry-run",
      "--legacy-agent",
      "--cursor-rule",
      "--json",
      "--help",
      "-h",
    ]),
    uninstall: new Set([
      "--target",
      "--scope",
      "--dry-run",
      "--legacy-agent",
      "--cursor-rule",
      "--json",
      "--help",
      "-h",
    ]),
    detect: new Set(["--scope", "--legacy-agent", "--json", "--help", "-h"]),
    doctor: new Set(["--scope", "--legacy-agent", "--json", "--help", "-h"]),
    list: new Set(["--scope", "--legacy-agent", "--json", "--help", "-h"]),
  };

  const VALUE_FLAGS = new Set(["--target", "--scope", "--mode"]);
  const allowed = ALLOWED_FLAGS[command];

  const options = {
    target: "auto",
    scope: command === "install" || command === "uninstall" ? "project" : "both",
    mode: "copy",
    force: false,
    dryRun: false,
    legacyAgent: false,
    cursorRule: false,
    json: false,
  };

  let i = 1;
  while (i < argv.length) {
    const raw = argv[i];
    if (raw === "-h" || raw === "--help") {
      return { command: "help", options: {} };
    }
    if (!raw.startsWith("-")) {
      exitWithError(`Unexpected positional argument "${raw}" for command "${command}".`);
    }

    let flag = raw;
    let inlineVal = undefined;
    const eqIdx = raw.indexOf("=");
    if (eqIdx !== -1) {
      flag = raw.slice(0, eqIdx);
      inlineVal = raw.slice(eqIdx + 1);
    }

    if (!allowed.has(flag)) {
      exitWithError(`Unknown or unsupported option "${flag}" for command "${command}".`);
    }

    if (VALUE_FLAGS.has(flag)) {
      let val = inlineVal;
      if (val === undefined) {
        if (i + 1 >= argv.length || argv[i + 1].startsWith("-")) {
          exitWithError(`Option "${flag}" requires a value.`);
        }
        val = argv[i + 1];
        i += 2;
      } else {
        i += 1;
      }
      if (flag === "--target") {
        options.target = val;
      } else if (flag === "--scope") {
        options.scope = val.trim().toLowerCase();
      } else if (flag === "--mode") {
        options.mode = val.trim().toLowerCase();
      }
    } else {
      if (inlineVal !== undefined) {
        exitWithError(`Boolean flag "${flag}" does not accept a value.`);
      }
      if (flag === "--force") options.force = true;
      else if (flag === "--dry-run") options.dryRun = true;
      else if (flag === "--legacy-agent") options.legacyAgent = true;
      else if (flag === "--cursor-rule") options.cursorRule = true;
      else if (flag === "--json") options.json = true;
      i += 1;
    }
  }

  // Validate option value domains
  if (command === "install" || command === "uninstall") {
    if (options.scope !== "project" && options.scope !== "global") {
      exitWithError(
        `Invalid --scope "${options.scope}" for "${command}". Expected "project" or "global".`
      );
    }
  } else {
    if (
      options.scope !== "project" &&
      options.scope !== "global" &&
      options.scope !== "both"
    ) {
      exitWithError(
        `Invalid --scope "${options.scope}" for "${command}". Expected "project", "global", or "both".`
      );
    }
  }

  if (command === "install") {
    if (options.mode !== "copy" && options.mode !== "symlink") {
      exitWithError(
        `Invalid --mode "${options.mode}". Expected "copy" or "symlink".`
      );
    }
  }

  return { command, options };
}

function shouldSkipCopyEntry(name) {
  return (
    name === "__pycache__" ||
    name === ".DS_Store" ||
    name === ".git" ||
    name.endsWith(".pyc") ||
    name.endsWith(".pyo")
  );
}

function copyDirRecursive(srcDir, dstDir) {
  const resolvedSrc = path.resolve(srcDir);
  const resolvedDst = path.resolve(dstDir);
  if (resolvedSrc === resolvedDst) {
    throw new Error(`Refusing to copy directory onto itself: ${resolvedDst}`);
  }
  fs.mkdirSync(resolvedDst, { recursive: true });
  const entries = fs.readdirSync(resolvedSrc, { withFileTypes: true });
  for (const entry of entries) {
    if (shouldSkipCopyEntry(entry.name)) continue;
    const srcPath = path.join(resolvedSrc, entry.name);
    const dstPath = path.join(resolvedDst, entry.name);
    if (entry.isDirectory()) {
      copyDirRecursive(srcPath, dstPath);
    } else if (entry.isSymbolicLink()) {
      const linkTarget = fs.readlinkSync(srcPath);
      fs.symlinkSync(linkTarget, dstPath);
    } else if (entry.isFile()) {
      fs.copyFileSync(srcPath, dstPath);
      const stat = fs.statSync(srcPath);
      fs.chmodSync(dstPath, stat.mode & 0o777);
    }
  }
}

function assertSafeSkillTargetPath(targetPath, expectedRoot) {
  const resolvedTarget = path.resolve(targetPath);
  const resolvedRoot = path.resolve(expectedRoot);
  if (path.basename(resolvedTarget) !== SKILL_NAME) {
    throw new Error(
      `Safety check failed: refusing to touch "${resolvedTarget}" (basename is not "${SKILL_NAME}").`
    );
  }
  if (path.basename(path.dirname(resolvedTarget)) !== "skills") {
    throw new Error(
      `Safety check failed: refusing to touch "${resolvedTarget}" (parent directory is not "skills").`
    );
  }
  const rel = path.relative(resolvedRoot, resolvedTarget);
  if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(
      `Safety check failed: "${resolvedTarget}" escapes root "${resolvedRoot}".`
    );
  }
  return resolvedTarget;
}

function assertSafeCursorRulePath(rulePath, expectedRoot) {
  const resolvedRule = path.resolve(rulePath);
  const resolvedRoot = path.resolve(expectedRoot);
  if (path.basename(resolvedRule) !== CURSOR_RULE_FILENAME) {
    throw new Error(
      `Safety check failed: refusing to touch "${resolvedRule}" (basename is not "${CURSOR_RULE_FILENAME}").`
    );
  }
  if (path.basename(path.dirname(resolvedRule)) !== "rules") {
    throw new Error(
      `Safety check failed: refusing to touch "${resolvedRule}" (parent directory is not "rules").`
    );
  }
  const rel = path.relative(resolvedRoot, resolvedRule);
  if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(
      `Safety check failed: "${resolvedRule}" escapes root "${resolvedRoot}".`
    );
  }
  return resolvedRule;
}

function deduplicateTargetPaths(targets, scope, cwd, home, legacyAgent) {
  const groups = new Map();
  for (const id of targets) {
    const dest = resolveHarnessPath(id, scope, cwd, home, legacyAgent);
    if (!groups.has(dest)) {
      groups.set(dest, {
        path: dest,
        displayPath: displayPath(dest, cwd, home),
        targets: [],
      });
    }
    groups.get(dest).targets.push(id);
  }
  return Array.from(groups.values());
}

function renderAsciiTable(headers, rows) {
  const widths = headers.map((h, idx) => {
    const maxCell = rows.reduce((max, row) => Math.max(max, String(row[idx] ?? "").length), 0);
    return Math.max(h.length, maxCell);
  });
  const sep = `+${widths.map((w) => "-".repeat(w + 2)).join("+")}+`;
  const fmtRow = (cells) =>
    `|${cells.map((c, idx) => ` ${String(c ?? "").padEnd(widths[idx])} `).join("|")}|`;

  return [sep, fmtRow(headers), sep, ...rows.map(fmtRow), sep].join("\n");
}

function stripYamlQuotes(value) {
  const trimmed = value.trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"') && trimmed.length >= 2) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'") && trimmed.length >= 2)
  ) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

function parseSimpleYamlFrontmatter(yamlText) {
  const lines = yamlText.split("\n");
  const root = {};
  const stack = [{ indent: -1, obj: root }];
  let lastScalar = null;

  let i = 0;
  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      i += 1;
      continue;
    }

    const indent = rawLine.length - rawLine.trimStart().length;

    // Handle plain multi-line scalar continuation lines indented under a string scalar key
    if (lastScalar && indent > lastScalar.indent && !/^[A-Za-z0-9_.-]+\s*:/.test(trimmed) && !trimmed.startsWith("- ")) {
      lastScalar.obj[lastScalar.key] = `${lastScalar.obj[lastScalar.key]} ${trimmed}`.trim();
      i += 1;
      continue;
    }
    lastScalar = null;

    // Pop stack back to parent indentation level
    while (stack.length > 1 && indent <= stack[stack.length - 1].indent) {
      stack.pop();
    }
    const currentObj = stack[stack.length - 1].obj;

    // Handle YAML list item inside a key if present
    if (trimmed.startsWith("- ")) {
      i += 1;
      continue;
    }

    const colonIdx = trimmed.indexOf(":");
    if (colonIdx === -1) {
      return { ok: false, error: `Invalid YAML frontmatter syntax at line: "${trimmed}"` };
    }

    const key = trimmed.slice(0, colonIdx).trim();
    const rest = trimmed.slice(colonIdx + 1).trim();

    if (!key) {
      return { ok: false, error: `Empty YAML key at line: "${trimmed}"` };
    }

    // Block scalar: |, >, |-, >-
    if (rest === "|" || rest === ">" || rest === "|-" || rest === ">-") {
      const folded = rest.startsWith(">");
      const blockLines = [];
      i += 1;
      let blockIndent = null;
      while (i < lines.length) {
        const nextRaw = lines[i];
        if (!nextRaw.trim()) {
          blockLines.push("");
          i += 1;
          continue;
        }
        const nextIndent = nextRaw.length - nextRaw.trimStart().length;
        if (nextIndent <= indent) break;
        if (blockIndent === null) blockIndent = nextIndent;
        blockLines.push(nextRaw.slice(Math.min(blockIndent, nextIndent)));
        i += 1;
      }
      const joined = folded
        ? blockLines.map((l) => l.trim()).filter(Boolean).join(" ")
        : blockLines.join("\n").trim();
      currentObj[key] = joined;
      continue;
    }

    // Nested mapping or list starting on next line
    if (rest === "") {
      // Peek next non-empty line
      let peek = i + 1;
      while (peek < lines.length && (!lines[peek].trim() || lines[peek].trim().startsWith("#"))) {
        peek += 1;
      }
      if (peek < lines.length) {
        const nextIndent = lines[peek].length - lines[peek].trimStart().length;
        const nextTrimmed = lines[peek].trim();
        if (nextIndent > indent && nextTrimmed.startsWith("- ")) {
          const arr = [];
          i = peek;
          while (i < lines.length) {
            const itemRaw = lines[i];
            const itemTrimmed = itemRaw.trim();
            if (!itemTrimmed || itemTrimmed.startsWith("#")) {
              i += 1;
              continue;
            }
            const itemIndent = itemRaw.length - itemRaw.trimStart().length;
            if (itemIndent <= indent || !itemTrimmed.startsWith("- ")) break;
            arr.push(stripYamlQuotes(itemTrimmed.slice(2)));
            i += 1;
          }
          currentObj[key] = arr;
          continue;
        }
        if (nextIndent > indent) {
          const child = {};
          currentObj[key] = child;
          stack.push({ indent, obj: child });
          i += 1;
          continue;
        }
      }
      currentObj[key] = "";
      i += 1;
      continue;
    }

    // Inline flow array: [a, b, c]
    if (rest.startsWith("[") && rest.endsWith("]")) {
      const inner = rest.slice(1, -1).trim();
      currentObj[key] = inner
        ? inner.split(",").map((s) => stripYamlQuotes(s))
        : [];
      i += 1;
      continue;
    }

    // Scalar value
    currentObj[key] = stripYamlQuotes(rest);
    if (!rest.startsWith('"') && !rest.startsWith("'")) {
      lastScalar = { indent, obj: currentObj, key };
    }
    i += 1;
  }

  return { ok: true, data: root };
}

function validateSkillMd(skillMdPath) {
  const result = {
    path: skillMdPath,
    exists: false,
    valid: false,
    lineCount: 0,
    maxLines: MAX_SKILL_LINES,
    frontmatter: null,
    errors: [],
  };

  if (!fs.existsSync(skillMdPath)) {
    result.errors.push(`SKILL.md not found at ${skillMdPath}`);
    return result;
  }

  result.exists = true;
  const rawContent = fs.readFileSync(skillMdPath, "utf8").replace(/\r\n/g, "\n");
  const splitLines = rawContent.split("\n");
  const lineCount =
    rawContent.endsWith("\n") && splitLines.length > 0
      ? splitLines.length - 1
      : splitLines.length;
  result.lineCount = lineCount;

  if (lineCount >= MAX_SKILL_LINES) {
    result.errors.push(
      `SKILL.md has ${lineCount} lines; must be strictly < ${MAX_SKILL_LINES} lines.`
    );
  }

  if (splitLines[0] !== "---") {
    result.errors.push("SKILL.md must begin with YAML frontmatter delimiter '---' on line 1.");
    return result;
  }

  let endIdx = -1;
  for (let idx = 1; idx < splitLines.length; idx += 1) {
    if (splitLines[idx] === "---") {
      endIdx = idx;
      break;
    }
  }
  if (endIdx === -1) {
    result.errors.push("SKILL.md YAML frontmatter is missing closing '---' delimiter.");
    return result;
  }

  const yamlBody = splitLines.slice(1, endIdx).join("\n");
  const parsed = parseSimpleYamlFrontmatter(yamlBody);
  if (!parsed.ok) {
    result.errors.push(parsed.error);
    return result;
  }

  const fm = parsed.data;
  result.frontmatter = fm;

  if (fm.name !== SKILL_NAME) {
    result.errors.push(
      `Frontmatter "name" must be "${SKILL_NAME}" (got ${JSON.stringify(fm.name ?? null)}).`
    );
  }

  if (typeof fm.description !== "string" || fm.description.trim().length === 0) {
    result.errors.push('Frontmatter "description" must be a non-empty string.');
  }

  const license = fm.license ?? (fm.metadata && typeof fm.metadata === "object" ? fm.metadata.license : undefined);
  if (license !== EXPECTED_LICENSE) {
    result.errors.push(
      `Frontmatter "license" must be "${EXPECTED_LICENSE}" (got ${JSON.stringify(license ?? null)}).`
    );
  }

  const rawAuthor =
    fm.author ?? (fm.metadata && typeof fm.metadata === "object" ? fm.metadata.author : undefined);
  const authorValue =
    rawAuthor && typeof rawAuthor === "object" && typeof rawAuthor.name === "string"
      ? rawAuthor.name
      : rawAuthor;
  if (authorValue !== EXPECTED_AUTHOR) {
    result.errors.push(
      `Frontmatter "author" (top-level or under metadata) must be "${EXPECTED_AUTHOR}" (got ${JSON.stringify(authorValue ?? null)}).`
    );
  }

  result.valid = result.errors.length === 0;
  return result;
}

function runMlxEnvProbe() {
  if (!fs.existsSync(BUNDLED_PROBE_SCRIPT)) {
    return {
      status: "unavailable",
      reason: `Probe script not found at ${BUNDLED_PROBE_SCRIPT}`,
      data: null,
    };
  }

  try {
    const stdout = execFileSync("python3", ["-I", BUNDLED_PROBE_SCRIPT], {
      encoding: "utf8",
      timeout: 15000,
      stdio: ["ignore", "pipe", "pipe"],
    });
    const trimmed = stdout.trim();
    if (!trimmed) {
      return {
        status: "warning",
        reason: "mlx_env_probe.py returned empty output.",
        data: null,
      };
    }
    const data = JSON.parse(trimmed);
    return {
      status: "ok",
      reason: null,
      data,
    };
  } catch (err) {
    if (err && err.code === "ENOENT") {
      return {
        status: "unavailable",
        reason: "python3 is not installed or not on PATH.",
        data: null,
      };
    }
    const stderr = err && err.stderr ? String(err.stderr).trim() : "";
    const stdout = err && err.stdout ? String(err.stdout).trim() : "";
    // Try parsing JSON from stdout even on non-zero exit if probe reported structured unavailability
    if (stdout) {
      try {
        const data = JSON.parse(stdout);
        return {
          status: "warning",
          reason: stderr || `Probe exited with status ${err.status ?? "unknown"}`,
          data,
        };
      } catch {
        // fall through
      }
    }
    return {
      status: "unavailable",
      reason: stderr || (err instanceof Error ? err.message : String(err)),
      data: null,
    };
  }
}

function summarizeProbeData(data) {
  if (!data || typeof data !== "object") return null;
  const hw = data.hardware || data.system || data.device || {};
  const mlx = data.mlx || data.versions || {};

  const chip =
    hw.chip ||
    hw.cpu_brand ||
    hw.architecture ||
    hw.model ||
    data.chip ||
    data.cpu_brand ||
    null;

  const memoryGb =
    hw.unified_memory_gb ??
    hw.memory_gb ??
    hw.ram_gb ??
    data.unified_memory_gb ??
    data.memory_gb ??
    null;

  const bandwidthGbs =
    hw.memory_bandwidth_gbps ??
    hw.bandwidth_gbps ??
    hw.memory_bandwidth_gbs ??
    hw.memory_bandwidth_gb_s ??
    hw.bandwidth_gbs ??
    hw.bandwidth_gb_s ??
    data.memory_bandwidth_gbps ??
    data.bandwidth_gbps ??
    data.memory_bandwidth_gbs ??
    data.bandwidth_gbs ??
    (data.roofline
      ? data.roofline.memory_bandwidth_gbps ??
        data.roofline.bandwidth_gbps ??
        data.roofline.bandwidth_gbs ??
        data.roofline.memory_bandwidth_gbs
      : null) ??
    null;

  const mlxVersion =
    (typeof mlx === "object" ? mlx.version || mlx.mlx : null) ||
    data.mlx_version ||
    null;

  const mlxAvailable =
    (typeof mlx === "object" && typeof mlx.available === "boolean" ? mlx.available : undefined) ??
    (typeof data.mlx_available === "boolean" ? data.mlx_available : undefined) ??
    Boolean(mlxVersion);

  const capabilities =
    (typeof mlx === "object"
      ? mlx.capabilities || mlx.apis || mlx.mx_fast || mlx.fast_ops
      : null) ||
    data.capabilities ||
    data.apis ||
    data.metal_apis ||
    null;

  return {
    chip,
    memoryGb,
    bandwidthGbs,
    mlxAvailable,
    mlxVersion,
    capabilities,
  };
}

function collectFilesRecursive(rootDir, baseDir = rootDir) {
  if (!fs.existsSync(rootDir)) return [];
  const out = [];
  const entries = fs.readdirSync(rootDir, { withFileTypes: true });
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (shouldSkipCopyEntry(entry.name)) continue;
    const full = path.join(rootDir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectFilesRecursive(full, baseDir));
    } else if (entry.isFile()) {
      const stat = fs.statSync(full);
      out.push({
        relativePath: path.relative(baseDir, full),
        bytes: stat.size,
      });
    }
  }
  return out;
}

function cmdDetect(options, cwd, home) {
  const scopes = options.scope === "both" ? ["project", "global"] : [options.scope];
  const byScope = {};
  for (const sc of scopes) {
    byScope[sc] = detectHarnesses(sc, cwd, home, options.legacyAgent);
  }

  if (options.json) {
    process.stdout.write(
      JSON.stringify(
        {
          version: PKG_VERSION,
          cwd,
          scope: options.scope,
          legacyAgent: options.legacyAgent,
          harnesses: byScope,
        },
        null,
        2
      ) + "\n"
    );
    return;
  }

  for (const sc of scopes) {
    const heading =
      sc === "project" ? `Project Scope (${cwd})` : `Global Scope (${home})`;
    process.stdout.write(`\n${heading}\n`);
    const rows = byScope[sc].map((item) => [
      item.harness,
      item.dirFound ? "yes" : "no",
      item.cliFound ? item.matchedClis.join(",") : "no",
      item.installed
        ? item.brokenSymlink
          ? "broken-link"
          : item.installMode
        : "no",
      item.displayPath,
    ]);
    process.stdout.write(
      renderAsciiTable(["Harness", "Dir", "CLI", "Installed", "Resolved Path"], rows) + "\n"
    );
  }

  if (scopes.includes("project")) {
    const shared = options.legacyAgent
      ? "agents, codex -> .agents/skills/mlx-fast-inference (antigravity -> .agent/skills/mlx-fast-inference)"
      : "agents, antigravity, codex share .agents/skills/mlx-fast-inference (deduplicated automatically on install)";
    process.stdout.write(`\nNote: In project scope, ${shared}.\n`);
  }
}

function cmdInstall(options, cwd, home) {
  const parsedTarget = parseTargetsArg(options.target);
  const scope = options.scope;
  const rootDir = scope === "project" ? cwd : home;
  const detectedAll = detectHarnesses(scope, cwd, home, options.legacyAgent);

  let selectedTargets = [];
  let autoFallbackNote = null;

  if (parsedTarget.kind === "auto") {
    selectedTargets = detectedAll.filter((d) => d.detected).map((d) => d.harness);
    if (selectedTargets.length === 0) {
      selectedTargets = ["agents"];
      autoFallbackNote =
        scope === "project"
          ? `No project harness directories detected in ${cwd}; defaulting to universal target "agents" (.agents/skills/${SKILL_NAME}, shared by Agents, Antigravity, and Codex).`
          : `No global harness directories or CLIs detected; defaulting to universal target "agents" (~/.agents/skills/${SKILL_NAME}).`;
    }
  } else {
    selectedTargets = parsedTarget.targets;
  }

  const bundledExists = fs.existsSync(BUNDLED_SKILL_DIR) && fs.existsSync(BUNDLED_SKILL_MD);
  if (!bundledExists && !options.dryRun) {
    exitWithError(
      `Bundled skill directory is missing or incomplete at ${BUNDLED_SKILL_DIR} (expected SKILL.md).`,
      false
    );
  }

  const deduped = deduplicateTargetPaths(selectedTargets, scope, cwd, home, options.legacyAgent);
  const actions = [];
  const warnings = [];
  const notes = [];

  if (!bundledExists && options.dryRun) {
    warnings.push(
      `Bundled SKILL.md not yet present at ${BUNDLED_SKILL_MD}; showing dry-run plan only.`
    );
  }

  if (autoFallbackNote) {
    notes.push(autoFallbackNote);
  }

  if (options.mode === "symlink" && scope === "project") {
    warnings.push(
      "--mode symlink in project scope creates machine-local symlinks that are not portable across git clones. Prefer --mode copy for project skills."
    );
  }

  for (const group of deduped) {
    const safePath = assertSafeSkillTargetPath(group.path, rootDir);
    const exists = pathExistsLstat(safePath);

    if (exists && !options.force) {
      actions.push({
        type: "skill",
        status: options.dryRun ? "would-skip" : "skipped",
        reason: "already exists (re-run with --force to overwrite)",
        mode: options.mode,
        path: safePath,
        displayPath: group.displayPath,
        covers: group.targets,
      });
      continue;
    }

    if (options.dryRun) {
      actions.push({
        type: "skill",
        status: exists ? "would-overwrite" : "would-install",
        mode: options.mode,
        path: safePath,
        displayPath: group.displayPath,
        covers: group.targets,
      });
      continue;
    }

    if (exists) {
      const existingStat = fs.lstatSync(safePath);
      if (existingStat.isSymbolicLink()) {
        fs.unlinkSync(safePath);
      } else {
        fs.rmSync(safePath, { recursive: true, force: true });
      }
    }
    fs.mkdirSync(path.dirname(safePath), { recursive: true });

    if (options.mode === "symlink") {
      fs.symlinkSync(BUNDLED_SKILL_DIR, safePath, "dir");
    } else {
      copyDirRecursive(BUNDLED_SKILL_DIR, safePath);
    }

    actions.push({
      type: "skill",
      status: exists ? "overwritten" : "installed",
      mode: options.mode,
      path: safePath,
      displayPath: group.displayPath,
      covers: group.targets,
    });
  }

  // Optional --cursor-rule bridge file
  if (options.cursorRule) {
    const rulePath = assertSafeCursorRulePath(resolveCursorRulePath(scope, cwd, home), rootDir);
    const ruleDisplay = displayPath(rulePath, cwd, home);
    const exists = pathExistsLstat(rulePath);

    if (scope === "global") {
      notes.push(
        "Cursor primarily loads `.mdc` rules from project `.cursor/rules/`; consider running `--cursor-rule` in `--scope project` as well."
      );
    }

    if (exists && !options.force) {
      actions.push({
        type: "cursor-rule",
        status: options.dryRun ? "would-skip" : "skipped",
        reason: "already exists (re-run with --force to overwrite)",
        mode: "file",
        path: rulePath,
        displayPath: ruleDisplay,
        covers: ["cursor"],
      });
    } else if (options.dryRun) {
      actions.push({
        type: "cursor-rule",
        status: exists ? "would-overwrite" : "would-install",
        mode: "file",
        path: rulePath,
        displayPath: ruleDisplay,
        covers: ["cursor"],
      });
    } else {
      fs.mkdirSync(path.dirname(rulePath), { recursive: true });
      fs.writeFileSync(rulePath, getCursorRuleContent(scope), "utf8");
      actions.push({
        type: "cursor-rule",
        status: exists ? "overwritten" : "installed",
        mode: "file",
        path: rulePath,
        displayPath: ruleDisplay,
        covers: ["cursor"],
      });
    }
  }

  const coveredSet = new Set(deduped.flatMap((g) => g.targets));
  if (
    coveredSet.has("antigravity") ||
    (!options.legacyAgent && coveredSet.has("agents"))
  ) {
    notes.push(HARNESS_SPECS.antigravity.postInstallNote);
  }

  const skippedCount = actions.filter(
    (a) => a.status === "skipped" || a.status === "would-skip"
  ).length;
  if (skippedCount > 0 && !options.dryRun) {
    warnings.push(
      `Skipped ${skippedCount} existing target(s). Re-run with --force to overwrite.`
    );
  }

  if (options.json) {
    process.stdout.write(
      JSON.stringify(
        {
          command: "install",
          version: PKG_VERSION,
          scope,
          mode: options.mode,
          dryRun: options.dryRun,
          force: options.force,
          legacyAgent: options.legacyAgent,
          cursorRule: options.cursorRule,
          actions,
          warnings,
          notes,
        },
        null,
        2
      ) + "\n"
    );
    return;
  }

  const header = options.dryRun
    ? `Dry-run install plan (${scope} scope, mode=${options.mode}):`
    : `Install results (${scope} scope, mode=${options.mode}):`;
  process.stdout.write(`${header}\n`);

  for (const act of actions) {
    const coversText = act.covers.length > 0 ? ` -> covers: ${act.covers.join(", ")}` : "";
    const reasonText = act.reason ? ` — ${act.reason}` : "";
    process.stdout.write(
      `  [${act.status}] ${act.displayPath} (${act.mode})${coversText}${reasonText}\n`
    );
  }

  for (const w of warnings) {
    process.stdout.write(`Warning: ${w}\n`);
  }
  for (const n of notes) {
    process.stdout.write(`Note: ${n}\n`);
  }
}

function cmdUninstall(options, cwd, home) {
  const parsedTarget = parseTargetsArg(options.target);
  const scope = options.scope;
  const rootDir = scope === "project" ? cwd : home;
  const detectedAll = detectHarnesses(scope, cwd, home, options.legacyAgent);

  let selectedTargets = [];
  if (parsedTarget.kind === "auto") {
    selectedTargets = detectedAll.filter((d) => d.installed).map((d) => d.harness);
  } else {
    selectedTargets = parsedTarget.targets;
  }

  const deduped = deduplicateTargetPaths(selectedTargets, scope, cwd, home, options.legacyAgent);
  const actions = [];

  for (const group of deduped) {
    const safePath = assertSafeSkillTargetPath(group.path, rootDir);
    const info = getInstallEntryInfo(safePath);

    if (!info.installed) {
      actions.push({
        type: "skill",
        status: "not-installed",
        path: safePath,
        displayPath: group.displayPath,
        covers: group.targets,
      });
      continue;
    }

    if (options.dryRun) {
      actions.push({
        type: "skill",
        status: "would-remove",
        mode: info.mode,
        path: safePath,
        displayPath: group.displayPath,
        covers: group.targets,
      });
      continue;
    }

    if (info.mode === "symlink") {
      fs.unlinkSync(safePath);
    } else {
      fs.rmSync(safePath, { recursive: true, force: false });
    }

    actions.push({
      type: "skill",
      status: "removed",
      mode: info.mode,
      path: safePath,
      displayPath: group.displayPath,
      covers: group.targets,
    });
  }

  if (options.cursorRule) {
    const rulePath = assertSafeCursorRulePath(resolveCursorRulePath(scope, cwd, home), rootDir);
    const ruleDisplay = displayPath(rulePath, cwd, home);
    if (!pathExistsLstat(rulePath)) {
      actions.push({
        type: "cursor-rule",
        status: "not-installed",
        path: rulePath,
        displayPath: ruleDisplay,
        covers: ["cursor"],
      });
    } else {
      const stat = fs.lstatSync(rulePath);
      if (stat.isDirectory()) {
        exitWithError(`Refusing to remove directory at cursor rule path: ${rulePath}`, false);
      }
      if (options.dryRun) {
        actions.push({
          type: "cursor-rule",
          status: "would-remove",
          mode: "file",
          path: rulePath,
          displayPath: ruleDisplay,
          covers: ["cursor"],
        });
      } else {
        fs.unlinkSync(rulePath);
        actions.push({
          type: "cursor-rule",
          status: "removed",
          mode: "file",
          path: rulePath,
          displayPath: ruleDisplay,
          covers: ["cursor"],
        });
      }
    }
  }

  if (options.json) {
    process.stdout.write(
      JSON.stringify(
        {
          command: "uninstall",
          version: PKG_VERSION,
          scope,
          dryRun: options.dryRun,
          actions,
        },
        null,
        2
      ) + "\n"
    );
    return;
  }

  if (actions.length === 0) {
    process.stdout.write(`No installed ${SKILL_NAME} targets found in ${scope} scope.\n`);
    return;
  }

  const header = options.dryRun
    ? `Dry-run uninstall plan (${scope} scope):`
    : `Uninstall results (${scope} scope):`;
  process.stdout.write(`${header}\n`);
  for (const act of actions) {
    const coversText = act.covers.length > 0 ? ` (covers: ${act.covers.join(", ")})` : "";
    process.stdout.write(`  [${act.status}] ${act.displayPath}${coversText}\n`);
  }
}

function cmdList(options, cwd, home) {
  const scopes = options.scope === "both" ? ["project", "global"] : [options.scope];
  const bundledFiles = collectFilesRecursive(BUNDLED_SKILL_DIR);
  const installedTargets = [];

  for (const sc of scopes) {
    const items = detectHarnesses(sc, cwd, home, options.legacyAgent);
    for (const item of items) {
      if (item.installed) {
        const info = getInstallEntryInfo(item.path);
        installedTargets.push({
          harness: item.harness,
          scope: sc,
          mode: info.mode,
          linkTarget: info.linkTarget,
          brokenSymlink: info.broken,
          path: item.path,
          displayPath: item.displayPath,
        });
      }
    }
    const rulePath = resolveCursorRulePath(sc, cwd, home);
    if (pathExistsLstat(rulePath)) {
      installedTargets.push({
        harness: "cursor-rule",
        scope: sc,
        mode: "file",
        linkTarget: null,
        brokenSymlink: false,
        path: rulePath,
        displayPath: displayPath(rulePath, cwd, home),
      });
    }
  }

  if (options.json) {
    process.stdout.write(
      JSON.stringify(
        {
          version: PKG_VERSION,
          bundledSkillDir: BUNDLED_SKILL_DIR,
          bundledFiles,
          installedTargets,
        },
        null,
        2
      ) + "\n"
    );
    return;
  }

  process.stdout.write(`Bundled Skill Files (${BUNDLED_SKILL_DIR}):\n`);
  if (bundledFiles.length === 0) {
    process.stdout.write("  (none found)\n");
  } else {
    for (const f of bundledFiles) {
      process.stdout.write(`  - ${f.relativePath} (${f.bytes} bytes)\n`);
    }
  }

  process.stdout.write(`\nInstalled Targets (scope=${options.scope}):\n`);
  if (installedTargets.length === 0) {
    process.stdout.write("  (none installed)\n");
  } else {
    const rows = installedTargets.map((t) => [
      t.harness,
      t.scope,
      t.brokenSymlink ? "broken-link" : t.mode,
      t.linkTarget ? `${t.displayPath} -> ${t.linkTarget}` : t.displayPath,
    ]);
    process.stdout.write(
      renderAsciiTable(["Target", "Scope", "Mode", "Path"], rows) + "\n"
    );
  }
}

function cmdDoctor(options, cwd, home) {
  const scopes = options.scope === "both" ? ["project", "global"] : [options.scope];
  const bundledCheck = validateSkillMd(BUNDLED_SKILL_MD);

  // Deduplicate installed SKILL.md paths across harnesses
  const installedChecksMap = new Map();
  const installedLocations = [];

  for (const sc of scopes) {
    const items = detectHarnesses(sc, cwd, home, options.legacyAgent);
    for (const item of items) {
      if (!item.installed) continue;
      const skillMdPath = path.join(item.path, "SKILL.md");
      if (!installedChecksMap.has(skillMdPath)) {
        installedChecksMap.set(skillMdPath, {
          scope: sc,
          harnesses: [],
          displayPath: item.displayPath,
          check: validateSkillMd(skillMdPath),
        });
      }
      installedChecksMap.get(skillMdPath).harnesses.push(item.harness);
      installedLocations.push({
        harness: item.harness,
        scope: sc,
        mode: item.installMode,
        path: item.path,
        displayPath: item.displayPath,
      });
    }
  }

  const installedChecks = Array.from(installedChecksMap.values());
  const probe = runMlxEnvProbe();
  const probeSummary = summarizeProbeData(probe.data);

  const hasInvalidInstalled = installedChecks.some((entry) => !entry.check.valid);
  const ok = bundledCheck.valid && !hasInvalidInstalled;

  if (options.json) {
    process.stdout.write(
      JSON.stringify(
        {
          ok,
          version: PKG_VERSION,
          bundledSkill: bundledCheck,
          installedSkills: installedChecks,
          installedLocations,
          environmentProbe: {
            status: probe.status,
            reason: probe.reason,
            summary: probeSummary,
            raw: probe.data,
          },
        },
        null,
        2
      ) + "\n"
    );
    if (!ok) process.exit(1);
    return;
  }

  process.stdout.write(`mlx-fast-inference doctor (v${PKG_VERSION})\n\n`);

  // 1. Bundled SKILL.md
  const bStatus = bundledCheck.valid ? "PASS" : "FAIL";
  process.stdout.write(
    `[Bundled SKILL.md] ${bStatus} (${bundledCheck.lineCount}/${MAX_SKILL_LINES - 1} max lines) — ${bundledCheck.path}\n`
  );
  if (bundledCheck.errors.length > 0) {
    for (const err of bundledCheck.errors) {
      process.stdout.write(`  - ${err}\n`);
    }
  } else {
    const fm = bundledCheck.frontmatter || {};
    const author =
      fm.author ?? (fm.metadata && typeof fm.metadata === "object" ? fm.metadata.author : "");
    const license =
      fm.license ?? (fm.metadata && typeof fm.metadata === "object" ? fm.metadata.license : "");
    process.stdout.write(
      `  name=${fm.name} | license=${license} | author=${typeof author === "object" ? author.name : author}\n`
    );
  }

  // 2. Installed locations
  process.stdout.write(`\n[Installed Skills] (scope=${options.scope})\n`);
  if (installedChecks.length === 0) {
    process.stdout.write("  None installed in checked scope(s).\n");
  } else {
    for (const entry of installedChecks) {
      const st = entry.check.valid ? "PASS" : "FAIL";
      process.stdout.write(
        `  ${st} ${entry.displayPath} (${entry.check.lineCount} lines) — covers: ${entry.harnesses.join(", ")}\n`
      );
      for (const err of entry.check.errors) {
        process.stdout.write(`    - ${err}\n`);
      }
    }
  }

  // 3. MLX Environment Probe
  process.stdout.write("\n[MLX Environment Probe]\n");
  if (probe.status === "unavailable") {
    process.stdout.write(`  Unavailable: ${probe.reason}\n`);
  } else {
    if (probe.reason) {
      process.stdout.write(`  Warning: ${probe.reason}\n`);
    }
    if (probeSummary) {
      if (probeSummary.chip) process.stdout.write(`  Chip:             ${probeSummary.chip}\n`);
      if (probeSummary.memoryGb !== null) {
        process.stdout.write(`  Unified Memory:   ${probeSummary.memoryGb} GB\n`);
      }
      if (probeSummary.bandwidthGbs !== null) {
        process.stdout.write(`  Memory Bandwidth: ${probeSummary.bandwidthGbs} GB/s\n`);
      }
      process.stdout.write(
        `  MLX Available:    ${probeSummary.mlxAvailable ? `yes (${probeSummary.mlxVersion || "detected"})` : "no (install mlx on Apple Silicon to run GPU benchmarks)"}\n`
      );
      if (probeSummary.capabilities && typeof probeSummary.capabilities === "object") {
        const capEntries = Object.entries(probeSummary.capabilities)
          .map(([k, v]) => `${k}=${Boolean(v) ? "yes" : "no"}`)
          .join(", ");
        if (capEntries) {
          process.stdout.write(`  API Capabilities: ${capEntries}\n`);
        }
      }
    } else {
      process.stdout.write("  Probe completed and returned structured JSON.\n");
    }
  }

  if (!ok) {
    process.exit(1);
  }
}

function main() {
  const { command, options } = parseCliArgs(process.argv.slice(2));
  const cwd = process.cwd();
  const home = os.homedir();

  if (command === "help") {
    printHelp();
    return;
  }
  if (command === "version") {
    process.stdout.write(`mlx-fast-inference v${PKG_VERSION}\n`);
    return;
  }
  if (command === "detect") {
    cmdDetect(options, cwd, home);
    return;
  }
  if (command === "install") {
    cmdInstall(options, cwd, home);
    return;
  }
  if (command === "uninstall") {
    cmdUninstall(options, cwd, home);
    return;
  }
  if (command === "list") {
    cmdList(options, cwd, home);
    return;
  }
  if (command === "doctor") {
    cmdDoctor(options, cwd, home);
  }
}

main();
