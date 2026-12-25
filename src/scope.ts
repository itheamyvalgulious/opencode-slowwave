// ---------------------------------------------------------------------------
// v3 — Canonical directory identity and scope isolation.
//
// A memory is only useful if it is retrieved under the SAME project identity it
// was written under. On this machine `/home/ithea/projects/X` is a symlink to
// `/dat/projects/X`, so the raw path a session reports and the path a store was
// written under can differ while denoting one project. Every scope decision in
// v3 goes through canonicalizeDir() so:
//
//   * a symlinked alias resolves to one canonical project id,
//   * configurable path aliases (plugin option `pathAliases`, or
//     OPENCODE_MEMORY_PATH_ALIASES) can map any additional mount point,
//   * a matching sibling path is auto-mapped when it exists on disk,
//   * a global entry that plainly describes ONE repository can be detected
//     (detectScopeLeak) instead of polluting every project's recall.
//
// The functions are pure aside from fs.realpathSync/existsSync probes and are
// shared by recall.ts, write.ts, dream.ts and the plugin runtime.
// ---------------------------------------------------------------------------

import fs from "node:fs"
import os from "node:os"

export type PathAliases = Record<string, string>

export type ScopeOptions = {
  /** `from` -> `to` prefix mappings (longest prefix wins). */
  pathAliases?: PathAliases
  /** Home directory used for `~` expansion (defaults to os.homedir()). */
  home?: string
  /** Treat a project entry for a parent directory as visible in its children. */
  allowNested?: boolean
  /** Disable the built-in `/home/<user>/projects` -> `/dat/projects` rule. */
  disableDefaultProjectAlias?: boolean
}

const OPTION_KEYS = new Set([
  "pathAliases",
  "home",
  "allowNested",
  "disableDefaultProjectAlias",
])

/** `{"/home/ithea/projects": "/dat/projects"}` or `"/a=/b;/c=/d"` or JSON text. */
export function parsePathAliases(raw: unknown): PathAliases {
  const out: PathAliases = {}
  if (!raw) return out
  if (typeof raw === "string") {
    const text = raw.trim()
    if (!text) return out
    if (text.startsWith("{")) {
      try {
        return parsePathAliases(JSON.parse(text))
      } catch {
        return out
      }
    }
    for (const pair of text.split(/[;,\n]+/)) {
      const idx = pair.indexOf("=")
      if (idx <= 0) continue
      const from = normalizeSlashes(pair.slice(0, idx).trim())
      const to = normalizeSlashes(pair.slice(idx + 1).trim())
      if (from && to) out[from] = to
    }
    return out
  }
  if (typeof raw === "object") {
    for (const [key, value] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof value !== "string") continue
      const from = normalizeSlashes(key.trim())
      const to = normalizeSlashes(value.trim())
      if (from && to) out[from] = to
    }
  }
  return out
}

/** Aliases from OPENCODE_SLOWWAVE_PATH_ALIASES (or legacy OPENCODE_MEMORY_PATH_ALIASES). */
export function aliasesFromEnv(env: Record<string, string | undefined> = process.env): PathAliases {
  return parsePathAliases(env.OPENCODE_SLOWWAVE_PATH_ALIASES || env.OPENCODE_MEMORY_PATH_ALIASES)
}

function normalizeSlashes(value: string): string {
  if (!value) return ""
  let d = String(value).trim().replace(/\\/g, "/")
  d = d.replace(/\/{2,}/g, "/")
  if (d.length > 1) d = d.replace(/\/+$/, "")
  return d
}

function looksLikeOptions(value: unknown): value is ScopeOptions {
  if (!value || typeof value !== "object") return false
  return Object.keys(value as Record<string, unknown>).some((k) => OPTION_KEYS.has(k))
}

function toOptions(input?: PathAliases | ScopeOptions): ScopeOptions {
  if (!input) return {}
  if (looksLikeOptions(input)) return input
  return { pathAliases: input as PathAliases }
}

function realpathSafe(p: string): string {
  if (!p) return p
  try {
    return fs.realpathSync(p)
  } catch {
    return p
  }
}

function prefixReplace(dir: string, from: string, to: string): string | undefined {
  if (!from) return undefined
  if (dir === from) return to
  if (dir.startsWith(from + "/")) return to + dir.slice(from.length)
  return undefined
}

/**
 * Auto-map a path to a matching sibling prefix when that sibling exists on
 * disk. This is what makes a store written under `/dat/projects` reachable from
 * a session that reports `/home/<user>/projects` even when neither path is a
 * configured alias and the symlink is not present (e.g. inside a sandbox).
 */
function autoSibling(dir: string, aliases: PathAliases): string | undefined {
  const candidates: Array<[string, string]> = Object.entries(aliases)
  // `/home/<u>/projects` style roots get the machine's canonical /dat/projects.
  const homeProjects = /^\/(?:home|Users)\/[^/]+\/projects(?=\/|$)/.exec(dir)
  if (homeProjects) candidates.push([homeProjects[0], "/dat/projects"])
  if (dir === "/root/projects" || dir.startsWith("/root/projects/")) {
    candidates.push(["/root/projects", "/dat/projects"])
  }
  for (const [from, to] of candidates) {
    const mapped = prefixReplace(dir, from, to)
    if (!mapped || mapped === dir) continue
    if (fs.existsSync(mapped)) return mapped
  }
  return undefined
}

/**
 * Canonical project identity for a directory.
 *
 * Order: slash normalisation -> `~` expansion -> symlink resolution -> explicit
 * aliases (longest first) -> built-in `/home/<user>/projects` rule -> sibling
 * auto-map -> symlink resolution again.
 */
const CANON_CACHE = new Map<string, string>()
const CANON_CACHE_MAX = 4096

export function clearCanonicalizeCache(): void {
  CANON_CACHE.clear()
}

function canonicalCacheKey(rawDir: string, opts: ScopeOptions): string {
  const aliases = Object.entries(opts.pathAliases ?? {})
    .map(([from, to]) => [from, to] as const)
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .map(([from, to]) => from + "=" + to)
    .join(";")
  return [rawDir, opts.home ?? "", opts.allowNested ? "1" : "0", opts.disableDefaultProjectAlias ? "1" : "0", aliases].join(String.fromCharCode(0))
}

// Memoised canonicalisation (M5 syscall hygiene): recall used to call
// fs.realpathSync once per entry per query; the mapping is pure for a given
// (dir, options) pair inside one process, so a bounded cache removes the storm.
export function canonicalizeDir(dir: string | null | undefined, options?: PathAliases | ScopeOptions): string {
  const opts = toOptions(options)
  const rawDir = String(dir ?? "")
  if (!rawDir) return ""
  const cacheKey = canonicalCacheKey(rawDir, opts)
  const cached = CANON_CACHE.get(cacheKey)
  if (cached !== undefined) return cached
  let d = normalizeSlashes(rawDir)
  const home = normalizeSlashes(opts.home ?? os.homedir())
  if (d === "~") d = home
  else if (d.startsWith("~/")) d = home + d.slice(1)
  d = realpathSafe(d)

  const aliases = Object.entries(opts.pathAliases ?? {})
    .map(([from, to]) => [normalizeSlashes(from), normalizeSlashes(to)] as const)
    .filter(([from, to]) => from && to)
    .sort((a, b) => b[0].length - a[0].length)
  for (const [from, to] of aliases) {
    const mapped = prefixReplace(d, from, to)
    if (mapped) {
      d = mapped
      break
    }
  }

  if (!opts.disableDefaultProjectAlias) {
    const defaultMapped = /^\/(?:home|Users)\/[^/]+\/projects(?=\/|$)/.exec(d)
    if (defaultMapped) d = "/dat/projects" + d.slice(defaultMapped[0].length)
    if (d === "/root/projects" || d.startsWith("/root/projects/")) {
      d = "/dat/projects" + d.slice("/root/projects".length)
    }
  }

  const sibling = autoSibling(d, Object.fromEntries(aliases))
  if (sibling) d = sibling
  d = realpathSafe(d)
  if (CANON_CACHE.size >= CANON_CACHE_MAX) CANON_CACHE.clear()
  CANON_CACHE.set(cacheKey, d)
  return d
}

export type ScopeEntryLike = {
  scope?: string
  projectID?: string | null
  text?: string
  category?: string
  id?: string
}

/** Equality of two project identities under the same canonicalisation rules. */
export function sameProject(a: string | null | undefined, b: string | null | undefined, options?: PathAliases | ScopeOptions): boolean {
  const ca = canonicalizeDir(a, options)
  const cb = canonicalizeDir(b, options)
  if (!ca || !cb) return ca === cb
  return ca === cb
}

/**
 * Scope gate used by every read path: global entries are always visible, a
 * project entry only inside its own canonical project.
 */
export function isProjectVisible(entry: ScopeEntryLike, canonicalDir: string, options?: PathAliases | ScopeOptions): boolean {
  const opts = toOptions(options)
  if (entry.scope === "global" || !entry.scope) return true
  if (entry.scope !== "project") return false
  const dir = canonicalizeDir(canonicalDir, opts)
  const project = canonicalizeDir(entry.projectID, opts)
  if (!dir) return false
  if (!project) return false
  if (project === dir) return true
  if (opts.allowNested) {
    return dir.startsWith(project + "/") || project.startsWith(dir + "/")
  }
  return false
}

export type ScopeLeak = {
  leak: boolean
  reason?: string
  /** The project the entry most plausibly belongs to, when the text names one. */
  suggestedProjectID?: string
  confidence?: number
  /** The exact path / phrase / marker that triggered the leak (for query exemption). */
  marker?: string
  /** Distinct topic cues that, when present in the query, make the entry relevant. */
  topics?: string[]
}

const PROJECT_PATH_RE =
  /\/dat\/projects\/[A-Za-z0-9._-]+|\/home\/[^/\s"'`]+\/projects\/[A-Za-z0-9._-]+|\/root\/projects\/[A-Za-z0-9._-]+/g
const HOME_APPS_PATH_RE = /\/home\/[^/\s"'`]+\/Apps\/[A-Za-z0-9._-]+/g
const HOME_REPO_PATH_RE = /\/home\/([^/\s"'`]+)\/([A-Za-z0-9._-]+)/g
const TILDE_PROJECT_RE = /~\/(?:projects|Apps)\//
const GODOT_FILE_RE = /\b[A-Za-z][A-Za-z0-9_]*\.gd\b/
const DEICTIC_PROJECT_RE =
  /(?:该[^\s，。；：、,;]{0,4}项目|本项目|当前项目|此项目|这个项目|本仓库|当前仓库|这个仓库|此仓库)/

// Home directories that are NOT a project checkout; they must never be
// mistaken for `/home/<user>/<repo>`.
const HOME_NON_REPO_DIRS = new Set([
  ".config", ".local", ".cache", ".ssh", ".gnupg", ".nvm", ".bun", ".npm", ".cargo", ".rustup", ".agents",
  ".opencode", ".vscode", ".cursor", ".codex", ".gemini", ".claude", "Desktop", "Downloads", "Documents",
  "Pictures", "Music", "Videos", "Public", "Templates", "tmp", "temp", "projects", "Apps", "bin", "src", "opt",
  "share", "snap", "node_modules",
])

const SINGLE_PROJECT_MARKERS: Array<{
  marker: RegExp
  reason: string
  confidence: number
  topics?: string[]
}> = [
  { marker: /\bow-machines\b/i, reason: "single_project_ow_machines", confidence: 0.6, topics: ["ow-machines", "owmachines"] },
  { marker: /\bpush-machines\b/i, reason: "single_project_ow_machines", confidence: 0.6, topics: ["push-machines", "ow-machines"] },
  { marker: /\bFrontierCloud\b/i, reason: "single_project_frontiercloud", confidence: 0.6, topics: ["frontiercloud"] },
  {
    marker: /\battr-gamejam\b/i,
    reason: "single_project_attr_gamejam",
    confidence: 0.65,
    topics: ["attr-gamejam", "attr_gamejam", "属性炼金", "gamejam"],
  },
  {
    marker: /LevelData\.gd|LevelPlayer\.gd/,
    reason: "single_project_godot_levels",
    confidence: 0.65,
    topics: ["leveldata.gd", "levelplayer.gd", "godot"],
  },
  {
    marker: /\bgamejam_2612_turn\b|\bnovel-studio\b|\bvideohoster\b|\bagy_manager\b/,
    reason: "single_project_named_repo",
    confidence: 0.6,
    topics: ["gamejam_2612_turn", "novel-studio", "videohoster", "agy_manager"],
  },
]

/**
 * Task / single-engagement markers that are NOT cross-project knowledge: a
 * game-asset acceptance checklist, a job-application bounce ticket or a
 * one-off browser handoff belong to ONE engagement, not to global memory.
 */
const SINGLE_ENGAGEMENT_MARKERS: Array<{
  marker: RegExp
  reason: string
  confidence: number
  topics?: string[]
}> = [
  {
    marker: /(?:像素\s*\/\s*游戏资产|像素美术|像素风格|像素\/游戏|游戏资产|pixel[-_ ]?art|pixel\s+art|game[-_ ]?assets?)/i,
    reason: "single_project_game_asset",
    confidence: 0.65,
    topics: ["像素", "游戏资产", "pixel art", "pixel-art", "game asset", "game-asset", "游戏"],
  },
  {
    marker: /\bGodot\b/i,
    reason: "single_project_godot",
    confidence: 0.55,
    topics: ["godot"],
  },
  {
    marker: /(?:verify_all\.py|static_diff_after|feature_stamp|feature_audit|connected_uniform_status|new_rules_exploration|Tiled\s*导出|shipped\s*资产)/i,
    reason: "single_project_game_asset_acceptance",
    confidence: 0.65,
    topics: ["verify_all.py", "static_diff_after", "feature_stamp", "feature_audit", "像素", "游戏资产", "godot", "tiled"],
  },
  {
    marker: /(?:\bJ\d{3,5}\b|\bSeldon\b|\bGarena\b|实习僧|\bMoka\b|mokahr\.com|网易易盾|招聘门户|投递成功页)/i,
    reason: "single_task_job_application",
    confidence: 0.65,
    topics: ["j0075", "seldon", "garena", "实习僧", "moka", "mokahr", "招聘", "投递", "简历", "滑块"],
  },
  {
    marker: /(?:\bhandoff\b|handoff-apply|浏览器交接|交接给用户|browser\s+handoff|Gmail\s*凭证注入|credential_apply\s*会新开)/i,
    reason: "single_engagement_browser_handoff",
    confidence: 0.55,
    topics: ["handoff", "handoff-apply", "browser handoff", "浏览器交接", "凭证注入"],
  },
]

function pathTopics(rawPath: string): string[] {
  const parts = rawPath.split("/").filter(Boolean)
  const repo = parts[parts.length - 1] ?? ""
  return repo && repo.length >= 2 ? [repo] : []
}

function aliasProjectMatch(
  text: string,
  options?: PathAliases | ScopeOptions,
): { raw: string; canonical: string } | undefined {
  const opts = toOptions(options)
  const aliases = opts.pathAliases ?? {}
  for (const fromRaw of Object.keys(aliases)) {
    const from = normalizeSlashes(fromRaw)
    if (!from) continue
    const idx = text.indexOf(from + "/")
    if (idx < 0) continue
    const rest = text.slice(idx + from.length + 1)
    const segment = /^[A-Za-z0-9._-]+/.exec(rest)?.[0]
    if (!segment || segment === "." || segment === "..") continue
    const raw = from + "/" + segment
    const canonical = canonicalizeDir(raw, opts)
    if (canonical) return { raw, canonical }
  }
  return undefined
}

function matchProjectPath(
  text: string,
  options?: PathAliases | ScopeOptions,
): { reason: string; suggestedProjectID: string; confidence: number; marker: string; topics: string[] } | undefined {
  const opts = toOptions(options)
  PROJECT_PATH_RE.lastIndex = 0
  let match: RegExpExecArray | null
  while ((match = PROJECT_PATH_RE.exec(text))) {
    const raw = match[0]
    const tail = raw.split("/").filter(Boolean).pop() ?? ""
    if (!tail || tail === "." || tail === "..") continue
    const canonical = canonicalizeDir(raw, opts)
    if (!canonical) continue
    return {
      reason: "explicit_project_path_in_global",
      suggestedProjectID: canonical,
      confidence: 0.9,
      marker: raw,
      topics: [tail],
    }
  }
  HOME_APPS_PATH_RE.lastIndex = 0
  while ((match = HOME_APPS_PATH_RE.exec(text))) {
    const raw = match[0]
    const tail = raw.split("/").filter(Boolean).pop() ?? ""
    if (!tail || tail === "." || tail === "..") continue
    const canonical = canonicalizeDir(raw, opts)
    if (!canonical) continue
    return {
      reason: "home_apps_path_in_global",
      suggestedProjectID: canonical,
      confidence: 0.85,
      marker: raw,
      topics: [tail],
    }
  }
  HOME_REPO_PATH_RE.lastIndex = 0
  while ((match = HOME_REPO_PATH_RE.exec(text))) {
    const raw = match[0]
    const user = match[1] ?? ""
    const segment = match[2] ?? ""
    if (!user || !segment || segment === "." || segment === "..") continue
    if (segment.startsWith(".") || HOME_NON_REPO_DIRS.has(segment)) continue
    if (/\.(?:json|md|txt|log|ya?ml|toml|conf|ini|ts|tsx|js|jsx|py|sh|db|sqlite|png|jpe?g|gif|webp|pdf|tex|html?|css)$/i.test(segment)) continue
    const canonical = canonicalizeDir(raw, opts)
    if (!canonical) continue
    return {
      reason: "home_repo_path_in_global",
      suggestedProjectID: canonical,
      confidence: 0.85,
      marker: raw,
      topics: [segment],
    }
  }
  const aliased = aliasProjectMatch(text, opts)
  if (aliased) {
    const tail = aliased.raw.split("/").filter(Boolean).pop() ?? ""
    return {
      reason: "explicit_project_path_in_global",
      suggestedProjectID: aliased.canonical,
      confidence: 0.85,
      marker: aliased.raw,
      topics: tail ? [tail] : [],
    }
  }
  return undefined
}

function firstProjectFromText(text: string, options?: PathAliases | ScopeOptions): string | undefined {
  return matchProjectPath(text, options)?.suggestedProjectID
}

/** True when a project path lives outside the canonical /dat/projects root. */
export function isUnmappedRepoPath(projectID: string | null | undefined, options?: PathAliases | ScopeOptions): boolean {
  const canonical = canonicalizeDir(projectID, options)
  if (!canonical) return false
  if (canonical === "/dat/projects" || canonical.startsWith("/dat/projects/")) return false
  return /^\/(?:home|Users|root)(?:\/|$)/.test(canonical)
}

/**
 * Does a GLOBAL entry plainly describe a single repository, project or
 * one-off engagement?
 *
 * Advisory/security gate: recall hard-excludes leaks that name a DIFFERENT
 * project, penalises ambiguous leaks unless the query names the marker, and
 * dream uses the suggestion as its RESCOPE hint. It never deletes content.
 */
export function detectScopeLeak(entry: ScopeEntryLike, options?: PathAliases | ScopeOptions): ScopeLeak {
  if (entry.scope !== "global") return { leak: false }
  const text = String(entry.text ?? "")
  if (!text) return { leak: false }
  const opts = toOptions(options)
  const pathMatch = matchProjectPath(text, opts)
  if (pathMatch) {
    return {
      leak: true,
      reason: pathMatch.reason,
      suggestedProjectID: pathMatch.suggestedProjectID,
      confidence: pathMatch.confidence,
      marker: pathMatch.marker,
      topics: pathMatch.topics,
    }
  }
  if (TILDE_PROJECT_RE.test(text)) {
    // `~/projects/x` names a repo but cannot be mapped to a canonical project
    // path on its own (it may be a generic skills/tools folder), so this is a
    // soft hint only: no suggested project, no automatic rescope.
    return { leak: true, reason: "home_projects_path_in_global", confidence: 0.4, topics: ["projects"] }
  }
  const deictic = DEICTIC_PROJECT_RE.exec(text)
  if (deictic) {
    return {
      leak: true,
      reason: "deictic_project_reference_in_global",
      confidence: 0.7,
      marker: deictic[0],
      topics: Array.from(new Set([deictic[0], "该项目", "本项目", "当前项目", "本仓库"])),
    }
  }
  for (const { marker, reason, confidence, topics } of SINGLE_PROJECT_MARKERS) {
    const hit = marker.exec(text)
    if (hit) {
      return {
        leak: true,
        reason,
        confidence,
        marker: hit[0],
        topics: [...(topics ?? []), hit[0]],
      }
    }
  }
  const godotFile = GODOT_FILE_RE.exec(text)
  if (godotFile) {
    return {
      leak: true,
      reason: "single_project_godot_source_file",
      confidence: 0.5,
      marker: godotFile[0],
      topics: [godotFile[0], "godot"],
    }
  }
  for (const { marker, reason, confidence, topics } of SINGLE_ENGAGEMENT_MARKERS) {
    const hit = marker.exec(text)
    if (hit) {
      const baseTopics = topics ?? []
      // For dynamic markers (e.g. J0170) also exempt the exact matched token.
      const extra = hit[0] && hit[0].length <= 40 ? [hit[0]] : []
      return {
        leak: true,
        reason,
        confidence,
        marker: hit[0],
        topics: [...baseTopics, ...extra],
      }
    }
  }
  return { leak: false }
}

/** The project an entry is persisted under (null for global/unscoped). */
export function entryProject(entry: ScopeEntryLike, options?: PathAliases | ScopeOptions): string | null {
  if (entry.scope !== "project") return null
  return canonicalizeDir(entry.projectID, options) || null
}
