// ---------------------------------------------------------------------------
// Configuration file persistence & status formatting for opencode-slowwave.
//
// Gives operators and agents a safe, atomic way to inspect live model/embedding
// health (memory_config action="status" / memory_inspect show="status" /
// /memory-status) and update SlowWave's options inside ~/.config/opencode/
// opencode.json (memory_config action="set" / /memory-config) with automatic
// backup and immediate in-memory reload.
// ---------------------------------------------------------------------------

import fs from "node:fs"
import os from "node:os"
import path from "node:path"

import {
  BUILTIN_EMBEDDING_PROFILES,
  EMBEDDING_OFF,
  parsePluginOptions,
  resolveRuntimeConfig,
  type EmbeddingProfile,
  type EmbeddingTransport,
  type PluginOptions,
  type RuntimeConfig,
} from "./config.ts"
import type { Entry } from "./core.ts"
import { EMBED_CACHE_FILE, profileCacheFile, type Embedder, type EmbedderProbeResult } from "./embed.ts"
import type { State } from "./store.ts"

export const SLOWWAVE_CONFIG_PATH_ENV = "OPENCODE_SLOWWAVE_CONFIG_PATH"
export const OPENCODE_CONFIG_PATH_ENV = "OPENCODE_CONFIG_PATH"

export function resolveConfigFilePath(env: Record<string, string | undefined> = process.env): string {
  const direct = String(env[SLOWWAVE_CONFIG_PATH_ENV] ?? "").trim()
  if (direct) return direct
  const oc = String(env[OPENCODE_CONFIG_PATH_ENV] ?? "").trim()
  if (oc) return oc
  return path.join(os.homedir(), ".config", "opencode", "opencode.json")
}

export function isSlowwavePackageName(pkg: unknown): boolean {
  if (typeof pkg !== "string") return false
  const norm = pkg.trim().replace(/\\/g, "/").replace(/\/+$/, "")
  return /(?:^|\/)opencode-(?:slowwave|memory)$/.test(norm) || norm === "opencode-slowwave" || norm === "opencode-memory"
}

export type SlowwavePluginLocation = {
  index: number
  isStringEntry: boolean
  packageName: string
  options: Record<string, unknown>
}

export function findSlowwavePluginEntry(plugins: unknown): SlowwavePluginLocation | undefined {
  if (!Array.isArray(plugins)) return undefined
  for (let i = 0; i < plugins.length; i++) {
    const item = plugins[i]
    if (typeof item === "string" && isSlowwavePackageName(item)) {
      return { index: i, isStringEntry: true, packageName: item, options: {} }
    }
    if (item && typeof item === "object" && !Array.isArray(item)) {
      const rec = item as Record<string, unknown>
      if (isSlowwavePackageName(rec.package)) {
        const opts =
          rec.options && typeof rec.options === "object" && !Array.isArray(rec.options)
            ? { ...(rec.options as Record<string, unknown>) }
            : {}
        return { index: i, isStringEntry: false, packageName: String(rec.package), options: opts }
      }
    }
  }
  return undefined
}

export type ConfigPatch = {
  dreamModel?: string
  rerankModel?: string
  embeddingProvider?: string
  embeddingFallback?: string
  /** Profile name to update when setting embeddingModel/Url/Dim/Type/Auth/Prefixes. Defaults to active provider. */
  embeddingProfile?: string
  embeddingModel?: string
  embeddingUrl?: string
  embeddingDim?: number
  embeddingType?: EmbeddingTransport
  embeddingAuth?: "opencode-oauth" | "none" | "bearer"
  queryPrefix?: string
  documentPrefix?: string
  auto?: boolean
  rerank?: boolean
  rerankTimeoutMs?: number
  embedTimeoutMs?: number
  hookTimeoutMs?: number
  debug?: boolean
}

export type ConfigPatchResult = {
  ok: boolean
  error?: string
  configPath: string
  backupPath?: string
  dryRun: boolean
  changes: string[]
  options?: PluginOptions
  rawOptions?: Record<string, unknown>
  runtime?: RuntimeConfig
}

function isClearToken(value: string): boolean {
  const v = value.trim().toLowerCase()
  return v === "" || v === "none" || v === "null" || v === "unset" || v === "clear"
}

function isValidHttpUrl(raw: string): boolean {
  try {
    const u = new URL(raw)
    return u.protocol === "http:" || u.protocol === "https:"
  } catch {
    return false
  }
}

export function patchSlowwaveConfigFile(
  patch: ConfigPatch,
  opts: {
    configPath?: string
    env?: Record<string, string | undefined>
    dryRun?: boolean
    now?: number
  } = {},
): ConfigPatchResult {
  const env = opts.env ?? process.env
  const configPath = opts.configPath ?? resolveConfigFilePath(env)
  const dryRun = opts.dryRun === true
  const changes: string[] = []

  if (!fs.existsSync(configPath)) {
    return { ok: false, error: `Config file not found: ${configPath}`, configPath, dryRun, changes }
  }

  let rawText: string
  let root: Record<string, unknown>
  try {
    rawText = fs.readFileSync(configPath, "utf8")
    const parsed = JSON.parse(rawText) as unknown
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { ok: false, error: "opencode.json root is not a JSON object", configPath, dryRun, changes }
    }
    root = parsed as Record<string, unknown>
  } catch (err) {
    return { ok: false, error: `Failed to parse ${configPath}: ${String(err)}`, configPath, dryRun, changes }
  }

  const plugins = Array.isArray(root.plugins) ? root.plugins.slice() : undefined
  const found = findSlowwavePluginEntry(plugins)
  if (!plugins || !found) {
    return {
      ok: false,
      error: `No opencode-slowwave plugin entry found in ${configPath}`,
      configPath,
      dryRun,
      changes,
    }
  }

  const nextOpts: Record<string, unknown> = { ...found.options }
  const currentProfiles: Record<string, Record<string, unknown>> = {}
  if (nextOpts.embeddingProfiles && typeof nextOpts.embeddingProfiles === "object" && !Array.isArray(nextOpts.embeddingProfiles)) {
    for (const [k, v] of Object.entries(nextOpts.embeddingProfiles as Record<string, unknown>)) {
      if (v && typeof v === "object" && !Array.isArray(v)) {
        currentProfiles[k] = { ...(v as Record<string, unknown>) }
      }
    }
  }

  // ---- Simple top-level option fields ------------------------------------
  if (patch.dreamModel !== undefined) {
    const val = String(patch.dreamModel).trim()
    if (isClearToken(val)) {
      if ("dreamModel" in nextOpts) {
        delete nextOpts.dreamModel
        changes.push("dreamModel: cleared")
      }
    } else {
      if (!val.includes("/")) {
        return {
          ok: false,
          error: `Invalid dreamModel "${val}": expected "providerID/modelID" (e.g. "devin2api/swe-2-1-max")`,
          configPath,
          dryRun,
          changes,
        }
      }
      if (nextOpts.dreamModel !== val) {
        changes.push(`dreamModel: ${String(nextOpts.dreamModel ?? "(unset)")} -> ${val}`)
        nextOpts.dreamModel = val
      }
    }
  }

  if (patch.rerankModel !== undefined) {
    const val = String(patch.rerankModel).trim()
    if (isClearToken(val)) {
      if ("rerankModel" in nextOpts) {
        delete nextOpts.rerankModel
        changes.push("rerankModel: cleared")
      }
    } else {
      if (!val.includes("/")) {
        return {
          ok: false,
          error: `Invalid rerankModel "${val}": expected "providerID/modelID" (e.g. "devin2api/swe-2-1-max")`,
          configPath,
          dryRun,
          changes,
        }
      }
      if (nextOpts.rerankModel !== val) {
        changes.push(`rerankModel: ${String(nextOpts.rerankModel ?? "(unset)")} -> ${val}`)
        nextOpts.rerankModel = val
      }
    }
  }

  for (const key of ["auto", "rerank", "debug"] as const) {
    if (patch[key] !== undefined && typeof patch[key] === "boolean") {
      if (nextOpts[key] !== patch[key]) {
        changes.push(`${key}: ${String(nextOpts[key] ?? "(default)")} -> ${String(patch[key])}`)
        nextOpts[key] = patch[key]
      }
    }
  }

  for (const key of ["rerankTimeoutMs", "embedTimeoutMs", "hookTimeoutMs"] as const) {
    if (patch[key] !== undefined) {
      const n = Number(patch[key])
      if (!Number.isFinite(n) || n < 0) {
        return { ok: false, error: `Invalid ${key}: ${String(patch[key])}`, configPath, dryRun, changes }
      }
      const rounded = Math.trunc(n)
      if (nextOpts[key] !== rounded) {
        changes.push(`${key}: ${String(nextOpts[key] ?? "(default)")} -> ${rounded}`)
        nextOpts[key] = rounded
      }
    }
  }

  // ---- Embedding profile mutations (before provider validation) ----------
  const hasProfileField =
    patch.embeddingModel !== undefined ||
    patch.embeddingUrl !== undefined ||
    patch.embeddingDim !== undefined ||
    patch.embeddingType !== undefined ||
    patch.embeddingAuth !== undefined ||
    patch.queryPrefix !== undefined ||
    patch.documentPrefix !== undefined

  if (hasProfileField) {
    const activeBefore =
      String(patch.embeddingProfile ?? "").trim() ||
      String(patch.embeddingProvider ?? "").trim() ||
      String(nextOpts.embeddingProvider ?? "").trim() ||
      "local-ollama"
    if (activeBefore === EMBEDDING_OFF) {
      return {
        ok: false,
        error: "Cannot edit embedding model/url on provider 'off'; pass embeddingProfile or switch embeddingProvider first",
        configPath,
        dryRun,
        changes,
      }
    }
    const baseBuiltin = BUILTIN_EMBEDDING_PROFILES[activeBefore]
    const target: Record<string, unknown> = {
      ...(baseBuiltin ? { ...baseBuiltin } : {}),
      ...(currentProfiles[activeBefore] ?? {}),
    }

    if (patch.embeddingType !== undefined) {
      if (patch.embeddingType !== "openai" && patch.embeddingType !== "ollama") {
        return {
          ok: false,
          error: `Invalid embeddingType "${String(patch.embeddingType)}": must be "openai" or "ollama"`,
          configPath,
          dryRun,
          changes,
        }
      }
      target.type = patch.embeddingType
      changes.push(`embeddingProfiles.${activeBefore}.type -> ${patch.embeddingType}`)
    }

    if (patch.embeddingUrl !== undefined) {
      const url = String(patch.embeddingUrl).trim()
      if (!isValidHttpUrl(url)) {
        return { ok: false, error: `Invalid embeddingUrl "${url}"`, configPath, dryRun, changes }
      }
      target.url = url
      changes.push(`embeddingProfiles.${activeBefore}.url -> ${url}`)
    }

    if (patch.embeddingModel !== undefined) {
      const model = String(patch.embeddingModel).trim()
      if (!model) {
        return { ok: false, error: "embeddingModel cannot be empty", configPath, dryRun, changes }
      }
      const prevModel = target.model
      target.model = model
      changes.push(`embeddingProfiles.${activeBefore}.model: ${String(prevModel ?? "(unset)")} -> ${model}`)
      // Avoid stale dimension mismatch when switching models without an explicit dim.
      if (patch.embeddingDim === undefined && prevModel !== model && "dim" in target) {
        delete target.dim
        changes.push(`embeddingProfiles.${activeBefore}.dim -> auto`)
      }
    }

    if (patch.embeddingDim !== undefined) {
      const dim = Number(patch.embeddingDim)
      if (!Number.isFinite(dim) || dim < 0) {
        return { ok: false, error: `Invalid embeddingDim: ${String(patch.embeddingDim)}`, configPath, dryRun, changes }
      }
      target.dim = Math.trunc(dim)
      changes.push(`embeddingProfiles.${activeBefore}.dim -> ${Math.trunc(dim)}`)
    }

    if (patch.embeddingAuth !== undefined) {
      if (!["none", "bearer", "opencode-oauth"].includes(patch.embeddingAuth)) {
        return {
          ok: false,
          error: `Invalid embeddingAuth "${String(patch.embeddingAuth)}"`,
          configPath,
          dryRun,
          changes,
        }
      }
      target.auth = patch.embeddingAuth
      changes.push(`embeddingProfiles.${activeBefore}.auth -> ${patch.embeddingAuth}`)
    }

    if (patch.queryPrefix !== undefined) {
      if (isClearToken(patch.queryPrefix)) {
        delete target.queryPrefix
        changes.push(`embeddingProfiles.${activeBefore}.queryPrefix -> cleared`)
      } else {
        target.queryPrefix = patch.queryPrefix
        changes.push(`embeddingProfiles.${activeBefore}.queryPrefix -> ${JSON.stringify(patch.queryPrefix)}`)
      }
    }

    if (patch.documentPrefix !== undefined) {
      if (isClearToken(patch.documentPrefix)) {
        delete target.documentPrefix
        changes.push(`embeddingProfiles.${activeBefore}.documentPrefix -> cleared`)
      } else {
        target.documentPrefix = patch.documentPrefix
        changes.push(`embeddingProfiles.${activeBefore}.documentPrefix -> ${JSON.stringify(patch.documentPrefix)}`)
      }
    }

    if (!target.url || !target.model) {
      return {
        ok: false,
        error: `Custom profile "${activeBefore}" requires both embeddingUrl and embeddingModel`,
        configPath,
        dryRun,
        changes,
      }
    }
    currentProfiles[activeBefore] = target
    nextOpts.embeddingProfiles = currentProfiles
  }

  // Known profile names after any profile update above.
  const knownProfiles = new Set<string>([
    ...Object.keys(BUILTIN_EMBEDDING_PROFILES),
    ...Object.keys(currentProfiles),
  ])

  if (patch.embeddingProvider !== undefined) {
    const prov = String(patch.embeddingProvider).trim()
    if (prov !== EMBEDDING_OFF && !knownProfiles.has(prov)) {
      return {
        ok: false,
        error: `Unknown embeddingProvider "${prov}". Known profiles: ${[...knownProfiles, EMBEDDING_OFF].join(", ")}`,
        configPath,
        dryRun,
        changes,
      }
    }
    if (nextOpts.embeddingProvider !== prov) {
      changes.push(`embeddingProvider: ${String(nextOpts.embeddingProvider ?? "(default)")} -> ${prov}`)
      nextOpts.embeddingProvider = prov
    }
  }

  if (patch.embeddingFallback !== undefined) {
    const fb = String(patch.embeddingFallback).trim()
    if (isClearToken(fb)) {
      if ("embeddingFallback" in nextOpts) {
        delete nextOpts.embeddingFallback
        changes.push("embeddingFallback: cleared")
      }
    } else {
      if (fb !== EMBEDDING_OFF && !knownProfiles.has(fb)) {
        return {
          ok: false,
          error: `Unknown embeddingFallback "${fb}". Known profiles: ${[...knownProfiles, EMBEDDING_OFF].join(", ")}`,
          configPath,
          dryRun,
          changes,
        }
      }
      if (nextOpts.embeddingFallback !== fb) {
        changes.push(`embeddingFallback: ${String(nextOpts.embeddingFallback ?? "(none)")} -> ${fb}`)
        nextOpts.embeddingFallback = fb
      }
    }
  }

  const parsedOptions = parsePluginOptions(nextOpts)
  const resolvedRuntime = resolveRuntimeConfig(parsedOptions, env)

  if (dryRun || changes.length === 0) {
    return {
      ok: true,
      configPath,
      dryRun,
      changes,
      options: parsedOptions,
      rawOptions: nextOpts,
      runtime: resolvedRuntime,
    }
  }

  const ts = Math.floor((opts.now ?? Date.now()) / 1000)
  const backupPath = `${configPath}.bak.slowwave-${ts}`
  plugins[found.index] = { package: found.packageName, options: nextOpts }
  const nextRoot = { ...root, plugins }

  try {
    fs.writeFileSync(backupPath, rawText, "utf8")
    const tmp = `${configPath}.tmp.${process.pid}`
    fs.writeFileSync(tmp, JSON.stringify(nextRoot, null, 2) + "\n", "utf8")
    fs.renameSync(tmp, configPath)
  } catch (err) {
    return {
      ok: false,
      error: `Failed to persist ${configPath}: ${String(err)}`,
      configPath,
      dryRun,
      changes,
    }
  }

  return {
    ok: true,
    configPath,
    backupPath,
    dryRun: false,
    changes,
    options: parsedOptions,
    rawOptions: nextOpts,
    runtime: resolvedRuntime,
  }
}

export function formatSlowwaveStatus(input: {
  runtime: RuntimeConfig
  embedder?: Embedder
  entries: Entry[]
  archivedCount: number
  state: State
  configPath: string
  probe?: EmbedderProbeResult
  env?: Record<string, string | undefined>
}): string {
  const env = input.env ?? process.env
  const cfg = input.runtime
  const activeEntries = input.entries.filter(
    (e) => String(e.status ?? "ACTIVE").toUpperCase() === "ACTIVE" && e.sensitivity !== "local-only",
  )
  const desc = input.embedder?.describe?.()
  const activeProfile: EmbeddingProfile | undefined = cfg.embeddingProfiles[cfg.embeddingProvider]
  const cacheFile =
    desc && !desc.disabled ? profileCacheFile(EMBED_CACHE_FILE, desc.provider) : undefined
  let coveredActive = 0
  if (input.embedder && activeEntries.length > 0) {
    const cachedVecs = input.embedder.cached(activeEntries.map((e) => e.text))
    for (const v of cachedVecs) if (v && v.length > 0) coveredActive++
  }

  const sessionTs = Object.values(input.state.sessions ?? {}).filter((n) => typeof n === "number" && n > 0)
  const latestConsolidatedMs = sessionTs.length > 0 ? Math.max(...sessionTs) : 0
  const envDream = String(env.OPENCODE_SLOWWAVE_DREAM_MODEL ?? env.OPENCODE_MEMORY_DREAM_MODEL ?? "").trim()
  const envRerank = String(env.OPENCODE_SLOWWAVE_RERANK_MODEL ?? env.OPENCODE_MEMORY_RERANK_MODEL ?? "").trim()
  const envEmbedProv = String(env.OPENCODE_SLOWWAVE_EMBEDDING_PROVIDER ?? env.OPENCODE_MEMORY_EMBEDDING_PROVIDER ?? "").trim()

  const lines: string[] = [
    "SlowWave Status & Model Configuration",
    "",
    `Config file: ${input.configPath}`,
    `Auto-DREAM: ${cfg.auto ? "ON" : "OFF"}   Rerank: ${cfg.recallRerank ? "ON" : "OFF"}   Debug: ${cfg.debug ? "ON" : "OFF"}`,
    `Timeouts: embed=${cfg.embedTimeoutMs}ms | rerank=${cfg.rerankTimeoutMs}ms | hook=${cfg.hookTimeoutMs}ms`,
    "",
    "LLM Models:",
    `  dreamModel:  ${cfg.dreamModel ?? "(session default)"}${envDream ? " [env override]" : ""}`,
    `  rerankModel: ${cfg.rerankModel ?? `${cfg.dreamModel ?? "(session default)"} (inherits dreamModel)`}${envRerank ? " [env override]" : ""}`,
    "",
    "Embeddings:",
    `  provider:    ${cfg.embeddingProvider}${envEmbedProv ? " [env override]" : ""}`,
    `  fallback:    ${cfg.embeddingFallback ?? "none"}`,
  ]

  if (desc && !desc.disabled) {
    lines.push(`  transport:   ${desc.type}`)
    lines.push(`  model:       ${desc.model}`)
    lines.push(`  url:         ${desc.url ?? activeProfile?.url ?? "(unknown)"}`)
    lines.push(`  dim:         ${desc.dim ?? activeProfile?.dim ?? "auto"}`)
    if (activeProfile?.queryPrefix || activeProfile?.documentPrefix) {
      lines.push(
        `  prefixes:    query=${JSON.stringify(activeProfile.queryPrefix ?? "")} | doc=${JSON.stringify(activeProfile.documentPrefix ?? "")}`,
      )
    }
    lines.push(`  live mode:   ${input.embedder?.mode() ?? "unknown"} (lastUsed=${input.embedder?.providerUsed?.() ?? desc.provider})`)
    const lastErr = input.embedder?.lastError()
    lines.push(`  last error:  ${lastErr ?? "none"}`)
    lines.push(`  cache:       ${cacheFile ? path.basename(cacheFile) : "disabled"} (${input.embedder?.cacheSize() ?? 0} total vectors; active store coverage ${coveredActive}/${activeEntries.length})`)
  } else {
    lines.push("  status:      disabled (lexical FTS5/BM25 + rerank only)")
  }

  if (input.probe) {
    lines.push(
      `  live probe:  ${input.probe.ok ? `OK (${input.probe.latencyMs}ms, dim=${input.probe.dim ?? "?"})` : `FAILED (${input.probe.latencyMs}ms): ${input.probe.error ?? "unknown error"}`}`,
    )
  }

  lines.push("")
  lines.push(`Available embedding profiles: ${[...Object.keys(cfg.embeddingProfiles), EMBEDDING_OFF].join(", ")}`)
  lines.push("")
  lines.push("Store & Consolidation:")
  lines.push(`  entries:      ${activeEntries.length} active (${input.entries.length} total) | ${input.archivedCount} archived`)
  lines.push(
    `  consolidated: ${sessionTs.length} sessions (latest: ${latestConsolidatedMs > 0 ? new Date(latestConsolidatedMs).toISOString() : "never"})`,
  )
  const inProg = Object.keys(input.state.inProgress ?? {}).length
  if (inProg > 0) lines.push(`  inProgress:   ${inProg} marker(s)`)

  return lines.join("\n")
}
