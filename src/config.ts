// Plugin configuration and well-known paths, split out of index.ts so tests
// can import constants (e.g. the child-session tool containment contract)
// without loading the OpenCode plugin runtime.

/** Read OPENCODE_SLOWWAVE_<suffix> first, falling back to legacy OPENCODE_MEMORY_<suffix>. */
export function readEnv(env: Record<string, string | undefined>, suffix: string): string | undefined {
  const primary = env[`OPENCODE_SLOWWAVE_${suffix}`]
  if (primary !== undefined && primary !== "") return primary
  const legacy = env[`OPENCODE_MEMORY_${suffix}`]
  return legacy !== undefined && legacy !== "" ? legacy : undefined
}

function readPrefixedEnv(env: Record<string, string | undefined>, key: string): string | undefined {
  if (key.startsWith("OPENCODE_SLOWWAVE_")) {
    return readEnv(env, key.slice("OPENCODE_SLOWWAVE_".length))
  }
  if (key.startsWith("OPENCODE_SLOWWAVE_")) {
    return readEnv(env, key.slice("OPENCODE_SLOWWAVE_".length))
  }
  const raw = env[key]
  return raw !== undefined && raw !== "" ? raw : undefined
}

export const CONSOLIDATION_TITLE = "memory-consolidation"
export const RERANK_TITLE = "memory-surfacing"

export const CONFIG = {
  off: readEnv(process.env, "OFF") === "1",
  // 自动记忆(DREAM:session 空闲后自动合并出新记忆)默认关闭。
  // 自动写记忆会大量产出"过程流水账"(status/进度快照),对未来会话没有指导价值,
  // 还挤占检索名额。需要时显式设 OPENCODE_MEMORY_AUTO=1 打开。
  auto: readEnv(process.env, "AUTO") === "1",
  debug: readEnv(process.env, "DEBUG") === "1",
  delayMs: Number(readEnv(process.env, "DELAY_MS") ?? 90000),
  // Active (non-archived) entry cap. Raised from 400 to 600 so the upcoming
  // opencode-learning migration does not immediately push the store into the
  // over-cap archive path.
  maxEntries: Number(readEnv(process.env, "MAX_ENTRIES") ?? 600),
  maxFacts: Number(readEnv(process.env, "MAX_FACTS") ?? 18),
  maxChars: Number(readEnv(process.env, "MAX_CHARS") ?? 2400),
  // ACP first-turn frozen block (see buildAcpL0Block). Kept smaller than the
  // passive block: it is prepended to the user message on every turn of the
  // session, including subagent turns.
  acpMaxChars: Number(readEnv(process.env, "ACP_MAX_CHARS") ?? 1800),
  acpCoreSlot: Number(readEnv(process.env, "ACP_CORE_SLOT") ?? 5),
  // Soft archiving: dreamed entries unused for this long are archived (not
  // deleted); archived entries are only hard-dropped past the retention
  // window when the archive exceeds its cap.
  maxUnusedDays: Number(readEnv(process.env, "MAX_UNUSED_DAYS") ?? 60),
  archiveRetentionDays: Number(readEnv(process.env, "ARCHIVE_RETENTION_DAYS") ?? 180),
  archiveCap: Number(readEnv(process.env, "ARCHIVE_CAP") ?? 500),
  // Optional DREAM-only model ("providerID/modelID" or
  // "providerID/modelID#variant"). Auto-DREAM on an antigravity-acp session
  // is skipped entirely unless this is configured (see src/acp.ts).
  dreamModel: readEnv(process.env, "DREAM_MODEL"),
  transcriptChars: Number(readEnv(process.env, "TRANSCRIPT_CHARS") ?? 12000),
  sweepIntervalMs: Number(readEnv(process.env, "SWEEP_MS") ?? 10 * 60 * 1000),
  sweepStartMs: Number(readEnv(process.env, "SWEEP_START_MS") ?? 20000),
  sweepBatch: Number(readEnv(process.env, "SWEEP_BATCH") ?? 8),
  gcChildAgeMs: Number(readEnv(process.env, "GC_CHILD_AGE_MS") ?? 10 * 60 * 1000),
  inProgressTimeoutMs: Number(readEnv(process.env, "INPROGRESS_TIMEOUT_MS") ?? 10 * 60 * 1000),
  // v3 recall: the abstain-capable reranker is ON by default (precision-first
  // retrieval is the whole point of v3; `OPENCODE_MEMORY_RERANK=0` restores the
  // deterministic-only path).
  recallRerank: readEnv(process.env, "RERANK") !== "0",
  // Turns shorter than this carry no durable question ("推", "整理一下仓库"):
  // no memory lookup happens at all, which keeps live-state commands silent.
  minSubstantiveChars: Number(readEnv(process.env, "MIN_SUBSTANTIVE") ?? 18),
  // Hybrid retrieval: optional semantic reranking stage. Off by default;
  // when enabled it reranks the lexical candidate window through a headless
  // LLM call, cached per query and bounded by a timeout that falls back to
  // the lexical order on any delay. The reranker may ABSTAIN ({"order":[]});
  // abstention surfaces nothing beyond the core slot.
  rerank: readEnv(process.env, "RERANK") === "1",
  rerankCandidates: Number(readEnv(process.env, "RERANK_CANDIDATES") ?? 30),
  // Hard deadline for ONE recall-path LLM call. Generous by design: a real
  // reasoning model rerank needs time, and the hook budget is derived from
  // embedTimeoutMs + rerankTimeoutMs so nothing is silently starved.
  rerankTimeoutMs: Number(readEnv(process.env, "RERANK_TIMEOUT_MS") ?? 20000),
  // In-memory recall-LLM response cache TTL (H4): repeated/similar turns reuse
  // the same rerank decision instead of paying for another call.
  rerankCacheMs: Number(readEnv(process.env, "RERANK_CACHE_MS") ?? 5 * 60 * 1000),
  coreSlot: Number(readEnv(process.env, "CORE_SLOT") ?? 3),
  // Generous, explicit time budgets (v3.2). Stingy timeouts (1.5s embed / 5s
  // rerank / 6.5s hook) caused needless silent abstains whenever a provider
  // took a couple extra seconds. The hook budget auto-grows to
  // embedTimeoutMs + rerankTimeoutMs + 2000 unless the user explicitly sets a
  // lower value.
  embedTimeoutMs: Number(readEnv(process.env, "EMBED_TIMEOUT_MS") ?? 10000),
  hookTimeoutMs: Number(readEnv(process.env, "HOOK_TIMEOUT_MS") ?? 32000),
  minConsolidationIntervalMs: Number(readEnv(process.env, "MIN_CONSOLIDATION_INTERVAL_MS") ?? 120000),
  // Surface exposure bookkeeping is persisted at most once per entry per
  // interval to avoid IO on every prompt. Exposure never refreshes recency.
  surfaceRefreshMs: Number(readEnv(process.env, "SURFACE_REFRESH_MS") ?? 15 * 60 * 1000),
}

import path from "path"
import os from "os"

export const DATA_DIR =
  readEnv(process.env, "DIR") ?? path.join(os.homedir(), ".local", "share", "opencode", "memory")
export const STORE_FILE = path.join(DATA_DIR, "store.json")
export const STATE_FILE = path.join(DATA_DIR, "state.json")
export const SUMMARY_FILE = path.join(DATA_DIR, "SUMMARY.md")
export const LOCK_FILE = path.join(DATA_DIR, ".lock")

// Tool configuration passed in the promptAsync body of EVERY headless helper
// session (DREAM consolidation, semantic dedup check, semantic rerank).
//
// CONTRACT (verified against OpenCode server source v1.18.0 and v1.18.20):
//   - packages/opencode/src/session/prompt.ts turns each body.tools entry
//     into a session permission rule { permission: key, action:
//     enabled ? "allow" : "deny", pattern: "*" }.
//   - packages/opencode/src/session/llm/request.ts (resolveTools) removes a
//     tool from the model-visible toolset when the LAST matching rule denies
//     it with pattern "*", and Permission glob-matching makes the permission
//     key "*" match every tool id (built-in, plugin-registered, MCP).
// Therefore { "*": false } is a true allow-none configuration. NEVER replace
// this with an enumeration of tool names: any unlisted tool (including tools
// added by future OpenCode versions or other plugins) would stay enabled in
// the untrusted-child session. See tests/containment.test.ts.
export const SESSION_TOOLS_DENY_ALL: Record<string, boolean> = { "*": false }

// ---------------------------------------------------------------------------
// v3 plugin options (opencode.json `options` block) + path aliases
// ---------------------------------------------------------------------------

export type PluginOptions = {
  auto?: boolean
  rerank?: boolean
  dreamModel?: string
  rerankModel?: string
  embeddingUrl?: string
  embeddingModel?: string
  /** v3.1: "opencode-go" | "local-ollama" | "off" | a custom profile name. */
  embeddingProvider?: string
  /** v3.1: partial overrides merged over the built-in profiles. */
  embeddingProfiles?: Record<string, unknown> | string
  /** v3.1: profile used when the active one fails ("local-ollama" / "off"). */
  embeddingFallback?: string
  pathAliases?: Record<string, string> | string
  maxChars?: number
  minSubstantiveChars?: number
  /** v3.2: generous live query-embedding deadline (default 10000 ms). */
  embedTimeoutMs?: number
  rerankTimeoutMs?: number
  hookTimeoutMs?: number
  /** Backward-compatible alias for embedTimeoutMs. */
  embeddingTimeoutMs?: number
  syncEmbedBudget?: number
  syncEmbedAll?: boolean
  recallSubagents?: boolean
  /** v3.2: enable debug-level plugin logs. */
  debug?: boolean
}

function asBool(value: unknown): boolean | undefined {
  if (typeof value === "boolean") return value
  if (value === "1" || value === "true") return true
  if (value === "0" || value === "false") return false
  return undefined
}

/** Normalise the raw `ctx.options` object into typed plugin options. */
export function parsePluginOptions(raw: unknown): PluginOptions {
  if (!raw || typeof raw !== "object") return {}
  const source = raw as Record<string, unknown>
  const out: PluginOptions = {}
  const auto = asBool(source.auto)
  if (auto !== undefined) out.auto = auto
  const rerank = asBool(source.rerank)
  if (rerank !== undefined) out.rerank = rerank
  for (const key of ["dreamModel", "rerankModel", "embeddingUrl", "embeddingModel"] as const) {
    const value = source[key]
    if (typeof value === "string" && value.trim()) out[key] = value.trim()
  }
  for (const key of ["embeddingProvider", "embeddingFallback"] as const) {
    const value = source[key]
    if (typeof value === "string" && value.trim()) out[key] = value.trim()
  }
  const profiles = source.embeddingProfiles
  if (typeof profiles === "string" && profiles.trim()) out.embeddingProfiles = profiles.trim()
  else if (profiles && typeof profiles === "object" && !Array.isArray(profiles)) {
    out.embeddingProfiles = { ...(profiles as Record<string, unknown>) }
  }
  for (const key of [
    "maxChars",
    "minSubstantiveChars",
    "embedTimeoutMs",
    "rerankTimeoutMs",
    "hookTimeoutMs",
    "embeddingTimeoutMs",
    "syncEmbedBudget",
  ] as const) {
    const value = source[key]
    if (typeof value === "number" && Number.isFinite(value)) out[key] = value
  }
  for (const key of ["syncEmbedAll", "recallSubagents", "debug"] as const) {
    const value = asBool(source[key])
    if (value !== undefined) out[key] = value
  }
  const aliases = source.pathAliases
  if (typeof aliases === "string") out.pathAliases = aliases
  else if (aliases && typeof aliases === "object") {
    const map: Record<string, string> = {}
    for (const [from, to] of Object.entries(aliases as Record<string, unknown>)) {
      if (typeof to === "string") map[from] = to
    }
    if (Object.keys(map).length) out.pathAliases = map
  }
  return out
}

/**
 * Merge path aliases: the env var is the operator override, the plugin option
 * travels with the config. Always include the built-in `/home/<user>/projects`
 * -> `/dat/projects` rule (canonicalizeDir applies it even when this object is
 * empty, this just makes the effective config inspectable).
 */
export function resolvePathAliases(options?: PluginOptions, env: Record<string, string | undefined> = process.env): Record<string, string> {
  const fromOptions = options?.pathAliases
  const base: Record<string, string> =
    typeof fromOptions === "string"
      ? parseAliasString(fromOptions)
      : fromOptions && typeof fromOptions === "object"
        ? { ...fromOptions }
        : {}
  const fromEnv = parseAliasString(readEnv(env, "PATH_ALIASES") ?? "")
  return { ...base, ...fromEnv }
}

function parseAliasString(raw: string): Record<string, string> {
  const out: Record<string, string> = {}
  const text = String(raw ?? "").trim()
  if (!text) return out
  if (text.startsWith("{")) {
    try {
      const parsed = JSON.parse(text) as Record<string, unknown>
      for (const [from, to] of Object.entries(parsed)) if (typeof to === "string") out[from] = to
      return out
    } catch {
      return out
    }
  }
  for (const pair of text.split(/[;,]+/)) {
    const idx = pair.indexOf("=")
    if (idx <= 0) continue
    const from = pair.slice(0, idx).trim()
    const to = pair.slice(idx + 1).trim()
    if (from && to) out[from] = to
  }
  return out
}


// ---------------------------------------------------------------------------
// Unified runtime configuration (defect #4: zero dead plugin options)
//
// ONE resolution point: built-in defaults -> environment variables ->
// opencode.json plugin options. Every consumer (index/recall/write/dream/acp/
// embed/scope) receives THIS object, so no option can be silently ignored.
// Precedence: an explicit plugin option wins over the env default EXCEPT for
// dreamModel/pathAliases, where the env var is the operator override.
// ---------------------------------------------------------------------------

export type RuntimeConfig = {
  off: boolean
  auto: boolean
  debug: boolean
  delayMs: number
  maxEntries: number
  maxFacts: number
  maxChars: number
  acpMaxChars: number
  acpCoreSlot: number
  maxUnusedDays: number
  archiveRetentionDays: number
  archiveCap: number
  dreamModel?: string
  rerankModel?: string
  transcriptChars: number
  sweepIntervalMs: number
  sweepStartMs: number
  sweepBatch: number
  gcChildAgeMs: number
  inProgressTimeoutMs: number
  /** v3 recall: the abstain-capable LLM reranker is enabled. */
  recallRerank: boolean
  /** Legacy v2 semantic reranker flag. */
  rerank: boolean
  rerankCandidates: number
  rerankTimeoutMs: number
  rerankCacheMs: number
  coreSlot: number
  surfaceRefreshMs: number
  minSubstantiveChars: number
  embeddingUrl: string
  embeddingModel: string
  /** v3.1: active dense-embedding provider ("opencode-go" | "local-ollama" | "off" | custom). */
  embeddingProvider: string
  /** v3.1: built-in profiles merged with the user's opencode.json overrides. */
  embeddingProfiles: Record<string, EmbeddingProfile>
  /** v3.1: optional fallback profile name ("local-ollama" / "off" / custom). */
  embeddingFallback?: string
  pathAliases: Record<string, string>
  /** Outer deadline for the whole context/ACP recall injection. */
  hookTimeoutMs: number
  /** Deadline for the live query embedding (default 10000 ms). */
  embedTimeoutMs: number
  /** Uncached store entries embedded synchronously during a live hook. */
  syncEmbedBudget: number
  /** Embed the whole candidate pool synchronously (pre-cached benchmark). */
  syncEmbedAll: boolean
  /** Recall for native subagent child sessions (off by default). */
  recallSubagents: boolean
  /** Minimum interval between auto-consolidation attempts per session (120000 ms). */
  minConsolidationIntervalMs: number
}

function num(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback
}

function envNum(env: Record<string, string | undefined>, key: string, fallback: number): number {
  const raw = readPrefixedEnv(env, key)
  if (raw === undefined) return fallback
  const value = Number(raw)
  return Number.isFinite(value) ? value : fallback
}

function boolEnv(env: Record<string, string | undefined>, key: string, fallback: boolean): boolean {
  const raw = readPrefixedEnv(env, key)
  if (raw === undefined) return fallback
  if (raw === "1" || raw === "true") return true
  if (raw === "0" || raw === "false") return false
  return fallback
}

export const DEFAULT_EMBEDDING_URL = "http://127.0.0.1:11434/api/embed"
export const DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:0.6b"

// ---------------------------------------------------------------------------
// Embedding profiles (v3.1)
//
// TWO providers can be configured side by side and switched with ONE field:
//
//   { "options": { "embeddingProvider": "opencode-go",
//                  "embeddingFallback": "local-ollama" } }
//
// Built-in profiles:
//   opencode-go   OpenAI-compatible /embeddings (gemini-embedding-2, 3072-d),
//                 authenticated with the OAuth token OpenCode already stores in
//                 ~/.local/share/opencode/opencode.db.
//   local-ollama  Ollama /api/embed (qwen3-embedding:0.6b, 1024-d, keep_alive 2m).
// embeddingProvider may also be "off": dense embeddings disabled, lexical
// FTS5/BM25 + rerank only. Default is the SAFE local provider.
// ---------------------------------------------------------------------------

export type EmbeddingTransport = "openai" | "ollama"

export interface EmbeddingProfile {
  type: EmbeddingTransport
  url: string
  model: string
  /** Expected vector width (e.g. 3072 for gemini-embedding-2, 1024 for qwen3, 768 for embeddinggemma-2). */
  dim?: number
  auth?: "opencode-oauth" | "none" | "bearer"
  apiKey?: string
  apiKeyEnv?: string
  dbPath?: string
  keepAlive?: string
  numGpu?: number
  headers?: Record<string, string>
  /** Optional asymmetric prefix prepended to recall queries (e.g. "task: search result | query: "). */
  queryPrefix?: string
  /** Optional asymmetric prefix prepended to indexed/document texts (e.g. "title: none | text: "). */
  documentPrefix?: string
}

export const EMBEDDING_PROVIDER_ENV = "OPENCODE_SLOWWAVE_EMBEDDING_PROVIDER"
export const EMBEDDING_FALLBACK_ENV = "OPENCODE_SLOWWAVE_EMBEDDING_FALLBACK"
export const EMBEDDING_PROFILES_ENV = "OPENCODE_SLOWWAVE_EMBEDDING_PROFILES"
export const EMBEDDING_OFF = "off"
export const DEFAULT_EMBEDDING_PROVIDER = "local-ollama"

export const BUILTIN_EMBEDDING_PROFILES: Record<string, EmbeddingProfile> = {
  "opencode-go": {
    type: "openai",
    url: "https://opencode.ai/inference/go/openai/v1/embeddings",
    model: "gemini-embedding-2",
    dim: 3072,
    auth: "opencode-oauth",
  },
  "local-ollama": {
    type: "ollama",
    url: DEFAULT_EMBEDDING_URL,
    model: DEFAULT_EMBEDDING_MODEL,
    dim: 1024,
    keepAlive: "2m",
  },
  "local-embeddinggemma2": {
    type: "openai",
    url: "http://127.0.0.1:11435/v1/embeddings",
    model: "embeddinggemma-2:270m-bf16-text",
    dim: 768,
    auth: "none",
    queryPrefix: "task: search result | query: ",
    documentPrefix: "title: none | text: ",
  },
}

function asEmbeddingTransport(value: unknown): EmbeddingTransport | undefined {
  return value === "openai" || value === "ollama" ? value : undefined
}

function inferEmbeddingTransport(url: string): EmbeddingTransport {
  return /\/api\/embed\b/i.test(url) || /:11434(\/|$)/.test(url) ? "ollama" : "openai"
}

function asHeaderMap(value: unknown): Record<string, string> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined
  const out: Record<string, string> = {}
  for (const [name, v] of Object.entries(value as Record<string, unknown>)) {
    if (typeof v === "string") out[name] = v
  }
  return Object.keys(out).length ? out : undefined
}

/** One profile from a (partial) user object, merged over an optional built-in. */
export function sanitizeEmbeddingProfile(raw: unknown, base?: EmbeddingProfile): EmbeddingProfile | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined
  const src = raw as Record<string, unknown>
  const str = (v: unknown): string | undefined => (typeof v === "string" && v.trim() ? v.trim() : undefined)
  const url = str(src.url) ?? base?.url
  const model = str(src.model) ?? base?.model
  if (!url || !model) return undefined
  const type = asEmbeddingTransport(src.type) ?? base?.type ?? inferEmbeddingTransport(url)
  const profile: EmbeddingProfile = { type, url, model }
  const modelChanged = Boolean(str(src.model) && base?.model && str(src.model) !== base.model)
  const dim =
    typeof src.dim === "number" && Number.isFinite(src.dim) && src.dim >= 0
      ? Math.trunc(src.dim)
      : modelChanged
        ? 0
        : base?.dim
  if (dim !== undefined) profile.dim = dim
  const auth = str(src.auth)
  if (auth === "opencode-oauth" || auth === "none" || auth === "bearer") profile.auth = auth
  else if (!auth && base?.auth) profile.auth = base.auth
  const apiKey = str(src.apiKey) ?? base?.apiKey
  if (apiKey) profile.apiKey = apiKey
  const apiKeyEnv = str(src.apiKeyEnv) ?? base?.apiKeyEnv
  if (apiKeyEnv) profile.apiKeyEnv = apiKeyEnv
  const dbPath = str(src.dbPath) ?? base?.dbPath
  if (dbPath) profile.dbPath = dbPath
  const keepAlive = str(src.keepAlive) ?? base?.keepAlive
  if (keepAlive) profile.keepAlive = keepAlive
  const numGpu =
    typeof src.numGpu === "number" && Number.isFinite(src.numGpu) ? src.numGpu : base?.numGpu
  if (numGpu !== undefined) profile.numGpu = numGpu
  const headers = asHeaderMap(src.headers) ?? base?.headers
  if (headers) profile.headers = headers
  // Preserve exact trailing spaces in instruction prefixes (e.g. "query: ").
  const prefixVal = (v: unknown): string | undefined =>
    typeof v === "string" ? (v.trim() ? v : "") : undefined
  const qp = prefixVal(src.queryPrefix)
  if (qp !== undefined) {
    if (qp) profile.queryPrefix = qp
  } else if (!modelChanged && base?.queryPrefix) {
    profile.queryPrefix = base.queryPrefix
  }
  const dp = prefixVal(src.documentPrefix)
  if (dp !== undefined) {
    if (dp) profile.documentPrefix = dp
  } else if (!modelChanged && base?.documentPrefix) {
    profile.documentPrefix = base.documentPrefix
  }
  return profile
}

/** Accept an object map or its JSON spelling (env var friendly). */
function parseProfileMap(raw: unknown): Record<string, unknown> | undefined {
  if (typeof raw === "string") {
    const text = raw.trim()
    if (!text) return undefined
    try {
      const parsed = JSON.parse(text) as unknown
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as Record<string, unknown>
    } catch {
      return undefined
    }
    return undefined
  }
  if (raw && typeof raw === "object" && !Array.isArray(raw)) return raw as Record<string, unknown>
  return undefined
}

/**
 * Merge user profiles over the built-ins. Legacy embeddingUrl/embeddingModel
 * (no embeddingProvider) keep overriding the local-ollama profile, exactly as
 * they did before profiles existed.
 */
export function resolveEmbeddingProfiles(input: {
  profiles?: unknown
  legacyUrl?: string
  legacyModel?: string
}): { profiles: Record<string, EmbeddingProfile>; userConfigured: string[] } {
  const profiles: Record<string, EmbeddingProfile> = {}
  for (const [name, builtin] of Object.entries(BUILTIN_EMBEDDING_PROFILES)) profiles[name] = { ...builtin }
  const legacyUrl = String(input.legacyUrl ?? "").trim()
  const legacyModel = String(input.legacyModel ?? "").trim()
  if (legacyUrl || legacyModel) {
    const ollama =
      profiles["local-ollama"] ?? { type: "ollama" as EmbeddingTransport, url: DEFAULT_EMBEDDING_URL, model: DEFAULT_EMBEDDING_MODEL }
    const modelChanged = Boolean(legacyModel && legacyModel !== ollama.model)
    profiles["local-ollama"] = {
      ...ollama,
      url: legacyUrl || ollama.url,
      model: legacyModel || ollama.model,
      ...(modelChanged ? { dim: 0 } : {}),
    }
  }
  const map = parseProfileMap(input.profiles)
  const userConfigured: string[] = []
  if (map) {
    for (const [name, raw] of Object.entries(map)) {
      const key = String(name).trim()
      if (!key) continue
      const merged = sanitizeEmbeddingProfile(raw, profiles[key])
      if (merged) {
        profiles[key] = merged
        userConfigured.push(key)
      }
    }
  }
  return { profiles, userConfigured }
}

/** Only a known profile name (or "off") that differs from the active one. */
export function resolveEmbeddingFallback(
  raw: string | undefined,
  profiles: Record<string, EmbeddingProfile>,
  active: string,
): string | undefined {
  const name = String(raw ?? "").trim()
  if (!name || name === active) return undefined
  if (name === EMBEDDING_OFF) return EMBEDDING_OFF
  return profiles[name] ? name : undefined
}

/** Resolve the ONE runtime configuration used by the whole plugin. */
export function resolveRuntimeConfig(
  options: PluginOptions = {},
  env: Record<string, string | undefined> = process.env,
): RuntimeConfig {
  const dreamModel = String(readEnv(env, "DREAM_MODEL") ?? "").trim() || options.dreamModel
  const rerankModel = String(readEnv(env, "RERANK_MODEL") ?? "").trim() || options.rerankModel

  // ---- v3.1 embedding provider / profiles / fallback ----------------------
  const envEmbeddingUrl = String(readEnv(env, "EMBEDDING_URL") ?? "").trim()
  const envEmbeddingModel = String(readEnv(env, "EMBEDDING_MODEL") ?? "").trim()
  const legacyUrl = envEmbeddingUrl || options.embeddingUrl
  const legacyModel = envEmbeddingModel || options.embeddingModel
  const embedding = resolveEmbeddingProfiles({
    profiles: options.embeddingProfiles ?? readPrefixedEnv(env, EMBEDDING_PROFILES_ENV),
    legacyUrl,
    legacyModel,
  })
  const explicitProvider =
    String(readPrefixedEnv(env, EMBEDDING_PROVIDER_ENV) ?? "").trim() || String(options.embeddingProvider ?? "").trim()
  // Safe default: the local Ollama provider. Writing an opencode-go profile in
  // the config (or setting OPENCODE_MEMORY_EMBEDDING_PROVIDER) opts into the
  // cloud provider explicitly.
  const defaultProvider = embedding.userConfigured.includes("opencode-go")
    ? "opencode-go"
    : DEFAULT_EMBEDDING_PROVIDER
  const embeddingProvider = explicitProvider || defaultProvider
  const embeddingFallback = resolveEmbeddingFallback(
    String(readPrefixedEnv(env, EMBEDDING_FALLBACK_ENV) ?? "").trim() || options.embeddingFallback,
    embedding.profiles,
    embeddingProvider,
  )

  const embedTimeoutMs = Math.max(
    0,
    num(
      options.embedTimeoutMs,
      num(
        options.embeddingTimeoutMs,
        envNum(
          env,
          "OPENCODE_SLOWWAVE_EMBED_TIMEOUT_MS",
          envNum(env, "OPENCODE_SLOWWAVE_EMBEDDING_TIMEOUT_MS", CONFIG.embedTimeoutMs ?? 10000),
        ),
      ),
    ),
  )
  const rerankTimeoutMs = Math.max(
    0,
    num(options.rerankTimeoutMs, envNum(env, "OPENCODE_SLOWWAVE_RERANK_TIMEOUT_MS", CONFIG.rerankTimeoutMs)),
  )
  const hookExplicit =
    options.hookTimeoutMs !== undefined ||
    (readEnv(env, "HOOK_TIMEOUT_MS") !== undefined)
  const hookRequested = hookExplicit
    ? num(options.hookTimeoutMs, envNum(env, "OPENCODE_SLOWWAVE_HOOK_TIMEOUT_MS", CONFIG.hookTimeoutMs ?? 32000))
    : (CONFIG.hookTimeoutMs ?? 32000)
  // The hook must cover embed + rerank + overhead. An explicit user value is
  // respected as-is (only floored at 1s); otherwise it grows automatically.
  const hookTimeoutMs = hookExplicit
    ? Math.max(1000, hookRequested)
    : Math.max(1000, hookRequested, embedTimeoutMs + rerankTimeoutMs + 2000)

  return {
    off: CONFIG.off,
    auto: options.auto ?? boolEnv(env, "OPENCODE_SLOWWAVE_AUTO", CONFIG.auto),
    debug: options.debug ?? boolEnv(env, "OPENCODE_SLOWWAVE_DEBUG", CONFIG.debug),
    delayMs: envNum(env, "OPENCODE_SLOWWAVE_DELAY_MS", CONFIG.delayMs),
    maxEntries: envNum(env, "OPENCODE_SLOWWAVE_MAX_ENTRIES", CONFIG.maxEntries),
    maxFacts: envNum(env, "OPENCODE_SLOWWAVE_MAX_FACTS", CONFIG.maxFacts),
    maxChars: Math.max(80, num(options.maxChars, envNum(env, "OPENCODE_SLOWWAVE_MAX_CHARS", CONFIG.maxChars))),
    acpMaxChars: envNum(env, "OPENCODE_SLOWWAVE_ACP_MAX_CHARS", CONFIG.acpMaxChars),
    acpCoreSlot: envNum(env, "OPENCODE_SLOWWAVE_ACP_CORE_SLOT", CONFIG.acpCoreSlot),
    maxUnusedDays: envNum(env, "OPENCODE_SLOWWAVE_MAX_UNUSED_DAYS", CONFIG.maxUnusedDays),
    archiveRetentionDays: envNum(env, "OPENCODE_SLOWWAVE_ARCHIVE_RETENTION_DAYS", CONFIG.archiveRetentionDays),
    archiveCap: envNum(env, "OPENCODE_SLOWWAVE_ARCHIVE_CAP", CONFIG.archiveCap),
    dreamModel,
    rerankModel,
    transcriptChars: envNum(env, "OPENCODE_SLOWWAVE_TRANSCRIPT_CHARS", CONFIG.transcriptChars),
    sweepIntervalMs: envNum(env, "OPENCODE_SLOWWAVE_SWEEP_MS", CONFIG.sweepIntervalMs),
    sweepStartMs: envNum(env, "OPENCODE_SLOWWAVE_SWEEP_START_MS", CONFIG.sweepStartMs),
    sweepBatch: envNum(env, "OPENCODE_SLOWWAVE_SWEEP_BATCH", CONFIG.sweepBatch),
    gcChildAgeMs: envNum(env, "OPENCODE_SLOWWAVE_GC_CHILD_AGE_MS", CONFIG.gcChildAgeMs),
    inProgressTimeoutMs: envNum(env, "OPENCODE_SLOWWAVE_INPROGRESS_TIMEOUT_MS", CONFIG.inProgressTimeoutMs),
    // Plugin option rerank wins; otherwise the env default (ON unless "0").
    recallRerank: options.rerank ?? boolEnv(env, "OPENCODE_SLOWWAVE_RERANK", CONFIG.recallRerank),
    // Same switch for the legacy field: an explicit `rerank: true` in
    // opencode.json must not silently resolve to OFF just because the env var
    // is unset (it did, so the two fields disagreed on the same install).
    rerank: options.rerank ?? boolEnv(env, "OPENCODE_SLOWWAVE_RERANK", CONFIG.rerank),
    rerankCandidates: envNum(env, "OPENCODE_SLOWWAVE_RERANK_CANDIDATES", CONFIG.rerankCandidates),
    rerankTimeoutMs,
    rerankCacheMs: Math.max(0, envNum(env, "OPENCODE_SLOWWAVE_RERANK_CACHE_MS", CONFIG.rerankCacheMs)),
    coreSlot: envNum(env, "OPENCODE_SLOWWAVE_CORE_SLOT", CONFIG.coreSlot),
    surfaceRefreshMs: envNum(env, "OPENCODE_SLOWWAVE_SURFACE_REFRESH_MS", CONFIG.surfaceRefreshMs),
    minSubstantiveChars: Math.max(
      0,
      num(options.minSubstantiveChars, envNum(env, "OPENCODE_SLOWWAVE_MIN_SUBSTANTIVE", CONFIG.minSubstantiveChars)),
    ),
    embeddingUrl: legacyUrl || DEFAULT_EMBEDDING_URL,
    embeddingModel: legacyModel || DEFAULT_EMBEDDING_MODEL,
    embeddingProvider,
    embeddingProfiles: embedding.profiles,
    embeddingFallback,
    pathAliases: resolvePathAliases(options, env),
    hookTimeoutMs,
    embedTimeoutMs,
    syncEmbedBudget: Math.max(
      0,
      num(options.syncEmbedBudget, envNum(env, "OPENCODE_SLOWWAVE_SYNC_EMBED_BUDGET", 4)),
    ),
    syncEmbedAll: options.syncEmbedAll ?? boolEnv(env, "OPENCODE_SLOWWAVE_SYNC_EMBED_ALL", false),
    recallSubagents: options.recallSubagents ?? boolEnv(env, "OPENCODE_SLOWWAVE_RECALL_SUBAGENTS", false),
    minConsolidationIntervalMs: Math.max(
      0,
      envNum(env, "OPENCODE_SLOWWAVE_MIN_CONSOLIDATION_INTERVAL_MS", CONFIG.minConsolidationIntervalMs ?? 120000),
    ),
  }
}
