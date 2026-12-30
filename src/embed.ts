// ---------------------------------------------------------------------------
// v3.1 — Dense embeddings with TWO transports and switchable profiles.
//
// A memory store can be embedded by more than one backend:
//
//   opencode-go   OpenAI-compatible POST https://opencode.ai/inference/go/
//                 openai/v1/embeddings, model gemini-embedding-2, 3072-d,
//                 auth = the OAuth token OpenCode already keeps in
//                 ~/.local/share/opencode/opencode.db (read-only, 60s cache).
//   local-ollama  Ollama POST /api/embed, qwen3-embedding:0.6b, 1024-d,
//                 keep_alive "2m", optional num_gpu.
//   off           no dense signal at all: lexical FTS5/BM25 + rerank only.
//
// The user picks ONE active provider (embeddingProvider) and MAY name a
// fallback (embeddingFallback). Two hard rules make switching safe:
//
//   1. Every cache entry is namespaced "<profile>:<model>:<sha256(text)>" and
//      every profile writes its OWN cache file, so a 3072-d gemini vector can
//      never be read back as a 1024-d qwen vector (or vice versa).
//   2. cosineSimilarity() returns 0 for vectors of different length instead of
//      silently comparing the first N components.
//
// Dense recall must never depend on a network service being up: every call
// site accepts an injected embed function, and an unreachable provider
// degrades to "no vectors" ([] per text) so retrieval falls back to the
// lexical path instead of failing the turn. Credentials are NEVER logged.
// ---------------------------------------------------------------------------

import crypto from "node:crypto"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"

import { DATA_DIR, type EmbeddingProfile } from "./config.ts"
import { withTimeout } from "./timeout.ts"

export const OLLAMA_EMBED_URL = process.env.OPENCODE_SLOWWAVE_EMBEDDING_URL ?? process.env.OPENCODE_MEMORY_EMBEDDING_URL ?? "http://127.0.0.1:11434/api/embed"
export const EMBED_MODEL = process.env.OPENCODE_SLOWWAVE_EMBEDDING_MODEL ?? process.env.OPENCODE_MEMORY_EMBEDDING_MODEL ?? "qwen3-embedding:0.6b"
export const EMBED_DIM = 1024
export const OPENAI_EMBED_URL = "https://opencode.ai/inference/go/openai/v1/embeddings"
export const OPENAI_EMBED_MODEL = "gemini-embedding-2"
export const OPENAI_EMBED_DIM = 3072
export const EMBED_MAX_CHARS = 350
export const EMBED_BATCH_SIZE = 8
export const OPENAI_BATCH_SIZE = 32
export const EMBED_CACHE_FILE = path.join(DATA_DIR, "embeddings.json")
export const DEFAULT_KEEP_ALIVE = "2m"
export const DEFAULT_REQUEST_TIMEOUT_MS = 12_000
export const EMBED_RECOVERY_COOLDOWN_MS = 60_000

// Cloudflare fronts opencode.ai and rejects the default undici/Bun UA with
// HTTP 1010 ("browser signature banned"). A plain browser UA is required.
export const BROWSER_USER_AGENT =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

/** OAuth tokens are cached in memory for 60s (never written to disk/logs). */
export const OAUTH_TOKEN_TTL_MS = 60_000
export const OPENCODE_DB_ENV = "OPENCODE_DB_PATH"
export const OPENCODE_DB_INTEGRATION = "opencode"

/**
 * Ollama's native embedding route lives at /api/embed. An operator who writes
 * just the origin in opencode.json (the documented, obvious spelling) must not
 * get a silent 404 that degrades recall to lexical-only: append the route when
 * the URL carries no path of its own (M4).
 */
export function normalizeEmbedUrl(raw: string | undefined): string {
  const text = String(raw ?? "").trim()
  if (!text) return OLLAMA_EMBED_URL
  try {
    const url = new URL(text)
    if (!url.pathname || url.pathname === "/") {
      url.pathname = "/api/embed"
      return url.toString().replace(/\/$/, "")
    }
    return url.toString().replace(/\/$/, "")
  } catch {
    return text
  }
}

/** OpenAI-compatible transports need the full /embeddings route. */
export function normalizeOpenAiEmbedUrl(raw: string | undefined): string {
  const text = String(raw ?? "").trim()
  if (!text) return OPENAI_EMBED_URL
  try {
    const url = new URL(text)
    if (!url.pathname || url.pathname === "/") url.pathname = "/v1/embeddings"
    return url.toString().replace(/\/$/, "")
  } catch {
    return text
  }
}

export type EmbedTransport = "openai" | "ollama"
export type EmbedAuthMode = "opencode-oauth" | "none" | "bearer"

export type EmbedFn = (texts: string[]) => Promise<number[][]>

export type EmbedOptions = {
  url?: string
  model?: string
  dim?: number
  maxChars?: number
  batchSize?: number
  /** Absolute cache path; null keeps the cache in memory only. */
  cacheFile?: string | null
  cache?: boolean
  timeoutMs?: number
  retries?: number
  fetchImpl?: typeof fetch
  /** Give up on the provider after this many consecutive batch failures. */
  maxConsecutiveFailures?: number
  /** v3.2: after entering lexical mode, retry the network after this cooldown (default 60s). */
  cooldownMs?: number
  log?: (message: string, extra?: Record<string, unknown>) => void
  /** v3.1: transport. "ollama" (default, backward compatible) or "openai". */
  type?: EmbedTransport
  /** Cache namespace + human name ("opencode-go", "local-ollama", ...). */
  profile?: string
  /** v3.1: how the Authorization header is produced. */
  auth?: EmbedAuthMode
  apiKey?: string
  apiKeyEnv?: string
  /** SQLite DB holding the OpenCode OAuth credential. */
  dbPath?: string
  keepAlive?: string
  numGpu?: number
  headers?: Record<string, string>
  env?: Record<string, string | undefined>
  /** Optional asymmetric prefix prepended to recall queries. */
  queryPrefix?: string
  /** Optional asymmetric prefix prepended to indexed/document texts. */
  documentPrefix?: string
}

export interface EmbeddingCacheFile {
  model: string
  dim: number
  updatedAt: number
  /** "<profile>:<model>:<sha256(text)>" -> { t: text, v: vector } */
  vectors: Record<string, { t: string; v: number[] }>
}

const MEMORY_ENVELOPE_RE = /<memory>[\s\S]*?<\/memory>/gi
const MEMORY_TAG_RE = /<\/?memory>/gi

/** Remove `<memory>...</memory>` envelopes / stray tags from text. */
export function stripMemoryEnvelope(text: string): string {
  return String(text ?? "").replace(MEMORY_ENVELOPE_RE, " ").replace(MEMORY_TAG_RE, " ")
}

/** True when text carries an actual `<memory>` wrapper tag. */
export function hasMemoryWrapper(text: string): boolean {
  return /<\/?memory>/i.test(String(text ?? ""))
}

export function normalizeForEmbed(text: string): string {
  return stripMemoryEnvelope(String(text ?? ""))
    .normalize("NFKC")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/[ ]{2,}/g, " ")
    .trim()
}

export function truncateForEmbed(text: string, maxChars: number = EMBED_MAX_CHARS): string {
  const norm = normalizeForEmbed(text)
  if (norm.length <= maxChars) return norm
  return norm.slice(0, maxChars)
}

export function embeddingKey(text: string, maxChars: number = EMBED_MAX_CHARS): string {
  return crypto.createHash("sha256").update(truncateForEmbed(text, maxChars)).digest("hex")
}

/**
 * Dimension-safe cache key. The profile name AND the model name are part of
 * the key, so switching gemini-embedding-2 (3072-d) <-> qwen3-embedding:0.6b
 * (1024-d) can never return a vector of the wrong width.
 */
export function namespacedEmbeddingKey(
  profile: string,
  model: string,
  text: string,
  maxChars: number = EMBED_MAX_CHARS,
): string {
  return profile + ":" + model + ":" + embeddingKey(text, maxChars)
}

/**
 * Cosine similarity; 0 for empty/degenerate vectors (missing embedding) AND
 * for vectors of different length (a profile switch must never compare the
 * first N components of two unrelated embedding spaces).
 */
export function cosineSimilarity(a: number[] | null | undefined, b: number[] | null | undefined): number {
  if (!a || !b || a.length === 0 || b.length === 0) return 0
  if (a.length !== b.length) return 0
  const n = a.length
  let dot = 0
  let na = 0
  let nb = 0
  for (let i = 0; i < n; i++) {
    dot += a[i]! * b[i]!
    na += a[i]! * a[i]!
    nb += b[i]! * b[i]!
  }
  if (na === 0 || nb === 0) return 0
  return dot / (Math.sqrt(na) * Math.sqrt(nb))
}

function roundVec(vec: number[]): number[] {
  const out = new Array<number>(vec.length)
  for (let i = 0; i < vec.length; i++) out[i] = Math.round(vec[i]! * 100000) / 100000
  return out
}

export type EmbedCache = {
  get(text: string): number[] | undefined
  put(text: string, vec: number[]): void
  flush(force?: boolean): void
  size(): number
  setDim?(dim: number): void
}

/** One cache file per profile: independent widths, independent flush cost. */
export function profileCacheFile(base: string, profile?: string): string {
  if (!profile) return base
  const slug = profile.replace(/[^A-Za-z0-9._-]+/g, "_")
  return base.replace(/\.json$/i, "") + "." + slug + ".json"
}

/** Content-hash disk cache, atomic (tmp + rename) and safe to leave disabled. */
export function createEmbedCache(opts?: {
  file?: string | null
  model?: string
  dim?: number
  maxChars?: number
  profile?: string
  log?: (message: string, extra?: Record<string, unknown>) => void
}): EmbedCache {
  const baseFile = opts && "file" in opts ? opts.file : EMBED_CACHE_FILE
  const file =
    baseFile === null || baseFile === undefined ? (baseFile ?? null) : profileCacheFile(baseFile, opts?.profile)
  const model = opts?.model ?? EMBED_MODEL
  let expectedDim = opts && opts.dim !== undefined ? opts.dim : EMBED_DIM
  const maxChars = opts?.maxChars ?? EMBED_MAX_CHARS
  const profile = opts?.profile
  const namespace = profile ? profile + ":" + model : undefined
  let cache: EmbeddingCacheFile | null = null
  let dirty = false

  const keyOf = (text: string): string | undefined => {
    const cleaned = truncateForEmbed(text, maxChars)
    if (!cleaned) return undefined
    const key = embeddingKey(cleaned, maxChars)
    return namespace ? namespace + ":" + key : key
  }

  function pruneMismatched(current: EmbeddingCacheFile): number {
    let pruned = 0
    for (const [key, entry] of Object.entries(current.vectors)) {
      const vec = entry?.v
      if (!Array.isArray(vec) || vec.length === 0 || (expectedDim > 0 && vec.length !== expectedDim)) {
        delete current.vectors[key]
        pruned++
      }
    }
    return pruned
  }

  function load(): EmbeddingCacheFile {
    if (cache) return cache
    if (file && fs.existsSync(file)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(file, "utf8")) as EmbeddingCacheFile
        // Namespaced keys make a stale header harmless: a vector of the wrong
        // width is rejected per-entry on read instead of nuking the file.
        if (parsed && parsed.vectors && typeof parsed.vectors === "object") {
          cache = { ...parsed, model: parsed.model ?? model, dim: parsed.dim ?? expectedDim, vectors: parsed.vectors }
          if (expectedDim > 0 && pruneMismatched(cache) > 0) dirty = true
          return cache
        }
      } catch {
        /* corrupt cache -> start fresh; the file is replaced on the next flush */
      }
    }
    cache = { model, dim: expectedDim, updatedAt: Date.now(), vectors: {} }
    return cache
  }

  function flush(force = false): void {
    const current = cache
    if (!current) return
    if (!force && !dirty) return
    if (!file) {
      dirty = false
      return
    }
    current.updatedAt = Date.now()
    current.model = model
    current.dim = expectedDim
    try {
      fs.mkdirSync(path.dirname(file), { recursive: true })
      const tmp = file + ".tmp"
      fs.writeFileSync(tmp, JSON.stringify(current))
      fs.renameSync(tmp, file)
      dirty = false
    } catch (err) {
      opts?.log?.("embedding cache write failed", { error: String(err) })
    }
  }

  return {
    get(text: string) {
      const key = keyOf(text)
      if (!key) return undefined
      const current = load()
      const entry = current.vectors[key]
      const hit = entry?.v
      if (!hit) return undefined
      // Per-entry width guard: a vector of another model's width is pruned as a miss.
      if (expectedDim > 0 && hit.length !== expectedDim) {
        delete current.vectors[key]
        dirty = true
        return undefined
      }
      return hit
    },
    put(text: string, vec: number[]) {
      const key = keyOf(text)
      if (!key) return
      if (!Array.isArray(vec) || vec.length === 0) return
      if (expectedDim > 0 && vec.length !== expectedDim) return
      load().vectors[key] = { t: truncateForEmbed(text, maxChars), v: vec }
      dirty = true
    },
    flush,
    size() {
      return Object.keys(load().vectors).length
    },
    setDim(next: number) {
      if (!(next > 0) || expectedDim === next) return
      expectedDim = next
      const current = load()
      if (current.dim !== next) {
        current.dim = next
        dirty = true
      }
      if (pruneMismatched(current) > 0) dirty = true
    },
  }
}

// ---------------------------------------------------------------------------
// OAuth credential (OpenCode SQLite store, read-only)
// ---------------------------------------------------------------------------

type OAuthTokenEntry = { token: string; at: number }
const oauthTokenCache = new Map<string, OAuthTokenEntry>()

export function defaultOpencodeDbPath(env: Record<string, string | undefined> = process.env): string {
  const raw = String(env[OPENCODE_DB_ENV] ?? "").trim()
  if (raw) return raw
  return path.join(os.homedir(), ".local", "share", "opencode", "opencode.db")
}

/** Drop the cached token (one DB path, or all of them). */
export function invalidateOpencodeOAuthToken(dbPath?: string): void {
  const target = String(dbPath ?? "").trim()
  if (target) oauthTokenCache.delete(target)
  else oauthTokenCache.clear()
}

function extractAccessToken(raw: unknown): string | undefined {
  if (raw === null || raw === undefined) return undefined
  let parsed: any = raw
  if (typeof raw === "string") {
    try {
      parsed = JSON.parse(raw)
    } catch {
      return undefined
    }
  }
  const candidates = [parsed?.access, parsed?.access_token, parsed?.tokens?.access, parsed?.oauth?.access]
  for (const value of candidates) {
    if (typeof value === "string" && value.trim()) return value.trim()
  }
  return undefined
}

/**
 * Read .access out of the credential row OpenCode writes for the "opencode"
 * integration. A missing DB / table / row is NOT an error: the caller simply
 * keeps going without an Authorization header.
 */
export async function readOpencodeOAuthTokenFromDb(dbPath: string): Promise<string | undefined> {
  try {
    if (!dbPath || !fs.existsSync(dbPath)) return undefined
  } catch {
    return undefined
  }
  let db: any
  try {
    // bun:sqlite is a Bun built-in and has no ambient types under tsc's Node
    // resolution; the specifier is therefore dynamic on purpose.
    const specifier = "bun:sqlite"
    const mod: any = await import(specifier as unknown as string)
    const Database = mod?.Database ?? mod?.default?.Database
    if (typeof Database !== "function") return undefined
    db = new Database(dbPath, { readonly: true })
    const row = db
      .query("SELECT value FROM credential WHERE integration_id = ? LIMIT 1")
      .get(OPENCODE_DB_INTEGRATION) as { value?: unknown } | null
    return extractAccessToken(row?.value)
  } catch {
    return undefined
  } finally {
    try {
      db?.close?.()
    } catch {
      /* ignore close errors */
    }
  }
}

/** Cached (60s) OAuth access token; forceRefresh re-reads the DB once. */
export async function readOpencodeOAuthToken(
  opts: {
    dbPath?: string
    env?: Record<string, string | undefined>
    now?: () => number
    forceRefresh?: boolean
  } = {},
): Promise<string | undefined> {
  const env = opts.env ?? process.env
  const dbPath = String(opts.dbPath ?? "").trim() || defaultOpencodeDbPath(env)
  const nowMs = opts.now ? opts.now() : Date.now()
  if (!opts.forceRefresh) {
    const hit = oauthTokenCache.get(dbPath)
    if (hit && nowMs - hit.at < OAUTH_TOKEN_TTL_MS) return hit.token
  }
  oauthTokenCache.delete(dbPath)
  const token = await readOpencodeOAuthTokenFromDb(dbPath)
  if (token) oauthTokenCache.set(dbPath, { token, at: nowMs })
  return token
}

// ---------------------------------------------------------------------------
// Transports
// ---------------------------------------------------------------------------

type BatchOptions = {
  url: string
  model: string
  dim: number
  maxChars: number
  timeoutMs: number
  retries: number
  fetchImpl: typeof fetch
}

async function ollamaEmbedBatch(
  batch: string[],
  opts: BatchOptions & { keepAlive?: string; numGpu?: number },
): Promise<number[][]> {
  const payload: Record<string, unknown> = {
    model: opts.model,
    input: batch.map((t) => truncateForEmbed(t, opts.maxChars)),
    truncate: true,
    keep_alive: opts.keepAlive ?? DEFAULT_KEEP_ALIVE,
  }
  if (opts.numGpu !== undefined && Number.isFinite(opts.numGpu)) payload.options = { num_gpu: opts.numGpu }
  let lastErr = ""
  for (let attempt = 0; attempt <= opts.retries; attempt++) {
    try {
      const res = await opts.fetchImpl(opts.url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(opts.timeoutMs),
      })
      const text = await res.text()
      if (!res.ok) {
        lastErr = "http_" + res.status + ":" + text.slice(0, 160)
        continue
      }
      const json = JSON.parse(text) as { embeddings?: number[][] }
      if (!json.embeddings || json.embeddings.length !== batch.length) {
        lastErr = "bad_count:" + (json.embeddings ? json.embeddings.length : "none") + "!=" + batch.length
        continue
      }
      for (const vec of json.embeddings) {
        if (!Array.isArray(vec) || vec.length === 0) throw new Error("bad_embedding")
        if (opts.dim > 0 && vec.length !== opts.dim) throw new Error("bad_dim:" + (vec ? vec.length : -1))
        for (let i = 0; i < vec.length; i++) {
          if (!Number.isFinite(vec[i])) throw new Error("non_finite_embedding")
        }
      }
      return json.embeddings
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err)
    }
  }
  throw new Error("ollama_embed_failed (" + opts.url + "): " + lastErr)
}

type AuthOptions = {
  auth: EmbedAuthMode
  apiKey?: string
  apiKeyEnv?: string
  dbPath?: string
  headers?: Record<string, string>
  env: Record<string, string | undefined>
  log?: (message: string, extra?: Record<string, unknown>) => void
}

function resolveApiKey(o: AuthOptions): string | undefined {
  const direct = String(o.apiKey ?? "").trim()
  if (direct) return direct
  const envName = String(o.apiKeyEnv ?? "").trim()
  if (!envName) return undefined
  const fromEnv = String(o.env[envName] ?? "").trim()
  return fromEnv || undefined
}

/**
 * Request headers for the OpenAI-compatible route. The browser UA is not
 * cosmetic: without it Cloudflare answers 1010 and the whole dense path dies.
 * Tokens are added here and NEVER logged.
 */
export async function openAiRequestHeaders(o: AuthOptions, forceRefresh = false): Promise<Record<string, string>> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
    "User-Agent": BROWSER_USER_AGENT,
  }
  if (o.auth === "opencode-oauth") {
    const token = await readOpencodeOAuthToken({ dbPath: o.dbPath, env: o.env, forceRefresh })
    if (token) headers.Authorization = "Bearer " + token
    else
      o.log?.("opencode OAuth token unavailable (the request will likely be rejected)", {
        dbPath: String(o.dbPath ?? "").trim() || defaultOpencodeDbPath(o.env),
      })
  } else if (o.auth === "bearer") {
    const key = resolveApiKey(o)
    if (key) headers.Authorization = "Bearer " + key
    else o.log?.("bearer embedding auth configured without a key", {})
  }
  for (const [name, value] of Object.entries(o.headers ?? {})) {
    if (typeof value === "string") headers[name] = value
  }
  return headers
}

/** OpenAI data[] -> vectors ordered by .index (servers may reorder them). */
export function parseOpenAiEmbeddings(json: unknown, expected: number, dim = 0): number[][] {
  const body = json as {
    data?: Array<{ index?: number; embedding?: number[] }>
    embeddings?: number[][]
  }
  let vectors: number[][] | undefined
  if (body && Array.isArray(body.data)) {
    const rows = body.data.slice()
    if (rows.every((row) => row && typeof row.index === "number")) {
      rows.sort((a, b) => (a.index as number) - (b.index as number))
    }
    vectors = rows.map((row) => (row && Array.isArray(row.embedding) ? (row.embedding as number[]) : []))
  } else if (body && Array.isArray(body.embeddings)) {
    vectors = body.embeddings
  }
  if (!vectors) throw new Error("bad_response:no_data")
  if (vectors.length !== expected) throw new Error("bad_count:" + vectors.length + "!=" + expected)
  for (const vec of vectors) {
    if (!Array.isArray(vec) || vec.length === 0) throw new Error("bad_embedding")
    if (dim > 0 && vec.length !== dim) throw new Error("bad_dim:" + vec.length)
    for (let i = 0; i < vec.length; i++) if (!Number.isFinite(vec[i])) throw new Error("non_finite_embedding")
  }
  return vectors
}

async function openaiEmbedBatch(batch: string[], opts: BatchOptions & AuthOptions): Promise<number[][]> {
  const payload = { model: opts.model, input: batch.map((t) => truncateForEmbed(t, opts.maxChars)) }
  let lastErr = ""
  let refreshed = false
  for (let attempt = 0; attempt <= opts.retries; attempt++) {
    try {
      const headers = await openAiRequestHeaders(opts, refreshed)
      const res = await opts.fetchImpl(opts.url, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(opts.timeoutMs),
      })
      const text = await res.text()
      if (res.status === 401 && opts.auth === "opencode-oauth" && !refreshed) {
        // Expired/rotated token: drop the 60s cache and re-read the DB once.
        refreshed = true
        invalidateOpencodeOAuthToken(String(opts.dbPath ?? "").trim() || defaultOpencodeDbPath(opts.env))
        lastErr = "http_401"
        continue
      }
      if (!res.ok) {
        lastErr = "http_" + res.status + ":" + text.slice(0, 160)
        continue
      }
      return parseOpenAiEmbeddings(JSON.parse(text), batch.length, opts.dim)
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err)
    }
  }
  throw new Error("openai_embed_failed (" + opts.url + "): " + lastErr)
}


// ---------------------------------------------------------------------------
// Embedder
// ---------------------------------------------------------------------------

export type EmbedderMode = "ollama" | "openai" | "lexical"

export type EmbedderDescription = {
  provider: string
  type: EmbedTransport | "off"
  model: string
  url?: string
  dim?: number
  fallback?: string
  disabled?: boolean
}

export type EmbedderProbeResult = {
  ok: boolean
  latencyMs: number
  provider: string
  model: string
  dim?: number
  error?: string
}

export type Embedder = {
  embed: EmbedFn
  /** Vectors already present in the persistent cache; [] for a miss. */
  cached: (texts: string[]) => number[][]
  /** Texts that are NOT in the persistent cache yet. */
  missing: (texts: string[]) => string[]
  /**
   * Live-recall embedding with a hard budget: the query gets the full network
   * budget, at most syncBudget uncached store entries are embedded
   * synchronously, and every remaining miss is queued for ONE debounced
   * background warm-up instead of blocking the chat hook (CRITICAL #2).
   */
  embedForRecall: (
    texts: string[],
    opts?: { timeoutMs?: number; syncBudget?: number; syncAll?: boolean },
  ) => Promise<number[][]>
  /** Debounced, fire-and-forget warm-up; never throws. */
  scheduleWarm: (texts: string[]) => void
  /** Await the pending warm-up (tests / shutdown). */
  warm: () => Promise<void>
  warmStats: () => { queued: number; scheduled: number; done: number }
  mode: () => EmbedderMode
  lastError: () => string | undefined
  cacheSize: () => number
  flush: () => void
  /** v3.1: which provider/model is live (token-free, safe to log). */
  describe?: () => EmbedderDescription
  /** v3.2: profile/provider that most recently produced vectors. */
  providerUsed?: () => string
  /** v3.3: lightweight non-cached connectivity & dimension check. */
  probe?: (timeoutMs?: number) => Promise<EmbedderProbeResult>
}

/**
 * Build the standalone embedder used by the plugin runtime.
 * The returned embed never throws: on failure it yields empty vectors.
 */
export function createEmbedder(opts: EmbedOptions = {}): Embedder {
  const type: EmbedTransport = opts.type ?? "ollama"
  const env = opts.env ?? process.env
  const url = type === "openai" ? normalizeOpenAiEmbedUrl(opts.url) : normalizeEmbedUrl(opts.url ?? OLLAMA_EMBED_URL)
  const model = opts.model ?? (type === "openai" ? OPENAI_EMBED_MODEL : EMBED_MODEL)
  let activeDim = opts.dim !== undefined ? Math.max(0, Math.trunc(opts.dim || 0)) : type === "ollama" ? EMBED_DIM : 0
  const maxChars = opts.maxChars ?? EMBED_MAX_CHARS
  const batchCap = type === "openai" ? OPENAI_BATCH_SIZE : EMBED_BATCH_SIZE
  const batchSize = Math.max(1, Math.min(opts.batchSize ?? batchCap, batchCap))
  const timeoutMs = opts.timeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS
  const retries = opts.retries ?? 2
  const fetchImpl = opts.fetchImpl ?? fetch
  const maxFailures = opts.maxConsecutiveFailures ?? 2
  const cooldownMs = opts.cooldownMs ?? EMBED_RECOVERY_COOLDOWN_MS
  const cache =
    opts.cache === false
      ? null
      : createEmbedCache({
          ...(opts.cacheFile !== undefined ? { file: opts.cacheFile } : {}),
          model,
          dim: activeDim,
          maxChars,
          profile: opts.profile,
          log: opts.log,
        })
  const auth: AuthOptions = {
    auth: opts.auth ?? "none",
    apiKey: opts.apiKey,
    apiKeyEnv: opts.apiKeyEnv,
    dbPath: opts.dbPath,
    headers: opts.headers,
    env,
    log: opts.log,
  }
  let mode: EmbedderMode = type
  let lastError: string | undefined
  let consecutiveFailures = 0
  let cooldownUntil = 0
  let lastProviderUsed = opts.profile ?? type

  const queryPrefix = typeof opts.queryPrefix === "string" && opts.queryPrefix.trim() ? opts.queryPrefix : ""
  const documentPrefix =
    typeof opts.documentPrefix === "string" && opts.documentPrefix.trim() ? opts.documentPrefix : ""
  const formatWithPrefix = (raw: string, prefix: string): string => {
    const cleaned = normalizeForEmbed(raw)
    if (!cleaned) return ""
    return prefix ? prefix + cleaned : cleaned
  }
  const formatDoc = (raw: string): string => formatWithPrefix(raw, documentPrefix)
  const formatQuery = (raw: string): string => formatWithPrefix(raw, queryPrefix)

  const runBatch = async (slice: string[], overrideTimeoutMs?: number): Promise<number[][]> => {
    const reqTimeout = overrideTimeoutMs ?? timeoutMs
    if (type === "openai") {
      return openaiEmbedBatch(slice, {
        url,
        model,
        dim: activeDim,
        maxChars,
        timeoutMs: reqTimeout,
        retries: overrideTimeoutMs !== undefined ? 0 : retries,
        fetchImpl,
        ...auth,
      })
    }
    return ollamaEmbedBatch(slice, {
      url,
      model,
      dim: activeDim,
      maxChars,
      timeoutMs: reqTimeout,
      retries: overrideTimeoutMs !== undefined ? 0 : retries,
      fetchImpl,
      keepAlive: opts.keepAlive ?? DEFAULT_KEEP_ALIVE,
      numGpu: opts.numGpu,
    })
  }

  const embedRaw: EmbedFn = async (texts) => {
    const list = Array.isArray(texts) ? texts : []
    const out: number[][] = new Array(list.length)
    const missing: Array<{ idx: number; text: string }> = []
    for (let i = 0; i < list.length; i++) {
      const prepared = truncateForEmbed(String(list[i] ?? ""), maxChars)
      if (!prepared) {
        out[i] = []
        continue
      }
      const hit = cache?.get(prepared)
      if (hit) out[i] = hit
      else missing.push({ idx: i, text: prepared })
    }
    if (missing.length === 0) return out
    if (mode === "lexical") {
      if (cooldownUntil > 0 && Date.now() >= cooldownUntil) {
        mode = type
        consecutiveFailures = 0
        cooldownUntil = 0
        opts.log?.("dense embeddings retrying after cooldown", { provider: opts.profile ?? type })
      } else {
        for (const m of missing) out[m.idx] = []
        return out
      }
    }
    for (let start = 0; start < missing.length; start += batchSize) {
      const slice = missing.slice(start, start + batchSize)
      try {
        const vectors = await runBatch(slice.map((m) => m.text))
        for (let j = 0; j < slice.length; j++) {
          const rawVec = vectors[j]
          if (!rawVec || rawVec.length === 0) {
            out[slice[j]!.idx] = []
            continue
          }
          const rounded = roundVec(rawVec)
          if (activeDim === 0 && rounded.length > 0) {
            activeDim = rounded.length
            cache?.setDim?.(activeDim)
          }
          if (activeDim > 0 && rounded.length !== activeDim) {
            out[slice[j]!.idx] = []
            continue
          }
          out[slice[j]!.idx] = rounded
          cache?.put(slice[j]!.text, rounded)
        }
        cache?.flush()
        consecutiveFailures = 0
        mode = type
        cooldownUntil = 0
        lastProviderUsed = opts.profile ?? type
      } catch (err) {
        lastError = err instanceof Error ? err.message : String(err)
        consecutiveFailures++
        opts.log?.("dense embeddings unavailable; falling back to lexical-only", {
          error: lastError,
          provider: opts.profile,
        })
        for (const m of slice) out[m.idx] = []
        if (consecutiveFailures >= maxFailures) {
          mode = "lexical"
          cooldownUntil = Date.now() + cooldownMs
          opts.log?.("dense embeddings paused; will retry after cooldown", {
            provider: opts.profile,
            cooldownMs,
          })
          break
        }
      }
    }
    for (let i = 0; i < out.length; i++) if (!out[i]) out[i] = []
    return out
  }

  const embed: EmbedFn = async (texts) => {
    const list = Array.isArray(texts) ? texts : []
    if (!documentPrefix) return embedRaw(list)
    return embedRaw(list.map((t) => formatDoc(String(t ?? ""))))
  }

  // ---- cache-aware live recall + debounced non-blocking warm-up ----------
  const warmQueue = new Set<string>()
  let warmTimer: ReturnType<typeof setTimeout> | undefined
  let warming = false
  let warmScheduled = 0
  let warmDone = 0

  async function drainWarm(): Promise<void> {
    if (warming) return
    warming = true
    try {
      while (warmQueue.size > 0) {
        const batch = Array.from(warmQueue).slice(0, 64)
        for (const text of batch) warmQueue.delete(text)
        await embedRaw(batch)
        warmDone += batch.length
      }
    } finally {
      warming = false
    }
  }

  function scheduleWarm(texts: string[]): void {
    for (const raw of texts) {
      const text = truncateForEmbed(formatDoc(String(raw ?? "")), maxChars)
      if (text && !cache?.get(text)) warmQueue.add(text)
    }
    if (warming || warmTimer || warmQueue.size === 0) return
    warmScheduled++
    warmTimer = setTimeout(() => {
      warmTimer = undefined
      void drainWarm()
    }, 250)
    ;(warmTimer as { unref?: () => void }).unref?.()
  }

  const cached = (texts: string[]): number[][] =>
    texts.map((text) => {
      const prepared = truncateForEmbed(formatDoc(String(text ?? "")), maxChars)
      return prepared ? cache?.get(prepared) ?? [] : []
    })
  const missing = (texts: string[]): string[] =>
    texts.filter((text) => {
      const prepared = truncateForEmbed(formatDoc(String(text ?? "")), maxChars)
      return !!prepared && !cache?.get(prepared)
    })

  const embedForRecall: Embedder["embedForRecall"] = async (texts, o = {}) => {
    const list = texts.map((t) => String(t))
    if (list.length === 0) return []
    const headRaw = formatQuery(list[0] ?? "")
    const restRaw = list.slice(1).map((t) => formatDoc(t))
    if (o.syncAll === true) return embedRaw([headRaw, ...restRaw])
    const out: number[][] = new Array(list.length)
    const budget = Math.max(0, o.syncBudget ?? 4)
    const recallTimeoutMs = o.timeoutMs ?? 10_000
    for (let i = 0; i < restRaw.length; i++) {
      const prepared = truncateForEmbed(restRaw[i]!, maxChars)
      out[i + 1] = prepared ? cache?.get(prepared) ?? [] : []
    }
    const cold: Array<{ rawText: string; origText: string; idx: number }> = []
    for (let i = 0; i < restRaw.length; i++) {
      const prepared = truncateForEmbed(restRaw[i]!, maxChars)
      if (prepared && !cache?.get(prepared)) cold.push({ rawText: restRaw[i]!, origText: list[i + 1]!, idx: i + 1 })
    }
    const batch = [headRaw, ...cold.slice(0, budget).map((c) => c.rawText)]
    let vectors: number[][] = []
    try {
      vectors = await withTimeout(embedRaw(batch), recallTimeoutMs, "query embedding")
    } catch {
      vectors = []
    }
    out[0] = vectors[0] ?? []
    for (let k = 0; k < Math.min(budget, cold.length); k++) out[cold[k]!.idx] = vectors[k + 1] ?? []
    if (cold.length > budget) scheduleWarm(cold.slice(budget).map((c) => c.origText))
    for (let i = 0; i < out.length; i++) if (!out[i]) out[i] = []
    return out
  }

  const probe: NonNullable<Embedder["probe"]> = async (probeTimeoutMs = 5000) => {
    const started = Date.now()
    const sample = formatQuery("health check") || "health check"
    try {
      const vecs = await withTimeout(runBatch([sample], probeTimeoutMs), probeTimeoutMs, "embedding probe")
      const dim = vecs[0]?.length
      if (!dim) {
        return {
          ok: false,
          latencyMs: Date.now() - started,
          provider: opts.profile ?? type,
          model,
          error: "empty vector returned",
        }
      }
      if (activeDim === 0) {
        activeDim = dim
        cache?.setDim?.(activeDim)
      }
      return {
        ok: true,
        latencyMs: Date.now() - started,
        provider: opts.profile ?? type,
        model,
        dim,
      }
    } catch (err) {
      return {
        ok: false,
        latencyMs: Date.now() - started,
        provider: opts.profile ?? type,
        model,
        error: err instanceof Error ? err.message : String(err),
      }
    }
  }

  return {
    embed,
    cached,
    missing,
    embedForRecall,
    scheduleWarm,
    warm: async () => {
      if (warmTimer) {
        clearTimeout(warmTimer)
        warmTimer = undefined
      }
      await drainWarm()
    },
    warmStats: () => ({ queued: warmQueue.size, scheduled: warmScheduled, done: warmDone }),
    mode: () => mode,
    lastError: () => lastError,
    cacheSize: () => (cache ? cache.size() : 0),
    flush: () => cache?.flush(),
    describe: () => ({
      provider: opts.profile ?? type,
      type,
      model,
      url,
      dim: activeDim || undefined,
    }),
    providerUsed: () => lastProviderUsed,
    probe,
  }
}

// ---------------------------------------------------------------------------
// Profile switching + automatic fallback
// ---------------------------------------------------------------------------

/** Everything the profiled embedder needs from RuntimeConfig (structurally). */
export type ProfiledEmbeddingConfig = {
  embeddingProvider?: string
  embeddingProfiles?: Record<string, EmbeddingProfile>
  embeddingFallback?: string
  embeddingUrl?: string
  embeddingModel?: string
  embedTimeoutMs?: number
}

export type ProfiledEmbedderOptions = {
  fetchImpl?: typeof fetch
  cache?: boolean
  cacheFile?: string | null
  /** Hard per-HTTP-request timeout (the live hook adds its own, tighter one). */
  requestTimeoutMs?: number
  retries?: number
  log?: (message: string, extra?: Record<string, unknown>) => void
  env?: Record<string, string | undefined>
}

function emptyVectors(count: number): number[][] {
  const out = new Array<number[]>(count)
  for (let i = 0; i < count; i++) out[i] = []
  return out
}

function padVectors(vectors: number[][], count: number): number[][] {
  const out: number[][] = new Array(count)
  for (let i = 0; i < count; i++) out[i] = vectors[i] && vectors[i]!.length > 0 ? vectors[i]! : []
  return out
}

function gapCount(vectors: number[][], count: number): number {
  let gaps = 0
  for (let i = 0; i < count; i++) if (!vectors[i] || vectors[i]!.length === 0) gaps++
  return gaps
}

/** Truly inert embedder: zero HTTP calls, zero cache IO (embeddingProvider "off"). */
export function createDisabledEmbedder(provider = "off", reason?: string): Embedder {
  return {
    embed: async (texts) => emptyVectors((texts ?? []).length),
    cached: (texts) => emptyVectors((texts ?? []).length),
    missing: (texts) => (texts ?? []).slice(),
    embedForRecall: async (texts) => emptyVectors((texts ?? []).length),
    scheduleWarm: () => {},
    warm: async () => {},
    warmStats: () => ({ queued: 0, scheduled: 0, done: 0 }),
    mode: () => "lexical",
    lastError: () => reason,
    cacheSize: () => 0,
    flush: () => {},
    describe: () => ({ provider, type: "off", model: "off", disabled: true }),
  }
}

/**
 * Build the embedder described by the runtime config.
 *
 *  - "off"                   -> inert embedder (no HTTP, no cache)
 *  - unknown provider        -> inert embedder + one warning
 *  - active provider fails   -> embeddingFallback (own cache namespace)
 *
 * Every profile keeps its own cache file and its own namespaced keys, so a
 * fallback (1024-d qwen) can never overwrite or shadow a primary (3072-d
 * gemini) vector.
 */
export function createProfiledEmbedder(
  cfg: ProfiledEmbeddingConfig = {},
  opts: ProfiledEmbedderOptions = {},
): Embedder {
  const log = opts.log
  const profiles = cfg.embeddingProfiles ?? {}
  const activeName = String(cfg.embeddingProvider ?? "local-ollama").trim() || "local-ollama"

  if (activeName === "off") return createDisabledEmbedder("off", "embeddingProvider=off")

  const activeProfile = profiles[activeName]
  const active = activeProfile ? buildProfileEmbedder(activeName, activeProfile, opts) : undefined
  if (!active) {
    log?.("embedding provider is not usable; dense recall disabled", {
      provider: activeName,
      configured: Object.keys(profiles),
    })
    return createDisabledEmbedder(activeName, "unknown_embedding_provider:" + activeName)
  }

  const fallbackName = String(cfg.embeddingFallback ?? "").trim()
  const fallbackUsable =
    !!fallbackName && fallbackName !== activeName && fallbackName !== "off" && !!profiles[fallbackName]
  const fallback = fallbackUsable ? buildProfileEmbedder(fallbackName, profiles[fallbackName]!, opts) : undefined
  const fallbackLabel = fallbackUsable ? fallbackName : undefined
  let primaryHealthy = true
  let lastProviderUsed = activeName

  const describe = (): EmbedderDescription => {
    const base = active.describe?.() ?? { provider: activeName, type: "ollama" as const, model: "" }
    return { ...base, provider: activeName, fallback: fallbackLabel }
  }

  const embed: EmbedFn = async (texts) => {
    const list = (Array.isArray(texts) ? texts : []).map((t) => String(t))
    if (list.length === 0) return []
    let primary: number[][] = []
    let primaryError: string | undefined
    try {
      primary = await active.embed(list)
    } catch (err) {
      primaryError = err instanceof Error ? err.message : String(err)
    }
    if (gapCount(primary, list.length) === 0) {
      primaryHealthy = true
      lastProviderUsed = activeName
      return primary
    }
    primaryHealthy = false
    if (!fallback) {
      log?.("embedding provider produced no vectors", {
        provider: activeName,
        error: primaryError ?? active.lastError(),
      })
      return padVectors(primary, list.length)
    }
    log?.("embedding fallback engaged", {
      from: activeName,
      to: fallbackLabel,
      gaps: gapCount(primary, list.length),
      error: primaryError ?? active.lastError(),
    })
    let secondary: number[][] = []
    try {
      secondary = await fallback.embed(list)
    } catch (err) {
      log?.("embedding fallback failed", {
        provider: fallbackLabel,
        error: err instanceof Error ? err.message : String(err),
      })
    }
    const out: number[][] = new Array(list.length)
    let secondaryUsed = false
    for (let i = 0; i < list.length; i++) {
      const first = primary[i]
      if (first && first.length > 0) out[i] = first
      else {
        out[i] = secondary[i] ?? []
        if (out[i]!.length > 0) secondaryUsed = true
      }
    }
    if (secondaryUsed && fallbackLabel) lastProviderUsed = fallbackLabel
    else lastProviderUsed = activeName
    return out
  }

  const embedForRecall: Embedder["embedForRecall"] = async (texts, o = {}) => {
    const list = (texts ?? []).map((t) => String(t))
    if (list.length === 0) return []
    const budget = Math.max(200, o.timeoutMs ?? cfg.embedTimeoutMs ?? 10_000)
    const started = Date.now()
    // With a fallback configured the primary gets 75% of the budget and the
    // fallback keeps the remaining time (with a generous 2500ms floor), so a
    // stalled primary never starves the fallback.
    const primaryBudget = fallback ? Math.max(150, Math.round(budget * 0.75)) : budget
    let primary: number[][] = []
    try {
      primary = await active.embedForRecall(list, { ...o, timeoutMs: primaryBudget })
    } catch (err) {
      log?.("primary embedding failed during recall", {
        provider: activeName,
        error: err instanceof Error ? err.message : String(err),
      })
      primary = emptyVectors(list.length)
    }
    for (let i = 0; i < list.length; i++) if (!primary[i]) primary[i] = []
    const headMissing = !primary[0] || primary[0]!.length === 0
    const wantsAll = o.syncAll === true && gapCount(primary, list.length) > 0
    primaryHealthy = !headMissing
    if (!headMissing) lastProviderUsed = activeName
    if (!fallback || (!headMissing && !wantsAll)) return padVectors(primary, list.length)

    const remaining = Math.max(2500, budget - (Date.now() - started))
    log?.("embedding fallback engaged during recall", {
      from: activeName,
      to: fallbackLabel,
      remainingMs: remaining,
    })
    let secondary: number[][] = []
    try {
      secondary = await fallback.embedForRecall(list, { ...o, timeoutMs: remaining })
    } catch (err) {
      log?.("embedding fallback failed during recall", {
        provider: fallbackLabel,
        error: err instanceof Error ? err.message : String(err),
      })
      return padVectors(primary, list.length)
    }
    const out: number[][] = new Array(list.length)
    let secondaryUsed = false
    for (let i = 0; i < list.length; i++) {
      const first = primary[i]
      if (first && first.length > 0) out[i] = first
      else {
        out[i] = secondary[i] ?? []
        if (out[i]!.length > 0) secondaryUsed = true
      }
    }
    if (secondaryUsed && fallbackLabel) lastProviderUsed = fallbackLabel
    return out
  }

  const target = (): Embedder => (primaryHealthy || !fallback ? active : fallback)

  const cached = (texts: string[]): number[][] => {
    const mine = active.cached(texts)
    if (!fallback) return mine
    const theirs = fallback.cached(texts)
    return texts.map((_, i) => (mine[i] && mine[i]!.length > 0 ? mine[i]! : (theirs[i] ?? [])))
  }

  const missing = (texts: string[]): string[] => {
    if (!fallback) return active.missing(texts)
    const hits = cached(texts)
    return texts.filter((_, i) => !hits[i] || hits[i]!.length === 0)
  }

  return {
    embed,
    cached,
    missing,
    embedForRecall,
    scheduleWarm: (texts: string[]) => target().scheduleWarm(texts),
    warm: async () => {
      await active.warm()
      if (fallback && !primaryHealthy) await fallback.warm()
    },
    warmStats: () => {
      const a = active.warmStats()
      if (!fallback) return a
      const b = fallback.warmStats()
      return { queued: a.queued + b.queued, scheduled: a.scheduled + b.scheduled, done: a.done + b.done }
    },
    mode: () => {
      // Report the backend that is actually serving vectors right now.
      if (fallback && !primaryHealthy) {
        const secondary = fallback.mode()
        if (secondary !== "lexical") return secondary
      }
      return active.mode()
    },
    lastError: () => active.lastError() ?? fallback?.lastError(),
    cacheSize: () => active.cacheSize() + (fallback ? fallback.cacheSize() : 0),
    flush: () => {
      active.flush()
      fallback?.flush()
    },
    describe,
    providerUsed: () => lastProviderUsed,
    probe: async (probeTimeoutMs?: number) => {
      const res = await active.probe?.(probeTimeoutMs)
      if (res) return res
      return {
        ok: false,
        latencyMs: 0,
        provider: activeName,
        model: activeProfile.model,
        error: "probe not supported",
      }
    },
  }
}

function buildProfileEmbedder(
  name: string,
  profile: EmbeddingProfile,
  opts: ProfiledEmbedderOptions,
): Embedder | undefined {
  if (!profile || !profile.model || !profile.url) return undefined
  const type: EmbedTransport = profile.type === "openai" ? "openai" : "ollama"
  return createEmbedder({
    type,
    url: profile.url,
    model: profile.model,
    profile: name,
    auth: profile.auth ?? "none",
    apiKey: profile.apiKey,
    apiKeyEnv: profile.apiKeyEnv,
    dbPath: profile.dbPath,
    keepAlive: profile.keepAlive ?? DEFAULT_KEEP_ALIVE,
    numGpu: profile.numGpu,
    headers: profile.headers,
    queryPrefix: profile.queryPrefix,
    documentPrefix: profile.documentPrefix,
    dim: profile.dim !== undefined ? Math.max(0, Math.trunc(profile.dim)) : type === "openai" ? 0 : EMBED_DIM,
    cache: opts.cache,
    ...(opts.cacheFile !== undefined ? { cacheFile: opts.cacheFile } : {}),
    fetchImpl: opts.fetchImpl,
    env: opts.env,
    retries: opts.retries ?? 1,
    timeoutMs: opts.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
    log: opts.log,
  })
}

