// ---------------------------------------------------------------------------
// v3 — Precision-first query-aware recall.
//
// The v2.1.2 context hook always dumped `coreSlot` memories, so every turn in
// every project paid for unrelated "core" facts and the injected block was
// mostly noise. v3 inverts that: retrieval runs ONLY for the current message,
// a strict reranker may return nothing, and no static core slot exists.
//
//   Step A  query sanitisation + trivial/liveness pre-gate (0 LLM calls)
//   Step B  scoped hybrid retrieval (dense cosine + CJK-bigram/symbol BM25,
//           RRF + max-signal fusion, top-12 union) with a fast abstain gate
//   Step C  abstain-capable LLM reranker (0..4 entries, `{"selected":[]}` is a
//           first-class answer; noise is penalised harder than silence)
//   Step D  compact <memory> renderer (whole bullets only, ~1500 chars)
//
// Everything here is dependency-injected (`entries`, `embed`, `callLLM`) so the
// same code runs inside the plugin and inside the benchmark harness.
// ---------------------------------------------------------------------------

import crypto from "node:crypto"

import { extractJson, type Entry } from "./core.ts"
import { cosineSimilarity, stripMemoryEnvelope, type EmbedFn } from "./embed.ts"
import { createLexicalIndex, meaningfulTokens, tokenize, type LexicalIndex } from "./fts.ts"
import { redactMemorySecrets } from "./redact.ts"
import { canonicalizeDir, detectScopeLeak, isProjectVisible, type PathAliases, type ScopeLeak } from "./scope.ts"
import { isTimeoutError, withTimeout } from "./timeout.ts"

export type RecallMessage = { role: "system" | "user" | "assistant"; content: string }

export type RecallLLMRequest = {
  messages: RecallMessage[]
  max_tokens?: number
  temperature?: number
  json?: boolean
  cacheKey?: string
}

export type RecallLLM = (req: RecallLLMRequest) => Promise<{ content: string }>

export type RecallEntryLike = {
  id: string
  text: string
  category?: string
  scope?: "global" | "project" | string
  projectID?: string | null
  status?: string
  tier?: string
  weight?: number
  lastSeen?: number
  sensitivity?: string
  expiresAt?: number
}

export type RecallOptions = {
  /** Include entries whose category is "status" (default: only for progress questions). */
  includeStatus?: boolean
  /** How many candidates the reranker sees. */
  maxCandidates?: number
  /** Hard cap on selected entries. */
  maxSelected?: number
  /** Character budget for the rendered block. */
  maxChars?: number
  /** Rerank with the LLM (default true when callLLM is provided). */
  rerank?: boolean
  /**
   * Let the reranker return a verbatim excerpt of each selected entry so the
   * injected block carries only the part that helps THIS message (default true).
   */
  quote?: boolean
  /** Dry-run policy for subagent dispatch messages (default false = abstain). */
  injectSubagents?: boolean
  /**
   * Minimum meaningful characters for a query to be worth a memory lookup.
   * A very short turn ("推", "整理一下仓库", "未提交的修改") is a command about
   * live session state; stored knowledge cannot answer it and injecting
   * anything is noise. Set 0 to disable the gate.
   */
  minSubstantiveChars?: number
  minDense?: number
  maxCandidateChars?: number
  /**
   * Hard deadline for the live query embedding. A cold/unreachable Ollama must
   * never hold the hook: on timeout retrieval degrades to lexical-only instead
   * of waiting for the network (0 disables the bound).
   */
  embedTimeoutMs?: number
  /** Embed the whole candidate pool synchronously (pre-cached benchmark). */
  syncEmbedAll?: boolean
  pathAliases?: PathAliases
  now?: number
  log?: (message: string, extra?: Record<string, unknown>) => void
  /**
   * Always-visible warning sink for provider/reranker failures. The plugin
   * routes this to its warn-level logger so production operators see failures
   * even when debug logging is off; standalone callers fall back to console.warn.
   */
  warn?: (message: string, extra?: Record<string, unknown>) => void
  /** Profile/provider that served live embeddings (telemetry only). */
  embedProvider?: string | (() => string | undefined)
}

export type RecallCandidateMeta = {
  id: string
  score: number
  dense: number | null
  lexical: number
  scope: string
  projectID: string | null
  category: string
  status_leak: boolean
}

export type RecallResult = {
  injected_text: string
  recalled_ids: string[]
  abstained: boolean
  latency_ms: number
  meta: {
    reason: string
    query: string
    sanitized_query: string
    canonical_dir: string
    is_subagent: boolean
    candidates: RecallCandidateMeta[]
    selected: string[]
    dense_top: number | null
    lexical_top: number
    lexical_engine: string
    rerank_used: boolean
    llm_calls: number
    /** v3.2 timing + provider observability. */
    embed_ms: number
    rerank_ms: number
    embed_provider_used: string | null
    rerank_status: string
    rerank_error?: string
    summary?: string
  }
}

/* ------------------------------------------------------------------ */
/* Step A — query sanitisation                                         */
/* ------------------------------------------------------------------ */

const TRIVIAL_RE =
  /^(?:ok|okay|k|ping|pong|继续|执行|好的|收到|嗯+|好|行|可以|行吧|谢谢|多谢|thanks|thank you|thx|ty|test|testing|1|\.+)[\s.!。！?？~～、,，]*$/i
const LIVENESS_RE = /(?:reply with (?:just )?ok|只回(?:复)?\s*ok|are you (?:there|alive)|ping\b|在吗|测试一下|你好|hello|hi\b)/i
const PUNCT_RE = /[\s.,!?;:'"()[\]{}<>/\\|@#$%^&*_+=~`，。！？；：、“”‘’（）【】《》〈〉…—\-]+/g
const MESH_TAG_RE = /<\/?(?:mesh-message|from|to|group|body|text|content|subject)>/gi
const PROGRESS_RE = /(?:上次|之前|进度|推进到哪|做到哪|存档|上次做到|previous|last time|earlier|progress|resume)/i

const SUBAGENT_DIRECTIVE_RE =
  /(?:you are (?:a|the) subagent|you are running as (?:a|the) subagent|你是(?:一个)?子代理|子代理任务|Report Format|Escalation|Scope & Boundaries)/i

export type SanitizedQuery = {
  original: string
  text: string
  isSubagent: boolean
  strippedFraming: boolean
  trivial: boolean
  reason?: string
  meaningfulChars: number
}

function extractTaggedBody(text: string): string | undefined {
  const body = /<(body|text|content)>([\s\S]*?)<\/\1>/i.exec(text)
  if (body && body[2] && body[2].trim()) return body[2].trim()
  const goal = /##\s*Goal\s*\n([\s\S]*?)(?:\n##\s|\n*$)/i.exec(text)
  if (goal && goal[1] && goal[1].trim()) return goal[1].trim()
  const objective = /(?:^|\n)\s*(?:目标|Objective|Task)\s*[:：]\s*([\s\S]*?)(?:\n\s*(?:背景|约束|要求|Escalation|Report Format|Scope)\b|$)/i.exec(text)
  if (objective && objective[1] && objective[1].trim()) return objective[1].trim()
  return undefined
}

/** Strip mesh/subagent protocol framing and decide whether the turn is trivial. */
export function sanitizeQuery(query: string): SanitizedQuery {
  const original = String(query ?? "")
  // A forwarded / ACP prompt may carry an already-injected <memory>...</memory>
  // envelope. It must never leak into embeddings, FTS tokenization or caches.
  let text = stripMemoryEnvelope(original).trim()
  let isSubagent = false
  let strippedFraming = false

  if (/<mesh-message>|<group>|<from>|<to>/i.test(text)) {
    isSubagent = true
    const body = extractTaggedBody(text)
    text = (body ?? text.replace(MESH_TAG_RE, " ")).trim()
    strippedFraming = true
  } else if (SUBAGENT_DIRECTIVE_RE.test(text)) {
    isSubagent = true
    const body = extractTaggedBody(text)
    if (body) text = body
    strippedFraming = true
  }

  // Collapse protocol noise that survived extraction.
  text = text
    .replace(/<mesh-message>|<\/mesh-message>/gi, " ")
    .replace(/<\/?(?:from|to|group)>/gi, " ")
    .replace(/\b(?:Report Format|Escalation|Scope & Boundaries)\s*:[^\n]*/gi, " ")
    .replace(/\s+/g, " ")
    .trim()

  const meaningfulChars = text.replace(PUNCT_RE, "").length
  let trivial = false
  let reason: string | undefined
  if (!meaningfulChars) {
    trivial = true
    reason = "empty"
  } else if (TRIVIAL_RE.test(text)) {
    trivial = true
    reason = "acknowledgement"
  } else if (LIVENESS_RE.test(text) && meaningfulChars < 24) {
    trivial = true
    reason = "liveness"
  } else if (meaningfulChars < 6) {
    trivial = true
    reason = "too_short"
  }

  return {
    original,
    text,
    isSubagent,
    strippedFraming,
    trivial,
    reason,
    meaningfulChars,
  }
}

/* ------------------------------------------------------------------ */
/* Step B — hybrid retrieval                                           */
/* ------------------------------------------------------------------ */

type Candidate = {
  entry: RecallEntryLike
  dense: number | null
  adjustedDense: number | null
  lexical: number
  meaningfulHits: number
  scopeLeak: boolean
  fused: number
  score: number
}

type ScopeInfo = {
  leak: boolean
  scopeLeak: boolean
  penalty: number
  softLeak: boolean
}

let cachedLexicalEngine: string | null = null

/** Detect the active lexical engine label once ("sqlite-fts5" | "bm25"). */
function lexicalEngineLabel(): string {
  if (cachedLexicalEngine) return cachedLexicalEngine
  const probe = createLexicalIndex({ engine: "auto" })
  ;(probe.index as { close?: () => void }).close?.()
  cachedLexicalEngine = probe.engine === "sqlite" ? "sqlite-fts5" : "bm25"
  return cachedLexicalEngine
}

function engineLabelOf(engine: "sqlite" | "js"): string {
  const label = engine === "sqlite" ? "sqlite-fts5" : "bm25"
  cachedLexicalEngine = label
  return label
}

function leakMentionsQuery(leak: ScopeLeak, query: string): boolean {
  const q = String(query ?? "").toLowerCase()
  if (!q) return false
  const terms: string[] = []
  if (leak.marker) terms.push(leak.marker)
  if (leak.topics) terms.push(...leak.topics)
  if (leak.suggestedProjectID) {
    const base = leak.suggestedProjectID.split("/").filter(Boolean).pop()
    if (base) terms.push(base)
  }
  return terms.some((term) => {
    const normalized = String(term ?? "").trim().toLowerCase()
    return normalized.length >= 2 && q.includes(normalized)
  })
}

function resolveEmbedProvider(opts: RecallOptions): string | null {
  const p = opts.embedProvider
  if (typeof p === "function") {
    try {
      return p() ?? null
    } catch {
      return null
    }
  }
  return p ?? null
}

function isActive(entry: RecallEntryLike, now: number): boolean {
  const status = String(entry.status ?? "ACTIVE").toUpperCase()
  if (status !== "ACTIVE") return false
  if (entry.expiresAt && Number(entry.expiresAt) > 0 && Number(entry.expiresAt) < now) return false
  return true
}

export function entryVisibleToDir(entry: RecallEntryLike, canonicalDir: string, aliases?: PathAliases): boolean {
  return isProjectVisible(entry, canonicalDir, { pathAliases: aliases })
}

function rrfTerm(rank: number | undefined): number {
  return rank ? 1 / (60 + rank) : 0
}

/** Build the candidate list with dense + lexical fusion (no LLM). */
async function buildCandidates(input: {
  query: string
  entries: RecallEntryLike[]
  canonicalDir: string
  embed?: EmbedFn | null
  opts: RecallOptions
  now: number
}): Promise<{
  candidates: Candidate[]
  denseTop: number | null
  lexicalTop: number
  engine: string
  visible: number
  embedMs: number
  embedProviderUsed: string | null
}> {
  const { query, entries, canonicalDir, embed, opts, now } = input
  const progressQuery = PROGRESS_RE.test(query)
  const scopeInfo = new Map<string, ScopeInfo>()
  const pool: RecallEntryLike[] = []
  for (const entry of entries) {
    if (!entry || typeof entry.text !== "string" || !entry.text.trim()) continue
    if (!isActive(entry, now)) continue
    if (entry.sensitivity === "local-only") continue
    if (!entryVisibleToDir(entry, canonicalDir, opts.pathAliases)) continue
    // A progress snapshot only helps a question that is explicitly about prior
    // progress; everywhere else it is journaling noise (and burns the judge's
    // noise budget). `includeStatus` forces it on for debugging.
    if (!opts.includeStatus && !progressQuery && String(entry.category ?? "") === "status") continue

    let info: ScopeInfo = { leak: false, scopeLeak: false, penalty: 0, softLeak: false }
    if (entry.scope === "global") {
      const leak = detectScopeLeak(entry, { pathAliases: opts.pathAliases })
      if (leak.leak) {
        if (leak.suggestedProjectID !== undefined) {
          const suggested = canonicalizeDir(leak.suggestedProjectID, { pathAliases: opts.pathAliases })
          if (suggested !== canonicalDir) {
            // A global entry describing ANOTHER project is never a candidate
            // for this session — hard exclusion, not a soft penalty.
            continue
          }
          // It names the CURRENT project: that is project knowledge, not a leak.
        } else {
          const mentioned = leakMentionsQuery(leak, query)
          info = {
            leak: true,
            scopeLeak: !mentioned,
            penalty: mentioned ? 0 : 0.35,
            softLeak: !mentioned,
          }
        }
      }
    }
    scopeInfo.set(entry.id, info)
    pool.push(entry)
  }
  if (pool.length === 0) {
    return {
      candidates: [],
      denseTop: null,
      lexicalTop: 0,
      engine: lexicalEngineLabel(),
      visible: 0,
      embedMs: 0,
      embedProviderUsed: null,
    }
  }

  const { index: lexical, engine: lexicalEngine } = createLexicalIndex({ engine: "auto" })
  const engineLabel = engineLabelOf(lexicalEngine)
  lexical.addAll(pool.map((e) => ({ id: e.id, text: e.text })))
  const lexScores = lexical.scores(query)
  const lexRanked = pool
    .map((entry) => ({ entry, score: lexScores.get(entry.id) ?? 0 }))
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score || a.entry.id.localeCompare(b.entry.id))
  const lexRank = new Map<string, number>()
  lexRanked.forEach((x, i) => lexRank.set(x.entry.id, i + 1))

  const qTokens = meaningfulTokens(query)
  const qTokenCount = Math.max(1, qTokens.length)
  const meaningMap = new Map<string, number>()
  for (const entry of pool) {
    if (!qTokens.length) {
      meaningMap.set(entry.id, 0)
      continue
    }
    const entryTokens = new Set(tokenize(entry.text))
    let hits = 0
    for (const token of qTokens) if (entryTokens.has(token)) hits++
    meaningMap.set(entry.id, hits)
  }

  const denseBy = new Map<string, number>()
  let embedMs = 0
  let embedProviderUsed: string | null = null
  if (embed) {
    const embedTimeoutMs = opts.syncEmbedAll ? 0 : (opts.embedTimeoutMs ?? 10_000)
    const embedStarted = Date.now()
    try {
      const texts = [query, ...pool.map((e) => e.text)]
      const vectors =
        embedTimeoutMs > 0
          ? await withTimeout(embed(texts), embedTimeoutMs, "recall embedding")
          : await embed(texts)
      const queryVec = vectors[0]
      if (queryVec && queryVec.length > 0) {
        for (let i = 0; i < pool.length; i++) {
          const vec = vectors[i + 1]
          if (!vec || vec.length === 0) continue
          const cosine = cosineSimilarity(queryVec, vec)
          const entry = pool[i]!
          const exactProject =
            entry.scope === "project" && canonicalizeDir(entry.projectID, { pathAliases: opts.pathAliases }) === canonicalDir
          const info = scopeInfo.get(entry.id)
          const softLeak = info?.softLeak ?? false
          denseBy.set(entry.id, cosine + (exactProject ? 0.06 : 0) - (softLeak ? 0.08 : 0))
        }
      }
    } catch (err) {
      opts.log?.("dense embeddings failed; lexical-only retrieval", { error: String(err) })
    } finally {
      embedMs = Date.now() - embedStarted
      embedProviderUsed = resolveEmbedProvider(opts)
    }
  }

  const denseRanked = pool
    .filter((entry) => denseBy.has(entry.id))
    .map((entry) => ({ entry, score: denseBy.get(entry.id) as number }))
    .sort((a, b) => b.score - a.score || a.entry.id.localeCompare(b.entry.id))
  const denseRank = new Map<string, number>()
  denseRanked.forEach((x, i) => denseRank.set(x.entry.id, i + 1))

  const denseTopIds = new Set(denseRanked.slice(0, 8).map((x) => x.entry.id))
  const lexTopIds = new Set(lexRanked.slice(0, 6).map((x) => x.entry.id))
  const union = new Set<string>([...denseTopIds, ...lexTopIds])
  // Nothing matched lexically and we have no vectors: no evidence at all.
  if (union.size === 0 && denseRanked.length === 0) {
    return {
      candidates: [],
      denseTop: null,
      lexicalTop: lexRanked[0]?.score ?? 0,
      engine: engineLabel,
      visible: pool.length,
      embedMs,
      embedProviderUsed,
    }
  }
  if (union.size === 0) {
    for (const x of denseRanked.slice(0, 8)) union.add(x.entry.id)
  }

  const maxRrf = Math.max(
    ...Array.from(union, (id) => rrfTerm(denseRank.get(id)) + rrfTerm(lexRank.get(id))),
    1e-9,
  )
  const candidates: Candidate[] = []
  for (const id of union) {
    const entry = pool.find((e) => e.id === id) as RecallEntryLike
    const adjustedDense = denseBy.has(id) ? (denseBy.get(id) as number) : null
    const lexicalRaw = lexScores.get(id) ?? 0
    const hits = meaningMap.get(id) ?? 0
    const info = scopeInfo.get(id) ?? { leak: false, scopeLeak: false, penalty: 0, softLeak: false }
    const lexicalScore = lexicalRaw
    // Reciprocal-rank fusion + best raw signal: scale-free, so a dense cosine
    // and a BM25 score never have to be calibrated against each other.
    const rrf = (rrfTerm(denseRank.get(id)) + rrfTerm(lexRank.get(id))) / maxRrf
    const maxSignal = Math.max(adjustedDense === null ? 0 : Math.max(0, adjustedDense), lexicalScore)
    const fusedFinal = Math.max(0, 0.55 * rrf + 0.45 * maxSignal - info.penalty)
    candidates.push({
      entry,
      dense: adjustedDense === null ? null : Math.round(adjustedDense * 1e4) / 1e4,
      adjustedDense,
      lexical: Math.round(lexicalScore * 1e4) / 1e4,
      meaningfulHits: hits,
      scopeLeak: info.scopeLeak,
      fused: fusedFinal,
      score: Math.round(fusedFinal * 1e4) / 1e4,
    })
  }
  candidates.sort((a, b) => b.fused - a.fused || a.entry.id.localeCompare(b.entry.id))
  return {
    candidates: candidates.slice(0, opts.maxCandidates ?? 12),
    denseTop: denseRanked.length ? Math.round((denseRanked[0]!.score) * 1e4) / 1e4 : null,
    lexicalTop: lexRanked[0]?.score ?? 0,
    engine: engineLabel,
    visible: pool.length,
    embedMs,
    embedProviderUsed,
  }
}

/* ------------------------------------------------------------------ */
/* Step C — abstain-capable reranker                                   */
/* ------------------------------------------------------------------ */

const RERANK_SYSTEM =
  "You are the recall gate of a coding agent's long-term memory. You receive ONE user message and numbered candidate memories retrieved for it. " +
  "Your only job: decide which candidates DIRECTLY help with THIS message right now.\n\n" +
  "Scope note: the store mixes global and project entries. Scope is storage bookkeeping, not relevance. A global entry that names this project, " +
  "its services, paths, ports, stack or this user's standing rules IS project knowledge — judge by content.\n\n" +
  "Select 0 to 3 candidate NUMBERS. Prefer 1-2: one genuinely relevant entry beats several loosely related ones. " +
  "A standing user rule or environment constraint that directly governs the tool/environment named in the message " +
  "(e.g. TeX must compile via Docker TeX Live) IS relevant even if recorded in another session.\n\n" +
  'ABSTAIN (return {"selected": []}) when:\n' +
  "- the message is small talk, an acknowledgement, a liveness check, or a one-line imperative about live session state (git status, kill a process, install a package) that no stored fact can answer;\n" +
  "- every candidate is about a different software project than CURRENT PROJECT (e.g. Godot game levels, CFD, animation, ow-machines when the task is networking/Sunshine/TeX/plugin work);\n" +
  "- the message asks for NEW work (literature search, write/summarize a report, make a plot/table, plan a refactor) and no candidate states a concrete constraint, decision, data contract or root cause that directly applies to that work — sharing only a broad domain or a generic word is NOT enough;\n" +
  "- the candidates are only generic workflow/debugging habits from unrelated tasks, or generic lessons sharing a word like 排障/日志/环境/计划/报告/文件/模型.\n\n" +
  "category=status entries are progress snapshots: select one only when the message asks about prior progress/state (上次/进度/检查点/回顾). Never use one as a rule or decision.\n\n" +
  "Otherwise select the candidates that give the biggest concrete help. A substantive multi-step request (planning, debugging, design, review, migration) usually " +
  "does benefit from this project's constraints, prior root causes or the user's standing rules, so prefer one on-topic entry over silence when a candidate really is about this project.\n" +
  'Reply with JSON only: {"selected":[1,3],"quotes":{"1":"<=220 chars copied verbatim"},"reason":"<=120 chars"}'

function candidateBlock(candidates: Candidate[], maxChars: number): string {
  return candidates
    .map((c, i) => {
      const entry = c.entry
      const scope = entry.scope === "project" ? "project" : "global"
      const category = String(entry.category ?? "other")
      const text = String(entry.text).replace(/\s+/g, " ").slice(0, maxChars)
      return `[${i + 1}] scope=${scope} category=${category}\n${text}`
    })
    .join("\n\n")
}

type Pick = { index: number; quote?: string }

type SelectionParse = { ok: true; picks: Pick[] } | { ok: false }

function parseSelection(raw: string, candidates: Candidate[]): SelectionParse {
  const text = String(raw ?? "").trim()
  if (!text) return { ok: false }
  const parsed = extractJson(text) as { selected?: unknown; ids?: unknown; quotes?: unknown } | undefined
  if (!parsed || typeof parsed !== "object") return { ok: false }
  const list = Array.isArray(parsed.selected)
    ? parsed.selected
    : Array.isArray(parsed.ids)
      ? parsed.ids
      : null
  if (!list) return { ok: false }
  const picked: Pick[] = []
  const byId = new Map(candidates.map((c, i) => [c.entry.id, i]))
  const push = (value: unknown) => {
    if (typeof value === "number" && Number.isFinite(value)) {
      const idx = Math.trunc(value) - 1
      if (idx >= 0 && idx < candidates.length) picked.push({ index: idx })
      return
    }
    if (typeof value === "string") {
      const trimmed = value.trim()
      if (/^\d+$/.test(trimmed)) {
        const idx = Number(trimmed) - 1
        if (idx >= 0 && idx < candidates.length) picked.push({ index: idx })
        return
      }
      const idx = byId.get(trimmed)
      if (idx !== undefined) picked.push({ index: idx })
      return
    }
    if (value && typeof value === "object") {
      const item = value as Record<string, unknown>
      const rawIndex = item.n ?? item.index ?? item.id ?? item.num
      let idx = -1
      if (typeof rawIndex === "number") idx = Math.trunc(rawIndex) - 1
      else if (typeof rawIndex === "string") {
        idx = /^\d+$/.test(rawIndex.trim()) ? Number(rawIndex.trim()) - 1 : (byId.get(rawIndex.trim()) ?? -1)
      }
      if (idx < 0 || idx >= candidates.length) return
      const quote = typeof item.quote === "string" ? item.quote : undefined
      picked.push({ index: idx, quote })
    }
  }
  for (const value of list) push(value)
  const quotes = parsed.quotes
  if (quotes && typeof quotes === "object") {
    for (const pick of picked) {
      const n = String(pick.index + 1)
      const id = candidates[pick.index]!.entry.id
      const value = (quotes as Record<string, unknown>)[n] ?? (quotes as Record<string, unknown>)[id]
      if (typeof value === "string") pick.quote = value
    }
  }
  const seen = new Set<number>()
  return { ok: true, picks: picked.filter((pick) => (seen.has(pick.index) ? false : (seen.add(pick.index), true))) }
}

const squash = (text: string) => text.replace(/\s+/g, "").toLowerCase()

/** A quote is only used when it really is a verbatim slice of the entry. */
function verbatimQuote(text: string, quote: string | undefined): string | undefined {
  const q = String(quote ?? "").replace(/\s+/g, " ").trim()
  if (q.length < 24) return undefined
  const haystack = squash(text)
  const needle = squash(q)
  return haystack.includes(needle) ? q : undefined
}

/* ------------------------------------------------------------------ */
/* Step D — render                                                     */
/* ------------------------------------------------------------------ */

function singleLine(text: string): string {
  return String(text).replace(/\s+/g, " ").trim()
}

export function renderMemoryBlock(selected: RecallEntryLike[], maxChars = 1500): { text: string; ids: string[] } {
  const header = "<memory>"
  const footer = "</memory>"
  let budget = maxChars - header.length - footer.length - 2
  const lines: string[] = []
  const ids: string[] = []
  for (const entry of selected) {
    const text = redactMemorySecrets(singleLine(entry.text))
    if (!text) continue
    const category = String(entry.category ?? "other")
    const line = `- [${category}] ${text}`
    if (line.length > budget) continue
    lines.push(line)
    ids.push(entry.id)
    budget -= line.length + 1
  }
  if (!lines.length) return { text: "", ids: [] }
  return { text: [header, ...lines, footer].join("\n"), ids }
}

/* ------------------------------------------------------------------ */
/* Public entry                                                        */
/* ------------------------------------------------------------------ */

export async function recallMemories(input: {
  query: string
  directory?: string | null
  entries: RecallEntryLike[]
  embed?: EmbedFn | null
  callLLM?: RecallLLM | null
  opts?: RecallOptions
}): Promise<RecallResult> {
  const started = Date.now()
  const opts = input.opts ?? {}
  const now = opts.now ?? started
  const aliases = opts.pathAliases
  const canonicalDir = canonicalizeDir(input.directory, { pathAliases: aliases })
  const sanitized = sanitizeQuery(input.query)
  const budget = opts.maxChars ?? 1500
  const maxSelected = Math.max(1, opts.maxSelected ?? 3)
  const warn = (message: string, extra?: Record<string, unknown>) => {
    if (opts.warn) opts.warn(message, extra)
    else console.warn("[opencode-slowwave] " + message, extra ? JSON.stringify(extra) : "")
  }

  const baseMeta = {
    query: sanitized.original.slice(0, 500),
    sanitized_query: sanitized.text.slice(0, 500),
    canonical_dir: canonicalDir,
    is_subagent: sanitized.isSubagent,
    candidates: [] as RecallCandidateMeta[],
    selected: [] as string[],
    dense_top: null as number | null,
    lexical_top: 0,
    lexical_engine: lexicalEngineLabel(),
    rerank_used: false,
    llm_calls: 0,
    embed_ms: 0,
    rerank_ms: 0,
    embed_provider_used: null as string | null,
    rerank_status: "skipped",
  }

  const abstain = (reason: string, extra?: Partial<RecallResult["meta"]>): RecallResult => ({
    injected_text: "",
    recalled_ids: [],
    abstained: true,
    latency_ms: Date.now() - started,
    meta: { ...baseMeta, ...extra, reason },
  })

  if (sanitized.trivial) return abstain("trivial_query:" + (sanitized.reason ?? "unknown"))
  if (sanitized.isSubagent && !opts.injectSubagents) {
    return abstain("subagent_dispatch")
  }
  if (sanitized.meaningfulChars < 6) return abstain("too_short")
  const minSubstantive = opts.minSubstantiveChars ?? 18
  if (minSubstantive > 0 && sanitized.meaningfulChars < minSubstantive) {
    return abstain("short_live_state_command")
  }

  const retrieval = await buildCandidates({
    query: sanitized.text,
    entries: input.entries,
    canonicalDir,
    embed: input.embed ?? null,
    opts,
    now,
  })
  const candidateMeta: RecallCandidateMeta[] = retrieval.candidates.map((c) => ({
    id: c.entry.id,
    score: c.score,
    dense: c.dense,
    lexical: c.lexical,
    scope: String(c.entry.scope ?? "global"),
    projectID: c.entry.projectID ?? null,
    category: String(c.entry.category ?? "other"),
    status_leak: c.scopeLeak,
  }))
  const metaPatch = {
    candidates: candidateMeta,
    dense_top: retrieval.denseTop,
    lexical_top: Math.round(retrieval.lexicalTop * 1e4) / 1e4,
    lexical_engine: retrieval.engine,
    embed_ms: retrieval.embedMs,
    embed_provider_used: retrieval.embedProviderUsed,
  }

  if (retrieval.candidates.length === 0) return abstain("no_candidates", metaPatch)

  const meaningfulHit = retrieval.candidates.some((c) => c.meaningfulHits > 0)
  const minDense = opts.minDense ?? 0.34
  const denseTop = retrieval.denseTop
  if (denseTop !== null && denseTop < minDense && !meaningfulHit) {
    return abstain("below_dense_gate", metaPatch)
  }

  let selected: Candidate[]
  let llmCalls = 0
  let rerankUsed = false
  let rerankMs = 0
  let rerankStatus = "skipped"
  let rerankError: string | undefined
  const useRerank = opts.rerank !== false && !!input.callLLM
  if (useRerank) {
    const prompt = [
      "USER MESSAGE (current turn):",
      '"""',
      sanitized.text.slice(0, 1600),
      '"""',
      "",
      "CURRENT PROJECT: " + (canonicalDir || "(unknown)"),
      "",
      "CANDIDATES:",
      candidateBlock(retrieval.candidates.slice(0, 10), opts.maxCandidateChars ?? 240),
      "",
      'Return JSON only: {"selected":[numbers],"quotes":{"n":"verbatim excerpt"},"reason":"..."} or {"selected":[]}.',
    ].join("\n")
    const rerankStarted = Date.now()
    try {
      const res = await input.callLLM!({
        messages: [
          { role: "system", content: RERANK_SYSTEM },
          { role: "user", content: prompt },
        ],
        max_tokens: 320,
        temperature: 0,
        json: true,
        cacheKey:
          "recall:v8:" +
          crypto.createHash("sha256").update(RERANK_SYSTEM + "\u0000" + prompt).digest("hex").slice(0, 24),
      })
      llmCalls++
      rerankMs = Date.now() - rerankStarted
      const parsedSelection = parseSelection(res.content ?? "", retrieval.candidates)
      if (!parsedSelection.ok) {
        rerankStatus = "parse_error"
        rerankUsed = false
        rerankError = "unparseable or empty reranker selection"
        warn("reranker returned unparseable output; abstaining", {
          error: rerankError,
          elapsed_ms: rerankMs,
          candidates: retrieval.candidates.length,
        })
        return abstain("reranker_parse_error", {
          ...metaPatch,
          rerank_used: false,
          llm_calls: llmCalls,
          rerank_status: rerankStatus,
          rerank_ms: rerankMs,
          rerank_error: rerankError,
        })
      }
      const picks = parsedSelection.picks
        .slice(0, maxSelected)
        .map((pick) => {
          const candidate = retrieval.candidates[pick.index]!
          const quote = opts.quote === true ? verbatimQuote(String(candidate.entry.text ?? ""), pick.quote) : undefined
          return quote ? { ...candidate, entry: { ...candidate.entry, text: quote } } : candidate
        })
      selected = picks.filter((c) => {
        // Defensive: a pick with no lexical overlap and a weak dense score is
        // the model being polite, not the memory being useful.
        if (c.dense !== null && c.dense < 0.25 && c.meaningfulHits === 0 && c.lexical < 0.2) return false
        return true
      })
      rerankUsed = true
      if (!selected.length) {
        // Explicit {"selected":[]} is a first-class abstain: NEVER resurrect a
        // candidate via a deterministic fallback.
        rerankStatus = "abstain"
        return abstain("llm_abstained", {
          ...metaPatch,
          rerank_used: true,
          llm_calls: llmCalls,
          rerank_status: rerankStatus,
          rerank_ms: rerankMs,
        })
      }
      rerankStatus = "ok"
    } catch (err) {
      rerankMs = Date.now() - rerankStarted
      const message = err instanceof Error ? err.message : String(err)
      const timedOut =
        isTimeoutError(err) ||
        /(?:timed?\s*out|timeout|abort)/i.test(err instanceof Error ? `${err.name} ${err.message}` : message)
      rerankStatus = timedOut ? "timeout" : "error"
      rerankUsed = false
      rerankError = message
      warn(`reranker ${timedOut ? "timed out" : "failed"}; abstaining (no blind deterministic fallback)`, {
        error: message,
        elapsed_ms: rerankMs,
        candidates: retrieval.candidates.length,
      })
      return abstain(timedOut ? "reranker_timeout" : "reranker_error", {
        ...metaPatch,
        rerank_used: false,
        llm_calls: llmCalls,
        rerank_status: rerankStatus,
        rerank_ms: rerankMs,
        rerank_error: rerankError,
      })
    }
  } else {
    rerankStatus = "disabled"
    const distinctMeaningful = new Set(meaningfulTokens(sanitized.text)).size
    selected = deterministicSelect(retrieval.candidates, maxSelected, distinctMeaningful)
    if (!selected.length) {
      return abstain("no_strong_candidate", {
        ...metaPatch,
        rerank_status: rerankStatus,
        rerank_ms: 0,
      })
    }
  }

  const rendered = renderMemoryBlock(
    selected.map((c) => c.entry),
    budget,
  )
  if (!rendered.text) {
    return abstain("nothing_fits_budget", {
      ...metaPatch,
      rerank_used: rerankUsed,
      llm_calls: llmCalls,
      rerank_status: rerankStatus,
      rerank_ms: rerankMs,
      ...(rerankError ? { rerank_error: rerankError } : {}),
    })
  }

  return {
    injected_text: rendered.text,
    recalled_ids: rendered.ids,
    abstained: false,
    latency_ms: Date.now() - started,
    meta: {
      ...baseMeta,
      ...metaPatch,
      selected: rendered.ids,
      rerank_used: rerankUsed,
      llm_calls: llmCalls,
      rerank_status: rerankStatus,
      rerank_ms: rerankMs,
      ...(rerankError ? { rerank_error: rerankError } : {}),
      reason: "ok",
    },
  }
}

/**
 * No-LLM fallback: only take candidates with a genuinely strong calibrated
 * signal, zero scope leak and a query with at least 2 distinct meaningful
 * tokens (at most 2 selected). Global ambiguous leaks never pass.
 */
function deterministicSelect(
  candidates: Candidate[],
  maxSelected: number,
  distinctMeaningfulTokens: number,
): Candidate[] {
  if (distinctMeaningfulTokens < 2) return []
  const out: Candidate[] = []
  for (const candidate of candidates) {
    if (candidate.scopeLeak) continue
    const strongDense =
      candidate.dense !== null && candidate.dense >= 0.62 && candidate.lexical >= 0.25
    const strongLex = candidate.meaningfulHits >= 2 && candidate.lexical >= 0.55
    if (!strongDense && !strongLex) continue
    out.push(candidate)
    if (out.length >= Math.min(2, maxSelected)) break
  }
  return out
}

/** Re-exported for callers that only need the scope gate. */
export type { Entry }
