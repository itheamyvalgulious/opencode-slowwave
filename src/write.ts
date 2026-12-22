// ---------------------------------------------------------------------------
// v3 — High-precision durable-fact extraction (WRITE path).
//
// v2.1.2 fed the LAST N chars of a transcript to one consolidation prompt, so
// long sessions were truncated at an arbitrary point and the model happily
// wrote progress journals. v3 instead:
//
//   1. renders a TIERED excerpt (user corrections/rules > assistant root
//      causes > error/tool lines > chatter) inside a hard character budget and
//      marks it explicitly when truncated, so the extractor never invents an
//      outcome it cannot see;
//   2. shows the extractor the NEAREST EXISTING entries (vector-assisted), so
//      "already known" facts become NOOP instead of duplicates;
//   3. asks for durable facts only, with an explicit forbidden list;
//   4. post-processes deterministically: secret redaction, pollution filter,
//      self-dedup and store-dedup (cosine + token overlap).
//
// The same function powers the DREAM multi-session pass (dream.ts).
// ---------------------------------------------------------------------------

import crypto from "node:crypto"

import { extractJson, type Entry } from "./core.ts"
import { cosineSimilarity, type EmbedFn } from "./embed.ts"
import { tokenize } from "./fts.ts"
import { redactMemorySecrets } from "./redact.ts"
import { canonicalizeDir, detectScopeLeak, isProjectVisible, type PathAliases } from "./scope.ts"
import type { RecallLLM } from "./recall.ts"

export type SessionTurn = { role: string; text?: string; tools?: unknown[]; ts?: number }

export type SessionTrack = {
  session_id?: string
  title?: string
  directory?: string
  canonical_directory?: string
  turns: SessionTurn[]
  time_updated?: number
}

export type ExtractedMemory = {
  text: string
  action: "ADD" | "UPDATE" | "DELETE" | "NOOP"
  scope?: "global" | "project"
  projectID?: string | null
  category?: string
  target_id?: string
  /** Internal: 0-based chunk index (stripped before returning). */
  chunk?: number
}

export type WriteOptions = {
  transcriptChars?: number
  maxNeighbors?: number
  maxOutputOps?: number
  pathAliases?: PathAliases
  now?: number
  log?: (message: string, extra?: Record<string, unknown>) => void
}

export type ExtractResult = {
  operations: ExtractedMemory[]
  llm_calls: number
  raw: string
  meta: {
    directory: string
    canonical_dir: string
    transcript_chars: number
    transcript_turns: number
    transcript_truncated: boolean
    neighbors: number
    dropped_pollution: number
    dropped_duplicates: number
    dropped_self_duplicates: number
    max_output_ops: number
    chunks: number
  }
}

/* ------------------------------------------------------------------ */
/* Tiered transcript rendering                                         */
/* ------------------------------------------------------------------ */

const USER_LIMIT = 2400
const ASSISTANT_ROOT_CAUSE_LIMIT = 1800
const ASSISTANT_LIMIT = 900
const ROOT_CAUSE_RE =
  /(根因|原因|因为|导致|错误|报错|失败|修复|解决|规避|root cause|caused by|because|fix(?:ed)?|error|failed|workaround)/i

function clip(text: string, limit: number): string {
  const value = String(text ?? "").trim()
  if (value.length <= limit) return value
  return value.slice(0, limit) + " …"
}

function toolLine(tools: unknown[] | undefined): string {
  if (!Array.isArray(tools) || tools.length === 0) return ""
  const lines: string[] = []
  for (const tool of tools.slice(0, 3)) {
    const raw = typeof tool === "string" ? tool : JSON.stringify(tool)
    lines.push("  [action] " + clip(raw.replace(/\s+/g, " "), 160))
  }
  return lines.join("\n")
}

export function renderTranscript(
  turns: SessionTurn[],
  opts?: { maxChars?: number },
): { text: string; shownTurns: number; totalTurns: number; truncated: boolean; chars: number } {
  const maxChars = opts?.maxChars ?? 14000
  const list = (turns ?? []).filter((t) => t && typeof t.text === "string" && t.text.trim().length > 0)
  const total = list.length

  type Item = { index: number; role: string; tier: number; body: string }
  const items: Item[] = []
  let userCount = 0
  for (let i = 0; i < list.length; i++) {
    const turn = list[i]!
    const role = String(turn.role ?? "assistant").toLowerCase()
    const text = String(turn.text ?? "").trim()
    if (role === "user") {
      userCount++
      items.push({ index: i, role: "user", tier: 0, body: clip(text, USER_LIMIT) })
    } else if (role === "assistant") {
      const tier = ROOT_CAUSE_RE.test(text) ? 1 : 2
      const limit = tier === 1 ? ASSISTANT_ROOT_CAUSE_LIMIT : ASSISTANT_LIMIT
      items.push({ index: i, role: "assistant", tier, body: clip(text, limit) })
    } else if (role === "system") {
      items.push({ index: i, role: "system", tier: 3, body: clip(text, 300) })
    }
  }

  // Errors/log output carried by tool calls is tier 2.5: useful evidence, but
  // never worth a user turn or a root-cause paragraph.
  const toolBlocks = new Map<number, string>()
  for (let i = 0; i < list.length; i++) {
    const line = toolLine(list[i]!.tools)
    if (line) toolBlocks.set(i, line)
  }

  // Priority budget: user turns first, then root causes, then tools, then the
  // rest, then system meta. A dropped item is reported via `truncated`.
  const order = items.slice().sort((a, b) => {
    if (a.tier !== b.tier) return a.tier - b.tier
    return a.index - b.index
  })
  const keep = new Set<number>()
  let used = 0
  // Reserve room for the truncation marker itself so the rendered excerpt
  // (marker included) never exceeds the caller's budget.
  const headerReserve = 240
  const contentBudget = Math.max(400, maxChars - headerReserve)
  for (const item of order) {
    const block = item.role + ": " + item.body
    const tool = toolBlocks.get(item.index) ?? ""
    const cost = block.length + tool.length + 2
    if (used + cost > contentBudget) continue
    keep.add(item.index)
    used += cost
  }
  // Always keep at least the first and last user turn: a short head/tail is
  // better than an empty transcript.
  const users = items.filter((x) => x.role === "user")
  for (const edge of [users[0], users[users.length - 1]]) {
    if (!edge || keep.has(edge.index)) continue
    const block = edge.role + ": " + edge.body
    used += block.length + 2
    keep.add(edge.index)
  }

  const lines: string[] = []
  const keptSorted = Array.from(keep).sort((a, b) => a - b)
  for (const index of keptSorted) {
    const source = list[index]!
    const role = String(source.role ?? "assistant").toLowerCase()
    const text = String(source.text ?? "").trim()
    const body =
      role === "user"
        ? clip(text, USER_LIMIT)
        : role === "assistant"
          ? clip(text, ROOT_CAUSE_RE.test(text) ? ASSISTANT_ROOT_CAUSE_LIMIT : ASSISTANT_LIMIT)
          : clip(text, 300)
    lines.push(role + ": " + body)
    const tool = toolBlocks.get(index)
    if (tool) lines.push(tool)
  }

  const truncated = keptSorted.length < total
  const header = truncated
    ? `[TRUNCATED: showing ${keptSorted.length} of ${total} turns (${userCount} user) — extract ONLY facts/constraints explicitly present above; NEVER invent outcomes!]`
    : ""
  const text = (header ? header + "\n\n" : "") + lines.join("\n\n")
  return {
    text,
    shownTurns: keptSorted.length,
    totalTurns: total,
    truncated,
    chars: text.length,
  }
}

const CHUNK_THRESHOLD_CHARS = 12000
const TARGET_CHUNK_CHARS = 13000
const MAX_CHUNKS = 4
const MAX_CHUNK_CHARS = 14000

/** Per-turn clipped blocks (no global budget): used for exhaustive chunking. */
function fullTranscriptBlocks(turns: SessionTurn[]): string[] {
  const list = (turns ?? []).filter((t) => t && typeof t.text === "string" && t.text.trim().length > 0)
  const blocks: string[] = []
  for (const turn of list) {
    const role = String(turn.role ?? "assistant").toLowerCase()
    const text = String(turn.text ?? "").trim()
    let body = ""
    if (role === "user") body = clip(text, USER_LIMIT)
    else if (role === "assistant") body = clip(text, ROOT_CAUSE_RE.test(text) ? ASSISTANT_ROOT_CAUSE_LIMIT : ASSISTANT_LIMIT)
    else if (role === "system") body = clip(text, 300)
    else continue
    blocks.push(role + ": " + body)
    const tool = toolLine(turn.tools)
    if (tool) blocks.push(tool)
  }
  return blocks
}

/**
 * Split a long session into consecutive chunks so extraction is exhaustive
 * instead of a random partial sample of one truncated window. Short sessions
 * keep the single tiered excerpt (renderTranscript); longer ones are rendered
 * without dropping turns and cut at turn boundaries (10k–14k target, <=4 chunks).
 */
export function splitTranscriptChunks(
  turns: SessionTurn[],
  opts?: { maxChars?: number; threshold?: number; targetChars?: number; maxChunks?: number },
): { chunks: string[]; totalChars: number; truncated: boolean; shownTurns: number; totalTurns: number } {
  const list = (turns ?? []).filter((t) => t && typeof t.text === "string" && t.text.trim().length > 0)
  const threshold = opts?.threshold ?? CHUNK_THRESHOLD_CHARS
  const blocks = fullTranscriptBlocks(turns)
  const fullText = blocks.join("\n\n")
  if (fullText.length <= threshold) {
    const single = renderTranscript(turns, { maxChars: opts?.maxChars ?? 14000 })
    return {
      chunks: [single.text],
      totalChars: single.chars,
      truncated: single.truncated,
      shownTurns: single.shownTurns,
      totalTurns: single.totalTurns,
    }
  }
  const target = opts?.targetChars ?? TARGET_CHUNK_CHARS
  const maxChunks = Math.max(1, Math.min(opts?.maxChunks ?? MAX_CHUNKS, MAX_CHUNKS))
  const nChunks = Math.min(maxChunks, Math.max(2, Math.ceil(fullText.length / target)))
  const perChunk = Math.ceil(fullText.length / nChunks)
  const groups: string[][] = []
  let current: string[] = []
  let currentLen = 0
  for (let i = 0; i < blocks.length; i++) {
    const block = blocks[i]!
    const remainingBlocks = blocks.length - i
    const chunksLeft = nChunks - groups.length
    const cost = (current.length ? 2 : 0) + block.length
    const mustClose =
      current.length > 0 &&
      chunksLeft > 1 &&
      (currentLen + cost > perChunk || remainingBlocks < chunksLeft)
    if (mustClose) {
      groups.push(current)
      current = []
      currentLen = 0
    }
    current.push(block)
    currentLen += (current.length > 1 ? 2 : 0) + block.length
  }
  if (current.length) groups.push(current)
  const chunks = groups.map((group, i) => {
    const header =
      "[TRANSCRIPT CHUNK " +
      (i + 1) +
      "/" +
      groups.length +
      " — extract ONLY durable facts evidenced in THIS chunk; never invent outcomes from other parts of the session]"
    let body = group.join("\n\n")
    if (body.length > MAX_CHUNK_CHARS) body = body.slice(0, MAX_CHUNK_CHARS) + " …"
    return header + "\n\n" + body
  })
  return {
    chunks,
    totalChars: chunks.reduce((sum, c) => sum + c.length, 0),
    truncated: false,
    shownTurns: list.length,
    totalTurns: list.length,
  }
}

/* ------------------------------------------------------------------ */
/* Neighbour retrieval (vector-assisted)                               */
/* ------------------------------------------------------------------ */

function neighborQuery(track: SessionTrack): string {
  const parts: string[] = []
  if (track.title) parts.push(track.title)
  let userChars = 0
  for (const turn of track.turns ?? []) {
    if (String(turn.role) !== "user") continue
    const text = String(turn.text ?? "").trim()
    if (!text) continue
    parts.push(text.slice(0, 300))
    userChars += text.length
    if (userChars > 1800) break
  }
  return parts.join("\n").slice(0, 2000)
}

export async function findNeighbors(input: {
  entries: Entry[]
  query: string
  canonicalDir: string
  embed?: EmbedFn | null
  maxNeighbors?: number
  pathAliases?: PathAliases
  now?: number
}): Promise<Entry[]> {
  const { entries, query, canonicalDir, embed } = input
  const maxNeighbors = input.maxNeighbors ?? 15
  const visible = entries.filter(
    (entry) =>
      String(entry.status ?? "ACTIVE").toUpperCase() === "ACTIVE" &&
      entry.sensitivity !== "local-only" &&
      isProjectVisible(entry, canonicalDir, { pathAliases: input.pathAliases }),
  )
  if (!visible.length) return []
  if (embed && query.trim()) {
    try {
      const vectors = await embed([query, ...visible.map((e) => e.text)])
      const queryVec = vectors[0]
      if (queryVec && queryVec.length) {
        const scored = visible
          .map((entry, i) => ({ entry, score: cosineSimilarity(queryVec, vectors[i + 1] ?? []) }))
          .filter((x) => x.score > 0)
          .sort((a, b) => b.score - a.score || a.entry.id.localeCompare(b.entry.id))
        if (scored.length) return scored.slice(0, maxNeighbors).map((x) => x.entry)
      }
    } catch {
      /* fall through to recency ordering */
    }
  }
  return visible
    .slice()
    .sort((a, b) => (b.lastSeen ?? 0) - (a.lastSeen ?? 0))
    .slice(0, maxNeighbors)
}

/* ------------------------------------------------------------------ */
/* Extraction                                                          */
/* ------------------------------------------------------------------ */

const EXTRACTION_SYSTEM =
  "You maintain the long-term memory of a coding agent. Read ONE session excerpt and write the DURABLE facts that a future session needs. Reply with JSON only.\n\n" +
  "GROUNDING (mandatory — unsupported output is a defect):\n" +
  "- Every claim, number, path, command, error signature and root cause MUST be directly evidenced in the session excerpt you were given. Never guess or extrapolate.\n" +
  "- 推测的根因不可作为事实写入，除非转录中有明确证据；不要猜测原因、补全未说出的结果或把推测当成事实。\n" +
  "- Distinguish CONFIRMED decisions and verified findings from speculative plans/predictions: only record the former as facts; omit unverified guesses.\n" +
  "- Do NOT narrate test runs or verification steps ('实测通过', '我测试了', '验证了…', '已跑通', '249MiB released'); record only the resulting durable rule/state.\n" +
  "- Each memory must be ONE atomic rule/fact. Never merge two distinct rules into one statement; never include garbled, truncated or uncertain values (if a number/token is unclear, omit it).\n" +
  "- Do NOT record session-state snapshots: what app is installed/logged in, current tab/node/selection, one-off runtime failure messages from this run, or disk/account quota inventories — unless it is a reusable configuration/contract. Record the resulting durable rule, root cause or contract instead.\n" +
  "- Do NOT record plan/file inventories (line counts, section lists, file lists) or passing test runs; record only the durable decision, constraint or conclusion.\n" +
  "- Ignore asides about unrelated projects; keep only facts belonging to THIS session's project or genuine cross-project rules.\n" +
  "- Prefer explicit USER rules/preferences and verified root causes over raw measurement dumps: summarize a result table into its durable conclusion/contract, not a wall of numbers.\n\n" +
  "Extract (only what the excerpt explicitly shows):\n" +
  "(a) VERIFIED ROOT CAUSES: the exact error signature / log line / failing command AND why it happened. Keep commands, flags, ports, paths, model names and versions verbatim.\n" +
  "(b) EXPLICIT USER RULES, preferences and workflow constraints — including secondary decisions (commit splitting, push approval, banned tools, language/format rules).\n" +
  "(c) CONCRETE environment / hardware / infrastructure facts (GPU, VRAM, Docker, proxy, gateway, service ports, file locations).\n" +
  "(d) Architecture / algorithm / design decisions WITH the reason, especially when a plausible alternative failed.\n\n" +
  "FORBIDDEN — such output is a defect:\n" +
  "- progress or status narration: 进行中, 待办, 已完成, 已提交, 已修复, 已回退, 下一步, pending, in progress, next step\n" +
  "- git commit hashes, 'commit X pushed', or current git HEAD/working-tree state snapshots\n" +
  "- 'the user asked to investigate X' / one-off task goals\n" +
  "- one-off verification narration ('实测通过', '249MiB released')\n" +
  "- restating an existing entry (see the existing list); only use UPDATE when the new text genuinely replaces it\n" +
  "- multiple variants of the same rule: prefer coverage of DISTINCT durable rules over restating one rule\n" +
  "- anything not supported by the excerpt (never invent an outcome)\n\n" +
  "Write the RESULTING rule/state in the present tense, never a changelog of the work ('X was removed / added / fixed'). " +
  "Do NOT record file inventories, row/field counts, or 'artifact Y was produced' unless that path IS the contract the next session must use.\n" +
  "Each memory is ONE self-contained statement: a reader with no session context must understand it. Keep Chinese facts in Chinese; identifiers stay verbatim.\n" +
  'scope "project" (+ projectID of THIS project) for anything repo/environment specific — including a lesson that mentions a repository path or project-specific artifact even if phrased generally; scope "global" ONLY for rules/preferences/environment facts that apply to every project.\n' +
  'If nothing durable exists, return {"memories": []}.'

const CATEGORY_LIST = "user|project|workflow|preferences|decisions|environment|other"

/** Sequential excerpt with the same 14k-char budget as the judge/production prompt. */
function sessionExcerpt(turns: SessionTurn[]): string {
  return (turns ?? [])
    .filter((t) => t && typeof t.text === "string" && t.text.trim().length > 0)
    .map((t) => `${t.role}: ${String(t.text).slice(0, 2500)}`)
    .join("\n\n")
    .slice(0, 14000)
}

const CURATION_SYSTEM =
  "You curate the FINAL long-term memory operations extracted from ONE coding session. You receive the session excerpt and a pool of candidate memories. " +
  "Return the durable memories (up to 8; typically 6-8 whenever the candidates contain that many distinct durable facts). " +
  "You may merge true near-duplicates or lightly rewrite for clarity, but NEVER omit a distinct user rule/preference, verified root cause, concrete contract/constraint, " +
  "or key environment/infrastructure fact that is evidenced in the excerpt. Prefer original candidate wording and keep every number, path, command, flag, port and error signature verbatim; " +
  "never invent any fact, number or cause; keep Chinese in Chinese. " +
  "DROP only candidates that are unsupported by the excerpt, are session-state snapshots (installed app, logged-in account, current selection, one-off runtime failure), " +
  "are progress/verification/test narration, speculative, off-topic asides, or duplicates of another selected rule. " +
  "Each memory must be ONE atomic self-contained statement in present tense. " +
  'scope "project" for repo/environment-specific facts; "global" only for cross-project rules. ' +
  'Reply with JSON only: {"memories":[{"action":"ADD","text":"...","scope":"project","category":"workflow"}]}'

function existingBlock(neighbors: Entry[]): string {
  if (!neighbors.length) return "(none)"
  return neighbors
    .map(
      (entry) =>
        "[" +
        entry.id +
        "] (" +
        (entry.scope === "project" ? "project" : "global") +
        "/" +
        String(entry.category ?? "other") +
        ") " +
        String(entry.text ?? "").replace(/\s+/g, " ").slice(0, 220),
    )
    .join("\n")
}

/**
 * Parse a JSON-ish memory object. Reasoning models occasionally emit
 * single-quoted keys/values (`'scope':'global'`); repair those instead of
 * losing an entire chunk's extraction.
 */
function parseLooseJson(text: string): any | null {
  try {
    return JSON.parse(text)
  } catch {
    /* try repair */
  }
  const repaired = text
    .replace(/([{,]\s*)'((?:[^'\\]|\\.)*)'(\s*:)/g, (_m, p1, p2, p3) => p1 + '"' + String(p2).replace(/"/g, '\\"') + '"' + p3)
    .replace(/(:\s*)'((?:[^'\\]|\\.)*)'/g, (_m, p1, p2) => p1 + '"' + String(p2).replace(/"/g, '\\"') + '"')
  try {
    return JSON.parse(repaired)
  } catch {
    return null
  }
}

/**
 * Recover individual memory objects from a truncated/fenced/malformed
 * response. A long extraction can hit max_tokens mid-string or contain a
 * single-quoted field, which makes the outer `{"memories":[...]}` unparseable
 * while every completed object is still valid; losing them all would silently
 * drop real knowledge.
 */
function salvageMemoryObjects(raw: string): unknown[] {
  const out: unknown[] = []
  const text = String(raw ?? "")
  let index = 0
  while (index < text.length) {
    const start = text.indexOf("{", index)
    if (start < 0) break
    let depth = 0
    let quote = ""
    let esc = false
    let end = -1
    for (let i = start; i < text.length; i++) {
      const ch = text[i]!
      if (quote) {
        if (esc) esc = false
        else if (ch === "\\") esc = true
        else if (ch === quote) quote = ""
        continue
      }
      if (ch === '"' || ch === "'") quote = ch
      else if (ch === "{") depth++
      else if (ch === "}") {
        depth--
        if (depth === 0) {
          end = i
          break
        }
      }
    }
    if (end < 0) break
    const parsed = parseLooseJson(text.slice(start, end + 1))
    let parsedAny = false
    if (parsed && typeof parsed === "object") {
      if (Array.isArray((parsed as any).memories)) {
        parsedAny = true
        for (const item of (parsed as any).memories) {
          if (item && typeof item.text === "string") out.push(item)
        }
      } else if (typeof (parsed as any).text === "string") {
        parsedAny = true
        out.push(parsed)
      }
    }
    // If the outer object itself was unparseable, advance past `{` only so
    // nested memory objects are still salvaged one by one.
    index = parsedAny ? end + 1 : start + 1
  }
  return out
}

function parseMemories(raw: string): unknown[] {
  const parsed = extractJson(raw) as any
  if (!parsed) return salvageMemoryObjects(raw)
  if (Array.isArray(parsed)) return parsed
  for (const key of ["memories", "new", "entries", "add", "items"]) {
    if (Array.isArray(parsed[key])) return parsed[key]
  }
  const salvaged = salvageMemoryObjects(raw)
  return salvaged
}

/* ------------------------------------------------------------------ */
/* Post-extraction guards                                              */
/* ------------------------------------------------------------------ */

const JOURNAL_RE = /(进行中|尚未|下一步|目前正在|正在处理|待办|in progress|pending|next step|todo)/i
const VERIFICATION_RE = /(验证通过|已修复|已提交|已回退|测试通过|复测|回归通过)/
const COMMIT_WORD_RE = /(commit|提交|merge|HEAD|sha|rev|回滚|revert)/i
const HEX_RE = /\b[0-9a-f]{7,40}\b/g

/** Deterministic pollution: a status journal that must never reach the store. */
export function looksLikePollution(text: string, category?: string): boolean {
  const value = String(text ?? "").trim()
  if (!value) return true
  if (String(category ?? "").toLowerCase() === "status") return true
  const hexes = (value.match(HEX_RE) ?? []).filter((h) => /[0-9]/.test(h) && /[a-f]/.test(h))
  if (hexes.length > 0 && COMMIT_WORD_RE.test(value) && value.length < 400) return true
  if (JOURNAL_RE.test(value) && value.length < 120) return true
  if (VERIFICATION_RE.test(value) && value.length < 60 && !/[0-9]/.test(value)) return true
  if (/^(?:已|刚|刚才|现在)?(?:完成|提交|推送|修复|回退|更新)[了。！!]?$/.test(value)) return true
  return false
}

function normalizeForCompare(text: string): string {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[\s\u3000]+/g, "")
    .replace(/[.,!?;:'"()[\]{}<>/\\|@#$%^&*_+=~`，。！？；：、“”‘’（）【】《》…—\-]/g, "")
}

export function tokenOverlapRatio(a: string, b: string): number {
  const ta = new Set(tokenize(a))
  const tb = new Set(tokenize(b))
  if (!ta.size || !tb.size) return 0
  let inter = 0
  for (const token of ta) if (tb.has(token)) inter++
  return inter / Math.min(ta.size, tb.size)
}

const CONCRETE_ANCHOR_RE =
  /`[^`]{2,80}`|https?:\/\/[^\s`"'）)]+|[\w.+-]+@[\w.-]+\.\w+|\b[A-Za-z0-9_-]+\.(?:com|org|net|io|cn|je|kg|dev|ai|app|edu|gov)\b|--[A-Za-z0-9_-]+|\/[A-Za-z0-9._~/-]{2,}|[A-Za-z]:\\[^\s]+|\b[A-Za-z_][A-Za-z0-9_]*\.(?:py|gd|ts|tsx|js|jsx|json|md|sh|ya?ml|toml|conf|ini|tex|pdf|log|txt|db|sqlite|html?|css|gguf|parquet|desktop)\b|\b[A-Za-z_][A-Za-z0-9_]*\(\)|\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b|\b[A-Za-z0-9_.-]*\d[A-Za-z0-9_.:-]*\b/g

function concreteAnchorSet(text: string): Set<string> {
  const out = new Set<string>()
  for (const match of String(text ?? "").matchAll(CONCRETE_ANCHOR_RE)) {
    const token = match[0].replace(/[.,;:!?，。；：！？]+$/, "").toLowerCase()
    if (token.length >= 1) out.add(token)
  }
  return out
}

export function concreteAnchorCount(text: string): number {
  return concreteAnchorSet(text).size
}

/**
 * Two texts can be near-duplicates only when their concrete anchors do not
 * conflict: equal, or one anchor set is a subset of the other (same fact with
 * an extra concrete detail). Distinct numbers/paths/commands are distinct facts
 * even when the surrounding sentence template is identical.
 */
export function anchorsCompatible(a: string, b: string): boolean {
  const sa = concreteAnchorSet(a)
  const sb = concreteAnchorSet(b)
  if (sa.size === 0 || sb.size === 0) return true
  const aSubsetB = [...sa].every((x) => sb.has(x))
  const bSubsetA = [...sb].every((x) => sa.has(x))
  return aSubsetB || bSubsetA
}

/** Near-duplicate variants: keep the text carrying more concrete anchors (then longer). */
function richerText(candidate: string, current: string): boolean {
  const ca = concreteAnchorCount(candidate)
  const cc = concreteAnchorCount(current)
  if (ca !== cc) return ca > cc
  return candidate.length > current.length
}

/** Same-batch dedup: near-duplicates collapse onto the richer statement. */
export function dedupeOperations(ops: ExtractedMemory[]): ExtractedMemory[] {
  const out: ExtractedMemory[] = []
  const adds: Array<{ op: ExtractedMemory; outIndex: number }> = []
  for (const op of ops) {
    if (!op.text.trim()) continue
    const isAdd = op.action === "ADD"
    let dupIndex = -1
    for (let i = 0; i < adds.length; i++) {
      const existing = adds[i]!.op
      const a = normalizeForCompare(existing.text)
      const b = normalizeForCompare(op.text)
      if (!a || !b) continue
      if (a === b) {
        dupIndex = i
        break
      }
      if (!anchorsCompatible(existing.text, op.text)) continue
      if (a.includes(b) || b.includes(a)) {
        dupIndex = i
        break
      }
      if (tokenOverlapRatio(existing.text, op.text) >= 0.75) {
        dupIndex = i
        break
      }
    }
    if (dupIndex >= 0) {
      const existing = adds[dupIndex]!
      if (isAdd && richerText(op.text, existing.op.text)) {
        out[existing.outIndex] = op
        adds[dupIndex] = { op, outIndex: existing.outIndex }
      }
      continue
    }
    if (isAdd) adds.push({ op, outIndex: out.length })
    out.push(op)
  }
  return out
}

const RULE_CUE_RE = /(用户|明确|要求|禁止|不得|必须|务必|不要|不能|不重|不重新|只允许|只应|仅允许|只跑|只执行|只保留|只需|改用|改为|避免|一律|须|never|must|always|prefer|preference|规则|规范)/i
const CAUSE_CUE_RE = /(根因|原因|错误签名|报错|错误|失败|异常|不生效|无效|root cause|error|failed|exception|not found|无法)/i
const SPECULATION_RE = /(推测|猜测|大概|也许|似乎|可能(?:会|是|由)|probably|maybe|might|未经证实|未验证|不排除)/i
const STATE_SNAPSHOT_RE =
  /(?:会话运行在|桌面可见图标|其中已安装|使用\s*Google\s*账号|通过\s*Google\s*Play\s*Games\s*登录|当前停在|当前选中|原出口为|当前出口|启动后弹出|点击\s*Update\s*Now|当前仅|本次(?:运行|会话)|已登录|正在运行|HEAD\s*(?:为|是|[:：])|工作区已|未提交的修改)/i
const ACCOUNT_SNAPSHOT_RE =
  /(?:账户.*(?:已有|额度|余额|到期)|到期\s*\d{4}[\/-]\d{1,2}|名额均为|免费\/付费\/套餐名额|可用\s*\d+\s*GB|盘位[:：])/i
const INVENTORY_RE = /(?:（\s*\d+\s*行\s*）|\d+\s*行\s*）|§\d|总计划|目录结构|文件清单|共\s*\d+\s*行)/i
const TEST_NARRATION_RE = /(?:实测通过|已跑通|验证通过|测试通过|已确认并|退出码\s*0|全部通过)/i
const QUALITY_FLOOR = 1.5

/** Deterministic quality score: concrete anchors + rules/root causes minus junk cues. */
export function operationQualityScore(op: ExtractedMemory, chunkCount = 1): number {
  const text = String(op.text ?? "")
  let score = Math.min(concreteAnchorCount(text), 6) * 0.8
  if (CAUSE_CUE_RE.test(text)) score += 1.8
  if (RULE_CUE_RE.test(text)) score += 5.5
  const category = String(op.category ?? "other").toLowerCase()
  if (category === "preferences" || category === "user") score += 2.0
  else if (category === "decisions" || category === "workflow") score += 0.4
  score += (Math.min(text.length, 360) / 360) * 1.2
  if (SPECULATION_RE.test(text)) score -= 1.6
  if (STATE_SNAPSHOT_RE.test(text)) score -= 3.2
  if (ACCOUNT_SNAPSHOT_RE.test(text)) score -= 6.5
  if (INVENTORY_RE.test(text)) score -= 2.2
  if (TEST_NARRATION_RE.test(text)) score -= 1.6
  if (text.length > 480) score -= 0.8
  if (op.action === "NOOP") score -= 5
  if (op.action === "DELETE") score -= 1
  if (chunkCount > 1 && typeof op.chunk === "number") {
    // Mild earlier-chunk prior: the opening of a session carries the problem
    // statement/constraints more often than late execution detail.
    score += 0.4 * (1 - op.chunk / (chunkCount - 1))
  }
  return score
}

/**
 * Prefer operations with strong concrete anchors (commands/paths/error
 * signatures/numbers/user rules), then greedily de-prioritise restatements of
 * an already selected rule so the final budget covers DISTINCT rules. Low
 * quality ops (state snapshots, speculation, inventories) are dropped even
 * when the model returned fewer than maxOps.
 */
export function rankOperations(ops: ExtractedMemory[], maxOps: number, chunkCount = 1): ExtractedMemory[] {
  const scored = ops.map((op, index) => ({ op, index, score: operationQualityScore(op, chunkCount) }))
  const remaining = scored.slice().sort((a, b) => b.score - a.score || a.index - b.index)
  // Multi-chunk sessions: keep the majority of the budget for the opening
  // chunk (problem statement, user rules) and cap later-chunk ops so late
  // execution detail cannot crowd out the durable constraints.
  const laterCap = chunkCount > 1 ? Math.max(2, maxOps - Math.ceil(maxOps * 0.6)) : maxOps
  let laterSelected = 0
  const selected: typeof scored = []
  while (selected.length < maxOps && remaining.length > 0) {
    let bestAt = -1
    let bestValue = -Infinity
    for (let i = 0; i < remaining.length; i++) {
      const candidate = remaining[i]!
      if (chunkCount > 1 && (candidate.op.chunk ?? 0) > 0 && laterSelected >= laterCap) continue
      let overlap = 0
      for (const chosen of selected) {
        const ratio = tokenOverlapRatio(chosen.op.text, candidate.op.text)
        if (ratio > overlap && anchorsCompatible(chosen.op.text, candidate.op.text)) overlap = ratio
      }
      const penalty = overlap >= 0.45 ? overlap * 4 : overlap >= 0.25 ? overlap : 0
      const value = candidate.score - penalty
      if (value > bestValue) {
        bestValue = value
        bestAt = i
      }
    }
    if (bestAt < 0) break
    const picked = remaining.splice(bestAt, 1)[0]!
    if ((picked.op.chunk ?? 0) > 0) laterSelected++
    selected.push(picked)
  }
  // If the opening chunk did not yield enough ops, fill the remaining slots
  // from the deferred later-chunk ops.
  while (selected.length < maxOps && remaining.length > 0) {
    let bestAt = 0
    let bestValue = -Infinity
    for (let i = 0; i < remaining.length; i++) {
      const candidate = remaining[i]!
      let overlap = 0
      for (const chosen of selected) {
        const ratio = tokenOverlapRatio(chosen.op.text, candidate.op.text)
        if (ratio > overlap && anchorsCompatible(chosen.op.text, candidate.op.text)) overlap = ratio
      }
      const penalty = overlap >= 0.45 ? overlap * 4 : overlap >= 0.25 ? overlap : 0
      const value = candidate.score - penalty
      if (value > bestValue) {
        bestValue = value
        bestAt = i
      }
    }
    selected.push(remaining.splice(bestAt, 1)[0]!)
  }
  return selected
    .filter((item) => item.score >= QUALITY_FLOOR)
    .sort((a, b) => a.index - b.index)
    .map((item) => item.op)
}

/**
 * Deterministic scope stamping: a global op whose text names a repository path,
 * deictic project reference or single-project artifact is repo-specific and
 * must be stored as project knowledge for THIS session's project.
 */
function stampScope(
  scopeRaw: "global" | "project",
  text: string,
  category: string,
  canonicalDir: string,
  directory: string,
  pathAliases?: PathAliases,
): { scope: "global" | "project"; projectID: string | null } | null {
  let scope = scopeRaw
  let projectID: string | null = scope === "project" ? canonicalDir || directory || null : null
  if (scope === "global") {
    const leak = detectScopeLeak({ scope: "global", text, category }, { pathAliases })
    if (leak.leak) {
      const target = canonicalDir || directory || leak.suggestedProjectID || ""
      if (target) {
        scope = "project"
        projectID = target
      }
    }
  }
  if (scope === "project" && !projectID) return null
  return { scope, projectID }
}

/* ------------------------------------------------------------------ */
/* Public entry                                                        */
/* ------------------------------------------------------------------ */

export async function extractMemories(input: {
  track: SessionTrack
  entries: Entry[]
  directory?: string | null
  callLLM: RecallLLM
  embed?: EmbedFn | null
  pathAliases?: PathAliases
  now?: number
  opts?: WriteOptions
  /** Pre-computed neighbours (dream batches them once). */
  neighbors?: Entry[]
}): Promise<ExtractResult> {
  const opts = input.opts ?? {}
  const now = opts.now ?? Date.now()
  const directory = input.directory ?? input.track.canonical_directory ?? input.track.directory ?? ""
  const canonicalDir = canonicalizeDir(directory, { pathAliases: input.pathAliases })
  const neighbors =
    input.neighbors ??
    (await findNeighbors({
      entries: input.entries,
      query: neighborQuery(input.track),
      canonicalDir,
      embed: input.embed ?? null,
      maxNeighbors: opts.maxNeighbors ?? 15,
      pathAliases: input.pathAliases,
      now,
    }))

  const split = splitTranscriptChunks(input.track.turns ?? [], {
    maxChars: opts.transcriptChars ?? 14000,
    targetChars: TARGET_CHUNK_CHARS,
    maxChunks: MAX_CHUNKS,
  })
  const chunks = split.chunks
  const maxOps = opts.maxOutputOps ?? 8
  const perChunkMax = Math.max(1, Math.min(maxOps, 8))

  const baseLines = [
    "SESSION TITLE: " + String(input.track.title ?? "(untitled)"),
    "PROJECT DIRECTORY (canonical): " + (canonicalDir || "(unknown)"),
    "user turns: " + (input.track.turns ?? []).filter((t) => String(t.role) === "user").length +
      " / total turns: " + (input.track.turns ?? []).length,
  ]
  const promptForChunk = (chunkText: string, index: number) =>
    [
      ...baseLines,
      "",
      "SESSION EXCERPT" + (chunks.length > 1 ? ` (chunk ${index + 1} of ${chunks.length})` : "") + ":",
      '"""',
      chunkText,
      '"""',
      "",
      "EXISTING MEMORY (do not duplicate):",
      existingBlock(neighbors),
      "",
      "Return JSON only. Schema:",
      '{"memories":[{"action":"ADD","text":"...","scope":"project","category":"workflow"}]}',
      "action: ADD | UPDATE (only with target_id of an existing entry it replaces) | NOOP.",
      "category: " + CATEGORY_LIST + " (never status).",
      'scope project entries MUST repeat projectID "' + canonicalDir + '".',
      `List every distinct durable rule/fact evidenced in this excerpt (up to ${perChunkMax}); never repeat variants of one rule.`,
      "Every claim must be directly evidenced in THIS excerpt; never guess root causes or turn speculative plans into decisions.",
    ].join("\n")

  const prompts = chunks.map((chunkText, i) => promptForChunk(chunkText, i))
  const settled = await Promise.allSettled(
    prompts.map((prompt) =>
      input.callLLM({
        messages: [
          { role: "system", content: EXTRACTION_SYSTEM },
          { role: "user", content: prompt },
        ],
        max_tokens: 8192,
        temperature: 0,
        json: true,
        // Hash the prompt itself: a wording change must invalidate the cache, or a
        // prompt improvement silently reuses yesterday's extraction. Identical
        // chunk content -> identical cache key across runs.
        cacheKey:
          "write:v3:" + crypto.createHash("sha256").update(EXTRACTION_SYSTEM + "\u0000" + prompt).digest("hex").slice(0, 24),
      }),
    ),
  )
  const contents: string[] = []
  let firstError: unknown = null
  for (const outcome of settled) {
    if (outcome.status === "fulfilled") contents.push(String(outcome.value?.content ?? ""))
    else if (!firstError) firstError = outcome.reason
  }
  if (contents.length === 0 && firstError) throw firstError

  const neighborIds = new Set(neighbors.map((entry) => entry.id))
  let droppedPollution = 0
  const ops: ExtractedMemory[] = []

  for (let chunkIndex = 0; chunkIndex < contents.length; chunkIndex++) {
    const content = contents[chunkIndex]!
    const rawItems = parseMemories(content)
    for (let i = 0; i < rawItems.length; i++) {
      const item = rawItems[i] as Record<string, unknown>
      if (!item || typeof item.text !== "string") continue
      const text = redactMemorySecrets(String(item.text).replace(/\s+/g, " ").trim())
      if (!text || text.length < 8) continue
      const actionRaw = String(item.action ?? "ADD").toUpperCase()
      const categoryRaw = String(item.category ?? "other").toLowerCase()
      if (looksLikePollution(text, categoryRaw)) {
        droppedPollution++
        continue
      }
      const scopeRaw: "global" | "project" = item.scope === "project" ? "project" : "global"
      const targetId = typeof item.target_id === "string" ? item.target_id : undefined
      let action: ExtractedMemory["action"] =
        actionRaw === "UPDATE" || actionRaw === "DELETE" || actionRaw === "NOOP" ? (actionRaw as ExtractedMemory["action"]) : "ADD"
      if (action === "UPDATE" || action === "DELETE") {
        if (!targetId || !neighborIds.has(targetId)) {
          // A target we cannot see is a hallucinated id: keep the knowledge as ADD.
          action = "ADD"
        }
      }
      if (action === "NOOP") {
        ops.push({ text, action: "NOOP", category: categoryRaw, chunk: chunkIndex })
        continue
      }
      const category = categoryRaw === "status" ? "other" : categoryRaw
      const stamped = stampScope(scopeRaw, text, category, canonicalDir, directory, input.pathAliases)
      if (!stamped) continue
      ops.push({
        text,
        action,
        scope: stamped.scope,
        projectID: stamped.projectID,
        category,
        ...(action === "UPDATE" || action === "DELETE" ? { target_id: targetId } : {}),
        chunk: chunkIndex,
      })
    }
  }

  // Store dedup: exact / near-exact restatements become NOOP (never a new copy).
  const filtered: ExtractedMemory[] = []
  let droppedStoreDup = 0
  for (const op of ops) {
    if (op.action !== "ADD") {
      filtered.push(op)
      continue
    }
    const duplicate = neighbors.find((entry) => {
      const a = normalizeForCompare(entry.text)
      const b = normalizeForCompare(op.text)
      if (a === b) return true
      if (!anchorsCompatible(entry.text, op.text)) return false
      if (a && b && (a.includes(b) || b.includes(a))) return true
      return tokenOverlapRatio(entry.text, op.text) >= 0.8
    })
    if (duplicate) {
      droppedStoreDup++
      continue
    }
    filtered.push(op)
  }

  const deduped = dedupeOperations(filtered)
  const selfDropped = filtered.length - deduped.length
  let totalLlmCalls = contents.length
  let finalPool = deduped
  if (deduped.length > 0) {
    const candidates = deduped
      .slice()
      .sort(
        (a, b) =>
          operationQualityScore(b, chunks.length) - operationQualityScore(a, chunks.length) || a.text.length - b.text.length,
      )
      .slice(0, 20)
    const candidateLines = candidates
      .map((op, i) => `[${i + 1}] scope=${op.scope ?? "global"} category=${op.category ?? "other"}\n${op.text}`)
      .join("\n\n")
    const curatePrompt = [
      "SESSION TITLE: " + String(input.track.title ?? "(untitled)"),
      "PROJECT DIRECTORY (canonical): " + (canonicalDir || "(unknown)"),
      "",
      "SESSION EXCERPT (authoritative for grounding):",
      '"""',
      sessionExcerpt(input.track.turns ?? []),
      '"""',
      "",
      "CANDIDATE MEMORIES (" + candidates.length + "):",
      candidateLines,
      "",
      `Return JSON only with 6-${maxOps} final memories when available (never drop a distinct durable fact just for brevity):`,
      '{"memories":[{"action":"ADD","text":"...","scope":"project","category":"workflow"}]}',
      "Use ONLY facts from the candidates that are evidenced in the excerpt; drop noise/duplicates; keep exact identifiers.",
    ].join("\n")
    try {
      const res = await input.callLLM({
        messages: [
          { role: "system", content: CURATION_SYSTEM },
          { role: "user", content: curatePrompt },
        ],
        max_tokens: 4096,
        temperature: 0,
        json: true,
        cacheKey:
          "write:curate:v1:" +
          crypto.createHash("sha256").update(CURATION_SYSTEM + "\u0000" + curatePrompt).digest("hex").slice(0, 24),
      })
      totalLlmCalls++
      const rawCurated = parseMemories(res.content ?? "")
      const strongAnchor = (token: string) => token.length >= 3 || /[a-z]/i.test(token)
      const poolAnchors = new Set<string>()
      for (const op of candidates) {
        for (const anchor of concreteAnchorSet(op.text)) if (strongAnchor(anchor)) poolAnchors.add(anchor)
      }
      const curated: ExtractedMemory[] = []
      for (const rawItem of rawCurated) {
        const item = rawItem as Record<string, unknown>
        if (!item || typeof item.text !== "string") continue
        const text = redactMemorySecrets(String(item.text).replace(/\s+/g, " ").trim())
        if (!text || text.length < 8) continue
        const categoryRaw = String(item.category ?? "other").toLowerCase()
        if (looksLikePollution(text, categoryRaw)) continue
        const novelAnchor = Array.from(concreteAnchorSet(text)).some((a) => strongAnchor(a) && !poolAnchors.has(a))
        if (novelAnchor) continue
        const scopeRaw: "global" | "project" = item.scope === "project" ? "project" : "global"
        const category = categoryRaw === "status" ? "other" : categoryRaw
        const stamped = stampScope(scopeRaw, text, category, canonicalDir, directory, input.pathAliases)
        if (!stamped) continue
        curated.push({ text, action: "ADD", scope: stamped.scope, projectID: stamped.projectID, category })
      }
      if (curated.length > 0) {
        // Keep the curator's cleaned/merged statements, then fill unused slots
        // from the top-ranked candidate pool so distinct durable facts are not
        // lost to over-eager brevity.
        const combined = dedupeOperations(curated)
        const rankedPool = rankOperations(deduped, maxOps, chunks.length)
        for (const candidate of rankedPool) {
          if (combined.length >= maxOps) break
          const duplicate = combined.some((op) => {
            const a = normalizeForCompare(op.text)
            const b = normalizeForCompare(candidate.text)
            if (a && b && (a === b || a.includes(b) || b.includes(a))) return true
            return anchorsCompatible(op.text, candidate.text) && tokenOverlapRatio(op.text, candidate.text) >= 0.6
          })
          if (!duplicate) combined.push(candidate)
        }
        finalPool = combined
      }
    } catch (err) {
      input.opts?.log?.("write curation failed; falling back to ranked candidates", { error: String(err) })
    }
  }
  const finalDeduped = dedupeOperations(finalPool)
  const limited = rankOperations(finalDeduped, maxOps, chunks.length).map(({ chunk: _chunk, ...rest }) => rest)

  return {
    operations: limited,
    llm_calls: totalLlmCalls,
    raw: contents.join("\n").slice(0, 4000),
    meta: {
      directory,
      canonical_dir: canonicalDir,
      transcript_chars: chunks.reduce((sum, chunk) => sum + chunk.length, 0),
      transcript_turns: split.shownTurns,
      transcript_truncated: split.truncated,
      neighbors: neighbors.length,
      dropped_pollution: droppedPollution,
      dropped_duplicates: droppedStoreDup,
      dropped_self_duplicates: selfDropped,
      max_output_ops: maxOps,
      chunks: chunks.length,
    },
  }
}
