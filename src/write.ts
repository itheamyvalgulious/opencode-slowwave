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
import { canonicalizeDir, isProjectVisible, type PathAliases } from "./scope.ts"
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
  "Extract (only what the excerpt explicitly shows):\n" +
  "(a) VERIFIED ROOT CAUSES: the exact error signature / log line / failing command AND why it happened. Keep commands, flags, ports, paths, model names and versions verbatim.\n" +
  "(b) EXPLICIT USER RULES, preferences and workflow constraints — including secondary decisions (commit splitting, push approval, banned tools, language/format rules).\n" +
  "(c) CONCRETE environment / hardware / infrastructure facts (GPU, VRAM, Docker, proxy, gateway, service ports, file locations).\n" +
  "(d) Architecture / algorithm / design decisions WITH the reason, especially when a plausible alternative failed.\n\n" +
  "FORBIDDEN — such output is a defect:\n" +
  "- progress or status narration: 进行中, 待办, 已完成, 已提交, 已修复, 已回退, 下一步, pending, in progress, next step\n" +
  "- git commit hashes or 'commit X pushed'\n" +
  "- 'the user asked to investigate X' / one-off task goals\n" +
  "- one-off verification narration ('实测通过', '249MiB released')\n" +
  "- restating an existing entry (see the existing list); only use UPDATE when the new text genuinely replaces it\n" +
  "- anything not supported by the excerpt (never invent an outcome)\n\n" +
  "Write the RESULTING rule/state in the present tense, never a changelog of the work ('X was removed / added / fixed'). " +
  "Do NOT record file inventories, row/field counts, or 'artifact Y was produced' unless that path IS the contract the next session must use.\n" +
  "Each memory is ONE self-contained statement: a reader with no session context must understand it. Keep Chinese facts in Chinese; identifiers stay verbatim.\n" +
  'scope "project" (+ projectID of THIS project) for anything repo/environment specific; scope "global" ONLY for rules/preferences/environment facts that apply to every project.\n' +
  'If nothing durable exists, return {"memories": []}.'

const CATEGORY_LIST = "user|project|workflow|preferences|decisions|environment|other"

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
 * Recover individual memory objects from a truncated/fenced response.
 * A long extraction can hit max_tokens mid-string, which makes the outer
 * `{"memories":[...]}` unparseable while every completed object is still
 * perfectly valid; losing them all would silently drop real knowledge.
 */
function salvageMemoryObjects(raw: string): unknown[] {
  const out: unknown[] = []
  const text = String(raw ?? "")
  let index = 0
  while (index < text.length) {
    const start = text.indexOf("{", index)
    if (start < 0) break
    let depth = 0
    let inStr = false
    let esc = false
    let end = -1
    for (let i = start; i < text.length; i++) {
      const ch = text[i]!
      if (inStr) {
        if (esc) esc = false
        else if (ch === "\\") esc = true
        else if (ch === '"') inStr = false
        continue
      }
      if (ch === '"') inStr = true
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
    try {
      const obj = JSON.parse(text.slice(start, end + 1)) as Record<string, unknown>
      if (obj && typeof obj.text === "string") out.push(obj)
    } catch {
      /* not a memory object */
    }
    index = end + 1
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

/** Same-batch dedup: later operations that merely restate an earlier ADD are dropped. */
export function dedupeOperations(ops: ExtractedMemory[]): ExtractedMemory[] {
  const out: ExtractedMemory[] = []
  const adds: ExtractedMemory[] = []
  for (const op of ops) {
    if (!op.text.trim()) continue
    const isAdd = op.action === "ADD"
    const duplicate = adds.some((existing) => {
      const a = normalizeForCompare(existing.text)
      const b = normalizeForCompare(op.text)
      if (!a || !b) return false
      if (a === b || a.includes(b) || b.includes(a)) return true
      return tokenOverlapRatio(existing.text, op.text) >= 0.75
    })
    if (duplicate) continue
    if (isAdd) adds.push(op)
    out.push(op)
  }
  return out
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
  const transcript = renderTranscript(input.track.turns ?? [], { maxChars: opts.transcriptChars ?? 14000 })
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

  const prompt = [
    "SESSION TITLE: " + String(input.track.title ?? "(untitled)"),
    "PROJECT DIRECTORY (canonical): " + (canonicalDir || "(unknown)"),
    "user turns: " + (input.track.turns ?? []).filter((t) => String(t.role) === "user").length +
      " / total turns: " + (input.track.turns ?? []).length,
    "",
    "SESSION EXCERPT:",
    '"""',
    transcript.text,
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
  ].join("\n")

  const res = await input.callLLM({
    messages: [
      { role: "system", content: EXTRACTION_SYSTEM },
      { role: "user", content: prompt },
    ],
    max_tokens: 8192,
    temperature: 0,
    json: true,
    // Hash the prompt itself: a wording change must invalidate the cache, or a
    // prompt improvement silently reuses yesterday's extraction.
    cacheKey:
      "write:v3:" + crypto.createHash("sha256").update(EXTRACTION_SYSTEM + "\u0000" + prompt).digest("hex").slice(0, 24),
  })

  const rawItems = parseMemories(res.content ?? "")
  const neighborIds = new Set(neighbors.map((entry) => entry.id))
  let droppedPollution = 0
  let droppedDuplicates = 0
  const ops: ExtractedMemory[] = []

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
    const scope: "global" | "project" = item.scope === "project" ? "project" : "global"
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
      ops.push({ text, action: "NOOP", category: categoryRaw })
      continue
    }
    const category = categoryRaw === "status" ? "other" : categoryRaw
    const projectID = scope === "project" ? canonicalDir || directory || null : null
    if (scope === "project" && !projectID) continue
    ops.push({
      text,
      action,
      scope,
      projectID,
      category,
      ...(action === "UPDATE" || action === "DELETE" ? { target_id: targetId } : {}),
    })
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
      if (a && b && (a === b || a.includes(b) || b.includes(a))) return true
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
  const maxOps = opts.maxOutputOps ?? 6
  const limited = deduped.slice(0, maxOps)


  return {
    operations: limited,
    llm_calls: 1,
    raw: String(res.content ?? "").slice(0, 4000),
    meta: {
      directory,
      canonical_dir: canonicalDir,
      transcript_chars: transcript.chars,
      transcript_turns: transcript.shownTurns,
      transcript_truncated: transcript.truncated,
      neighbors: neighbors.length,
      dropped_pollution: droppedPollution,
      dropped_duplicates: droppedStoreDup,
      dropped_self_duplicates: selfDropped,
      max_output_ops: maxOps,
    },
  }
}
