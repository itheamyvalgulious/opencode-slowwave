// ---------------------------------------------------------------------------
// v3 — Lexical index: CJK bigrams + technical symbols, FTS5/BM25.
//
// Why bigrams: MiMo-Code indexed single CJK characters, so a query containing
// 「和」 matched half the store. v3 indexes overlapping 2-grams only, which
// keeps Chinese matching useful (「端口」→ 端口) without the false positives.
//
// Latin/technical identifiers are indexed verbatim AND split on `_ - . /`, so
// TIME_WAIT, afterprint, hevc_nvenc, 7892, agym, GRPO, paths and flags all hit.
//
// Two engines share one interface:
//   * SqliteFtsIndex — bun:sqlite FTS5 (bm25), used automatically in Bun.
//   * Bm25Index      — pure-JS BM25, used when FTS5 is unavailable.
// Both return normalized 0..1 scores (0 = no lexical evidence), because the
// hybrid retriever fuses them with dense cosine.
// ---------------------------------------------------------------------------

import { createRequire } from "node:module"

const CJK_RUN_RE = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+/g
const LATIN_RUN_RE = /[A-Za-z][A-Za-z0-9_.+\-/]*|[0-9][A-Za-z0-9_.+\-/]*/g

/**
 * Boilerplate that carries no retrieval signal: English function words, the
 * mesh/subagent envelope vocabulary, and the Chinese chat fillers that made
 * every query look similar.
 */
export const STOPWORDS: ReadonlySet<string> = new Set<string>([
  // English function words
  "the", "and", "for", "with", "that", "this", "from", "into", "your", "you", "our", "are", "was", "were",
  "have", "has", "had", "not", "but", "all", "any", "can", "will", "would", "should", "could", "there",
  "their", "them", "they", "what", "when", "where", "which", "who", "why", "how", "its", "it", "is", "be",
  "been", "being", "do", "does", "did", "done", "than", "then", "now", "also", "just", "only", "very",
  "more", "most", "some", "such", "own", "same", "too", "use", "used", "using", "get", "got", "make",
  "made", "may", "might", "must", "shall", "about", "after", "before", "again", "further", "once", "here",
  "out", "off", "over", "under", "up", "down", "on", "in", "at", "by", "to", "of", "or", "as", "if",
  // subagent / mesh envelope boilerplate
  "mesh", "message", "group", "body", "from", "to", "subagent", "subagents", "agent", "agents", "session",
  "sessions", "task", "tasks", "report", "reports", "format", "escalation", "scope", "boundaries", "goal",
  "step", "steps", "tool", "tools", "toolcall", "prompt", "prompts", "system", "assistant", "role", "turn",
  "turns", "completed", "complete", "running", "status", "result", "results", "output", "outputs", "text",
  "content", "file", "files", "line", "lines", "code", "example", "reply", "please", "thanks", "hello",
  "world", "test", "tests", "testing", "work", "working", "new", "next", "last", "first", "second",
  // machine / path vocabulary that exists in every memory
  "dat", "projects", "home", "ithea", "desktop", "root", "usr", "local", "share", "config", "tmp",
  "http", "https", "com", "org", "www", "json", "yaml", "true", "false", "null", "none", "undefined",
  // Chinese fillers / meta vocabulary
  "这个", "那个", "我们", "你们", "他们", "什么", "怎么", "可以", "的话", "就是", "不是", "没有", "已经",
  "现在", "然后", "但是", "因为", "所以", "如果", "需要", "进行", "一个", "一下", "一些", "这样", "那样",
  "还是", "或者", "而且", "并且", "以及", "对于", "关于", "通过", "根据", "由于", "为了", "之后", "之前",
  "请你", "帮我", "请帮", "麻烦", "谢谢", "好的", "收到", "继续", "执行", "研究", "说明", "汇报", "实际",
  "测试", "尝试", "看看", "看一下", "我觉得", "感觉", "应该", "可能", "其实", "只是", "东西", "时候",
  "问题", "情况", "地方", "部分", "内容", "方式", "方法", "要求", "用户", "这里", "那里", "其中",
])

const SEPARATOR_RE = /[_.+\-/]/

/** Overlapping CJK 2-grams. Single-character runs are intentionally dropped. */
export function cjkBigrams(text: string): string[] {
  const out: string[] = []
  for (const run of String(text ?? "").match(CJK_RUN_RE) ?? []) {
    if (run.length < 2) continue
    for (let i = 0; i + 1 < run.length; i++) out.push(run.slice(i, i + 2))
  }
  return out
}

function pushLatin(out: string[], raw: string, stopwords: ReadonlySet<string>): void {
  const token = raw.toLowerCase().replace(/^[._+\-/]+|[._+\-/]+$/g, "")
  if (token.length < 2) return
  if (!stopwords.has(token)) out.push(token)
  if (SEPARATOR_RE.test(token) && token.length >= 4) {
    for (const part of token.split(/[_.+\-/]+/)) {
      if (part.length >= 2 && !stopwords.has(part)) out.push(part)
    }
  }
}

/** Latin/technical terms only. */
export function latinTerms(text: string, stopwords: ReadonlySet<string> = STOPWORDS): string[] {
  const out: string[] = []
  for (const match of String(text ?? "").match(LATIN_RUN_RE) ?? []) pushLatin(out, match, stopwords)
  return out
}

/** Full index token stream: CJK bigrams + latin terms, stopword filtered. */
export function tokenize(text: string, stopwords: ReadonlySet<string> = STOPWORDS): string[] {
  const norm = String(text ?? "")
  const out: string[] = []
  for (const bigram of cjkBigrams(norm)) if (!stopwords.has(bigram)) out.push(bigram)
  for (const term of latinTerms(norm, stopwords)) out.push(term)
  return out
}

/** Distinct tokens, used for "does the query touch this entry at all" gates. */
export function meaningfulTokens(text: string, stopwords: ReadonlySet<string> = STOPWORDS): string[] {
  return Array.from(new Set(tokenize(text, stopwords)))
}

export function tokenOverlap(query: string, text: string, stopwords: ReadonlySet<string> = STOPWORDS): number {
  const q = new Set(tokenize(query, stopwords))
  if (q.size === 0) return 0
  const t = new Set(tokenize(text, stopwords))
  if (t.size === 0) return 0
  let hits = 0
  for (const token of q) if (t.has(token)) hits++
  return hits / q.size
}

export interface LexicalIndex {
  add(id: string, text: string): void
  addAll(docs: Array<{ id: string; text: string }>): void
  /** Normalized 0..1 BM25 score per document id (absent = 0). */
  scores(query: string): Map<string, number>
  topK(query: string, k: number): Array<{ id: string; score: number }>
  size(): number
}

/**
 * Saturating calibration shared by both lexical engines. Raw BM25 magnitudes
 * vary wildly with corpus size and query length; max-normalisation would make
 * ANY top hit (even one matching a single generic CJK bigram) score 1.0 and
 * dominate hybrid fusion. raw/(raw+6) keeps a single weak hit small and lets
 * multi-term rare matches approach 1 asymptotically.
 */
export const BM25_SATURATION = 6
function calibrateBm25(raw: number): number {
  if (!Number.isFinite(raw) || raw <= 0) return 0
  return Math.round((raw / (raw + BM25_SATURATION)) * 1e6) / 1e6
}

/* ------------------------------------------------------------------ */
/* Pure-JS BM25                                                        */
/* ------------------------------------------------------------------ */

export class Bm25Index implements LexicalIndex {
  private readonly k1: number
  private readonly b: number
  private readonly stopwords: ReadonlySet<string>
  private readonly docs = new Map<string, Map<string, number>>()
  private readonly lens = new Map<string, number>()
  private readonly postings = new Map<string, Set<string>>()
  private totalLen = 0

  constructor(opts?: { k1?: number; b?: number; stopwords?: ReadonlySet<string> }) {
    this.k1 = opts?.k1 ?? 1.2
    this.b = opts?.b ?? 0.75
    this.stopwords = opts?.stopwords ?? STOPWORDS
  }

  add(id: string, text: string): void {
    if (this.docs.has(id)) return
    const tokens = tokenize(text, this.stopwords)
    const tf = new Map<string, number>()
    for (const token of tokens) tf.set(token, (tf.get(token) ?? 0) + 1)
    this.docs.set(id, tf)
    const len = tokens.length || 1
    this.lens.set(id, len)
    this.totalLen += len
    for (const token of tf.keys()) {
      let post = this.postings.get(token)
      if (!post) {
        post = new Set<string>()
        this.postings.set(token, post)
      }
      post.add(id)
    }
  }

  addAll(docs: Array<{ id: string; text: string }>): void {
    for (const doc of docs) this.add(doc.id, doc.text)
  }

  size(): number {
    return this.docs.size
  }

  scores(query: string): Map<string, number> {
    const qtf = new Map<string, number>()
    for (const token of tokenize(query, this.stopwords)) qtf.set(token, (qtf.get(token) ?? 0) + 1)
    const raw = new Map<string, number>()
    if (qtf.size === 0 || this.docs.size === 0) return raw
    const n = this.docs.size
    const avgLen = this.totalLen / n || 1
    for (const [token, qcount] of qtf) {
      const post = this.postings.get(token)
      if (!post) continue
      const df = post.size
      const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5))
      const weight = idf * Math.min(3, qcount)
      for (const id of post) {
        const tf = this.docs.get(id)?.get(token) ?? 0
        const len = this.lens.get(id) ?? 1
        const norm = tf / (tf + this.k1 * (1 - this.b + (this.b * len) / avgLen))
        raw.set(id, (raw.get(id) ?? 0) + weight * norm)
      }
    }
    // Saturating calibration: raw/(raw+6) keeps a single weak bigram hit small
    // (~0.05) while a query that hits many rare terms approaches 1. A max
    // normalisation would make ANY top hit score 1.0 and dominate fusion.
    const out = new Map<string, number>()
    for (const [id, value] of raw) {
      const calibrated = calibrateBm25(value)
      if (calibrated > 0) out.set(id, calibrated)
    }
    return out
  }

  topK(query: string, k: number): Array<{ id: string; score: number }> {
    return Array.from(this.scores(query).entries())
      .map(([id, score]) => ({ id, score }))
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, k)
  }
}

/* ------------------------------------------------------------------ */
/* SQLite FTS5                                                         */
/* ------------------------------------------------------------------ */

function requireBunSqlite(): any | null {
  try {
    const requireFn = createRequire(import.meta.url)
    return requireFn("bun:sqlite")
  } catch {
    return null
  }
}

function ftsQuery(query: string, stopwords: ReadonlySet<string>): string {
  const tokens = Array.from(new Set(tokenize(query, stopwords))).slice(0, 48)
  if (!tokens.length) return ""
  return tokens
    .map((token) => '"' + token.replace(/"/g, "") + '"')
    .join(" OR ")
}

/**
 * FTS5 index over the same token stream. `bm25()` returns negative values
 * where lower is better, so the score handed to callers is `-bm25` normalized
 * to 0..1.
 */
export class SqliteFtsIndex implements LexicalIndex {
  private readonly db: any
  private readonly stopwords: ReadonlySet<string>
  private readonly ids = new Set<string>()
  private ftsFailed = false

  constructor(sqlite: any, opts?: { stopwords?: ReadonlySet<string> }) {
    this.stopwords = opts?.stopwords ?? STOPWORDS
    this.db = new sqlite.Database(":memory:")
    this.db.run("CREATE VIRTUAL TABLE mem_fts USING fts5(doc_id UNINDEXED, toks, tokenize = 'unicode61')")
  }

  add(id: string, text: string): void {
    if (this.ftsFailed || this.ids.has(id)) return
    try {
      this.db.run("INSERT INTO mem_fts (doc_id, toks) VALUES (?, ?)", [id, tokenize(text, this.stopwords).join(" ")])
      this.ids.add(id)
    } catch {
      this.ftsFailed = true
    }
  }

  addAll(docs: Array<{ id: string; text: string }>): void {
    for (const doc of docs) this.add(doc.id, doc.text)
  }

  size(): number {
    return this.ids.size
  }

  scores(query: string): Map<string, number> {
    const out = new Map<string, number>()
    if (this.ftsFailed || this.ids.size === 0) return out
    const match = ftsQuery(query, this.stopwords)
    if (!match) return out
    try {
      const rows = this.db
        .query("SELECT doc_id AS id, bm25(mem_fts) AS score FROM mem_fts WHERE mem_fts MATCH ? ORDER BY score LIMIT 200")
        .all(match) as Array<{ id: string; score: number }>
      for (const row of rows) {
        // bun:sqlite FTS5 bm25() returns NEGATIVE values (lower is better).
        // Use the same raw/(raw+6) saturating calibration as Bm25Index: a
        // single generic CJK bigram hit must never score 1.0.
        const raw = Math.max(0, -Number(row.score))
        if (!Number.isFinite(raw) || raw <= 0) continue
        const calibrated = calibrateBm25(raw)
        if (calibrated > 0) out.set(String(row.id), calibrated)
      }
    } catch {
      // A malformed MATCH must never abort retrieval: report "no lexical hit".
      return new Map()
    }
    return out
  }

  topK(query: string, k: number): Array<{ id: string; score: number }> {
    return Array.from(this.scores(query).entries())
      .map(([id, score]) => ({ id, score }))
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, k)
  }

  close(): void {
    try {
      this.db.close()
    } catch {
      /* ignore */
    }
  }
}

export type LexicalEngine = "sqlite" | "js"

export function createLexicalIndex(opts?: {
  engine?: "auto" | LexicalEngine
  stopwords?: ReadonlySet<string>
}): { index: LexicalIndex; engine: LexicalEngine } {
  const wanted = opts?.engine ?? "auto"
  if (wanted === "sqlite" || wanted === "auto") {
    const sqlite = requireBunSqlite()
    if (sqlite) {
      try {
        return { index: new SqliteFtsIndex(sqlite, { stopwords: opts?.stopwords }), engine: "sqlite" }
      } catch {
        /* fall through to pure JS */
      }
    }
    if (wanted === "sqlite") {
      // Explicit request without FTS5 still has to work.
      return { index: new Bm25Index({ stopwords: opts?.stopwords }), engine: "js" }
    }
  }
  return { index: new Bm25Index({ stopwords: opts?.stopwords }), engine: "js" }
}
