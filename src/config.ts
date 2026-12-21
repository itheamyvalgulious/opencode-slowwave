// Plugin configuration and well-known paths, split out of index.ts so tests
// can import constants (e.g. the child-session tool containment contract)
// without loading the OpenCode plugin runtime.

export const CONSOLIDATION_TITLE = "memory-consolidation"
export const RERANK_TITLE = "memory-surfacing"

export const CONFIG = {
  off: process.env.OPENCODE_MEMORY_OFF === "1",
  // 自动记忆(DREAM:session 空闲后自动合并出新记忆)默认关闭。
  // 自动写记忆会大量产出"过程流水账"(status/进度快照),对未来会话没有指导价值,
  // 还挤占检索名额。需要时显式设 OPENCODE_MEMORY_AUTO=1 打开。
  auto: process.env.OPENCODE_MEMORY_AUTO === "1",
  debug: process.env.OPENCODE_MEMORY_DEBUG === "1",
  delayMs: Number(process.env.OPENCODE_MEMORY_DELAY_MS ?? 90000),
  // Active (non-archived) entry cap. Raised from 400 to 600 so the upcoming
  // opencode-learning migration does not immediately push the store into the
  // over-cap archive path.
  maxEntries: Number(process.env.OPENCODE_MEMORY_MAX_ENTRIES ?? 600),
  maxFacts: Number(process.env.OPENCODE_MEMORY_MAX_FACTS ?? 18),
  maxChars: Number(process.env.OPENCODE_MEMORY_MAX_CHARS ?? 2400),
  // ACP first-turn frozen block (see buildAcpL0Block). Kept smaller than the
  // passive block: it is prepended to the user message on every turn of the
  // session, including subagent turns.
  acpMaxChars: Number(process.env.OPENCODE_MEMORY_ACP_MAX_CHARS ?? 1800),
  acpCoreSlot: Number(process.env.OPENCODE_MEMORY_ACP_CORE_SLOT ?? 5),
  // Soft archiving: dreamed entries unused for this long are archived (not
  // deleted); archived entries are only hard-dropped past the retention
  // window when the archive exceeds its cap.
  maxUnusedDays: Number(process.env.OPENCODE_MEMORY_MAX_UNUSED_DAYS ?? 60),
  archiveRetentionDays: Number(process.env.OPENCODE_MEMORY_ARCHIVE_RETENTION_DAYS ?? 180),
  archiveCap: Number(process.env.OPENCODE_MEMORY_ARCHIVE_CAP ?? 500),
  // Optional DREAM-only model ("providerID/modelID" or
  // "providerID/modelID#variant"). Auto-DREAM on an antigravity-acp session
  // is skipped entirely unless this is configured (see src/acp.ts).
  dreamModel: process.env.OPENCODE_MEMORY_DREAM_MODEL,
  transcriptChars: Number(process.env.OPENCODE_MEMORY_TRANSCRIPT_CHARS ?? 12000),
  sweepIntervalMs: Number(process.env.OPENCODE_MEMORY_SWEEP_MS ?? 10 * 60 * 1000),
  sweepStartMs: Number(process.env.OPENCODE_MEMORY_SWEEP_START_MS ?? 20000),
  sweepBatch: Number(process.env.OPENCODE_MEMORY_SWEEP_BATCH ?? 8),
  gcChildAgeMs: Number(process.env.OPENCODE_MEMORY_GC_CHILD_AGE_MS ?? 10 * 60 * 1000),
  inProgressTimeoutMs: Number(process.env.OPENCODE_MEMORY_INPROGRESS_TIMEOUT_MS ?? 10 * 60 * 1000),
  // Hybrid retrieval: optional semantic reranking stage. Off by default;
  // when enabled it reranks the lexical candidate window through a headless
  // LLM call, cached per query and bounded by a timeout that falls back to
  // the lexical order on any delay. The reranker may ABSTAIN ({"order":[]});
  // abstention surfaces nothing beyond the core slot.
  rerank: process.env.OPENCODE_MEMORY_RERANK === "1",
  rerankCandidates: Number(process.env.OPENCODE_MEMORY_RERANK_CANDIDATES ?? 30),
  // Measured live: a 6-candidate semantic rerank against a real provider takes
  // well over 4s, and the old 4000ms default silently degraded every rerank to
  // the lexical fallback. 8000ms keeps the fail-safe bounded without making
  // the fallback the normal path.
  rerankTimeoutMs: Number(process.env.OPENCODE_MEMORY_RERANK_TIMEOUT_MS ?? 8000),
  rerankCacheMs: Number(process.env.OPENCODE_MEMORY_RERANK_CACHE_MS ?? 60 * 1000),
  coreSlot: Number(process.env.OPENCODE_MEMORY_CORE_SLOT ?? 3),
  // Surface exposure bookkeeping is persisted at most once per entry per
  // interval to avoid IO on every prompt. Exposure never refreshes recency.
  surfaceRefreshMs: Number(process.env.OPENCODE_MEMORY_SURFACE_REFRESH_MS ?? 15 * 60 * 1000),
}

import path from "path"
import os from "os"

export const DATA_DIR =
  process.env.OPENCODE_MEMORY_DIR ?? path.join(os.homedir(), ".local", "share", "opencode", "memory")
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
