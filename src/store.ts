// Store I/O: atomic writes, cross-instance lockfile, always-fresh reads.
// Split out of index.ts so persistence concerns have a single boundary; the
// consolidation and tool paths all go through these helpers.

import { mkdir, open, readFile, rename, stat, unlink, writeFile } from "fs/promises"
import path from "path"
import { DATA_DIR, LOCK_FILE, STATE_FILE, STORE_FILE, SUMMARY_FILE } from "./config.ts"
import { emptyStore, normalizeStore, type Store } from "./core.ts"

function now() {
  return Date.now()
}

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms))
}

// A lock older than this is abandoned even when its PID is still alive (e.g.
// a recycled PID or a hung holder). 30s is far longer than any single critical
// section after the /dream refactor (snapshot + merge are both <10ms).
export const LOCK_STALE_MS = 30_000

// v3.2: wait up to ~10s for a concurrent holder instead of timing out after
// ~2.7s. Recall/dream/tool writes only hold the lock for milliseconds, so a
// long budget eliminates spurious lock timeouts under bursts of activity.
export const LOCK_WAIT_BUDGET_MS = 10_000

type LockInfo = { pid?: number; ts?: number; token?: string }

function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)
    return true
  } catch (err) {
    // EPERM means the PID exists but belongs to another user: alive.
    return (err as { code?: string }).code === "EPERM"
  }
}

async function readLockInfo(): Promise<{ info: LockInfo | null; mtimeMs: number } | null> {
  try {
    const [raw, st] = await Promise.all([readFile(LOCK_FILE, "utf8"), stat(LOCK_FILE)])
    let info: LockInfo | null = null
    try {
      info = JSON.parse(raw) as LockInfo
    } catch {
      info = null
    }
    return { info, mtimeMs: st.mtimeMs }
  } catch {
    return null
  }
}

/**
 * A lock is stale when (a) its recorded timestamp is older than
 * LOCK_STALE_MS, or (b) its recorded PID is no longer alive on this host.
 * A freshly created but still EMPTY lock (the holder has not written metadata
 * yet) is never considered stale: its mtime is used as the timestamp.
 */
async function lockIsStale(): Promise<boolean> {
  const lock = await readLockInfo()
  if (!lock) return false
  const { info, mtimeMs } = lock
  const ts = typeof info?.ts === "number" && Number.isFinite(info.ts) ? info.ts : mtimeMs
  if (now() - ts > LOCK_STALE_MS) return true
  const pid = typeof info?.pid === "number" && Number.isFinite(info.pid) ? info.pid : undefined
  if (pid && pid !== process.pid && !pidAlive(pid)) return true
  return false
}

export async function withLock<T>(fn: () => Promise<T>): Promise<T> {
  await mkdir(DATA_DIR, { recursive: true }).catch(() => {})
  const token = process.pid + ":" + now().toString(36) + ":" + Math.random().toString(36).slice(2, 8)
  const started = now()
  let fd: Awaited<ReturnType<typeof open>> | undefined
  for (let i = 0; ; i++) {
    try {
      fd = await open(LOCK_FILE, "wx")
      // Record holder identity immediately so a crashed holder is detectable
      // (stale-lock recovery) and a late release cannot delete a lock that was
      // already recovered and re-acquired by another process.
      await fd.writeFile(JSON.stringify({ pid: process.pid, ts: now(), token }), "utf8")
      break
    } catch {
      if (fd) {
        await fd.close().catch(() => {})
        fd = undefined
      }
      if (await lockIsStale()) {
        await unlink(LOCK_FILE).catch(() => {})
        continue
      }
      if (now() - started >= LOCK_WAIT_BUDGET_MS) break
      await sleep(Math.min(100, i < 12 ? 25 : 50))
    }
  }
  if (!fd) throw new Error("memory store lock timeout")
  try {
    return await fn()
  } finally {
    await fd.close().catch(() => {})
    const held = await readLockInfo()
    if (held?.info?.token === token) await unlink(LOCK_FILE).catch(() => {})
  }
}

type ReadOutcome<T> = { ok: true; value: T } | { ok: false; missing: boolean; corrupt: boolean }

async function readJsonFile<T>(file: string): Promise<ReadOutcome<T>> {
  let raw: string
  try {
    raw = await readFile(file, "utf8")
  } catch {
    return { ok: false, missing: true, corrupt: false }
  }
  if (!raw.trim()) return { ok: false, missing: true, corrupt: false }
  try {
    return { ok: true, value: JSON.parse(raw) as T }
  } catch {
    return { ok: false, missing: false, corrupt: true }
  }
}

async function readJson<T>(file: string, fallback: T): Promise<T> {
  const outcome = await readJsonFile<T>(file)
  return outcome.ok ? outcome.value : fallback
}

async function writeJson(file: string, value: unknown) {
  await mkdir(path.dirname(file), { recursive: true }).catch(() => {})
  const tmp = file + ".tmp"
  await writeFile(tmp, JSON.stringify(value, null, 2), "utf8")
  await rename(tmp, file)
}

async function writeTextAtomic(file: string, body: string) {
  await mkdir(path.dirname(file), { recursive: true }).catch(() => {})
  const tmp = file + ".tmp"
  await writeFile(tmp, body, "utf8")
  await rename(tmp, file)
}

// Always read the store fresh from disk: the consolidation writes it inside
// its own lock, and a stale in-memory copy would make the consolidation
// prompt and the dedup guard see outdated entries (or none at all).
// No lock needed on read: writeJson uses an atomic rename, so we always see
// a complete file (old or new version). This also avoids nested locks inside
// the critical sections that call readStore() themselves.
//
// Corruption policy (H5): a non-empty store.json that fails to parse is
// QUARANTINED to store.json.bad.<ts> (never silently overwritten) and the
// last good store.json.bak is restored. An unreadable backup degrades to an
// empty store, but the quarantine file always keeps the damaged original.
async function readStore(): Promise<Store> {
  const primary = await readJsonFile<Store>(STORE_FILE)
  if (primary.ok) return normalizeStore(primary.value)
  if (primary.missing) return emptyStore()
  const quarantined = STORE_FILE + ".bad." + now()
  await rename(STORE_FILE, quarantined).catch(() => {})
  const backup = await readJsonFile<Store>(STORE_FILE + ".bak")
  if (backup.ok) {
    const restored = normalizeStore(backup.value)
    await writeJson(STORE_FILE, restored).catch(() => {})
    return restored
  }
  return emptyStore()
}

export async function getStore(): Promise<Store> {
  return readStore()
}

export async function writeStore(store: Store) {
  // Keep the last KNOWN-GOOD store as store.json.bak before overwriting it:
  // only a parseable snapshot is a valid backup, and a corrupt file must not
  // overwrite the good one.
  try {
    const raw = await readFile(STORE_FILE, "utf8")
    if (raw.trim()) {
      JSON.parse(raw)
      await writeFile(STORE_FILE + ".bak", raw, "utf8")
    }
  } catch {
    /* missing or corrupt store: nothing worth backing up */
  }
  await writeJson(STORE_FILE, store)
  await writeTextAtomic(
    SUMMARY_FILE,
    "# opencode memory summary\n\nUpdated: " + new Date(store.updatedAt).toISOString() + "\n\n" +
      (store.summary || "_No summary yet — it is generated after the first consolidation._") +
      "\n",
  )
}

export type InProgress = {
  targetTs: number
  startedAt: number
  childID?: string
}

export type State = {
  sessions: Record<string, number>
  inProgress?: Record<string, InProgress>
  // Session ids that already received the one-shot ACP L0 block (see
  // src/acp.ts). Persisted so a restart cannot inject the block twice.
  injectedSessions?: Record<string, number>
}

export async function getState(): Promise<State> {
  const state = await withLock(() => readJson<State>(STATE_FILE, { sessions: {}, inProgress: {} }))
  state.sessions = state.sessions ?? {}
  state.inProgress = state.inProgress ?? {}
  state.injectedSessions = state.injectedSessions ?? {}
  return state
}

// Persist ONLY the ACP first-turn injection markers, merged into the freshest
// state under a single lock.
//
// The injector must read state, await (session.get, store read, block render)
// and then persist. Writing its whole snapshot back would erase a "sessions"
// or "inProgress" marker that a consolidation wrote in that window. getState()
// and saveState() each take the lock themselves, so this cannot be composed
// from them without nesting (which would deadlock); the read-merge-write
// therefore happens inline.
export const MAX_INJECTED_SESSIONS = 1000

function trimInjectedMap(injected: Record<string, number>, max: number): Record<string, number> {
  const limit = Math.max(1, Math.trunc(max))
  const entries = Object.entries(injected)
  if (entries.length <= limit) return injected
  entries.sort((a, b) => (b[1] ?? 0) - (a[1] ?? 0))
  return Object.fromEntries(entries.slice(0, limit))
}

/**
 * Locked read-merge-write for state.json. EVERY state mutation (sessions,
 * inProgress, injectedSessions) must go through this so one writer can never
 * clobber a concurrent writer's fields.
 */
export async function updateState<T>(mutator: (state: State) => T | Promise<T>): Promise<T> {
  return withLock(async () => {
    const state = await readJson<State>(STATE_FILE, { sessions: {}, inProgress: {} })
    state.sessions = state.sessions ?? {}
    state.inProgress = state.inProgress ?? {}
    state.injectedSessions = state.injectedSessions ?? {}
    const result = await mutator(state)
    await writeJson(STATE_FILE, state)
    return result
  })
}

// Persist ONLY the ACP first-turn injection markers, merged into the freshest
// state under a single lock.
//
// The injector must read state, await (session.get, store read, block render)
// and then persist. Writing its whole snapshot back would erase a "sessions"
// or "inProgress" marker that a consolidation wrote in that window. getState()
// and saveState() each take the lock themselves, so this cannot be composed
// from them without nesting (which would deadlock); the read-merge-write
// therefore happens inline via updateState() and enforces the persisted cap.
export async function mergeInjectedSessions(
  injectedSessions: Record<string, number>,
  maxInjected: number = MAX_INJECTED_SESSIONS,
): Promise<void> {
  await updateState((state) => {
    state.injectedSessions = trimInjectedMap(
      { ...(state.injectedSessions ?? {}), ...injectedSessions },
      maxInjected,
    )
  })
}

export async function saveState(state: State) {
  await updateState((current) => {
    current.sessions = state.sessions ?? current.sessions
    current.inProgress = state.inProgress ?? current.inProgress
    current.injectedSessions = state.injectedSessions ?? current.injectedSessions
  })
}
