// Store I/O: atomic writes, cross-instance lockfile, always-fresh reads.
// Split out of index.ts so persistence concerns have a single boundary; the
// consolidation and tool paths all go through these helpers.

import { mkdir, open, readFile, rename, unlink, writeFile } from "fs/promises"
import path from "path"
import { CONFIG, DATA_DIR, LOCK_FILE, STATE_FILE, STORE_FILE, SUMMARY_FILE } from "./config.ts"
import { emptyStore, normalizeStore, type Store } from "./core.ts"

function now() {
  return Date.now()
}

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms))
}

export async function withLock<T>(fn: () => Promise<T>): Promise<T> {
  await mkdir(DATA_DIR, { recursive: true }).catch(() => {})
  let fd: Awaited<ReturnType<typeof open>> | undefined
  for (let i = 0; i < 40; i++) {
    try {
      fd = await open(LOCK_FILE, "wx")
      break
    } catch {
      await sleep(50)
    }
  }
  if (!fd) throw new Error("memory store lock timeout")
  try {
    return await fn()
  } finally {
    await fd.close().catch(() => {})
    await unlink(LOCK_FILE).catch(() => {})
  }
}

async function readJson<T>(file: string, fallback: T): Promise<T> {
  try {
    return JSON.parse(await readFile(file, "utf8")) as T
  } catch {
    return fallback
  }
}

async function writeJson(file: string, value: unknown) {
  await mkdir(path.dirname(file), { recursive: true }).catch(() => {})
  const tmp = `${file}.tmp`
  await writeFile(tmp, JSON.stringify(value, null, 2), "utf8")
  await rename(tmp, file)
}

// Always read the store fresh from disk: the consolidation writes it inside
// its own lock, and a stale in-memory copy would make the consolidation
// prompt and the dedup guard see outdated entries (or none at all).
// No lock needed on read: writeJson uses an atomic rename, so we always see
// a complete file (old or new version). This also avoids nested locks inside
// the critical sections that call readStore() themselves.
async function readStore(): Promise<Store> {
  return normalizeStore(await readJson<Store>(STORE_FILE, emptyStore()))
}

export async function getStore(): Promise<Store> {
  return readStore()
}

export async function writeStore(store: Store) {
  await writeJson(STORE_FILE, store)
  await writeFile(
    SUMMARY_FILE,
    `# opencode memory summary\n\nUpdated: ${new Date(store.updatedAt).toISOString()}\n\n${store.summary || "_No summary yet — it is generated after the first consolidation._"}\n`,
    "utf8",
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
export async function mergeInjectedSessions(injectedSessions: Record<string, number>): Promise<void> {
  await withLock(async () => {
    const state = await readJson<State>(STATE_FILE, { sessions: {}, inProgress: {} })
    state.sessions = state.sessions ?? {}
    state.inProgress = state.inProgress ?? {}
    state.injectedSessions = { ...(state.injectedSessions ?? {}), ...injectedSessions }
    await writeJson(STATE_FILE, state)
  })
}

export async function saveState(state: State) {
  await withLock(() => writeJson(STATE_FILE, state))
}
