// ACP injection persistence must MERGE, never clobber.
//
// The first-turn injector reads state, awaits, then persists. Writing its stale
// snapshot back would erase a "sessions"/"inProgress" marker written by a
// consolidation in that window.
import { afterAll, beforeAll, describe, expect, test } from "bun:test"
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

const tempDir = await mkdtemp(join(tmpdir(), "opencode-memory-state-"))
process.env.OPENCODE_MEMORY_DIR = tempDir
await mkdir(tempDir, { recursive: true })
await writeFile(join(tempDir, "state.json"), "{}")

const config = await import("../src/config.ts")
const store = await import("../src/store.ts")
// Safety: only touch the store when the module really resolved to our temp dir.
const isolated = config.DATA_DIR === tempDir
const statePath = join(tempDir, "state.json")

const readState = async () => JSON.parse(await readFile(statePath, "utf8"))
const writeState = async (value: unknown) => writeFile(statePath, JSON.stringify(value, null, 2))

afterAll(async () => {
  await rm(tempDir, { recursive: true, force: true })
})

describe("mergeInjectedSessions", () => {
  test.skipIf(!isolated)("preserves sessions and inProgress written by consolidation", async () => {
    await writeState({
      sessions: { ses_a: 111 },
      inProgress: { ses_b: { targetTs: 222, startedAt: 333 } },
      injectedSessions: {},
    })

    await store.mergeInjectedSessions({ ses_acp: 444 })

    const state = await readState()
    expect(state.sessions).toEqual({ ses_a: 111 })
    expect(state.inProgress).toEqual({ ses_b: { targetTs: 222, startedAt: 333 } })
    expect(state.injectedSessions).toEqual({ ses_acp: 444 })
  })

  test.skipIf(!isolated)("adds new markers without dropping existing ones", async () => {
    await writeState({ sessions: {}, inProgress: {}, injectedSessions: { one: 1 } })
    await store.mergeInjectedSessions({ two: 2 })
    expect((await readState()).injectedSessions).toEqual({ one: 1, two: 2 })
  })

  test.skipIf(!isolated)("creates a missing state file cleanly", async () => {
    await rm(statePath, { force: true })
    await store.mergeInjectedSessions({ ses_first: 7 })
    const state = await readState()
    expect(state.injectedSessions).toEqual({ ses_first: 7 })
    expect(state.sessions).toEqual({})
    expect(state.inProgress).toEqual({})
  })
})
