// Active recall telemetry + soft archiving (v2.1).
//
// Two independent feedback channels must never be conflated:
//
//   recallCount / lastRecalled  — a deliberate memory_read returned the entry
//                                  (or memory_useful confirmed it).
//   surfacedCount / lastSurfaced — the entry was passively injected by the
//                                  context/prompt hook.
//
// Forgetting is a transition, not a delete: decayed / over-cap / long-unused
// dreamed entries move to store.archived with status ARCHIVED and can be
// restored.
import { describe, expect, test } from "bun:test"
import {
  applyRecallFeedback,
  applySurfaceFeedback,
  applyUsefulFeedback,
  archivedEntries,
  consolidationEntries,
  coreSlot,
  emptyStore,
  prune,
  readQuery,
  readableEntries,
  restoreArchived,
  retrieve,
  score,
  type Entry,
} from "../src/core.ts"

const DAY = 24 * 60 * 60 * 1000

function entry(overrides: Partial<Entry> = {}): Entry {
  return {
    id: "e1",
    text: "The user likes coffee.",
    category: "preferences",
    scope: "global",
    weight: 2,
    created: Date.now(),
    lastSeen: Date.now(),
    source: "dreamed",
    tier: "archival",
    status: "ACTIVE",
    sensitivity: "normal",
    ...overrides,
  }
}

describe("applyRecallFeedback (active recall)", () => {
  test("increments recallCount and lastRecalled only", () => {
    const t = 1_800_000_000_000
    const entries = [entry({ id: "x" })]
    expect(applyRecallFeedback(entries, ["x"], t)).toBe(1)
    expect(entries[0].recallCount).toBe(1)
    expect(entries[0].lastRecalled).toBe(t)
    // strictly separate from passive exposure and from confirmation
    expect(entries[0].surfacedCount).toBeUndefined()
    expect(entries[0].lastSurfaced).toBeUndefined()
    expect(entries[0].lastSeen).toBe(entries[0].created)
  })

  test("counts every recall and refreshes the timestamp", () => {
    const entries = [entry({ id: "x" })]
    applyRecallFeedback(entries, ["x"], 1000)
    applyRecallFeedback(entries, ["x"], 2000)
    expect(entries[0].recallCount).toBe(2)
    expect(entries[0].lastRecalled).toBe(2000)
  })

  test("ignores unknown ids and returns the number of touched entries", () => {
    const entries = [entry({ id: "x" })]
    expect(applyRecallFeedback(entries, ["missing"], 1000)).toBe(0)
    expect(applyRecallFeedback(entries, ["x", "missing"], 1000)).toBe(1)
  })

  test("active recall modestly boosts the score without touching lastSeen", () => {
    const t = Date.now()
    const neutral = entry({ id: "n" })
    const recalled = entry({ id: "r", recallCount: 3, lastRecalled: t })
    expect(score(recalled, t)).toBeGreaterThan(score(neutral, t))
    expect(recalled.lastSeen).toBe(neutral.lastSeen)
  })

  test("passive surface feedback never writes recall telemetry", () => {
    const store = emptyStore()
    store.entries = [entry({ id: "x" })]
    applySurfaceFeedback(store, ["x"], Date.now())
    expect(store.entries[0].surfacedCount).toBe(1)
    expect(store.entries[0].recallCount).toBeUndefined()
    expect(store.entries[0].lastRecalled).toBeUndefined()
  })

  test("memory_useful also refreshes lastRecalled", () => {
    const t = Date.now()
    const store = emptyStore()
    store.entries = [entry({ id: "x", lastSeen: t - 30 * DAY })]
    expect(applyUsefulFeedback(store, "x", t)).toBe(true)
    expect(store.entries[0].lastRecalled).toBe(t)
    expect(store.entries[0].lastSeen).toBe(t)
  })
})

describe("prune soft-archives instead of deleting", () => {
  test("a long-unused dreamed entry moves to the archive with reason 'unused'", () => {
    const t = Date.now()
    const store = emptyStore()
    // Fresh enough not to hit the score floor, but never recalled since creation.
    store.entries = [
      entry({ id: "unused", weight: 3, created: t - 100 * DAY, lastSeen: t }),
      entry({ id: "fresh", weight: 3, created: t - 1 * DAY, lastSeen: t }),
    ]
    prune(store, t)
    expect(store.entries.map((e) => e.id)).toEqual(["fresh"])
    const archived = store.archived ?? []
    expect(archived.map((e) => e.id)).toEqual(["unused"])
    expect(archived[0].status).toBe("ARCHIVED")
    expect(archived[0].archiveReason).toBe("unused")
    expect(archived[0].archivedAt).toBe(t)
  })

  test("recently recalled entries are kept (recall extends useful life)", () => {
    const t = Date.now()
    const store = emptyStore()
    store.entries = [
      entry({ id: "used", weight: 3, created: t - 100 * DAY, lastSeen: t, recallCount: 2, lastRecalled: t - 10 * DAY }),
    ]
    prune(store, t)
    expect(store.entries.map((e) => e.id)).toEqual(["used"])
    expect(store.archived).toHaveLength(0)
  })

  test("explicit entries are never archived for age", () => {
    const t = Date.now()
    const store = emptyStore()
    store.entries = [entry({ id: "explicit", source: "explicit", created: t - 400 * DAY, lastSeen: t, weight: 2 })]
    prune(store, t)
    expect(store.entries.map((e) => e.id)).toEqual(["explicit"])
    expect(store.archived).toHaveLength(0)
  })

  test("decayed entries are archived with reason 'decayed'", () => {
    const t = Date.now()
    const store = emptyStore()
    store.entries = [entry({ id: "stale", weight: 0.5, lastSeen: t - 400 * DAY })]
    prune(store, t)
    expect(store.entries).toHaveLength(0)
    expect(store.archived?.[0].archiveReason).toBe("decayed")
  })

  test("over-cap entries are archived, not dropped", () => {
    const t = Date.now()
    const store = emptyStore()
    store.entries = [
      entry({ id: "a", weight: 3, lastSeen: t }),
      entry({ id: "b", weight: 2, lastSeen: t }),
      entry({ id: "c", weight: 1, lastSeen: t }),
    ]
    prune(store, t, 2)
    expect(store.entries.map((e) => e.id)).toEqual(["a", "b"])
    expect(store.archived?.map((e) => e.id)).toEqual(["c"])
    expect(store.archived?.[0].archiveReason).toBe("over-cap")
  })

  test("the archive is never trimmed while it is under the cap", () => {
    const t = Date.now()
    const store = emptyStore()
    store.archived = [entry({ id: "old", status: "ARCHIVED", archivedAt: t - 400 * DAY, archiveReason: "decayed" })]
    prune(store, t)
    expect(store.archived?.map((e) => e.id)).toEqual(["old"])
  })

  test("over the archive cap, entries past retention are dropped and the rest capped", () => {
    const t = Date.now()
    const store = emptyStore()
    const archived = Array.from({ length: 501 }, (_, i) =>
      entry({
        id: `a${i}`,
        status: "ARCHIVED",
        archivedAt: i === 0 ? t - 200 * DAY : t,
        archiveReason: "decayed",
      }),
    )
    store.archived = archived
    prune(store, t, 600, { archiveCap: 500, archiveRetentionDays: 180 })
    const ids = (store.archived ?? []).map((e) => e.id)
    expect(ids).toHaveLength(500)
    expect(ids).not.toContain("a0")
  })
})

describe("archived entries are invisible to the active paths", () => {
  const t = Date.now()
  function storeWithArchive() {
    const store = emptyStore()
    const archived = entry({ id: "old", text: "The user's gateway needs a reload.", status: "ARCHIVED", archivedAt: t })
    store.archived = [archived]
    return store
  }

  test("retrieve / coreSlot / consolidationEntries ignore the archive", () => {
    const store = storeWithArchive()
    expect(retrieve(store, undefined, "gateway reload", t)).toHaveLength(0)
    expect(coreSlot(store, undefined, new Set(), t, 5)).toHaveLength(0)
    expect(consolidationEntries(store, undefined)).toHaveLength(0)
  })

  test("memory_read hides the archive by default and can include it explicitly", () => {
    const store = storeWithArchive()
    expect(readQuery(store, undefined, { query: "gateway" })).toHaveLength(0)
    expect(readQuery(store, undefined, { query: "gateway", includeArchived: true }).map((e) => e.id)).toEqual(["old"])
    expect(readableEntries(store, undefined).map((e) => e.id)).toEqual([])
    expect(readableEntries(store, undefined, { includeArchived: true })).toHaveLength(1)
    expect(archivedEntries(store, undefined).map((e) => e.id)).toEqual(["old"])
  })

  test("restoreArchived brings an entry back to ACTIVE and to the readable set", () => {
    const store = storeWithArchive()
    expect(restoreArchived(store, "old", t)).toBe(true)
    expect(store.archived).toHaveLength(0)
    const restored = store.entries.find((e) => e.id === "old")!
    expect(restored.status).toBe("ACTIVE")
    expect(restored.archivedAt).toBeUndefined()
    expect(restored.archiveReason).toBeUndefined()
    expect(restored.lastSeen).toBe(t)
    expect(readQuery(store, undefined, { query: "gateway" }).map((e) => e.id)).toEqual(["old"])
    expect(restoreArchived(store, "old", t)).toBe(false)
  })

  test("project-scoped archive stays inside its project", () => {
    const store = emptyStore()
    store.archived = [
      entry({ id: "a", status: "ARCHIVED", scope: "project", projectID: "/p/a" }),
      entry({ id: "b", status: "ARCHIVED", scope: "project", projectID: "/p/b" }),
    ]
    expect(archivedEntries(store, "/p/a").map((e) => e.id)).toEqual(["a"])
    expect(readQuery(store, "/p/b", { query: "coffee", includeArchived: true }).map((e) => e.id)).toEqual(["b"])
  })
})
