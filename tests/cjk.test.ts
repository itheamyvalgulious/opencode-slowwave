// CJK bigram retrieval (v2.1).
//
// Han text has no whitespace word boundaries, so the pre-v2.1 tokenizer only
// ever matched a Chinese query when the entry contained the query as a
// literal substring. The ported fallback (from opencode-learning/memory.ts)
// emits overlapping 2-grams for every Han run, in BOTH directions:
//
//   - passive retrieval (retrieve / passesRelevanceGate) ranks candidates on
//     matched query keywords, so bigrams make a rephrased query hit;
//   - memory_read (readQuery) keeps its all-terms contract for Latin terms and
//     adds a CJK path that needs min(2, query bigrams) shared bigrams.
import { describe, expect, test } from "bun:test"
import {
  cjkBigrams,
  consolidationEntries,
  coreSlot,
  emptyStore,
  isCjkToken,
  passesRelevanceGate,
  readQuery,
  retrieve,
  tokens,
  topicKeywords,
  type Entry,
  type RankedMemory,
  type Store,
} from "../src/core.ts"

const PROJ_A = "/workspace/project-a"
const PROJ_B = "/workspace/project-b"

function entry(overrides: Partial<Entry> = {}): Entry {
  return {
    id: "e1",
    text: "fact",
    category: "other",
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

function storeWith(entries: Entry[]): Store {
  const s = emptyStore()
  s.entries = entries
  return s
}

function surfaceable(store: Store, query: string): RankedMemory[] {
  return retrieve(store, undefined, query, Date.now(), {
    excludeSensitivity: new Set(["local-only"]),
  }).filter(passesRelevanceGate)
}

describe("CJK bigram tokenization", () => {
  test("overlapping 2-grams for long Han runs, the run itself for short ones", () => {
    expect(cjkBigrams("中文检索")).toEqual(["中文", "文检", "检索"])
    expect(cjkBigrams("中文")).toEqual(["中文"])
    expect(cjkBigrams("中")).toEqual(["中"])
    expect(cjkBigrams("hello 世界")).toEqual(["世界"])
    expect(cjkBigrams("no han here")).toEqual([])
  })

  test("tokens() exposes Han bigrams alongside Latin tokens", () => {
    const t = tokens("网关重启 reload")
    expect(t).toContain("reload")
    expect(t).toContain("网关重启")
    expect(t).toContain("网关")
    expect(t).toContain("关重")
    expect(t).toContain("重启")
  })

  test("topicKeywords keeps CJK bigrams but drops Chinese function-word grams", () => {
    expect(topicKeywords("网关重启")).toContain("网关")
    expect(topicKeywords("这个")).not.toContain("这个")
    expect(topicKeywords("这个 网关")).toContain("网关")
  })

  test("isCjkToken only accepts Han-only tokens", () => {
    expect(isCjkToken("网关")).toBe(true)
    expect(isCjkToken("gateway网关")).toBe(false)
    expect(isCjkToken("gateway")).toBe(false)
  })
})

describe("CJK passive retrieval", () => {
  test("a rephrased Chinese query surfaces the right memory through bigrams", () => {
    const store = storeWith([
      entry({ id: "gateway", text: "修改网关配置后必须 reload 才能生效。" }),
      entry({ id: "coffee", text: "The user drinks coffee every morning." }),
    ])
    const surfaced = surfaceable(store, "配置改完不生效怎么办")
    expect(surfaced.map((r) => r.entry.id)).toEqual(["gateway"])
    expect(surfaced[0].keywordHits).toBeGreaterThan(0)
    expect(surfaced[0].matches.some((m) => isCjkToken(m.keyword))).toBe(true)
  })

  test("an unrelated English memory never surfaces for a Chinese query", () => {
    const store = storeWith([entry({ id: "coffee", text: "The user drinks coffee every morning." })])
    expect(surfaceable(store, "网关配置不生效")).toHaveLength(0)
  })

  test("an unrelated Chinese memory never surfaces for a Chinese query", () => {
    const store = storeWith([entry({ id: "version", text: "复盘教训：必须先确认软件版本。" })])
    expect(surfaceable(store, "网关配置不生效")).toHaveLength(0)
  })

  test("CJK matching respects project isolation", () => {
    const store = storeWith([
      entry({ id: "a", text: "项目 A 使用网关配置。", scope: "project", projectID: PROJ_A }),
      entry({ id: "b", text: "项目 B 使用网关配置。", scope: "project", projectID: PROJ_B }),
    ])
    const inA = retrieve(store, PROJ_A, "网关配置", Date.now()).filter(passesRelevanceGate)
    expect(inA.map((r) => r.entry.id)).toEqual(["a"])
    expect(retrieve(store, undefined, "网关配置", Date.now()).filter(passesRelevanceGate)).toHaveLength(0)
  })

  test("archived Chinese memories never surface", () => {
    const store = storeWith([
      entry({ id: "old", text: "网关配置不生效时先 reload。", status: "ARCHIVED" }),
    ])
    store.archived = [store.entries[0]]
    store.entries = []
    expect(surfaceable(store, "网关配置不生效")).toHaveLength(0)
    expect(coreSlot(store, undefined, new Set(), Date.now(), 5)).toHaveLength(0)
  })
})

describe("CJK readQuery (memory_read)", () => {
  test("non-contiguous Han query matches without a literal substring", () => {
    const store = storeWith([entry({ id: "x", text: "复盘教训：修改网关配置后必须重启服务。" })])
    expect(readQuery(store, undefined, { query: "网关 重启" }).map((e) => e.id)).toEqual(["x"])
    expect(readQuery(store, undefined, { query: "配置 网关" }).map((e) => e.id)).toEqual(["x"])
  })

  test("a query about a different topic does not match", () => {
    const store = storeWith([entry({ id: "x", text: "复盘教训：必须先确认软件版本。" })])
    expect(readQuery(store, undefined, { query: "网关配置不生效" })).toHaveLength(0)
  })

  test("mixed queries still require every Latin term", () => {
    const store = storeWith([entry({ id: "x", text: "网关配置需要 reload 才能生效。" })])
    expect(readQuery(store, undefined, { query: "reload 网关配置" }).map((e) => e.id)).toEqual(["x"])
    expect(readQuery(store, undefined, { query: "docker 网关配置" })).toHaveLength(0)
  })

  test("CJK readQuery respects project isolation and privacy", () => {
    const store = storeWith([
      entry({ id: "a", text: "网关配置在项目 A。", scope: "project", projectID: PROJ_A }),
      entry({ id: "b", text: "网关配置在项目 B。", scope: "project", projectID: PROJ_B }),
      entry({ id: "lo", text: "网关配置的密码是 hunter2。", sensitivity: "local-only" }),
    ])
    expect(readQuery(store, PROJ_A, { query: "网关配置" }).map((e) => e.id)).toEqual(["a"])
    expect(readQuery(store, PROJ_B, { query: "网关配置" }).map((e) => e.id)).toEqual(["b"])
    expect(readQuery(store, PROJ_A, { query: "密码" })).toHaveLength(0)
  })

  test("CJK queries still never touch the store", () => {
    const store = storeWith([entry({ id: "x", text: "网关配置需要重启。" })])
    const before = JSON.stringify(store)
    readQuery(store, undefined, { query: "网关 重启" })
    expect(JSON.stringify(store)).toBe(before)
  })

  test("archived CJK entries are hidden unless includeArchived is passed", () => {
    const store = emptyStore()
    const old = entry({ id: "old", text: "网关配置需要重启。", status: "ARCHIVED", archivedAt: 1, archiveReason: "decayed" })
    store.archived = [old]
    expect(readQuery(store, undefined, { query: "网关 重启" })).toHaveLength(0)
    expect(readQuery(store, undefined, { query: "网关 重启", includeArchived: true }).map((e) => e.id)).toEqual(["old"])
  })

  test("archived entries are excluded from consolidation entries", () => {
    const store = emptyStore()
    store.archived = [entry({ id: "old", status: "ARCHIVED" })]
    expect(consolidationEntries(store, undefined)).toHaveLength(0)
  })
})
