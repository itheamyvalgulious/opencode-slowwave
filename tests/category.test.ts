// Category alias normalization (v2.1).
//
// opencode-learning used singular categories ("decision", "preference").
// Migrating those entries verbatim would have dropped them into "other" and
// demoted them to the archival tier. normalizeCategory maps the singular
// spellings onto the canonical plural categories BEFORE the fallback, and
// normalizeStore applies it to every entry on read.
import { describe, expect, test } from "bun:test"
import {
  CATEGORIES,
  CATEGORY_ALIASES,
  emptyStore,
  normalizeCategory,
  normalizeStore,
  type Entry,
} from "../src/core.ts"

function entry(overrides: Partial<Entry> = {}): Entry {
  return {
    id: "e1",
    text: "fact",
    category: "other",
    scope: "global",
    weight: 2,
    created: Date.now(),
    lastSeen: Date.now(),
    source: "explicit",
    status: "ACTIVE",
    sensitivity: "normal",
    ...overrides,
  }
}

describe("normalizeCategory", () => {
  test("maps the opencode-learning singular spellings onto canonical categories", () => {
    expect(CATEGORY_ALIASES.decision).toBe("decisions")
    expect(CATEGORY_ALIASES.preference).toBe("preferences")
    expect(normalizeCategory("decision")).toBe("decisions")
    expect(normalizeCategory("preference")).toBe("preferences")
    expect(normalizeCategory("Decision")).toBe("decisions")
    expect(normalizeCategory(" Preference ")).toBe("preferences")
  })

  test("keeps canonical categories and falls back to 'other'", () => {
    for (const category of CATEGORIES) expect(normalizeCategory(category)).toBe(category)
    expect(normalizeCategory("general")).toBe("other")
    expect(normalizeCategory("not-a-category")).toBe("other")
    expect(normalizeCategory(undefined)).toBe("other")
    expect(normalizeCategory(42)).toBe("other")
  })
})

describe("normalizeStore applies aliases before deriving tier", () => {
  test("decision/preference entries keep their category AND become core", () => {
    const store = emptyStore()
    store.entries = [
      { ...entry({ id: "d", category: "decision" }), tier: undefined },
      { ...entry({ id: "p", category: "preference" }), tier: undefined },
    ]
    const out = normalizeStore(store)
    const d = out.entries.find((e) => e.id === "d")!
    const p = out.entries.find((e) => e.id === "p")!
    expect(d.category).toBe("decisions")
    expect(p.category).toBe("preferences")
    expect(d.tier).toBe("core")
    expect(p.tier).toBe("core")
  })

  test("an already-normalized store is left untouched", () => {
    const store = emptyStore()
    store.entries = [entry({ id: "d", category: "decisions", tier: "core" })]
    expect(normalizeStore(store).entries[0].category).toBe("decisions")
  })

  test("unknown categories still fall back to 'other' and archival", () => {
    const store = emptyStore()
    store.entries = [{ ...entry({ id: "x", category: "general" }), tier: undefined }]
    const out = normalizeStore(store)
    expect(out.entries[0].category).toBe("other")
    expect(out.entries[0].tier).toBe("archival")
  })
})
