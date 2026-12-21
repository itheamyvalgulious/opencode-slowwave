// opencode-memory v3 — SUMMARY.md truncation guards.
//
// A real 203-entry store produced SUMMARY.md bullets that ended inside an
// identifier ("…）、tools/fixr …", "…/api/levels/save …"): the model echoed a
// prompt line that clipAtBoundary had cut at the character budget, and the
// persisted index therefore contained half-words. These tests pin both halves
// of the fix: the clip itself backs off a split token, and any "…" bullet the
// model writes is repaired before it reaches disk.
import { describe, expect, test } from "bun:test"

import { clipAtBoundary, repairSummary } from "../src/dream.ts"

const CJK = "记忆插件会把项目内的长期事实写入本地索引并参与检索"

/** A dense CJK line (no spaces) with an identifier straddling the budget. */
function denseLine(max: number): string {
  const filler = CJK.repeat(40) // 1200 chars, no space at all
  const head = filler.slice(0, max - 4)
  return head + "tools/fixregex.py" + " 之后继续"
}

describe("summary.clipAtBoundary", () => {
  test("never ends inside an identifier when a dense CJK line hits the budget", () => {
    const max = 240
    const clipped = clipAtBoundary(denseLine(max), max)
    expect(clipped.endsWith(" …")).toBe(true)
    // The identifier straddles the cut: it must be gone entirely, not "tools/fixr".
    expect(clipped.includes("tools/fixr")).toBe(false)
    expect(/[0-9A-Za-z_.\-]$/.test(clipped.replace(/ ?…$/, ""))).toBe(false)
  })

  test("still prefers a real sentence boundary when one fits", () => {
    const text = "部署脚本统一走 Docker。 ".repeat(8) + "然后还有一些补充说明"
    const clipped = clipAtBoundary(text, 120)
    expect(clipped.endsWith("。")).toBe(true)
    expect(clipped.includes("…")).toBe(false)
  })

  test("leaves short text untouched", () => {
    expect(clipAtBoundary("短句", 120)).toBe("短句")
  })
})

describe("summary.repairSummary", () => {
  const entries = [
    { text: "项目脚本用 tools/fixregex.py 扫描未定义宏，再由 tools/assemble.py 装配。" },
    { text: "解码文本不足字数时会提前返回 EOS，最小词长约束 --min-chars 默认 2。" },
  ]

  test("repairs a model-written ellipsis that cuts a partial identifier", () => {
    const draft = [
      "# Memory Summary",
      "## Global Rules & Preferences",
      "- 已有 macros.py（扫描未定义宏）、tools/fixr …",
    ].join("\n")
    const repaired = repairSummary(draft, entries)
    expect(repaired.includes("tools/fixr")).toBe(false)
    const bullet = repaired.split("\n").find((line) => line.startsWith("- "))!
    // The line stops on a whole word ("tools"), never on the half-word ("fixr").
    expect(/([0-9A-Za-z_.\-]+)\s*…$/.exec(bullet)?.[1]).toBe("tools")
  })

  test("keeps a trailing word that really is a whole word in the store", () => {
    const draft = [
      "# Memory Summary",
      "## Environment & Infra Index",
      "- 生成器在解码文本不达标时直接返回 EOS …",
    ].join("\n")
    const repaired = repairSummary(draft, entries)
    expect(repaired).toContain("EOS")
  })

  test("completes an ellipsis bullet from the entry it truncated", () => {
    const draft = [
      "# Memory Summary",
      "## Global Rules & Preferences",
      "- 项目脚本用 tools/fixregex.py 扫描未定义宏 …",
    ].join("\n")
    const repaired = repairSummary(draft, entries)
    expect(repaired).toContain("tools/fixregex.py")
    expect(repaired.includes("fixregex.py 扫描未定义宏 …")).toBe(false)
  })

  test("a summary without ellipsis bullets is passed through unchanged", () => {
    const draft = "# Memory Summary\n## Gardening Stats\n- kept: 151\n- archived: 54"
    expect(repairSummary(draft, entries).trim()).toBe(draft)
  })
})
