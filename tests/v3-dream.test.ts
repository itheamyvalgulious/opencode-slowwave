// opencode-memory v3 — WRITE extraction guards + DREAM consolidation.
//
// The dream pass is the riskiest code in the plugin (it rewrites the whole
// store), so these tests pin the safety properties:
//   * deterministic pollution is archived, durable anchors are never touched,
//   * an unparseable gardening batch is KEPT (anti-wipe),
//   * a timeless rule is never archived on the model's word alone,
//   * multi-session distillation keeps each track's canonical projectID,
//   * the summary is never empty and the integrity check is enforced.
import { describe, expect, test } from "bun:test"

import { emptyStore, type Entry } from "../src/core.ts"
import { dreamSessions, dreamStore } from "../src/dream.ts"
import { dedupeOperations, looksLikePollution, renderTranscript } from "../src/write.ts"

function makeEntry(overrides: Partial<Entry> & { id: string; text: string }): Entry {
  return {
    category: "workflow",
    scope: "global",
    weight: 1,
    created: 1,
    lastSeen: 1,
    source: "dreamed",
    tier: "archival",
    status: "ACTIVE",
    ...overrides,
  }
}

const GARDENER_IDS = /\[([A-Za-z0-9_.:-]+)\] scope=/g

function fakeDreamLLM(options: { failGardener?: boolean; archiveEverything?: boolean } = {}) {
  const calls: string[] = []
  const callLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
    const system = req.messages[0]?.content ?? ""
    const user = req.messages[1]?.content ?? ""
    calls.push(system.slice(0, 40))
    if (system.includes("gardener")) {
      if (options.failGardener) throw new Error("provider down")
      const ids: string[] = []
      GARDENER_IDS.lastIndex = 0
      let match: RegExpExecArray | null
      while ((match = GARDENER_IDS.exec(user))) ids.push(match[1]!)
      const decisions = ids.map((id) => ({ id, action: options.archiveEverything ? "ARCHIVE" : "KEEP" }))
      return { content: JSON.stringify({ decisions }) }
    }
    if (system.includes("consolidate overlapping")) return { content: '{"merge":false}' }
    if (system.includes("SUMMARY.md")) {
      return {
        content:
          "# Memory Summary\n## Global Rules & Preferences\n- TeX 必须用 Docker TeX Live\n## Environment & Infra Index\n- 端口 7892\n## Per-Project Durable Knowledge\n### /dat/projects/demo\n- 规则\n## Gardening Stats\n- kept: 2\n- archived: 1",
      }
    }
    if (system.includes("long-term memory of a coding agent")) {
      if (user.includes("SESSION TITLE: 第一个会话")) {
        return {
          content: JSON.stringify({
            memories: [
              { action: "ADD", text: "该项目的 Docker 镜像 tag 固定为 texlive:2024（冒烟前不要升级）", scope: "project", category: "environment" },
            ],
          }),
        }
      }
      if (user.includes("SESSION TITLE: 第二个会话")) {
        return {
          content: JSON.stringify({
            memories: [
              { action: "ADD", text: "该项目必须用 pnpm 而不是 npm 安装依赖（package-lock 已废弃）", scope: "project", category: "environment" },
            ],
          }),
        }
      }
      return {
        content: JSON.stringify({
          memories: [
            { action: "ADD", text: "用户要求所有 TeX 编译走 Docker TeX Live，禁止本机安装", scope: "global", category: "preferences" },
          ],
        }),
      }
    }
    return { content: "{}" }
  }
  return { callLLM, calls }
}

async function fakeEmbed(texts: string[]): Promise<number[][]> {
  return texts.map((text) => [text.length % 7, (text.match(/TeX/g) ?? []).length, 0.5])
}

function baseStore(): Entry[] {
  return [
    makeEntry({ id: "keep-pref", text: "用户要求所有 TeX 编译走 Docker TeX Live，禁止本机安装", category: "preferences" }),
    makeEntry({ id: "keep-env", text: "端口 7892 是下载代理，只有 0.01 倍率节点", category: "environment" }),
    makeEntry({ id: "kill-status", text: "进行中：正在整理讲义的第 3 章", category: "status" }),
    makeEntry({ id: "kill-commit", text: "仓库整理已提交 commit 585e45e 并推送", category: "project" }),
    makeEntry({
      id: "leak-global",
      text: "LevelData.gd 与 LevelPlayer.gd 透传 solution 字段，交付于 /dat/projects/attr-gamejam/levels",
    }),
    makeEntry({ id: "keep-other-project", text: "该项目的 evaluate.py 用 4 折交叉验证", scope: "project", projectID: "/dat/projects/other" }),
  ]
}

describe("write.guards", () => {
  test("status journals, commit narration and verification noise are pollution", () => {
    expect(looksLikePollution("进行中：正在整理讲义", "other")).toBe(true)
    expect(looksLikePollution("已提交 commit 585e45e 并推送", "project")).toBe(true)
    expect(looksLikePollution("随便什么", "status")).toBe(true)
    expect(looksLikePollution("所有 TeX 编译都必须使用 Docker TeX Live 环境", "preferences")).toBe(false)
    expect(looksLikePollution("端口 7892 是下载代理，只有 0.01 倍率节点", "environment")).toBe(false)
  })

  test("same-batch restatements are dropped, distinct facts survive", () => {
    const out = dedupeOperations([
      { text: "端口 7892 是下载代理，只有 0.01 倍率节点可用", action: "ADD", category: "environment" },
      { text: "端口 7892 是下载代理，只有 0.01 倍率的节点可用", action: "UPDATE", category: "environment" },
      { text: "TeX 必须用 Docker TeX Live 编译", action: "ADD", category: "preferences" },
    ])
    expect(out).toHaveLength(2)
    expect(out[1]!.text).toContain("TeX")
  })

  test("the tiered transcript keeps user turns and marks truncation", () => {
    const turns = Array.from({ length: 40 }, (_, i) => ({
      role: i % 2 === 0 ? "user" : "assistant",
      text: (i % 2 === 0 ? "用户要求：" : "助手结论：") + "细节".repeat(200),
    }))
    const rendered = renderTranscript(turns, { maxChars: 3000 })
    expect(rendered.truncated).toBe(true)
    expect(rendered.text.startsWith("[TRUNCATED:")).toBe(true)
    expect(rendered.text).toContain("用户要求")
    expect(rendered.chars).toBeLessThanOrEqual(3000 + 240 + 260)
  })
})

describe("dream.dreamStore", () => {
  test("archives pollution, keeps durable rules and produces an honest summary", async () => {
    const { callLLM } = fakeDreamLLM()
    const result = await dreamStore(baseStore(), { callLLM, embed: fakeEmbed })
    const kept = new Set(result.kept_entries.map((e) => e.id))
    expect(kept.has("keep-pref")).toBe(true)
    expect(kept.has("keep-env")).toBe(true)
    expect(kept.has("keep-other-project")).toBe(true)
    expect(kept.has("kill-status")).toBe(false)
    expect(kept.has("kill-commit")).toBe(false)
    expect(result.meta.integrity_ok).toBe(true)
    expect(result.summary_text).toContain("Gardening Stats")
    expect(result.kept_entries.every((e) => e.scope === "global" || !!e.projectID)).toBe(true)
    expect(result.store.archived?.length).toBe(
      result.removed_or_archived_ids.length,
    )
  })

  test("never wipes the store when the gardener fails (anti-wipe)", async () => {
    const { callLLM } = fakeDreamLLM({ failGardener: true })
    const input = baseStore()
    const result = await dreamStore(input, { callLLM, embed: fakeEmbed })
    expect(result.meta.batch_failures).toBeGreaterThan(0)
    // Only deterministic pollution is gone; every durable entry survives.
    const kept = new Set(result.kept_entries.map((e) => e.id))
    expect(kept.has("keep-pref")).toBe(true)
    expect(kept.has("keep-env")).toBe(true)
    expect(kept.has("keep-other-project")).toBe(true)
    expect(result.kept_entries.length).toBeGreaterThanOrEqual(3)
  })

  test("a timeless rule is not archived on the model's word alone", async () => {
    const { callLLM } = fakeDreamLLM({ archiveEverything: true })
    const result = await dreamStore(baseStore(), { callLLM, embed: fakeEmbed })
    const kept = new Set(result.kept_entries.map((e) => e.id))
    // preferences/environment with concrete identifiers are protected.
    expect(kept.has("keep-pref")).toBe(true)
    expect(kept.has("keep-env")).toBe(true)
  })

  test("a store with no LLM still gardens deterministically and never empties", async () => {
    const result = await dreamStore(baseStore(), {})
    expect(result.kept_entries.length).toBeGreaterThan(0)
    expect(result.summary_text.length).toBeGreaterThan(0)
    expect(result.meta.integrity_ok).toBe(true)
  })
})

describe("dream.dreamSessions", () => {
  test("each session's facts keep its own canonical projectID", async () => {
    const { callLLM } = fakeDreamLLM()
    const tracks = [
      {
        session_id: "s1",
        title: "第一个会话",
        directory: "/home/ithea/projects/demo",
        canonical_directory: "/dat/projects/demo",
        turns: [{ role: "user", text: "请编译 TeX" }],
      },
      {
        session_id: "s2",
        title: "第二个会话",
        directory: "/home/ithea/projects/other",
        canonical_directory: "/dat/projects/other",
        turns: [{ role: "user", text: "请安装依赖" }],
      },
    ]
    const result = await dreamSessions(
      [makeEntry({ id: "seed", text: "端口 7892 是下载代理", category: "environment" })],
      tracks,
      { callLLM, embed: fakeEmbed },
    )
    const projectIDs = new Set(result.kept_entries.filter((e) => e.scope === "project").map((e) => e.projectID))
    expect(projectIDs.has("/dat/projects/demo")).toBe(true)
    expect(projectIDs.has("/dat/projects/other")).toBe(true)
    // No project entry may point at a directory outside the two tracks.
    for (const entry of result.kept_entries) {
      if (entry.scope !== "project") continue
      expect(["/dat/projects/demo", "/dat/projects/other"]).toContain(entry.projectID as string)
    }
    expect(result.meta.integrity_ok).toBe(true)
  })
})

// emptyStore is imported to prove the dream engine builds a REAL Store object.
describe("dream.store contract", () => {
  test("returns a version-2 store whose entries mirror kept_entries", async () => {
    const result = await dreamStore(baseStore(), {})
    const store = result.store
    expect(store.version).toBe(2)
    expect(store.entries.length).toBe(result.kept_entries.length)
    expect(emptyStore().version).toBe(2)
  })
})
