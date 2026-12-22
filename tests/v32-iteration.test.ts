// v3.2 iteration regression tests:
//   * chunked exhaustive write extraction + deterministic merge/rank/scope guard
//   * D1 conservative clustering (no over-pruning) + in-place rescope
//   * D2 merge restoration (focused same-project pairs, anchor preservation,
//     provenance) + deterministic scope isolation
//   * rescope direction guard on project-specific / unmapped repo entries
import { describe, expect, test } from "bun:test"

import type { Entry } from "../src/core.ts"
import { dreamSessions, dreamStore, goldenAnchors, mergeableClusters } from "../src/dream.ts"
import {
  concreteAnchorCount,
  dedupeOperations,
  extractMemories,
  rankOperations,
  splitTranscriptChunks,
} from "../src/write.ts"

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
    sensitivity: "normal",
    ...overrides,
  }
}

const GARDENER_IDS = /\[([A-Za-z0-9_.:-]+)\] scope=/g

function gardenerKeep(user: string): string {
  const ids: string[] = []
  GARDENER_IDS.lastIndex = 0
  let match: RegExpExecArray | null
  while ((match = GARDENER_IDS.exec(user))) ids.push(match[1]!)
  return JSON.stringify({ decisions: ids.map((id) => ({ id, action: "KEEP" })) })
}

/* ------------------------------------------------------------------ */
/* Write: chunking, merge, ranking, scope stamping                     */
/* ------------------------------------------------------------------ */

describe("write chunked extraction", () => {
  test("long transcripts split into 2..4 consecutive chunks covering head and tail", () => {
    const turns = Array.from({ length: 40 }, (_, i) => ({
      role: i % 2 === 0 ? "user" : "assistant",
      text: `turn-${i}-marker ` + "细节说明".repeat(160),
    }))
    const split = splitTranscriptChunks(turns)
    expect(split.chunks.length).toBeGreaterThanOrEqual(2)
    expect(split.chunks.length).toBeLessThanOrEqual(4)
    expect(split.chunks[0]).toContain("turn-0-marker")
    expect(split.chunks[split.chunks.length - 1]).toContain("turn-39-marker")
    for (const chunk of split.chunks) expect(chunk.length).toBeLessThanOrEqual(14000 + 240)
    const short = splitTranscriptChunks([
      { role: "user", text: "短会话" },
      { role: "assistant", text: "短回答" },
    ])
    expect(short.chunks).toHaveLength(1)
  })

  test("extractMemories runs one LLM call per chunk, merges near-dups onto richer text, keeps <=8 distinct ops, stamps project scope", async () => {
    const turns = Array.from({ length: 36 }, (_, i) => ({
      role: i % 2 === 0 ? "user" : "assistant",
      text: `第${i}轮 ` + "会话内容".repeat(180),
    }))
    const calls: Array<{ prompt: string; cacheKey?: string }> = []
    const ruleTexts = Array.from({ length: 5 }, (_, i) =>
      `规则 ${i}：脚本 script_${i}.py 使用参数 --mode-${i} 绑定端口 ${2100 + i}，属于模块 ${["alpha", "beta", "gamma", "delta", "epsilon"][i]} 的独立约束`,
    )
    const callLLM = async (req: any) => {
      const system = String(req.messages?.[0]?.content ?? "")
      const prompt = String(req.messages?.[1]?.content ?? "")
      calls.push({ prompt, cacheKey: req.cacheKey })
      if (system.includes("You curate the FINAL")) {
        const curated = [
          { action: "ADD", text: "端口 7892 是下载代理，只有 0.01 倍率节点可用（补充说明）", scope: "global", category: "environment" },
          { action: "ADD", text: "`.gitignore` 父目录忽略后内部 `!` 反排除无效（/dat/projects/cfd 的 advisor_diag 白名单失败）", scope: "global", category: "workflow" },
          { action: "ADD", text: "使用 type() 填长正文会错行，改用剪贴板或脚本一次性写入", scope: "global", category: "workflow" },
          ...ruleTexts.map((text, i) => ({ action: "ADD", text, scope: "project", category: "workflow", i })),
        ]
        return { content: JSON.stringify({ memories: curated }) }
      }
      const chunkMatch = /\(chunk (\d+) of (\d+)\)/.exec(prompt)
      const chunk = chunkMatch ? Number(chunkMatch[1]) : 1
      const memories =
        chunk === 1
          ? [
              { action: "ADD", text: "端口 7892 是下载代理，只有 0.01 倍率节点可用", scope: "global", category: "environment" },
              { action: "ADD", text: "端口 7892 是下载代理，只有 0.01 倍率节点可用（补充说明）", scope: "global", category: "environment" },
              { action: "ADD", text: "`.gitignore` 父目录忽略后内部 `!` 反排除无效（/dat/projects/cfd 的 advisor_diag 白名单失败）", scope: "global", category: "workflow" },
              { action: "ADD", text: "进行中：正在整理第 3 章", scope: "global", category: "other" },
            ]
          : [
              { action: "ADD", text: "使用 type() 填长正文会错行", scope: "global", category: "workflow" },
              { action: "ADD", text: "使用 type() 填长正文会错行，改用剪贴板或脚本一次性写入", scope: "global", category: "workflow" },
              ...ruleTexts.map((text) => ({
                action: "ADD",
                text,
                scope: "project",
                category: "workflow",
              })),
            ]
      return { content: JSON.stringify({ memories }) }
    }
    const track = {
      session_id: "s-chunk",
      title: "chunk test",
      directory: "/home/ithea/projects/cfd",
      canonical_directory: "/dat/projects/cfd",
      turns,
    }
    const res = await extractMemories({
      track,
      entries: [],
      directory: "/home/ithea/projects/cfd",
      callLLM,
      embed: null,
    })
    expect(calls.length).toBeGreaterThanOrEqual(2)
    expect(calls.length).toBeLessThanOrEqual(4)
    expect(res.llm_calls).toBe(calls.length)
    expect(res.meta.chunks).toBe(calls.length - 1)
    // Every chunk prompt is distinct and carries a stable cache key.
    expect(new Set(calls.map((c) => c.cacheKey)).size).toBe(calls.length)
    const again: string[] = []
    await extractMemories({
      track,
      entries: [],
      directory: "/home/ithea/projects/cfd",
      callLLM: async (req: any) => {
        again.push(String(req.cacheKey))
        return { content: '{"memories":[]}' }
      },
      embed: null,
    })
    expect(again.slice(0, res.meta.chunks)).toEqual(calls.slice(0, res.meta.chunks).map((c) => c.cacheKey))
    // Default maxOutputOps raised to 8.
    expect(res.operations.length).toBe(8)
    expect(res.meta.max_output_ops).toBe(8)
    // Near-duplicate keeps the richer (longer) variant, never both.
    const texts = res.operations.map((o) => o.text)
    expect(texts.some((t) => t.includes("改用剪贴板或脚本一次性写入"))).toBe(true)
    expect(texts.filter((t) => t.includes("填长正文会错行"))).toHaveLength(1)
    expect(texts.filter((t) => t.includes("7892 是下载代理"))).toHaveLength(1)
    // Repo-specific lesson phrased as global is deterministically stamped project.
    const gitignore = res.operations.find((o) => o.text.includes(".gitignore"))
    expect(gitignore).toBeTruthy()
    expect(gitignore!.scope).toBe("project")
    expect(gitignore!.projectID).toBe("/dat/projects/cfd")
    // Pollution filtered, no duplicate normalized texts.
    expect(res.meta.dropped_pollution).toBeGreaterThanOrEqual(1)
    expect(texts.some((t) => t.includes("进行中"))).toBe(false)
    expect(new Set(texts.map((t) => t.replace(/\s+/g, "").toLowerCase())).size).toBe(texts.length)
  })

  test("rankOperations prefers distinct anchored/user rules and de-duplicates variants", () => {
    const ops = [
      { text: "端口 7892 是下载代理，只有 0.01 倍率节点可用", action: "ADD" as const, category: "environment" },
      { text: "7892 下载代理只允许 0.01 倍率节点", action: "ADD" as const, category: "environment" },
      { text: "用户禁止把 7892 下载组切到非下载专用节点，也不得擅自走 TUN", action: "ADD" as const, category: "preferences" },
      { text: "Waydroid 镜像只有 x86 ABI，用 waydroid_script 安装 libndk ARM 翻译层", action: "ADD" as const, category: "environment" },
      { text: "也许大概可能有什么问题", action: "ADD" as const, category: "other" },
    ]
    const ranked = rankOperations(ops, 3)
    expect(ranked).toHaveLength(3)
    expect(ranked.some((o) => o.text.includes("用户禁止"))).toBe(true)
    expect(ranked.some((o) => o.text.includes("libndk"))).toBe(true)
    expect(ranked.some((o) => o.text.includes("也许"))).toBe(false)
    // At most one variant of the 7892 download-proxy rule.
    expect(ranked.filter((o) => o.text.includes("下载代理")).length).toBe(1)
  })

  test("extractMemories salvages single-quoted JSON fields instead of dropping the chunk", async () => {
    const callLLM = async () => ({
      content:
        '{"memories":[' +
        '{"action":"ADD","text":"端口 7892 是下载代理，只有 0.01 倍率节点可用","scope":"global","category":"environment"},' +
        '{"action":"ADD","text":"本机 Mihomo TUN 接管 192.168.0.0/16，探测须绕过 TUN 从 enp3s0 直发",\'scope\':\'global\',\'category\':\'environment\'}' +
        "]}",
    })
    const res = await extractMemories({
      track: {
        session_id: "s-loose",
        title: "loose json",
        directory: "/dat/projects/demo",
        canonical_directory: "/dat/projects/demo",
        turns: [{ role: "user", text: "排查端口和 TUN" }],
      },
      entries: [],
      directory: "/dat/projects/demo",
      callLLM,
      embed: null,
    })
    expect(res.operations).toHaveLength(2)
    expect(res.operations.some((o) => o.text.includes("Mihomo TUN"))).toBe(true)
  })

  test("curation pass drops unsupported/noisy candidates and rejects invented anchors", async () => {
    const callLLM = async (req: any) => {
      const system = String(req.messages?.[0]?.content ?? "")
      if (system.includes("You curate the FINAL")) {
        return {
          content: JSON.stringify({
            memories: [
              { action: "ADD", text: "所有 TeX 编译都必须使用 Docker TeX Live 环境", scope: "global", category: "preferences" },
              { action: "ADD", text: "本机端口 99999 上运行着未知服务，必须关闭", scope: "global", category: "environment" },
            ],
          }),
        }
      }
      return {
        content: JSON.stringify({
          memories: [
            { action: "ADD", text: "所有 TeX 编译都必须使用 Docker TeX Live 环境", scope: "global", category: "preferences" },
            { action: "ADD", text: "Waydroid 会话运行在 DESKTOP:10，其中已安装 Dragon Raja，桌面可见图标", scope: "project", category: "environment" },
          ],
        }),
      }
    }
    const res = await extractMemories({
      track: {
        session_id: "s-curate",
        title: "curate",
        directory: "/dat/projects/demo",
        canonical_directory: "/dat/projects/demo",
        turns: [{ role: "user", text: "所有 TeX 编译都必须使用 Docker TeX Live 环境" }],
      },
      entries: [],
      directory: "/dat/projects/demo",
      callLLM,
      embed: null,
    })
    expect(res.llm_calls).toBe(2)
    expect(res.operations.map((o) => o.text)).toEqual(["所有 TeX 编译都必须使用 Docker TeX Live 环境"])
  })

  test("dedupeOperations keeps the richer near-duplicate text", () => {
    const out = dedupeOperations([
      { text: "逐字 type() 填长正文会错行", action: "ADD", category: "workflow" },
      {
        text: "逐字 type() 填长正文会错行（实测 Gmail 2 次返工），改用剪贴板一次性写入",
        action: "ADD",
        category: "workflow",
      },
    ])
    expect(out).toHaveLength(1)
    expect(out[0]!.text).toContain("剪贴板")
    expect(concreteAnchorCount(out[0]!.text)).toBeGreaterThan(0)
  })
})

/* ------------------------------------------------------------------ */
/* Dream D1: no over-pruning, in-place rescope, identical-anchor merge */
/* ------------------------------------------------------------------ */

describe("dream D1 conservative merge + in-place rescope", () => {
  test("identical-anchor near-duplicates merge, superset-anchor pairs and related topics do not", async () => {
    const base = {
      category: "workflow" as const,
      scope: "global" as const,
      weight: 1,
      created: 1,
      lastSeen: 1,
      tier: "archival" as const,
      status: "ACTIVE" as const,
      sensitivity: "normal" as const,
      source: "dreamed" as const,
    }
    const entries = [
      makeEntry({ ...base, id: "g1", text: "从官网 mailto 拿到的招聘邮箱可能是失效地址：J0075 Seldon 的 careers 邮箱退信，投递后必须查退信确认送达" }),
      makeEntry({ ...base, id: "g2", text: "从官网 mailto 链接拿到的招聘邮箱可能是失效地址：实测 J0075 Seldon 的 careers 邮箱发信后退信，投递后必须查退信确认送达" }),
      // Superset anchors (extra number/identifier): NOT a D1 duplicate.
      makeEntry({ ...base, id: "s1", text: "在共享浏览器环境 handoff-apply 测试 Gmail 凭证注入时 credential_apply 会覆盖已有标签页" }),
      makeEntry({ ...base, id: "s2", text: "共享 handoff 环境测试凭证 credential_apply 必须新开标签页，Tab 2 的登录页曾被覆盖" }),
    ]
    const mergeCalls: string[] = []
    const callLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
      const system = req.messages[0]?.content ?? ""
      const user = req.messages[1]?.content ?? ""
      if (system.includes("gardener")) return { content: gardenerKeep(user) }
      if (system.includes("consolidate overlapping")) {
        mergeCalls.push(user)
        return {
          content: JSON.stringify({
            merge: true,
            text: "从官网 mailto 拿到的招聘邮箱可能是失效地址：J0075 Seldon 的 careers 邮箱退信，投递后必须查退信确认送达",
          }),
        }
      }
      return { content: "{}" }
    }
    const fakeEmbed = async (texts: string[]) =>
      texts.map((t) => (t.includes("Seldon") ? [1, 0, 0] : t.includes("credential_apply") ? [0, 1, 0] : [0, 0, 1]))
    const result = await dreamStore(entries, { callLLM, embed: fakeEmbed })
    // Only the identical-anchor pair was clustered/merged; the superset pair stays intact.
    expect(mergeCalls).toHaveLength(1)
    expect(result.meta.cluster_merges).toBe(1)
    expect(result.kept_entries.map((e) => e.id).sort()).toEqual(["g2", "s1", "s2"])
    expect(result.removed_or_archived_ids).toEqual(["g1"])
  })

  test("hard RESCOPE mutates scope in place and keeps the entry id (no deletion / over-pruning)", async () => {
    const entries = [
      makeEntry({
        id: "newapi",
        text: "new-api 部署在 /home/ithea/Apps/newapi（Docker 容器，端口 3000），仅 ithea 管理员",
        category: "environment",
        scope: "global",
      }),
      makeEntry({
        id: "attr",
        text: "attr-gamejam《属性炼金》原型交付于 /home/ithea/attr-gamejam，运行 cli_vocab.py --auto 10",
        category: "project",
        scope: "global",
      }),
    ]
    const callLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
      const system = req.messages[0]?.content ?? ""
      const user = req.messages[1]?.content ?? ""
      if (system.includes("gardener")) return { content: gardenerKeep(user) }
      return { content: "{}" }
    }
    const result = await dreamStore(entries, { callLLM })
    const kept = new Map(result.kept_entries.map((e) => [e.id, e]))
    expect(kept.get("newapi")?.scope).toBe("project")
    expect(kept.get("newapi")?.projectID).toBe("/home/ithea/Apps/newapi")
    expect(kept.get("attr")?.scope).toBe("project")
    expect(kept.get("attr")?.projectID).toBe("/home/ithea/attr-gamejam")
    expect(result.removed_or_archived_ids).toEqual([])
    expect(result.meta.rescoped.sort()).toEqual(["attr", "newapi"])
    expect(result.kept_entries.some((e) => e.id.endsWith("-rescoped"))).toBe(false)
  })
})

/* ------------------------------------------------------------------ */
/* Dream D2: merge restoration + scope isolation                       */
/* ------------------------------------------------------------------ */

describe("dream D2 merge restoration + isolation", () => {
  test("mergeableClusters pairs same-project overlaps and never crosses projects", () => {
    const entries = [
      makeEntry({ id: "a1", text: "cfd 仓库大产物不入 git，rigid_mixed 与 neural_hbm/runs 仅本地保留", scope: "project", projectID: "/dat/projects/cfd", category: "workflow" }),
      makeEntry({ id: "a2", text: "cfd 仓库大产物不进 git，rigid_mixed 与 neural_hbm/runs 只保留本地并写 .gitignore", scope: "project", projectID: "/dat/projects/cfd", category: "workflow" }),
      makeEntry({ id: "b1", text: "cfd 仓库大产物不入 git，rigid_mixed 与 neural_hbm/runs 仅本地保留", scope: "project", projectID: "/dat/projects/rl", category: "workflow" }),
    ]
    const vectors = new Map<string, number[]>([
      ["a1", [1, 0]],
      ["a2", [1, 0.01]],
      ["b1", [1, 0]],
    ])
    const clusters = mergeableClusters(entries as any, vectors, 0.72, 10)
    expect(clusters).toHaveLength(1)
    expect(clusters[0]!.ids.slice().sort()).toEqual(["a1", "a2"])
    for (const c of clusters) expect(c.ids.includes("b1")).toBe(false)
  })

  test("dreamSessions synthesizes overlapping same-project entries, preserves anchors/provenance, and eliminates out-of-scope leaks", async () => {
    const seed = [
      // Out-of-scope project entry -> archived.
      makeEntry({
        id: "foreign",
        text: "foreign 项目的发布流程使用 rsync",
        scope: "project",
        projectID: "/dat/projects/foreign",
        category: "workflow",
      }),
      // Global project-specific leaks -> archived or rescoped to a tracked project.
      makeEntry({
        id: "godot",
        text: "关卡设计项目（Godot 方块模拟）：LevelData.gd 与 LevelPlayer.gd 透传 solution 字段",
        scope: "global",
        category: "environment",
      }),
      makeEntry({
        id: "deictic",
        text: "该项目的新版本要求每个显式宏内的方块类型、朝向都相同",
        scope: "global",
        category: "decisions",
      }),
      makeEntry({
        id: "cfd-pdf",
        text: "CFD 交付 PDF 正文实际嵌入 NotoSerifCJKjp-Regular/Bold，须改用 ttc 的 SC face 重编译",
        scope: "global",
        category: "environment",
      }),
      // Same-project complementary pair to synthesize.
      makeEntry({
        id: "gitignore-a",
        text: "cfd 仓库约 4.6 GB 大产物不入 git，写入 .gitignore 并仅本地保留",
        scope: "project",
        projectID: "/dat/projects/cfd",
        category: "decisions",
        source: "explicit",
        weight: 4,
        sourceSessionID: "ses_keep",
      }),
      makeEntry({
        id: "gitignore-b",
        text: "cfd 仓库的 rigid_mixed/influence_matrix_C.mat 与 neural_hbm/runs 不进 git，仅本地保留",
        scope: "project",
        projectID: "/dat/projects/cfd",
        category: "decisions",
        weight: 1,
      }),
    ]
    const tracks = [
      {
        session_id: "t-cfd",
        title: "cfd session",
        directory: "/dat/projects/cfd",
        canonical_directory: "/dat/projects/cfd",
        turns: [{ role: "user", text: "整理 cfd 仓库并规范提交" }],
      },
    ]
    const mergedText =
      "cfd 仓库约 4.6 GB 大产物不入 git，写入 .gitignore 仅本地保留；rigid_mixed/influence_matrix_C.mat 与 neural_hbm/runs 也不进 git"
    const callLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
      const system = req.messages[0]?.content ?? ""
      const user = req.messages[1]?.content ?? ""
      if (system.includes("gardener")) return { content: gardenerKeep(user) }
      if (system.includes("consolidate overlapping")) return { content: JSON.stringify({ merge: true, text: mergedText }) }
      if (system.includes("SUMMARY.md")) {
        return {
          content:
            "# Memory Summary\n## Global Rules & Preferences\n- TeX 走 Docker\n## Environment & Infra Index\n- cfd\n## Per-Project Durable Knowledge\n### /dat/projects/cfd\n- 大产物不入 git\n## Gardening Stats\n- kept: 2\n- archived: 4\n- merged: 1\n- duplicates_removed: 0",
        }
      }
      if (system.includes("long-term memory of a coding agent")) {
        return {
          content: JSON.stringify({
            memories: [
              {
                action: "ADD",
                text: "用户要求 cfd 仓库不自动 push，等明确指示再推到 origin/master",
                scope: "project",
                category: "workflow",
              },
            ],
          }),
        }
      }
      return { content: "{}" }
    }
    const fakeEmbed = async (texts: string[]) =>
      texts.map((t) => (t.includes("大产物") || t.includes("influence_matrix") ? [1, 0.01, 0] : [0, 1, 0.2]))
    const result = await dreamSessions(seed, tracks, { callLLM, embed: fakeEmbed })
    const kept = new Map(result.kept_entries.map((e) => [e.id, e]))
    // Out-of-scope and single-project globals are gone; tracked-project global is rescoped.
    expect(kept.has("foreign")).toBe(false)
    expect(kept.has("godot")).toBe(false)
    expect(kept.has("deictic")).toBe(false)
    expect(kept.get("cfd-pdf")?.scope).toBe("project")
    expect(kept.get("cfd-pdf")?.projectID).toBe("/dat/projects/cfd")
    // Same-project pair merged with anchors + provenance preserved.
    expect(result.merged_or_synthesized.length).toBeGreaterThanOrEqual(1)
    expect(result.merged_or_synthesized[0]).toBe(mergedText)
    const mergedEntry = kept.get("gitignore-a")!
    expect(mergedEntry.text).toBe(mergedText)
    expect(mergedEntry.source).toBe("explicit")
    expect(mergedEntry.weight).toBe(4)
    expect(mergedEntry.sourceSessionID).toBe("ses_keep")
    expect(kept.has("gitignore-b")).toBe(false)
    // Anchor retention guard: all member anchors survive in the merged text.
    const anchors = goldenAnchors(
      "cfd 仓库约 4.6 GB 大产物不入 git，写入 .gitignore 并仅本地保留",
    )
    for (const a of anchors) expect(mergedText.toLowerCase()).toContain(a)
    // All kept project entries belong to the distilled track's project.
    for (const entry of result.kept_entries) {
      if (entry.scope === "project") expect(entry.projectID).toBe("/dat/projects/cfd")
    }
  })

  test("merge is rejected when the synthesized text would drop a golden anchor", async () => {
    const seed = [
      makeEntry({
        id: "p1",
        text: "端口 7892 是下载代理，只允许 0.01 倍率节点",
        scope: "project",
        projectID: "/dat/projects/cfd",
        category: "environment",
      }),
      makeEntry({
        id: "p2",
        text: "7892 下载代理仅允许 0.01 倍率节点，禁止切到其他节点",
        scope: "project",
        projectID: "/dat/projects/cfd",
        category: "environment",
      }),
    ]
    const callLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
      const system = req.messages[0]?.content ?? ""
      const user = req.messages[1]?.content ?? ""
      if (system.includes("gardener")) return { content: gardenerKeep(user) }
      if (system.includes("consolidate overlapping")) return { content: '{"merge":true,"text":"下载代理只允许专用节点"}' }
      if (system.includes("SUMMARY.md")) {
        return {
          content:
            "# Memory Summary\n## Global Rules & Preferences\n- x\n## Environment & Infra Index\n- y\n## Per-Project Durable Knowledge\n### /dat/projects/cfd\n- z\n## Gardening Stats\n- kept: 2\n- archived: 0\n- merged: 0\n- duplicates_removed: 0",
        }
      }
      if (system.includes("long-term memory of a coding agent")) return { content: '{"memories":[]}' }
      return { content: "{}" }
    }
    const fakeEmbed = async (texts: string[]) => texts.map(() => [1, 0, 0])
    const result = await dreamSessions(seed, [
      {
        session_id: "t-cfd",
        title: "cfd",
        directory: "/dat/projects/cfd",
        canonical_directory: "/dat/projects/cfd",
        turns: [{ role: "user", text: "端口 7892 怎么配" }],
      },
    ], { callLLM, embed: fakeEmbed })
    expect(result.merged_or_synthesized).toHaveLength(0)
    expect(result.kept_entries.map((e) => e.id).sort()).toEqual(["p1", "p2"])
  })

  test("rescope guard refuses project -> global for project-specific text even on a mapped project", async () => {
    const entries = [
      makeEntry({
        id: "mapped-specific",
        text: "LevelData.gd 透传 solution 字段，所有关卡必须走真实游戏路径验证",
        category: "decisions",
        scope: "project",
        projectID: "/dat/projects/demo",
      }),
      makeEntry({
        id: "universal",
        text: "所有 TeX 编译都必须使用 Docker TeX Live 环境",
        category: "workflow",
        scope: "project",
        projectID: "/dat/projects/demo",
      }),
    ]
    const callLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
      const system = req.messages[0]?.content ?? ""
      const user = req.messages[1]?.content ?? ""
      if (system.includes("gardener")) {
        const ids = [...user.matchAll(/^\[([^\]]+)\] scope=/gm)].map((m) => m[1])
        return {
          content: JSON.stringify({ decisions: ids.map((id) => ({ id, action: "RESCOPE", scope: "global" })) }),
        }
      }
      return { content: "{}" }
    }
    const result = await dreamStore(entries, { callLLM })
    const specific = result.kept_entries.find((e) => e.id === "mapped-specific")
    expect(specific?.scope).toBe("project")
    expect(result.meta.rescoped).not.toContain("mapped-specific")
    const universal = result.kept_entries.find((e) => e.id === "universal")
    expect(universal?.scope).toBe("global")
    expect(result.meta.rescoped).toContain("universal")
  })
})
