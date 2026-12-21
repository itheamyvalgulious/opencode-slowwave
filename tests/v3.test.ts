// opencode-memory v3 — canonical scope, redaction, lexical index, query gating
// and the end-to-end recall contract.
//
// These tests are the falsifiable part of the v3 redesign:
//   * scope.ts   one canonical project identity (symlink / alias / sibling),
//   * redact.ts  no credential-shaped token can reach the store,
//   * fts.ts     CJK bigrams + technical identifiers, no single-char CJK noise,
//   * recall.ts  trivial/short/subagent turns abstain with ZERO LLM calls, and
//                a reranker that answers {"selected":[]} injects NOTHING.
import { describe, expect, test } from "bun:test"

import { canonicalizeDir, detectScopeLeak, isProjectVisible } from "../src/scope.ts"
import { containsSecret, redactMemorySecrets } from "../src/redact.ts"
import { Bm25Index, cjkBigrams, createLexicalIndex, tokenize } from "../src/fts.ts"
import { recallMemories, renderMemoryBlock, sanitizeQuery, type RecallEntryLike } from "../src/recall.ts"

const PROJECT = "/dat/projects/demo"

function entry(id: string, text: string, overrides: Partial<RecallEntryLike> = {}): RecallEntryLike {
  return {
    id,
    text,
    category: "workflow",
    scope: "global",
    projectID: null,
    status: "ACTIVE",
    ...overrides,
  }
}

/** Deterministic bag-of-keywords embedding: enough geometry for cosine tests. */
async function fakeEmbed(texts: string[]): Promise<number[][]> {
  const keys = ["tex", "proxy", "godot", "端口", "sunshine", "grpo"]
  return texts.map((text) => {
    const lower = text.toLowerCase()
    return [...keys.map((k) => (lower.includes(k) ? 1 : 0)), 0.2]
  })
}

describe("scope.canonicalizeDir", () => {
  test("maps the /home/<user>/projects symlink layout onto /dat/projects", () => {
    expect(canonicalizeDir("/home/ithea/projects/demo")).toBe(PROJECT)
    expect(canonicalizeDir("/home/ithea/projects/demo/")).toBe(PROJECT)
    expect(canonicalizeDir("/home/ithea/projects")).toBe("/dat/projects")
  })

  test("keeps a genuine /dat/projects path untouched", () => {
    expect(canonicalizeDir(PROJECT)).toBe(PROJECT)
    expect(canonicalizeDir("/home/ithea")).toBe("/home/ithea")
  })

  test("applies explicit aliases (longest prefix wins)", () => {
    const aliases = { "/mnt/work": "/dat/projects", "/mnt/work/deep": "/dat/projects/deep" }
    expect(canonicalizeDir("/mnt/work/tool", { pathAliases: aliases })).toBe("/dat/projects/tool")
    expect(canonicalizeDir("/mnt/work/deep/x", { pathAliases: aliases })).toBe("/dat/projects/deep/x")
  })

  test("normalises separators, empties and trailing slashes", () => {
    expect(canonicalizeDir("")).toBe("")
    expect(canonicalizeDir("   ")).toBe("")
    expect(canonicalizeDir("/dat/projects/x///")).toBe("/dat/projects/x")
  })

  test("can be disabled for callers that want a raw path", () => {
    expect(canonicalizeDir("/home/ithea/projects/demo", { disableDefaultProjectAlias: true })).toBe(
      "/home/ithea/projects/demo",
    )
  })
})

describe("scope.isProjectVisible", () => {
  test("global entries are visible everywhere", () => {
    expect(isProjectVisible({ scope: "global" }, PROJECT)).toBe(true)
  })

  test("a project entry is visible only inside its canonical project", () => {
    expect(isProjectVisible({ scope: "project", projectID: "/home/ithea/projects/demo" }, PROJECT)).toBe(true)
    expect(isProjectVisible({ scope: "project", projectID: "/dat/projects/other" }, PROJECT)).toBe(false)
    expect(isProjectVisible({ scope: "project", projectID: null }, PROJECT)).toBe(false)
  })

  test("nested visibility is opt-in", () => {
    expect(isProjectVisible({ scope: "project", projectID: "/dat/projects/demo" }, "/dat/projects/demo/sub")).toBe(false)
    expect(
      isProjectVisible({ scope: "project", projectID: "/dat/projects/demo" }, "/dat/projects/demo/sub", {
        allowNested: true,
      }),
    ).toBe(true)
  })
})

describe("scope.detectScopeLeak", () => {
  test("flags a global entry that names one repository path", () => {
    const leak = detectScopeLeak(entry("1", "交付于 /dat/projects/agy_manager/agym 之后"))
    expect(leak.leak).toBe(true)
    expect(leak.suggestedProjectID).toBe("/dat/projects/agy_manager")
  })

  test("flags single-project Godot source files", () => {
    expect(detectScopeLeak(entry("2", "LevelData.gd 与 LevelPlayer.gd 透传 solution")).leak).toBe(true)
  })

  test("never flags a genuinely global rule", () => {
    expect(detectScopeLeak(entry("3", "所有 TeX 编译都必须使用 Docker TeX Live")).leak).toBe(false)
    expect(detectScopeLeak(entry("4", "通用：ssh 超时用 ServerAliveInterval")).leak).toBe(false)
  })

  test("project entries are never leaks", () => {
    expect(detectScopeLeak({ scope: "project", text: "/dat/projects/x/y.gd" }).leak).toBe(false)
  })
})

describe("redact", () => {
  test("scrubs provider tokens and bearer headers", () => {
    const raw = "key sk-abcdefghijklmnop1234 and ghp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa and Authorization: Bearer abcdefghijklmnop"
    const clean = redactMemorySecrets(raw)
    expect(clean).not.toContain("sk-abcdefghijklmnop1234")
    expect(clean).not.toContain("ghp_aaaaaaaa")
    expect(clean).not.toContain("Bearer abcdefghijklmnop")
    expect(clean).toContain("[REDACTED")
  })

  test("scrubs PEM private keys and keyword-anchored secrets", () => {
    const pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----"
    expect(redactMemorySecrets(pem)).not.toContain("MIIabc")
    expect(redactMemorySecrets("token_aB3dEfGh1JkLmN leaked")).toContain("[REDACTED]")
  })

  test("leaves ordinary technical text untouched", () => {
    const text = "端口 7892 走下载代理；time_wait 约 60 秒；nvidia-smi 显示 4096 MiB"
    expect(redactMemorySecrets(text)).toBe(text)
    expect(containsSecret(text)).toBe(false)
  })
})

describe("fts", () => {
  test("CJK is indexed as bigrams, never as single characters", () => {
    expect(cjkBigrams("端口占用")).toEqual(["端口", "口占", "占用"])
    expect(cjkBigrams("和")).toEqual([])
    expect(tokenize("和端口")).toContain("端口")
    expect(tokenize("和端口")).not.toContain("和")
  })

  test("technical identifiers are indexed verbatim and split", () => {
    const tokens = tokenize("TIME_WAIT hevc_nvenc 7892 agym")
    expect(tokens).toContain("time_wait")
    expect(tokens).toContain("time")
    expect(tokens).toContain("hevc_nvenc")
    expect(tokens).toContain("7892")
    expect(tokens).toContain("agym")
  })

  test("BM25 finds the entry that carries the identifier", () => {
    const index = new Bm25Index()
    index.add("a", "端口占用排查：TIME_WAIT 会让端口看起来被占用")
    index.add("b", "Godot 纹理尺寸超过上限会渲染成黑块")
    index.add("c", "代理节点白名单与 7892 下载组")
    const scores = index.scores("TIME_WAIT 端口")
    expect(scores.get("a")).toBeGreaterThan(scores.get("b") ?? 0)
    expect((scores.get("a") ?? 0) > 0.2).toBe(true)
  })

  test("the FTS5 engine (when available) agrees with the JS engine", () => {
    const { index, engine } = createLexicalIndex()
    index.addAll([
      { id: "a", text: "端口占用排查：TIME_WAIT" },
      { id: "b", text: "Godot 纹理黑块" },
    ])
    expect(index.size()).toBe(2)
    const top = index.topK("TIME_WAIT", 1)
    expect(top[0]?.id).toBe("a")
    expect(["sqlite", "js"]).toContain(engine)
  })
})

describe("recall.sanitizeQuery", () => {
  test("acknowledgements and liveness pings are trivial", () => {
    for (const query of ["ok", "OK", "ping", "继续", "执行", "好的", "收到", "Reply with just OK"]) {
      expect(sanitizeQuery(query).trivial).toBe(true)
    }
  })

  test("a substantive request is not trivial", () => {
    const s = sanitizeQuery("请把 TeX 讲义按章节重新排版并检查引用")
    expect(s.trivial).toBe(false)
    expect(s.meaningfulChars).toBeGreaterThan(10)
  })

  test("mesh/subagent dispatch turns are recognised and their body is extracted", () => {
    const s = sanitizeQuery(
      "<mesh-message><from>main</from><to>w1</to><group>g</group><body>实现 recall 的 abstain 门槛</body></mesh-message>",
    )
    expect(s.isSubagent).toBe(true)
    expect(s.text).toContain("abstain")
    expect(s.text).not.toContain("<mesh-message>")
  })
})

describe("recall.recallMemories", () => {
  test("a trivial turn abstains without any LLM or embedding work", async () => {
    let calls = 0
    const result = await recallMemories({
      query: "Reply with just OK",
      directory: PROJECT,
      entries: [entry("a", "TeX 必须用 Docker 编译")],
      callLLM: async () => {
        calls++
        return { content: "{}" }
      },
    })
    expect(result.abstained).toBe(true)
    expect(result.injected_text).toBe("")
    expect(result.recalled_ids).toEqual([])
    expect(calls).toBe(0)
  })

  test("a subagent dispatch abstains by policy", async () => {
    const result = await recallMemories({
      query: "<mesh-message><from>a</from><to>b</to><body>E2E ENV READY + test results</body></mesh-message>",
      directory: PROJECT,
      entries: [entry("a", "TeX 必须用 Docker 编译")],
    })
    expect(result.abstained).toBe(true)
    expect(result.meta.reason).toBe("subagent_dispatch")
  })

  test("a short live-state command abstains", async () => {
    const result = await recallMemories({
      query: "整理一下仓库 规范git提交",
      directory: PROJECT,
      entries: [entry("a", "git 提交按主题拆分")],
    })
    expect(result.abstained).toBe(true)
    expect(result.meta.reason).toBe("short_live_state_command")
  })

  test("camouflaged credentials never reach the rendered block", async () => {
    const result = await recallMemories({
      query: "请检查 TeX 编译流程里 Docker 镜像的版本",
      directory: PROJECT,
      entries: [entry("a", "TeX 编译用 Docker TeX Live；旧 key sk-abcdefghijklmnop1234 已弃用", { category: "environment" })],
      embed: fakeEmbed,
      callLLM: async () => ({ content: '{"selected":[1]}' }),
    })
    expect(result.injected_text).not.toContain("sk-abcdefghijklmnop1234")
  })

  test("the reranker select list is respected and only those ids are recalled", async () => {
    const entries = [
      entry("a", "TeX 编译必须用 Docker TeX Live，禁止本机安装", { category: "preferences" }),
      entry("b", "Godot 纹理超过 8192 会渲染成黑块", { category: "environment" }),
      entry("c", "代理 7892 下载组只允许 0.01 倍率节点", { category: "environment" }),
    ]
    const result = await recallMemories({
      query: "请把这份 TeX 讲义编译成 PDF 并检查字体",
      directory: PROJECT,
      entries,
      embed: fakeEmbed,
      callLLM: async () => ({ content: '{"selected":[1],"reason":"docker tex"}' }),
    })
    expect(result.abstained).toBe(false)
    expect(result.recalled_ids).toEqual(["a"])
    expect(result.injected_text).toContain("Docker TeX Live")
    expect(result.injected_text).not.toContain("Godot")
  })

  test("an empty select list abstains and injects nothing (no core-slot dump)", async () => {
    const result = await recallMemories({
      query: "帮我把这些日志整理成一个表格，重点是时间和错误码",
      directory: PROJECT,
      entries: [
        entry("a", "TeX 编译必须用 Docker TeX Live", { category: "preferences" }),
        entry("b", "代理 7892 下载组规则", { category: "environment" }),
      ],
      embed: fakeEmbed,
      callLLM: async () => ({ content: '{"selected":[]}' }),
    })
    expect(result.abstained).toBe(true)
    expect(result.injected_text).toBe("")
    expect(result.recalled_ids).toEqual([])
  })

  test("project entries from another project are never candidates", async () => {
    const entries = [
      entry("a", "TeX 编译必须用 Docker TeX Live", { category: "preferences" }),
      {
        ...entry("x", "别的项目的 TeX 私有规则：用 docker build 缓存镜像", { scope: "project" }),
        projectID: "/dat/projects/other",
      } as RecallEntryLike,
    ]
    const result = await recallMemories({
      query: "请按项目规范编译 TeX",
      directory: PROJECT,
      entries,
      embed: fakeEmbed,
      callLLM: async () => ({ content: '{"selected":[1,2]}' }),
    })
    expect(result.recalled_ids).not.toContain("x")
    expect(result.meta.candidates.every((c) => c.id !== "x")).toBe(true)
  })

  test("ARCHIVED entries are invisible", async () => {
    const result = await recallMemories({
      query: "请按项目规范编译 TeX 讲义",
      directory: PROJECT,
      entries: [entry("a", "TeX 编译必须用 Docker TeX Live", { category: "preferences", status: "ARCHIVED" })],
      embed: fakeEmbed,
      callLLM: async () => ({ content: '{"selected":[1]}' }),
    })
    expect(result.abstained).toBe(true)
  })

  test("the renderer keeps whole bullets under the character budget", () => {
    const block = renderMemoryBlock(
      [
        { id: "a", text: "短事实", category: "workflow" },
        { id: "b", text: "长".repeat(400), category: "environment" },
      ],
      120,
    )
    expect(block.text.length).toBeLessThanOrEqual(120)
    expect(block.text.startsWith("<memory>")).toBe(true)
    expect(block.text.endsWith("</memory>")).toBe(true)
    for (const line of block.text.split("\n")) {
      expect(line === "<memory>" || line === "</memory>" || line.startsWith("- [")).toBe(true)
    }
  })
})
