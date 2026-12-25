// v3.2.0 production-fix regression suite.
//
// Covers every P0+P1 fix from the production audit:
//   1. FTS5 saturating calibration (raw/(raw+k)) + real host-store CFD replay
//   2. Reranker abstain / timeout / error / parse-error semantics + telemetry
//   3. Generous timeouts + profile dim / maxChars / cooldown / wrapper handling
//   4. applyConsolidation: no SUMMARY overwrite, project scope default, dedup
//   5. Scope leaks (deictic, /home/<user>/<repo>, single-engagement) + D1 merge
//   6. ACP hot-reload first-turn detection, abstain marker, transient retries
//   7. Locked read-merge-write state persistence + bounded injector state
import { afterAll, describe, expect, test } from "bun:test"
import fs from "node:fs"
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

const tempDir = await mkdtemp(join(tmpdir(), "opencode-memory-v32-"))
process.env.OPENCODE_MEMORY_DIR = tempDir
process.env.OPENCODE_MEMORY_AUTO = "0"
for (const key of [
  "OPENCODE_MEMORY_RERANK",
  "OPENCODE_MEMORY_RERANK_TIMEOUT_MS",
  "OPENCODE_MEMORY_HOOK_TIMEOUT_MS",
  "OPENCODE_MEMORY_EMBED_TIMEOUT_MS",
  "OPENCODE_MEMORY_EMBEDDING_TIMEOUT_MS",
  "OPENCODE_MEMORY_DEBUG",
  "OPENCODE_MEMORY_MIN_CONSOLIDATION_INTERVAL_MS",
  "OPENCODE_MEMORY_EMBEDDING_PROVIDER",
  "OPENCODE_MEMORY_EMBEDDING_FALLBACK",
  "OPENCODE_MEMORY_EMBEDDING_PROFILES",
  "OPENCODE_MEMORY_EMBEDDING_URL",
  "OPENCODE_MEMORY_EMBEDDING_MODEL",
  "OPENCODE_MEMORY_DREAM_MODEL",
  "OPENCODE_MEMORY_RERANK_MODEL",
  "OPENCODE_MEMORY_DREAM_MODEL",
]) {
  delete process.env[key]
}

const config = await import("../src/config.ts")
const fts = await import("../src/fts.ts")
const embed = await import("../src/embed.ts")
const recall = await import("../src/recall.ts")
const core = await import("../src/core.ts")
const scope = await import("../src/scope.ts")
const dream = await import("../src/dream.ts")
const acp = await import("../src/acp.ts")
const storeMod = await import("../src/store.ts")
const timeoutMod = await import("../src/timeout.ts")

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))
const FIXTURE = join(import.meta.dir, "fixtures", "host-store.json")
const CHILD = join(import.meta.dir, "v32-plugin-child.ts")

/** Run a plugin/store scenario in an isolated child process with its own DATA_DIR. */
function runChild(scenario: string, extraEnv: Record<string, string> = {}): any {
  const dir = join(tempDir, "child-" + scenario + "-" + Math.random().toString(36).slice(2, 8))
  const proc = Bun.spawnSync([process.execPath, CHILD, scenario], {
    env: { ...process.env, OPENCODE_MEMORY_DIR: dir, OPENCODE_MEMORY_AUTO: "0", ...extraEnv },
    cwd: join(import.meta.dir, ".."),
    stdout: "pipe",
    stderr: "pipe",
  })
  const stdout = proc.stdout.toString()
  const line = stdout.split("\n").find((l) => l.startsWith("V32_RESULT "))
  if (!line) {
    throw new Error(
      "child " + scenario + " failed rc=" + proc.exitCode + "\n" + stdout + "\n" + proc.stderr.toString(),
    )
  }
  return JSON.parse(line.slice("V32_RESULT ".length))
}
const fixtureStore = JSON.parse(fs.readFileSync(FIXTURE, "utf8")) as { entries: RecallEntryLike[] }

type RecallEntryLike = Parameters<typeof recall.recallMemories>[0]["entries"][number]
type AnyEntry = Record<string, any>

afterAll(async () => {
  await rm(tempDir, { recursive: true, force: true })
})

function rentry(id: string, text: string, overrides: Partial<RecallEntryLike> = {}): RecallEntryLike {
  return {
    id,
    text,
    category: "environment",
    scope: "global",
    projectID: null,
    status: "ACTIVE",
    sensitivity: "normal",
    weight: 3,
    lastSeen: Date.now(),
    ...overrides,
  }
}

/** Deterministic embedding: identical vector => cosine 1 for every pair. */
const sameVec = async (texts: string[]): Promise<number[][]> => texts.map(() => [1, 0, 0, 0.1])

async function captureWarnings<T>(fn: () => Promise<T>): Promise<{ result: T; warnings: string[] }> {
  const warnings: string[] = []
  const original = console.warn
  console.warn = (...args: unknown[]) => {
    warnings.push(args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" "))
  }
  try {
    const result = await fn()
    return { result, warnings }
  } finally {
    console.warn = original
  }
}

function makeDreamEntry(overrides: Partial<AnyEntry> & { id: string; text: string }): AnyEntry {
  return {
    category: "environment",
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

/* ================================================================== */
/* 1. FTS5 saturating calibration + real host store fixture           */
/* ================================================================== */

describe("v3.2 FTS5 saturating calibration", () => {
  test("single generic CJK bigram never scores 1.0; multi-term rare matches approach 0.7-0.95", () => {
    const { index, engine } = fts.createLexicalIndex({ engine: "auto" })
    expect(engine).toBe("sqlite")
    const docs: Array<{ id: string; text: string }> = []
    for (let i = 0; i < 200; i++) {
      const generic = i < 15 ? " 端口占用排查" : ""
      docs.push({ id: "d" + i, text: `通用软件工程条目 ${i} 网络配置说明${generic}` })
    }
    docs.push({
      id: "rare",
      text: "quantum flux capacitor calibration unicorn protocol",
    })
    index.addAll(docs)

    const genericScores = index.scores("端口")
    const bestGeneric = Math.max(...genericScores.values())
    expect(bestGeneric).toBeGreaterThan(0.05)
    expect(bestGeneric).toBeLessThan(0.31)
    expect(bestGeneric).not.toBe(1)

    const rareScores = index.scores("quantum flux capacitor calibration unicorn protocol")
    const rareScore = rareScores.get("rare") ?? 0
    expect(rareScore).toBeGreaterThan(0.7)
    expect(rareScore).toBeLessThan(0.96)
    expect(rareScore).toBeGreaterThan(bestGeneric * 2)
    ;(index as unknown as { close?: () => void }).close?.()
  })

  test("recall meta.lexical_engine reports sqlite-fts5 (never none)", async () => {
    const result = await recall.recallMemories({
      query: "what is the preferred TeX compiler configuration in this repo",
      directory: "/dat/projects/demo",
      entries: [rentry("a", "TeX must be compiled through Docker TeX Live")],
      embed: sameVec,
      callLLM: null,
      opts: { rerank: false, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(result.meta.lexical_engine).toBe("sqlite-fts5")
    expect(result.meta.lexical_engine).not.toBe("none")
    expect(typeof result.meta.embed_ms).toBe("number")
    expect(typeof result.meta.rerank_ms).toBe("number")
    expect(result.meta).toHaveProperty("rerank_status")
    expect(result.meta).toHaveProperty("embed_provider_used")
  })

  test("real host store fixture: CFD query ranks CFD entries above pixel/gamejam be2deca0 & ed4e5757", async () => {
    const entries = fixtureStore.entries
    const beId = entries.find((e) => e.id.startsWith("be2deca0"))!.id
    const edId = entries.find((e) => e.id.startsWith("ed4e5757"))!.id
    const query = "请复核 CFD 讲义第三部分的收敛性内容并检查引用与排版"

    const { index, engine } = fts.createLexicalIndex({ engine: "auto" })
    expect(engine).toBe("sqlite")
    index.addAll(entries.map((e) => ({ id: e.id, text: e.text })))
    const scores = index.scores(query)
    const ranked = [...scores.entries()].sort((a, b) => b[1] - a[1])
    const topScore = ranked[0]?.[1] ?? 0
    expect(topScore).toBeGreaterThan(0.6)
    expect(topScore).toBeLessThan(1)
    const topEntry = entries.find((e) => e.id === ranked[0]?.[0])
    expect(topEntry?.text).toContain("CFD")
    const beScore = scores.get(beId) ?? 0
    const edScore = scores.get(edId) ?? 0
    expect(beScore).toBeLessThan(topScore)
    expect(beScore).toBeLessThan(0.4)
    expect(edScore).toBeLessThan(topScore)
    ;(index as unknown as { close?: () => void }).close?.()

    const result = await recall.recallMemories({
      query,
      directory: "/dat/projects/cfd",
      entries,
      callLLM: null,
      opts: { rerank: false, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(result.meta.lexical_engine).toBe("sqlite-fts5")
    expect(result.abstained).toBe(false)
    expect(result.recalled_ids.length).toBeGreaterThan(0)
    expect(result.recalled_ids).not.toContain(beId)
    expect(result.recalled_ids).not.toContain(edId)
    const candidates = result.meta.candidates
    const cfdIndex = candidates.findIndex((c) => {
      const entry = entries.find((e) => e.id === c.id)
      return !!entry && /CFD|cfd/.test(entry.text)
    })
    const beIndex = candidates.findIndex((c) => c.id === beId)
    const edIndex = candidates.findIndex((c) => c.id === edId)
    expect(cfdIndex).toBeGreaterThanOrEqual(0)
    expect(beIndex === -1 || cfdIndex < beIndex).toBe(true)
    expect(edIndex === -1 || cfdIndex < edIndex).toBe(true)
    expect(candidates[0]!.status_leak).toBe(false)
  })
})

/* ================================================================== */
/* 2. Reranker explicit abstain / failure abstain / telemetry         */
/* ================================================================== */

describe("v3.2 reranker abstain semantics and telemetry", () => {
  const entries = [
    rentry("a", "TeX must be compiled with Docker TeX Live to keep fonts consistent", {
      category: "environment",
    }),
    rentry("b", "The deployment proxy on port 7892 only uses 0.01 multiplier nodes", {
      category: "environment",
    }),
  ]
  const longQuery = "请帮我把这份 LaTeX 讲义按照学校模板重新排版并检查参考文献引用是否完整"

  test("explicit {\"selected\":[]} is respected (no fallback resurrection)", async () => {
    const result = await recall.recallMemories({
      query: longQuery,
      directory: "/dat/projects/demo",
      entries,
      embed: sameVec,
      callLLM: async () => ({ content: '{"selected":[]}' }),
      opts: { rerank: true, minSubstantiveChars: 6, now: Date.now(), embedProvider: "fake-provider" },
    })
    expect(result.abstained).toBe(true)
    expect(result.injected_text).toBe("")
    expect(result.recalled_ids).toEqual([])
    expect(result.meta.reason).toBe("llm_abstained")
    expect(result.meta.rerank_used).toBe(true)
    expect(result.meta.rerank_status).toBe("abstain")
    expect(result.meta.llm_calls).toBe(1)
    expect(result.meta.embed_provider_used).toBe("fake-provider")
    expect(result.meta.embed_ms).toBeGreaterThanOrEqual(0)
    expect(result.meta.rerank_ms).toBeGreaterThanOrEqual(0)
  })

  test("reranker timeout abstains, sets meta, and warns always (no deterministic fallback)", async () => {
    const { result, warnings } = await captureWarnings(() =>
      recall.recallMemories({
        query: longQuery,
        directory: "/dat/projects/demo",
        entries,
        embed: sameVec,
        callLLM: () => timeoutMod.withTimeout(new Promise<never>(() => {}), 25, "recall llm call"),
        opts: { rerank: true, minSubstantiveChars: 6, now: Date.now() },
      }),
    )
    expect(result.abstained).toBe(true)
    expect(result.injected_text).toBe("")
    expect(result.recalled_ids).toEqual([])
    expect(result.meta.rerank_used).toBe(false)
    expect(result.meta.rerank_status).toBe("timeout")
    expect(result.meta.rerank_error).toContain("timed out")
    expect(result.meta.rerank_ms).toBeGreaterThanOrEqual(20)
    expect(warnings.length).toBeGreaterThan(0)
    expect(warnings.join("\n")).toContain("reranker")
    expect(warnings.join("\n")).toContain("elapsed_ms")
  })

  test("reranker error abstains with rerank_status=error and always-visible warn", async () => {
    const { result, warnings } = await captureWarnings(() =>
      recall.recallMemories({
        query: longQuery,
        directory: "/dat/projects/demo",
        entries,
        embed: sameVec,
        callLLM: async () => {
          throw new Error("provider 503 unavailable")
        },
        opts: { rerank: true, minSubstantiveChars: 6, now: Date.now() },
      }),
    )
    expect(result.abstained).toBe(true)
    expect(result.recalled_ids).toEqual([])
    expect(result.meta.rerank_used).toBe(false)
    expect(result.meta.rerank_status).toBe("error")
    expect(result.meta.rerank_error).toContain("provider 503")
    expect(result.meta.rerank_ms).toBeGreaterThanOrEqual(0)
    expect(warnings.join("\n")).toContain("provider 503")
  })

  test("unparseable reranker output abstains with rerank_status=parse_error", async () => {
    const { result, warnings } = await captureWarnings(() =>
      recall.recallMemories({
        query: longQuery,
        directory: "/dat/projects/demo",
        entries,
        embed: sameVec,
        callLLM: async () => ({ content: "sorry, I cannot decide that" }),
        opts: { rerank: true, minSubstantiveChars: 6, now: Date.now() },
      }),
    )
    expect(result.abstained).toBe(true)
    expect(result.recalled_ids).toEqual([])
    expect(result.meta.rerank_used).toBe(false)
    expect(result.meta.rerank_status).toBe("parse_error")
    expect(result.meta.rerank_error).toBeTruthy()
    expect(result.meta.llm_calls).toBe(1)
    expect(warnings.join("\n")).toContain("unparseable")
  })

  test("successful rerank populates timing telemetry and selects the requested entry", async () => {
    const result = await recall.recallMemories({
      query: longQuery,
      directory: "/dat/projects/demo",
      entries,
      embed: sameVec,
      callLLM: async () => ({ content: '{"selected":[1],"reason":"docker tex"}' }),
      opts: { rerank: true, minSubstantiveChars: 6, now: Date.now(), embedProvider: () => "provider-fn" },
    })
    expect(result.abstained).toBe(false)
    expect(result.recalled_ids).toEqual(["a"])
    expect(result.meta.rerank_used).toBe(true)
    expect(result.meta.rerank_status).toBe("ok")
    expect(result.meta.llm_calls).toBe(1)
    expect(result.meta.rerank_ms).toBeGreaterThanOrEqual(0)
    expect(result.meta.embed_provider_used).toBe("provider-fn")
    expect(result.meta.lexical_engine).toBe("sqlite-fts5")
  })

  test("deterministic selector (rerank:false) requires strong dense+lexical or hits+lexical", async () => {
    const fillers = Array.from({ length: 40 }, (_, i) => rentry("f" + i, `office plants weekend hiking trails note ${i}`))
    const target = rentry("t", "docker texlive sandbox compiler", {
      scope: "project",
      projectID: "/dat/projects/demo",
    })
    const pool = [...fillers, target]
    const result = await recall.recallMemories({
      query: "docker texlive sandbox compiler",
      directory: "/dat/projects/demo",
      entries: pool,
      embed: sameVec,
      callLLM: null,
      opts: { rerank: false, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(result.abstained).toBe(false)
    expect(result.recalled_ids).toEqual(["t"])
    expect(result.meta.rerank_status).toBe("disabled")
    expect(result.meta.rerank_ms).toBe(0)

    // Dense strong but lexical below 0.25 => rejects.
    const denseOnly = await recall.recallMemories({
      query: "docker texlive sandbox compiler",
      directory: "/dat/projects/demo",
      entries: [rentry("x", "unrelated office plants note", { scope: "project", projectID: "/dat/projects/demo" })],
      embed: sameVec,
      callLLM: null,
      opts: { rerank: false, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(denseOnly.abstained).toBe(true)
    expect(denseOnly.meta.reason).toBe("no_strong_candidate")

    // Strong lexical hits >=2 + lexical >=0.55 without dense passes.
    const fillers2 = Array.from({ length: 80 }, (_, i) => rentry("g" + i, `office plants weekend hiking trails note ${i}`))
    const target2 = rentry("t2", "docker texlive sandbox compiler quantum flux", {
      scope: "project",
      projectID: "/dat/projects/demo",
    })
    const lexOnly = await recall.recallMemories({
      query: "docker texlive sandbox compiler quantum flux",
      directory: "/dat/projects/demo",
      entries: [...fillers2, target2],
      callLLM: null,
      opts: { rerank: false, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(lexOnly.abstained).toBe(false)
    expect(lexOnly.recalled_ids).toEqual(["t2"])
  })

  test("deterministic selector requires >=2 distinct meaningful query tokens", async () => {
    const fillers = Array.from({ length: 40 }, (_, i) => rentry("h" + i, `office plants weekend hiking trails note ${i}`))
    const target = rentry("t3", "docker texlive sandbox compiler", {
      scope: "project",
      projectID: "/dat/projects/demo",
    })
    const result = await recall.recallMemories({
      query: "docker docker docker docker docker",
      directory: "/dat/projects/demo",
      entries: [...fillers, target],
      embed: sameVec,
      callLLM: null,
      opts: { rerank: false, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(result.abstained).toBe(true)
    expect(result.meta.reason).toBe("no_strong_candidate")
  })

  test("recall strips a <memory>...</memory> envelope before embedding and FTS", async () => {
    const seen: string[][] = []
    const capturingEmbed = async (texts: string[]) => {
      seen.push(texts)
      return texts.map(() => [1, 0, 0])
    }
    const result = await recall.recallMemories({
      query: "<memory>\n- [environment] CFD old noise fact\n</memory>\n\n请帮我把 TeX 讲义编译成 PDF 并检查字体",
      directory: "/dat/projects/demo",
      entries: [rentry("a", "TeX 讲义必须用 Docker TeX Live 编译")],
      embed: capturingEmbed,
      callLLM: async () => ({ content: '{"selected":[1]}' }),
      opts: { rerank: true, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(result.meta.sanitized_query).not.toContain("<memory>")
    expect(result.meta.sanitized_query).not.toContain("old noise fact")
    expect(result.meta.sanitized_query).toContain("TeX")
    expect(seen[0]![0]).not.toContain("<memory>")
    expect(seen[0]![0]).not.toContain("old noise fact")
  })
})

/* ================================================================== */
/* 3. Generous timeouts, config options, embedder robustness         */
/* ================================================================== */

describe("v3.2 configuration and embedder robustness", () => {
  test("defaults are generous and auto-grow hookTimeoutMs to cover embed+rerank", () => {
    const cfg = config.resolveRuntimeConfig({}, {})
    expect(cfg.embedTimeoutMs).toBe(10000)
    expect(cfg.rerankTimeoutMs).toBe(20000)
    expect(cfg.hookTimeoutMs).toBe(32000)
    expect(cfg.debug).toBe(false)
    expect(cfg.minConsolidationIntervalMs).toBe(120000)

    const grown = config.resolveRuntimeConfig({ embedTimeoutMs: 15000, rerankTimeoutMs: 25000 }, {})
    expect(grown.embedTimeoutMs).toBe(15000)
    expect(grown.rerankTimeoutMs).toBe(25000)
    expect(grown.hookTimeoutMs).toBeGreaterThanOrEqual(15000 + 25000 + 2000)

    // An explicit lower user hookTimeoutMs is respected.
    const explicit = config.resolveRuntimeConfig({ hookTimeoutMs: 6000 }, {})
    expect(explicit.hookTimeoutMs).toBe(6000)
    const envExplicit = config.resolveRuntimeConfig({}, { OPENCODE_MEMORY_HOOK_TIMEOUT_MS: "7000" })
    expect(envExplicit.hookTimeoutMs).toBe(7000)
  })

  test("PluginOptions / parsePluginOptions / env expose embedTimeoutMs, rerankTimeoutMs, hookTimeoutMs, debug", () => {
    const options = config.parsePluginOptions({
      embedTimeoutMs: 11000,
      rerankTimeoutMs: 21000,
      hookTimeoutMs: 34000,
      debug: true,
    })
    expect(options.embedTimeoutMs).toBe(11000)
    expect(options.rerankTimeoutMs).toBe(21000)
    expect(options.hookTimeoutMs).toBe(34000)
    expect(options.debug).toBe(true)
    const cfg = config.resolveRuntimeConfig(options, {})
    expect(cfg.embedTimeoutMs).toBe(11000)
    expect(cfg.rerankTimeoutMs).toBe(21000)
    expect(cfg.hookTimeoutMs).toBe(34000)
    expect(cfg.debug).toBe(true)

    const fromEnv = config.resolveRuntimeConfig(
      {},
      {
        OPENCODE_MEMORY_EMBED_TIMEOUT_MS: "12000",
        OPENCODE_MEMORY_RERANK_TIMEOUT_MS: "22000",
        OPENCODE_MEMORY_HOOK_TIMEOUT_MS: "36000",
        OPENCODE_MEMORY_DEBUG: "1",
      },
    )
    expect(fromEnv.embedTimeoutMs).toBe(12000)
    expect(fromEnv.rerankTimeoutMs).toBe(22000)
    expect(fromEnv.hookTimeoutMs).toBe(36000)
    expect(fromEnv.debug).toBe(true)

    // Legacy embeddingTimeoutMs alias still works.
    const legacy = config.resolveRuntimeConfig({ embeddingTimeoutMs: 9000 }, {})
    expect(legacy.embedTimeoutMs).toBe(9000)
  })

  test("store lock retry budget is ~10s", () => {
    expect(storeMod.LOCK_WAIT_BUDGET_MS).toBe(10000)
  })

  test("opencode-go profile preserves dim 3072 and auto-populates dim for custom OpenAI profiles", async () => {
    const cfg = config.resolveRuntimeConfig({}, {})
    expect(cfg.embeddingProfiles["opencode-go"]!.dim).toBe(3072)
    expect(cfg.embeddingProfiles["local-ollama"]!.dim).toBe(1024)

    const cacheFile = join(tempDir, "dim", "embeddings.json")
    const fetchImpl = (async (input: any, init: any) => {
      const body = JSON.parse(String(init?.body ?? "{}"))
      if (String(input).includes("/embeddings")) {
        const n = Array.isArray(body.input) ? body.input.length : 1
        return new Response(
          JSON.stringify({
            data: Array.from({ length: n }, (_, i) => ({
              index: i,
              embedding: new Array(3072).fill(0.1),
            })),
          }),
        )
      }
      return new Response(JSON.stringify({ embeddings: [[0.1, 0.2, 0.3]] }))
    }) as unknown as typeof fetch

    const go = embed.createProfiledEmbedder(
      { embeddingProvider: "opencode-go", embeddingProfiles: cfg.embeddingProfiles },
      { fetchImpl, cacheFile },
    )
    expect(go.describe?.().dim).toBe(3072)
    const out = await go.embed(["dim probe"])
    expect(out[0]!.length).toBe(3072)
    const file = JSON.parse(await readFile(embed.profileCacheFile(cacheFile, "opencode-go"), "utf8"))
    expect(file.dim).toBe(3072)

    // Custom OpenAI profile with dim omitted auto-populates from first vector.
    const customCache = join(tempDir, "dim", "custom.json")
    const custom = embed.createProfiledEmbedder(
      {
        embeddingProvider: "custom-openai",
        embeddingProfiles: {
          "custom-openai": { type: "openai", url: "https://example.invalid/v1/embeddings", model: "m", auth: "none" },
        },
      },
      { fetchImpl, cacheFile: customCache },
    )
    expect(custom.describe?.().dim).toBeUndefined()
    const customOut = await custom.embed(["custom probe"])
    expect(customOut[0]!.length).toBe(3072)
    expect(custom.describe?.().dim).toBe(3072)
  })

  test("cache key honors custom maxChars instead of hardcoded 350", async () => {
    const cacheBase = join(tempDir, "maxchars", "embeddings.json")
    let calls = 0
    const fetchImpl = (async (_url: any, init: any) => {
      calls++
      const body = JSON.parse(String(init?.body ?? "{}"))
      return new Response(
        JSON.stringify({ embeddings: (body.input as string[]).map(() => [1, 2, 3]) }),
      )
    }) as unknown as typeof fetch
    const embedder = embed.createEmbedder({
      type: "ollama",
      profile: "p-max",
      model: "m-max",
      maxChars: 20,
      dim: 3,
      cacheFile: cacheBase,
      fetchImpl,
      retries: 0,
    })
    const textA = "abcdefghijklmnopqrst-AAA-different-tail"
    const textB = "abcdefghijklmnopqrst-BBB-another-tail"
    const first = await embedder.embed([textA, textB])
    expect(calls).toBe(1)
    expect(first[0]).toEqual([1, 2, 3])
    expect(first[1]).toEqual([1, 2, 3])
    const cachePath = embed.profileCacheFile(cacheBase, "p-max")
    const file = JSON.parse(await readFile(cachePath, "utf8"))
    const keys = Object.keys(file.vectors)
    expect(keys).toEqual([embed.namespacedEmbeddingKey("p-max", "m-max", textA, 20)])
    expect(file.vectors[keys[0]!].t.length).toBe(20)
  })

  test("cache ignores/prunes vectors whose length mismatches dim", async () => {
    const cacheBase = join(tempDir, "mismatch", "embeddings.json")
    const cachePath = embed.profileCacheFile(cacheBase, "p-mis")
    await mkdir(join(tempDir, "mismatch"), { recursive: true })
    const goodKey = embed.namespacedEmbeddingKey("p-mis", "m-mis", "good")
    const badKey = embed.namespacedEmbeddingKey("p-mis", "m-mis", "bad")
    await writeFile(
      cachePath,
      JSON.stringify({
        model: "m-mis",
        dim: 3,
        updatedAt: 1,
        vectors: {
          [goodKey]: { t: "good", v: [1, 2, 3] },
          [badKey]: { t: "bad", v: [1, 2, 3, 4] },
        },
      }),
    )
    const fetchImpl = (async () => new Response("{}", { status: 500 })) as unknown as typeof fetch
    const embedder = embed.createEmbedder({
      type: "ollama",
      profile: "p-mis",
      model: "m-mis",
      dim: 3,
      cacheFile: cacheBase,
      fetchImpl,
      retries: 0,
    })
    expect(embedder.cached(["good"])[0]).toEqual([1, 2, 3])
    expect(embedder.cached(["bad"])[0]).toEqual([])
    embedder.flush()
    const pruned = JSON.parse(await readFile(cachePath, "utf8"))
    expect(Object.keys(pruned.vectors)).toEqual([goodKey])
  })

  test("embedder strips/skips <memory> wrappers before HTTP or cache", async () => {
    const inputs: string[][] = []
    const fetchImpl = (async (_url: any, init: any) => {
      const body = JSON.parse(String(init?.body ?? "{}"))
      inputs.push(body.input)
      return new Response(JSON.stringify({ embeddings: body.input.map(() => [0.5, 0.5]) }))
    }) as unknown as typeof fetch
    const cacheFile = join(tempDir, "wrapper", "embeddings.json")
    const embedder = embed.createEmbedder({
      type: "ollama",
      model: "m",
      dim: 2,
      cache: true,
      cacheFile,
      fetchImpl,
      retries: 0,
      cooldownMs: 50,
    })
    const out = await embedder.embed([
      "<memory>\n- old injected fact\n</memory>",
      "<memory>\n- injected envelope\n</memory>\n\nreal user text",
    ])
    expect(out[0]).toEqual([])
    expect(out[1]!.length).toBe(2)
    expect(inputs[0]).toEqual(["real user text"])
    const cache = JSON.parse(await readFile(embed.profileCacheFile(cacheFile, undefined), "utf8"))
    expect(Object.keys(cache.vectors).length).toBe(1)
    expect(JSON.stringify(cache)).not.toContain("<memory>")
  })

  test("embedder recovers from lexical lock-out after cooldown", async () => {
    let fail = true
    let calls = 0
    const fetchImpl = (async (_url: any, init: any) => {
      calls++
      if (fail) return new Response("down", { status: 503 })
      const body = JSON.parse(String(init?.body ?? "{}"))
      return new Response(JSON.stringify({ embeddings: body.input.map(() => [0.1, 0.2, 0.3]) }))
    }) as unknown as typeof fetch
    const logs: string[] = []
    const embedder = embed.createEmbedder({
      type: "ollama",
      dim: 3,
      cache: false,
      fetchImpl,
      maxConsecutiveFailures: 1,
      cooldownMs: 30,
      retries: 0,
      timeoutMs: 2000,
      log: (msg) => logs.push(msg),
    })
    const first = await embedder.embed(["recover me"])
    expect(first).toEqual([[]])
    expect(embedder.mode()).toBe("lexical")
    // During cooldown no network call is attempted.
    const during = await embedder.embed(["recover me"])
    expect(during).toEqual([[]])
    const callsDuring = calls
    expect(callsDuring).toBe(1)
    await sleep(45)
    fail = false
    const recovered = await embedder.embed(["recover me"])
    expect(recovered[0]!.length).toBe(3)
    expect(embedder.mode()).toBe("ollama")
    expect(calls).toBeGreaterThan(callsDuring)
  })

  test("cache flush is dirty-gated and atomic", async () => {
    const cacheFile = join(tempDir, "dirty", "cache.json")
    const cache = embed.createEmbedCache({ file: cacheFile, model: "m", dim: 2, profile: "p" })
    // No data -> flush must not create/touch a file.
    cache.flush()
    expect(fs.existsSync(cache.profileCacheFile?.(cacheFile, "p") ?? embed.profileCacheFile(cacheFile, "p"))).toBe(false)
    cache.put("alpha", [1, 2])
    cache.flush()
    const path = embed.profileCacheFile(cacheFile, "p")
    expect(fs.existsSync(path)).toBe(true)
    expect(fs.existsSync(path + ".tmp")).toBe(false)
    // Remove the file: a clean cache flush must NOT recreate it.
    fs.rmSync(path)
    cache.flush()
    expect(fs.existsSync(path)).toBe(false)
    cache.put("beta", [3, 4])
    cache.flush()
    expect(fs.existsSync(path)).toBe(true)
    const parsed = JSON.parse(fs.readFileSync(path, "utf8"))
    expect(Object.keys(parsed.vectors).length).toBe(2)
  })

  test("profiled embedder gives primary 75% and fallback a 2500ms floor; live recall retries=1", async () => {
    let primaryCalls = 0
    let fallbackCalls = 0
    const fetchImpl = (async (input: any, init: any) => {
      const url = String(input)
      if (url.startsWith("https://opencode.ai")) {
        primaryCalls++
        await sleep(320)
        return new Response("upstream unavailable", { status: 503 })
      }
      fallbackCalls++
      await sleep(450)
      const body = JSON.parse(String(init?.body ?? "{}"))
      return new Response(
        JSON.stringify({
          embeddings: (body.input as string[]).map(() => new Array(1024).fill(0.01)),
        }),
      )
    }) as unknown as typeof fetch
    const profiles = config.resolveEmbeddingProfiles({}).profiles
    const profiled = embed.createProfiledEmbedder(
      {
        embeddingProvider: "opencode-go",
        embeddingFallback: "local-ollama",
        embeddingProfiles: profiles,
        embedTimeoutMs: 400,
      },
      {
        fetchImpl,
        cacheFile: join(tempDir, "budget", "embeddings.json"),
        requestTimeoutMs: 2000,
        retries: 0,
      },
    )
    const started = Date.now()
    const out = await profiled.embedForRecall(["live query", "cold entry"], { timeoutMs: 400, syncBudget: 2 })
    const elapsed = Date.now() - started
    expect(primaryCalls).toBeGreaterThanOrEqual(1)
    expect(fallbackCalls).toBeGreaterThanOrEqual(1)
    // Fallback slept 450ms: only the 2500ms floor keeps it alive after the
    // primary consumed 75% (300ms) of the 400ms budget.
    expect(elapsed).toBeGreaterThanOrEqual(650)
    expect(elapsed).toBeLessThan(2500)
    expect(out[0]!.length).toBe(1024)

    // Default live-recall retries: 1 => at most 2 HTTP attempts on failure.
    let attempts = 0
    const failingFetch = (async () => {
      attempts++
      return new Response("nope", { status: 503 })
    }) as unknown as typeof fetch
    const failing = embed.createProfiledEmbedder(
      { embeddingProvider: "local-ollama", embeddingProfiles: profiles },
      { fetchImpl: failingFetch, cache: false },
    )
    const failed = await failing.embed(["x"])
    expect(failed).toEqual([[]])
    expect(attempts).toBe(2)
  })
})

/* ================================================================== */
/* 4. applyConsolidation + state merge                                */
/* ================================================================== */

describe("v3.2 consolidation and state integrity", () => {
  test("applyConsolidation NEVER overwrites store.summary", () => {
    const store = core.emptyStore()
    store.summary = "SUMMARY.md owned by memory_dream"
    store.entries = [
      {
        id: "e1",
        text: "The user's favorite color is green.",
        category: "preferences",
        scope: "global",
        weight: 3,
        created: 1,
        lastSeen: 1,
        source: "explicit",
        tier: "core",
        status: "ACTIVE",
        sensitivity: "normal",
      },
    ]
    core.applyConsolidation(
      store,
      {
        new: [{ text: "The user prefers TypeScript over JavaScript.", category: "preferences" }],
        summary: "overwritten by auto consolidation",
      },
      undefined,
    )
    expect(store.summary).toBe("SUMMARY.md owned by memory_dream")
    expect(store.entries).toHaveLength(2)
  })

  test("auto-extracted entries default to project scope when projectID is known; only clean cross-project rules stay global", () => {
    const a = core.emptyStore()
    core.applyConsolidation(
      a,
      { new: [{ text: "package.json 使用 pnpm 锁文件管理依赖", category: "project" }] },
      "/dat/projects/demo",
    )
    expect(a.entries[0]!.scope).toBe("project")
    expect(a.entries[0]!.projectID).toBe("/dat/projects/demo")

    // Explicit global request with a deictic phrase is coerced to project.
    const b = core.emptyStore()
    core.applyConsolidation(
      b,
      { new: [{ text: "该项目使用 Vite 构建前端产物", category: "workflow", scope: "global" }] },
      "/dat/projects/demo",
    )
    expect(b.entries[0]!.scope).toBe("project")
    expect(b.entries[0]!.projectID).toBe("/dat/projects/demo")

    // Project path marker in global request is coerced to project.
    const c = core.emptyStore()
    core.applyConsolidation(
      c,
      { new: [{ text: "交付产物位于 /home/ithea/attr-gamejam/dist", category: "workflow", scope: "global" }] },
      "/dat/projects/demo",
    )
    expect(c.entries[0]!.scope).toBe("project")

    // Clean cross-project rule/environment fact may remain global.
    const d = core.emptyStore()
    core.applyConsolidation(
      d,
      {
        new: [
          {
            text: "所有 TeX 编译都必须使用 Docker TeX Live 环境",
            category: "environment",
            scope: "global",
          },
        ],
      },
      "/dat/projects/demo",
    )
    expect(d.entries[0]!.scope).toBe("global")
    expect(d.entries[0]!.projectID).toBeUndefined()
  })

  test("applyConsolidation passes pathAliases to consolidationEntries and only matches ACTIVE entries", () => {
    const base = {
      category: "environment",
      scope: "project" as const,
      projectID: "/dat/projects/demo",
      weight: 1,
      created: 1,
      lastSeen: 1,
      source: "dreamed" as const,
      tier: "archival" as const,
      status: "ACTIVE" as const,
      sensitivity: "normal" as const,
    }
    const store = core.emptyStore()
    store.entries = [
      { ...base, id: "active1", text: "端口 7892 是下载代理，只有 0.01 倍率节点" },
      { ...base, id: "tomb", text: "旧规则 A 已废弃", status: "SUPERSEDED" },
      {
        ...base,
        id: "conf",
        text: "冲突规则 B",
        source: "explicit",
        status: "CONFLICTED",
        conflictEvidence: "older evidence",
      },
    ]
    core.applyConsolidation(
      store,
      {
        new: [
          { text: "端口 7892 为下载代理，只允许 0.01 倍率的节点", category: "environment", scope: "project" },
          { text: "旧规则 A 已废弃", category: "environment", scope: "project" },
        ],
        update: [{ id: "conf", text: "hijacked conflicted" }],
        delete: ["conf"],
      },
      "/home/tester/projects/demo",
      100,
      undefined,
      { pathAliases: { "/home/tester/projects": "/dat/projects" } },
    )
    // Active entry matched through alias + CN paraphrase dedup (no duplicate).
    const active = store.entries.filter((e) => e.id === "active1")
    expect(active).toHaveLength(1)
    expect(active[0]!.text).toContain("只允许")
    expect(active[0]!.weight).toBeGreaterThan(1)
    // SUPERSEDED tombstone was NOT matched/refreshed: a fresh active copy lands.
    const tomb = store.entries.find((e) => e.id === "tomb")!
    expect(tomb.status).toBe("SUPERSEDED")
    expect(store.entries.filter((e) => e.text === "旧规则 A 已废弃").length).toBe(2)
    // CONFLICTED entry was neither updated nor deleted.
    const conf = store.entries.find((e) => e.id === "conf")!
    expect(conf.status).toBe("CONFLICTED")
    expect(conf.text).toBe("冲突规则 B")
  })

  test("dedup merges CN/EN paraphrases and optional vector cosine >= 0.85", () => {
    const base = {
      category: "environment",
      scope: "global" as const,
      weight: 1,
      created: 1,
      lastSeen: 1,
      source: "dreamed" as const,
      tier: "archival" as const,
      status: "ACTIVE" as const,
      sensitivity: "normal" as const,
    }
    const cn = core.emptyStore()
    cn.entries = [{ ...base, id: "cn1", text: "端口 7892 是下载代理，只有 0.01 倍率节点" }]
    core.applyConsolidation(
      cn,
      { new: [{ text: "端口 7892 为下载代理，只允许 0.01 倍率的节点", category: "environment" }] },
      undefined,
    )
    expect(cn.entries).toHaveLength(1)
    expect(cn.entries[0]!.text).toContain("只允许")

    const en = core.emptyStore()
    en.entries = [
      {
        ...base,
        id: "en1",
        category: "preferences",
        text: "The user prefers bun for installing dependencies.",
      },
    ]
    core.applyConsolidation(
      en,
      { new: [{ text: "The user likes bun to install dependencies.", category: "preferences" }] },
      undefined,
    )
    expect(en.entries).toHaveLength(1)
    expect(en.entries[0]!.text).toBe("The user likes bun to install dependencies.")

    // Cross-language paraphrase without lexical overlap uses optional vectors.
    const vec = core.emptyStore()
    vec.entries = [
      {
        ...base,
        id: "vec1",
        category: "preferences",
        text: "The user prefers bun for installing dependencies.",
      },
    ]
    const candidateText = "用户偏好用 bun 安装依赖。"
    const vectors = new Map<string, number[]>([
      ["vec1", [1, 0, 0]],
      [candidateText, [0.99, 0.01, 0]],
    ])
    core.applyConsolidation(
      vec,
      { new: [{ text: candidateText, category: "preferences" }] },
      undefined,
      Date.now(),
      undefined,
      undefined,
      { vectors },
    )
    expect(vec.entries).toHaveLength(1)
    expect(vec.entries[0]!.text).toBe(candidateText)

    // Without vectors, the cross-language pair is NOT lexically >= 0.55.
    const noVec = core.emptyStore()
    noVec.entries = [
      {
        ...base,
        id: "vec2",
        category: "preferences",
        text: "The user prefers bun for installing dependencies.",
      },
    ]
    core.applyConsolidation(
      noVec,
      { new: [{ text: candidateText, category: "preferences" }] },
      undefined,
    )
    expect(noVec.entries.length).toBe(2)
  })

  test("updateState read-merge-writes all fields without clobbering; mergeInjectedSessions caps", () => {
    const result = runChild("state")
    const state1 = result.state1
    expect(state1.sessions).toEqual({ ses_a: 111, ses_c: 444 })
    expect(state1.inProgress).toEqual({
      ses_b: { targetTs: 222, startedAt: 333 },
      ses_d: { targetTs: 555, startedAt: 666 },
    })
    expect(state1.injectedSessions).toEqual({ old: 1 })

    const state2 = result.state2
    expect(Object.keys(state2.injectedSessions).sort()).toEqual(["s2", "s3"])
    expect(state2.sessions.ses_a).toBe(111)
    expect(state2.inProgress.ses_b).toEqual({ targetTs: 222, startedAt: 333 })
  })
})

/* ================================================================== */
/* 5. Scope leaks, recall exclusion, dream D1 merge + rescope guard   */
/* ================================================================== */

describe("v3.2 scope isolation, D1 merge and rescope guard", () => {
  test("detectScopeLeak catches deictic phrases, home repo/Apps paths and single-engagement markers", () => {
    for (const phrase of ["该项目要求", "本项目规范", "当前项目配置", "此项目说明", "这个项目脚本", "本仓库约定", "当前仓库路径"]) {
      const leak = scope.detectScopeLeak({ scope: "global", text: phrase })
      expect(leak.leak).toBe(true)
      expect(leak.reason).toBe("deictic_project_reference_in_global")
    }
    for (const path of ["/home/ithea/attr-gamejam", "/home/ithea/attr-gamejam/levels"]) {
      const leak = scope.detectScopeLeak({ scope: "global", text: `交付于 ${path} 的关卡` })
      expect(leak.leak).toBe(true)
      expect(leak.suggestedProjectID).toBe("/home/ithea/attr-gamejam")
    }
    const apps = scope.detectScopeLeak({ scope: "global", text: "服务部署在 /home/ithea/Apps/newapi 上" })
    expect(apps.leak).toBe(true)
    expect(apps.suggestedProjectID).toBe("/home/ithea/Apps/newapi")

    const mapped = scope.detectScopeLeak({ scope: "global", text: "仓库在 /home/tester/projects/demo" })
    expect(mapped.leak).toBe(true)
    expect(mapped.suggestedProjectID).toBe("/dat/projects/demo")
    const aliased = scope.detectScopeLeak(
      { scope: "global", text: "仓库在 /home/tester/projects/demo" },
      { pathAliases: { "/home/tester/projects": "/mnt/work" } },
    )
    expect(aliased.suggestedProjectID).toBe("/mnt/work/demo")

    const markers = [
      "独立验收像素/游戏资产项目时，必须核对 shipped 资产与 verify_all.py",
      "LevelData.gd 与 LevelPlayer.gd 透传 solution 字段",
      "J0075 Seldon 的 careers 邮箱退信",
      "Garena（Moka 系统）提交时弹网易易盾滑块",
      "实习僧在线简历完成率把选填模块也算进分母",
      "在 handoff-apply 环境里做 Gmail 凭证注入",
    ]
    for (const text of markers) {
      expect(scope.detectScopeLeak({ scope: "global", text }).leak).toBe(true)
    }
    // Genuinely global rules stay clean.
    expect(scope.detectScopeLeak({ scope: "global", text: "所有 TeX 编译都必须使用 Docker TeX Live" }).leak).toBe(false)
    expect(scope.detectScopeLeak({ scope: "global", text: "通用：ssh 超时用 ServerAliveInterval" }).leak).toBe(false)
    expect(scope.detectScopeLeak({ scope: "global", text: "The user prefers TypeScript over JavaScript." }).leak).toBe(false)
  })

  test("recall hard-excludes global entries naming a different project, and penalizes ambiguous leaks unless query names them", async () => {
    const query = "请复核 CFD 讲义第三部分的收敛性内容并检查引用与排版"
    const visibleEntry = rentry("clean", "CFD 讲义第三部分的收敛性内容与引用排版规范", { category: "project" })
    const leakOther = rentry("leak-other", "CFD 讲义第三部分的收敛性内容与引用排版交付于 /dat/projects/other", {
      category: "project",
    })
    const otherRes = await recall.recallMemories({
      query,
      directory: "/dat/projects/demo",
      entries: [visibleEntry, leakOther],
      embed: sameVec,
      callLLM: async () => ({ content: '{"selected":[1,2]}' }),
      opts: { rerank: true, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(otherRes.meta.candidates.every((c) => c.id !== "leak-other")).toBe(true)
    expect(otherRes.recalled_ids).not.toContain("leak-other")

    // When the current project IS /dat/projects/other, the same entry is valid project knowledge.
    const sameRes = await recall.recallMemories({
      query,
      directory: "/dat/projects/other",
      entries: [visibleEntry, leakOther],
      embed: sameVec,
      callLLM: async () => ({ content: '{"selected":[1,2]}' }),
      opts: { rerank: true, minSubstantiveChars: 6, now: Date.now() },
    })
    expect(sameRes.meta.candidates.some((c) => c.id === "leak-other")).toBe(true)

    // Ambiguous no-suggested leak (deictic): penalized -0.35 unless query mentions marker/topic.
    const deictic = rentry(
      "deictic",
      "检查 CFD 讲义第三部分的收敛性内容与引用排版，该项目要求保持格式统一",
      { category: "project" },
    )
    const clean = rentry("clean2", "检查 CFD 讲义第三部分的收敛性内容与引用排版规范", { category: "project" })
    const penalized = await recall.recallMemories({
      query,
      directory: "/dat/projects/demo",
      entries: [deictic, clean],
      embed: sameVec,
      callLLM: null,
      opts: { rerank: false, minSubstantiveChars: 6, now: Date.now() },
    })
    const dCand = penalized.meta.candidates.find((c) => c.id === "deictic")
    const cCand = penalized.meta.candidates.find((c) => c.id === "clean2")
    expect(dCand?.status_leak).toBe(true)
    expect(dCand!.score).toBeLessThan(cCand!.score)

    const exempt = await recall.recallMemories({
      query: "请按照该项目要求检查 CFD 讲义第三部分的收敛性内容与引用排版",
      directory: "/dat/projects/demo",
      entries: [deictic, clean],
      embed: sameVec,
      callLLM: null,
      opts: { rerank: false, minSubstantiveChars: 6, now: Date.now() },
    })
    const dExempt = exempt.meta.candidates.find((c) => c.id === "deictic")
    expect(dExempt?.status_leak).toBe(false)
  })

  test("D1 merges near-duplicates (cosine>=0.86) preserving explicit provenance/max weight; distinct anchors stay intact", async () => {
    const base = {
      category: "environment",
      scope: "project" as const,
      projectID: "/dat/projects/demo",
      weight: 1,
      created: 1,
      lastSeen: 1,
      tier: "archival" as const,
      status: "ACTIVE" as const,
      sensitivity: "normal" as const,
    }
    const entries = [
      makeDreamEntry({
        ...base,
        id: "a1",
        text: "端口 7892 是下载代理，只有 0.01 倍率节点",
        source: "explicit",
        weight: 4,
      }),
      makeDreamEntry({ ...base, id: "a2", text: "7892 端口为下载代理，只允许 0.01 倍率的节点", weight: 1 }),
      makeDreamEntry({
        ...base,
        id: "b1",
        text: "端口 7893 是下载代理，只有 0.01 倍率节点",
        source: "explicit",
        weight: 3,
      }),
    ]
    const mergePrompts: string[] = []
    const callLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
      const system = req.messages[0]?.content ?? ""
      const user = req.messages[1]?.content ?? ""
      if (system.includes("gardener")) {
        const ids = [...user.matchAll(/^\[([^\]]+)\] scope=/gm)].map((m) => m[1])
        return { content: JSON.stringify({ decisions: ids.map((id) => ({ id, action: "KEEP" })) }) }
      }
      if (system.includes("consolidate overlapping")) {
        mergePrompts.push(system)
        return { content: '{"merge":true,"text":"端口 7892 是下载代理，只允许 0.01 倍率节点"}' }
      }
      return { content: "{}" }
    }
    const fakeEmbed = async (texts: string[]) =>
      texts.map((t) => {
        if (t.includes("7892")) return [1, 0, 0]
        if (t.includes("7893")) return [0.999, 0.001, 0]
        return [0, 1, 0]
      })
    const result = await dream.dreamStore(entries, { callLLM, embed: fakeEmbed })
    expect(result.meta.cluster_merges).toBe(1)
    const kept = result.kept_entries
    expect(kept.map((e) => e.id).sort()).toEqual(["a1", "b1"])
    const merged = kept.find((e) => e.id === "a1")!
    expect(merged.source).toBe("explicit")
    expect(merged.weight).toBe(4)
    expect(merged.text).toContain("7892")
    // Strict D1 prompt explicitly requires true near-duplicates.
    expect(mergePrompts.length).toBe(1)
    expect(mergePrompts[0]).toContain("TRUE near-duplicates")
    expect(result.removed_or_archived_ids).toContain("a2")
    // Distinct anchor b1 was never merged away even though cosine was ~1.
    expect(kept.some((e) => e.id === "b1")).toBe(true)
  })

  test("D1 lexical duplicate clustering works without vectors; distinct anchors never merge", async () => {
    const base = {
      category: "environment",
      scope: "project" as const,
      projectID: "/dat/projects/demo",
      weight: 1,
      created: 1,
      lastSeen: 1,
      tier: "archival" as const,
      status: "ACTIVE" as const,
      sensitivity: "normal" as const,
      source: "dreamed" as const,
    }
    const lexEntries = [
      makeDreamEntry({ ...base, id: "l1", text: "端口 7892 是下载代理，只有 0.01 倍率节点" }),
      makeDreamEntry({ ...base, id: "l2", text: "端口 7892 是下载代理，只有 0.01 倍率节点可用" }),
    ]
    const lexicalLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
      const system = req.messages[0]?.content ?? ""
      const user = req.messages[1]?.content ?? ""
      if (system.includes("gardener")) {
        const ids = [...user.matchAll(/^\[([^\]]+)\] scope=/gm)].map((m) => m[1])
        return { content: JSON.stringify({ decisions: ids.map((id) => ({ id, action: "KEEP" })) }) }
      }
      if (system.includes("consolidate overlapping")) {
        return { content: '{"merge":true,"text":"端口 7892 是下载代理，只允许 0.01 倍率节点"}' }
      }
      return { content: "{}" }
    }
    const lexResult = await dream.dreamStore(lexEntries, { callLLM: lexicalLLM })
    expect(lexResult.meta.cluster_merges).toBe(1)
    expect(lexResult.kept_entries).toHaveLength(1)
    expect(lexResult.kept_entries[0]!.text).toContain("7892")

    let mergeCalled = 0
    const distinctLLM = async (req: { messages: Array<{ role: string; content: string }> }) => {
      const system = req.messages[0]?.content ?? ""
      const user = req.messages[1]?.content ?? ""
      if (system.includes("gardener")) {
        const ids = [...user.matchAll(/^\[([^\]]+)\] scope=/gm)].map((m) => m[1])
        return { content: JSON.stringify({ decisions: ids.map((id) => ({ id, action: "KEEP" })) }) }
      }
      if (system.includes("consolidate overlapping")) {
        mergeCalled++
        return { content: '{"merge":true,"text":"端口 7892/7893 是下载代理"}' }
      }
      return { content: "{}" }
    }
    const distinct = [
      makeDreamEntry({ ...base, id: "d1", text: "端口 7892 是下载代理，只有 0.01 倍率节点" }),
      makeDreamEntry({ ...base, id: "d2", text: "端口 7893 是下载代理，只有 0.01 倍率节点" }),
    ]
    const distinctEmbed = async (texts: string[]) => texts.map(() => [1, 0, 0])
    const distinctResult = await dream.dreamStore(distinct, { callLLM: distinctLLM, embed: distinctEmbed })
    expect(distinctResult.kept_entries).toHaveLength(2)
    expect(distinctResult.meta.cluster_merges).toBe(0)
    expect(mergeCalled).toBe(0)
  })

  test("rescope guard never promotes a project entry with an unmapped repo path to global", async () => {
    const entries = [
      makeDreamEntry({
        id: "unmapped",
        text: "本地构建需要 Node 20 与 pnpm 9",
        category: "environment",
        scope: "project",
        projectID: "/home/ithea/attr-gamejam",
      }),
      makeDreamEntry({
        id: "mapped",
        text: "All TeX builds must use Docker TeX Live",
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
          content: JSON.stringify({
            decisions: ids.map((id) => ({ id, action: "RESCOPE", scope: "global" })),
          }),
        }
      }
      return { content: "{}" }
    }
    const result = await dream.dreamStore(entries, { callLLM })
    const unmapped = result.kept_entries.find((e) => e.id === "unmapped")
    expect(unmapped?.scope).toBe("project")
    expect(unmapped?.projectID).toBe("/home/ithea/attr-gamejam")
    expect(result.meta.rescoped).not.toContain("unmapped")
    const mapped = result.kept_entries.find((e) => e.id === "mapped")
    expect(mapped?.scope).toBe("global")
    expect(result.meta.rescoped).toContain("mapped")
  })
})

/* ================================================================== */
/* 6. ACP first-turn injection after hot reload                       */
/* ================================================================== */

describe("v3.2 ACP first-turn injector hardening", () => {
  const BLOCK = "<memory>\nnote\n</memory>"

  function fakeDeps(overrides: Partial<acp.FirstTurnInjectorDeps> = {}) {
    const state: { injectedSessions?: Record<string, number> } = { injectedSessions: {} }
    let saves = 0
    let buildCalls = 0
    const originalBuild = overrides.buildBlock ?? (async () => BLOCK)
    const deps: acp.FirstTurnInjectorDeps = {
      getSessionInfo: async () => ({ providerID: "antigravity-acp", directory: "/p" }),
      getState: async () => state,
      saveState: async (next) => {
        saves += 1
        state.injectedSessions = next.injectedSessions
      },
      now: () => 1234,
      ...overrides,
      buildBlock: async (...args) => {
        buildCalls++
        return originalBuild(...args)
      },
    }
    return { deps, state, saves: () => saves, buildCalls: () => buildCalls }
  }

  test("isFirstTurn=false skips an existing multi-turn conversation after reload and marks it checked", async () => {
    let firstTurnCalls = 0
    const { deps, state, buildCalls } = fakeDeps({
      isFirstTurn: async () => {
        firstTurnCalls++
        return false
      },
    })
    const inject = acp.createFirstTurnInjector(deps)
    const event = { sessionID: "ses_turn6", prompt: { text: "turn 6 question" } }
    expect(await inject(event)).toBe(false)
    expect(event.prompt.text).toBe("turn 6 question")
    expect(buildCalls()).toBe(0)
    expect(state.injectedSessions?.ses_turn6).toBe(1234)
    // Persisted marker + bounded done means no re-evaluation across reloads.
    const reloaded = acp.createFirstTurnInjector(deps)
    expect(await reloaded({ sessionID: "ses_turn6", prompt: { text: "turn 7" } })).toBe(false)
    expect(firstTurnCalls).toBe(1)
  })

  test("isFirstTurn=true injects normally on turn 1", async () => {
    const { deps, state } = fakeDeps({ isFirstTurn: async () => true })
    const inject = acp.createFirstTurnInjector(deps)
    const event = { sessionID: "ses_turn1", prompt: { text: "first question" } }
    expect(await inject(event)).toBe(true)
    expect(event.prompt.text).toBe(`${BLOCK}\n\nfirst question`)
    expect(state.injectedSessions?.ses_turn1).toBe(1234)
  })

  test("buildBlock abstain (undefined or empty) persists the checked marker", async () => {
    for (const abort of [undefined, ""]) {
      const { deps, state, buildCalls } = fakeDeps({ buildBlock: async () => abort as any })
      const inject = acp.createFirstTurnInjector(deps)
      const event = { sessionID: "ses_abstain", prompt: { text: "hello" } }
      expect(await inject(event)).toBe(false)
      expect(event.prompt.text).toBe("hello")
      expect(state.injectedSessions?.ses_abstain).toBe(1234)
      // After a reload the persisted marker stops a retry.
      const reloaded = acp.createFirstTurnInjector({ ...deps, isFirstTurn: async () => true })
      expect(await reloaded({ sessionID: "ses_abstain", prompt: { text: "later" } })).toBe(false)
      expect(buildCalls()).toBe(1)
    }
  })

  test("transient getSessionInfo / getState failures do not lock out the session", async () => {
    let infoAttempts = 0
    const infoFailure = fakeDeps({
      getSessionInfo: async () => {
        infoAttempts++
        if (infoAttempts === 1) throw new Error("session lookup transient failure")
        return { providerID: "antigravity-acp", directory: "/p" }
      },
    })
    const inject1 = acp.createFirstTurnInjector(infoFailure.deps)
    expect(await inject1({ sessionID: "ses_retry", prompt: { text: "hello" } })).toBe(false)
    const second = { sessionID: "ses_retry", prompt: { text: "hello" } }
    expect(await inject1(second)).toBe(true)
    expect(second.prompt.text.startsWith(BLOCK)).toBe(true)

    let stateAttempts = 0
    const baseState = { injectedSessions: {} as Record<string, number> }
    const stateFailure = fakeDeps({
      getState: async () => {
        stateAttempts++
        if (stateAttempts === 1) throw new Error("state read transient failure")
        return baseState
      },
      saveState: async (next) => {
        baseState.injectedSessions = next.injectedSessions ?? {}
      },
    })
    const inject2 = acp.createFirstTurnInjector(stateFailure.deps)
    expect(await inject2({ sessionID: "ses_state_retry", prompt: { text: "hello" } })).toBe(false)
    const stateRetryEvent = { sessionID: "ses_state_retry", prompt: { text: "hello" } }
    expect(await inject2(stateRetryEvent)).toBe(true)
    expect(baseState.injectedSessions.ses_state_retry).toBe(1234)
  })

  test("only a real <memory>...</memory> envelope counts as already injected", async () => {
    const { deps } = fakeDeps()
    const inject = acp.createFirstTurnInjector(deps)
    // Casual mention of the tag must NOT block injection.
    const mention = { sessionID: "ses_mention", prompt: { text: "why does <memory> show up in prompts?" } }
    expect(await inject(mention)).toBe(true)
    expect(mention.prompt.text).toBe(`${BLOCK}\n\nwhy does <memory> show up in prompts?`)

    const envelope = {
      sessionID: "ses_envelope",
      prompt: { text: `${BLOCK}\n\nforwarded prompt` },
    }
    expect(await inject(envelope)).toBe(false)
    expect(envelope.prompt.text).toBe(`${BLOCK}\n\nforwarded prompt`)
  })

  test("in-memory done Set is bounded (cap 2000)", async () => {
    let saves = 0
    const deps: acp.FirstTurnInjectorDeps = {
      getSessionInfo: async () => ({ providerID: "antigravity-acp" }),
      getState: async () => ({ injectedSessions: {} }),
      saveState: async () => {
        saves++
      },
      buildBlock: async () => BLOCK,
      now: () => 1,
    }
    const inject = acp.createFirstTurnInjector(deps)
    for (let i = 0; i < 2001; i++) {
      const ev = { sessionID: "s" + i, prompt: { text: "x" } }
      expect(await inject(ev)).toBe(true)
    }
    // The first session was evicted from `done`; with a no-op state store it
    // injects again instead of holding an unbounded Set.
    const evicted = { sessionID: "s0", prompt: { text: "x" } }
    expect(await inject(evicted)).toBe(true)
    expect(saves).toBe(2002)
  })
})

/* ================================================================== */
/* 7. Plugin wiring: warn visibility, empty completion not cached,    */
/*    full rerankTimeoutMs not starved by embed latency               */
/* ================================================================== */

describe("v3.2 plugin wiring", () => {
  test("reranker failure logs a visible warn even without debug mode", () => {
    const result = runChild("warn")
    expect(result.block).toBe("")
    expect(result.calls).toBe(1)
    const warnings = (result.warnings as string[]).join("\n")
    expect(warnings).toContain("[opencode-slowwave]")
    expect(warnings).toContain("judge exploded")
    expect(warnings).toContain("reranker")
  })

  test("empty LLM completions are never cached by recallCallLLM", () => {
    const result = runChild("empty")
    expect(result.firstBlock).toBe("")
    expect(result.callsAfterFirst).toBe(1)
    // Same query again: an empty completion must not poison the cache.
    expect(result.callsAfterSecond).toBe(2)
    expect(result.secondBlock).toContain("build:release")
  })

  test("auto-consolidation respects cooldown + message progression, preserves summary and injectedSessions", () => {
    const result = runChild("auto", {
      OPENCODE_MEMORY_DELAY_MS: "5",
      OPENCODE_MEMORY_MIN_CONSOLIDATION_INTERVAL_MS: "80",
    })
    expect(result.mainCallsAfterFirst).toBe(1)
    // applyConsolidation must NOT overwrite SUMMARY.md / store.summary.
    expect(result.saved.summary).toBe("KEEP THIS SUMMARY")
    expect(
      (result.saved.entries as Array<{ text: string }>).some((e) => e.text.includes("preferred runtime")),
    ).toBe(true)
    expect(result.state1.injectedSessions.ses_acp_mark).toBe(123)
    expect(result.state1.sessions.ses_v32_auto).toBe(1000)
    expect(result.state1.inProgress.ses_v32_auto).toBeUndefined()
    // Cooldown + timestamp progression prevent duplicate consolidation bursts.
    expect(result.mainCallsAfterCooldownSkip).toBe(1)
    expect(result.mainCallsAfterNoProgressSkip).toBe(1)
    // New message timestamp allows a second consolidation.
    expect(result.mainCallsAfterProgress).toBe(2)
    expect(result.state2.sessions.ses_v32_auto).toBe(2000)
    expect(result.state2.injectedSessions.ses_acp_mark).toBe(123)
    expect(result.dedupCalls).toBeGreaterThanOrEqual(1)
  }, 15_000)

  test("rerank receives the FULL rerankTimeoutMs (embed latency is not subtracted)", () => {
    const result = runChild("full_timeout")
    expect(result.totalMs).toBeLessThan(2500)
    expect(result.ms).toBeGreaterThanOrEqual(550)
    expect(result.calls).toBe(1)
    // Old code subtracted ~350ms embed from the 500ms rerank budget,
    // leaving ~150ms < 250ms judge delay and aborting to silence.
    expect(result.block).toContain("build:release")
  }, 15_000)
})
