// Regression suite for the five production defects found by the independent
// real-plugin E2E audit (plus four hardening items):
//
//   #1 canonical project identity across the WHOLE tool/core layer
//   #2 hard time bounds + non-blocking cold embedding warm-up
//   #3 lock-free /dream with stale-lock recovery + 3-way merge
//   #4 every opencode.json plugin option is wired end-to-end
//   #5 SUMMARY.md is a distilled, boundary-safe index (<=6 KB, no mid-word cuts)
//
// The store-backed tests run against a private OPENCODE_MEMORY_DIR created
// BEFORE the plugin modules are imported (dynamic import, like state-merge).
import { afterAll, describe, expect, test } from "bun:test"
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

const tempDir = await mkdtemp(join(tmpdir(), "opencode-memory-v3-regress-"))
process.env.OPENCODE_MEMORY_DIR = tempDir
process.env.OPENCODE_MEMORY_AUTO = "0"
delete process.env.OPENCODE_MEMORY_RERANK
delete process.env.OPENCODE_MEMORY_RERANK_TIMEOUT_MS
delete process.env.OPENCODE_MEMORY_MAX_CHARS
delete process.env.OPENCODE_MEMORY_MIN_SUBSTANTIVE
delete process.env.OPENCODE_MEMORY_EMBEDDING_URL
delete process.env.OPENCODE_MEMORY_DREAM_MODEL
delete process.env.OPENCODE_MEMORY_HOOK_TIMEOUT_MS

const config = await import("../src/config.ts")
const core = await import("../src/core.ts")
const scope = await import("../src/scope.ts")
const storeMod = await import("../src/store.ts")
const embedMod = await import("../src/embed.ts")
const recallMod = await import("../src/recall.ts")
const dreamMod = await import("../src/dream.ts")
const timeoutMod = await import("../src/timeout.ts")
const H = await import("./plugin-harness.ts")
const plugin = (await import("../src/index.ts")).default

const isolated = config.DATA_DIR === tempDir
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))
const RAW_PROJECT = H.projectDirRaw
const CANON_PROJECT = H.projectDirCanonical

afterAll(async () => {
  await rm(tempDir, { recursive: true, force: true })
})

type AnyEntry = Record<string, any>

function entry(overrides: AnyEntry = {}): AnyEntry {
  return {
    id: "e_" + Math.random().toString(36).slice(2, 8),
    text: "The user prefers the hardened build profile.",
    category: "preferences",
    scope: "global",
    weight: 3,
    created: Date.now(),
    lastSeen: Date.now(),
    source: "explicit",
    tier: "core",
    status: "ACTIVE",
    sensitivity: "normal",
    ...overrides,
  }
}

/* ------------------------------------------------------------------ */
/* CRITICAL #1 — canonical identity everywhere                         */
/* ------------------------------------------------------------------ */

describe("CRITICAL #1 canonical project identity", () => {
  const projectEntry = entry({
    id: "p-canon",
    text: "The plugin uses bun test with a temp OPENCODE_MEMORY_DIR.",
    category: "project",
    scope: "project",
    projectID: CANON_PROJECT,
  })

  test("projectVisible matches a symlinked session directory", () => {
    expect(core.projectVisible(projectEntry, RAW_PROJECT)).toBe(true)
    expect(core.projectVisible(projectEntry, CANON_PROJECT)).toBe(true)
    expect(core.projectVisible(projectEntry, "/home/ithea/projects/other-repo")).toBe(false)
    expect(core.projectVisible(projectEntry, undefined)).toBe(false)
  })

  test("readQuery and readableEntries see canonical project entries", () => {
    const s = core.emptyStore()
    s.entries = [projectEntry, entry({ id: "g1", text: "Always redact API keys before logging." })]
    const visible = core.readableEntries(s, RAW_PROJECT)
    expect(visible.map((e) => e.id).sort()).toEqual(["g1", "p-canon"])
    const hits = core.readQuery(s, RAW_PROJECT, { query: "bun test", pathAliases: { [RAW_PROJECT]: CANON_PROJECT } })
    expect(hits.some((e) => e.id === "p-canon")).toBe(true)
  })

  test("findWritableTarget refreshes the canonical entry (write dedup)", () => {
    const target = core.findWritableTarget(
      [projectEntry],
      "The plugin uses bun test with a temp OPENCODE_MEMORY_DIR.",
      "project",
      RAW_PROJECT,
      0.6,
      false,
    )
    expect(target?.id).toBe("p-canon")
  })

  test("clearProjectEntries removes canonical entries from a symlinked session", () => {
    const s = core.emptyStore()
    s.entries = [projectEntry, entry({ id: "g1" })]
    expect(core.clearProjectEntries(s, RAW_PROJECT)).toBe(1)
    expect(s.entries.map((e) => e.id)).toEqual(["g1"])
  })

  test("canonicalizeDir is memoised (same identity object result)", () => {
    const first = scope.canonicalizeDir(RAW_PROJECT)
    const second = scope.canonicalizeDir(RAW_PROJECT)
    expect(first).toBe(CANON_PROJECT)
    expect(second).toBe(first)
  })
})

/* ------------------------------------------------------------------ */
/* CRITICAL #2 — hard time bounds                                      */
/* ------------------------------------------------------------------ */

describe("CRITICAL #2 time bounds", () => {
  test("a 12s provider stall is cut at the 5s recall deadline", async () => {
    const started = Date.now()
    const value = await timeoutMod.withTimeoutOr(sleep(12_000).then(() => "late"), 5000, "fallback", "recall llm call")
    const elapsed = Date.now() - started
    expect(value).toBe("fallback")
    expect(elapsed).toBeLessThan(5500)
  }, 10_000)

  test("live query embedding is cut at embedTimeoutMs (slow Ollama -> lexical only)", async () => {
    const slowEmbed = async (texts: string[]) => {
      await sleep(5000)
      return texts.map(() => [1, 0, 0])
    }
    const started = Date.now()
    const result = await recallMod.recallMemories({
      query: "what build command does the plugin repository use for releases",
      directory: RAW_PROJECT,
      entries: [
        entry({
          id: "p1",
          text: "The plugin repository uses the release build command bun run build:release.",
          category: "project",
          scope: "project",
          projectID: CANON_PROJECT,
        }),
      ],
      embed: slowEmbed,
      callLLM: null,
      opts: { rerank: false, embedTimeoutMs: 1500, now: Date.now() },
    })
    expect(Date.now() - started).toBeLessThan(2500)
    expect(result.latency_ms).toBeLessThan(2500)
  })

  test("200 cold entries never block the live hook embedding", async () => {
    let batchCalls = 0
    const hangingFetch = (async () => {
      batchCalls++
      await new Promise(() => {})
      return new Response("{}")
    }) as unknown as typeof fetch
    const embedder = embedMod.createEmbedder({
      url: "http://127.0.0.1:11434",
      cacheFile: null,
      cache: false,
      fetchImpl: hangingFetch,
      maxConsecutiveFailures: 1,
    })
    const texts = Array.from({ length: 201 }, (_, i) => "durable memory entry number " + i + " about the build cache")
    const started = Date.now()
    const vectors = await embedder.embedForRecall(texts, { timeoutMs: 1500, syncBudget: 4 })
    const elapsed = Date.now() - started
    expect(elapsed).toBeLessThan(2000)
    expect(vectors.length).toBe(201)
    // Only the query + the 4-entry synchronous budget may have a vector.
    expect(vectors.filter((vec) => vec.length > 0).length).toBeLessThanOrEqual(5)
    expect(embedder.warmStats().scheduled).toBeGreaterThanOrEqual(1)
    expect(batchCalls).toBeGreaterThanOrEqual(1)
  })

  test("embeddingUrl without a path is normalized to /api/embed (M4)", async () => {
    expect(embedMod.normalizeEmbedUrl("http://127.0.0.1:11434")).toBe("http://127.0.0.1:11434/api/embed")
    expect(embedMod.normalizeEmbedUrl("http://127.0.0.1:11434/")).toBe("http://127.0.0.1:11434/api/embed")
    expect(embedMod.normalizeEmbedUrl("http://127.0.0.1:11434/api/embed")).toBe("http://127.0.0.1:11434/api/embed")
    let seen = ""
    const fetchImpl = (async (url: string) => {
      seen = String(url)
      return new Response(JSON.stringify({ embeddings: [new Array(1024).fill(0.01)] }))
    }) as unknown as typeof fetch
    const embedder = embedMod.createEmbedder({ url: "http://127.0.0.1:11434", cache: false, fetchImpl })
    await embedder.embed(["probe"])
    expect(seen).toBe("http://127.0.0.1:11434/api/embed")
  })
})

/* ------------------------------------------------------------------ */
/* HIGH #4 — every plugin option is wired                              */
/* ------------------------------------------------------------------ */

describe("HIGH #4 runtime configuration", () => {
  test("resolveRuntimeConfig maps every opencode.json option", () => {
    const cfg = config.resolveRuntimeConfig(
      {
        auto: true,
        rerank: false,
        dreamModel: "DAWNFM/dream-mini#high",
        rerankModel: "DAWNFM/rerank-mini",
        embeddingUrl: "http://127.0.0.1:11434",
        embeddingModel: "qwen3-embedding:0.6b",
        pathAliases: { "/mnt/data/projects": "/dat/projects" },
        maxChars: 300,
        minSubstantiveChars: 5,
        rerankTimeoutMs: 4200,
        hookTimeoutMs: 6000,
        embeddingTimeoutMs: 1200,
        syncEmbedBudget: 2,
        syncEmbedAll: true,
        recallSubagents: true,
      },
      {},
    )
    expect(cfg.auto).toBe(true)
    expect(cfg.recallRerank).toBe(false)
    expect(cfg.dreamModel).toBe("DAWNFM/dream-mini#high")
    expect(cfg.rerankModel).toBe("DAWNFM/rerank-mini")
    expect(cfg.embeddingUrl).toBe("http://127.0.0.1:11434")
    expect(cfg.embeddingModel).toBe("qwen3-embedding:0.6b")
    expect(cfg.pathAliases["/mnt/data/projects"]).toBe("/dat/projects")
    expect(cfg.maxChars).toBe(300)
    expect(cfg.minSubstantiveChars).toBe(5)
    expect(cfg.rerankTimeoutMs).toBe(4200)
    expect(cfg.hookTimeoutMs).toBe(6000)
    expect(cfg.embedTimeoutMs).toBe(1200)
    expect(cfg.syncEmbedBudget).toBe(2)
    expect(cfg.syncEmbedAll).toBe(true)
    expect(cfg.recallSubagents).toBe(true)
  })

  test("defaults keep the reranker on with generous time budgets", () => {
    const cfg = config.resolveRuntimeConfig({}, {})
    expect(cfg.recallRerank).toBe(true)
    // v3.2: no stingy timeouts (was 5000 / 6500 / 1500).
    expect(cfg.rerankTimeoutMs).toBe(20000)
    expect(cfg.hookTimeoutMs).toBe(32000)
    expect(cfg.embedTimeoutMs).toBe(10000)
  })
})

/* ------------------------------------------------------------------ */
/* HIGH #5 — summary guard                                             */
/* ------------------------------------------------------------------ */

describe("HIGH #5 summary quality", () => {
  const longTexts = Array.from({ length: 70 }, (_, i) =>
    "Rule " + i + ": the deployment pipeline runs the hardened build command with the sandbox profile and flushes the token cache before every release because stale credentials otherwise break the packaged artifact verification step for the nightly channel at path /dat/projects/opencode-plugins and port 8080.",
  )
  const entries: AnyEntry[] = longTexts.map((text, i) =>
    entry({
      id: "s" + i,
      text,
      category: i % 3 === 0 ? "workflow" : "project",
      scope: i % 2 === 0 ? "global" : "project",
      projectID: i % 2 === 0 ? undefined : CANON_PROJECT,
      tier: "core",
    }),
  )

  // The OLD bug: the summary inputs were sliced at 220 chars, so the model
  // copied mid-word fragments. This fake reproduces that echo exactly.
  const truncatingLLM = async (req: { messages: Array<{ content: string }> }) => {
    const prompt = req.messages.map((m) => m.content).join("\n\n")
    if (prompt.includes("SUMMARY.md")) {
      const bullets = entries.map((e) => "- " + String(e.text).slice(0, 220)).join("\n")
      return {
        content:
          "# Memory Summary\n\n## Global Rules & Preferences\n" +
          bullets +
          "\n\n## Gardening Stats\n- kept: " +
          entries.length +
          "\n- archived: 0\n- merged: 0\n- duplicates_removed: 0\n",
      }
    }
    if (prompt.includes("Entries (")) {
      const ids = [...prompt.matchAll(/^\[([^\]]+)\] scope=/gm)].map((m) => m[1])
      return { content: JSON.stringify({ decisions: ids.map((id) => ({ id, action: "KEEP" })) }) }
    }
    return { content: '{"merge":false}' }
  }

  function midWordPrefixes(summary: string, kept: Array<{ text: string }>): string[] {
    const bad: string[] = []
    for (const line of summary.split("\n")) {
      if (!line.startsWith("- ")) continue
      const body = line.slice(2).trim()
      if (!body) continue
      for (const source of kept) {
        const text = String(source.text).replace(/\s+/g, " ").trim()
        if (text.length > body.length + 8 && text.startsWith(body)) {
          const next = text.charAt(body.length)
          if (/[A-Za-z0-9]/.test(next) || /[\u3400-\u9fff]/.test(next)) bad.push(body.slice(0, 60))
        }
      }
    }
    return bad
  }

  test("an LLM that echoes 220-char slices cannot persist a mid-word cut", async () => {
    const result = await dreamMod.dreamStore(entries as any, { callLLM: truncatingLLM as any })
    expect(result.summary_text.length).toBeLessThanOrEqual(6000)
    expect(new TextEncoder().encode(result.summary_text).length).toBeLessThanOrEqual(6000)
    expect(midWordPrefixes(result.summary_text, result.kept_entries)).toEqual([])
    expect(result.summary_text).toContain("## Gardening Stats")
  })

  test("the deterministic summary is boundary-safe and under 6 KB", async () => {
    const result = await dreamMod.dreamStore(entries as any, { callLLM: null })
    expect(result.summary_text.length).toBeLessThanOrEqual(6000)
    expect(new TextEncoder().encode(result.summary_text).length).toBeLessThanOrEqual(6000)
    expect(midWordPrefixes(result.summary_text, result.kept_entries)).toEqual([])
  })

  test("clipAtBoundary never splits a word", () => {
    const text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau"
    const clipped = dreamMod.clipAtBoundary(text, 30)
    expect(clipped.endsWith("…")).toBe(true)
    const head = clipped.slice(0, -2).trimEnd()
    expect(text.startsWith(head)).toBe(true)
    const next = text.charAt(head.length)
    expect(next === "" || next === " ").toBe(true)
  })
});


/* ------------------------------------------------------------------ */
/* HIGH #3 — 3-way dream merge (pure)                                  */
/* ------------------------------------------------------------------ */

describe("HIGH #3 dream 3-way merge", () => {
  test("3-way merge keeps concurrent writes and applies dream archives", () => {
    const base = entry({ id: "a", text: "alpha rule", scope: "project", projectID: CANON_PROJECT })
    const stale = entry({ id: "b", text: "beta pollution", category: "status", scope: "project", projectID: CANON_PROJECT })
    const snapshot = dreamMod.snapshotEntries([base, stale] as any)
    const current: any = {
      version: 2,
      summary: "",
      updatedAt: 0,
      entries: [
        { ...base, text: "alpha rule (edited by user)", lastSeen: base.lastSeen + 5 },
        { ...stale },
        entry({ id: "c", text: "gamma concurrently created", scope: "project", projectID: CANON_PROJECT }),
      ],
      archived: [],
    }
    const dreamResult: any = {
      workload: "D1_gardening",
      kept_entries: [{ ...base, tier: "archival" }],
      removed_or_archived_ids: ["b"],
      merged_or_synthesized: [],
      summary_text: "fresh summary",
      llm_calls: 1,
      meta: {},
      store: {
        version: 2,
        summary: "",
        updatedAt: 0,
        entries: [],
        archived: [{ ...stale, status: "ARCHIVED", archiveReason: "dream-pollution" }],
      },
    }
    const merged = dreamMod.mergeDreamResult(current, snapshot, dreamResult, 123)
    expect(merged.entries.map((e) => e.id).sort()).toEqual(["a", "c"])
    expect(merged.entries.find((e) => e.id === "a")?.text).toBe("alpha rule (edited by user)")
    expect(merged.entries.find((e) => e.id === "a")?.tier).toBe("archival")
    expect(merged.archived?.map((e) => e.id)).toEqual(["b"])
    expect(merged.summary).toBe("fresh summary")
  })

  test("a concurrent edit of a dream-archived entry is never destroyed", () => {
    const stale = entry({ id: "b", text: "beta pollution", category: "status", scope: "project", projectID: CANON_PROJECT })
    const snapshot = dreamMod.snapshotEntries([stale] as any)
    const current: any = {
      version: 2,
      summary: "",
      updatedAt: 0,
      entries: [{ ...stale, text: "beta rewritten by the user while dream ran", lastSeen: stale.lastSeen + 9 }],
      archived: [],
    }
    const dreamResult: any = {
      workload: "D1_gardening",
      kept_entries: [],
      removed_or_archived_ids: ["b"],
      merged_or_synthesized: [],
      summary_text: "s",
      llm_calls: 0,
      meta: {},
      store: { version: 2, summary: "", updatedAt: 0, entries: [], archived: [{ ...stale, status: "ARCHIVED" }] },
    }
    const merged = dreamMod.mergeDreamResult(current, snapshot, dreamResult, 1)
    expect(merged.entries.map((e) => e.id)).toEqual(["b"])
    expect(merged.entries[0]?.text).toContain("rewritten by the user")
    expect(merged.archived?.length).toBe(0)
  })
})

/* ------------------------------------------------------------------ */
/* Process-isolated E2E (the plugin runtime is a module singleton)      */
/* ------------------------------------------------------------------ */

const CHILD = join(import.meta.dir, "plugin-e2e-child.ts")

function runChild(scenario: string): any {
  const dir = join(tempDir, "e2e-" + scenario)
  const proc = Bun.spawnSync([process.execPath, CHILD, scenario], {
    env: { ...process.env, OPENCODE_MEMORY_DIR: dir, OPENCODE_MEMORY_AUTO: "0" },
    cwd: join(import.meta.dir, ".."),
    stdout: "pipe",
    stderr: "pipe",
  })
  const stdout = proc.stdout.toString()
  const line = stdout.split("\n").find((entry) => entry.startsWith("E2E_RESULT "))
  if (!line) {
    throw new Error(
      "child " + scenario + " failed rc=" + proc.exitCode + "\n" + stdout + "\n" + proc.stderr.toString(),
    )
  }
  return JSON.parse(line.slice("E2E_RESULT ".length))
}

describe("HIGH #3 stale lock recovery (real store.ts)", () => {
  test("a stale .lock from a dead PID is recovered immediately", () => {
    const result = runChild("lock")
    expect(result.deadPidValue).toBe(7)
    expect(result.deadPidMs).toBeLessThan(2000)
    expect(result.lockAfterDeadPid).toBe(false)
    expect(result.lockAfterOldTs).toBe(false)
    expect(result.oldTsValue).toBe("ok")
    expect(result.oldTsMs).toBeLessThan(2000)
  })
})

describe("H5 corrupt store recovery (real store.ts)", () => {
  test("a corrupt store.json is quarantined and restored from store.json.bak", () => {
    const result = runChild("corrupt")
    expect(result.ids).toEqual(["bak1"])
    expect(result.badFiles).toBe(1)
    expect(result.bakSummary).toBe("backup summary")
    expect(result.summaryFile).toContain("new summary")
    expect(result.tmpLeft).toBe(false)
  })
})

describe("live plugin E2E", () => {
  test("memory_read/memory_inspect see canonical project entries from a symlinked session", () => {
    const result = runChild("tools")
    expect(result.plain).toContain("[p1]")
    expect(result.plain).not.toContain("GLOBAL RULES")
    expect(result.inspectProject).toContain("[p1]")
    expect(result.summaryQuery).toContain("GLOBAL RULES")
    expect(result.entriesAfterWrite).toBe(result.entriesBeforeWrite)
  })

  test("rerank:false makes zero LLM calls and maxChars caps the injection", () => {
    const result = runChild("options")
    expect(result.calls).toBe(0)
    expect(result.blockLen).toBeGreaterThan(0)
    expect(result.blockLen).toBeLessThanOrEqual(300)
    expect(result.ms).toBeLessThan(2000)
  })

  test("rerankModel routes the rerank call", () => {
    const result = runChild("model")
    expect(result.calls).toBe(1)
    expect(result.modelID).toBe("rerank-mini")
    expect(result.providerID).toBe("DAWNFM")
  })

  test("a native subagent child session never pays for a recall LLM call (H4)", () => {
    const result = runChild("subagent")
    expect(result.calls).toBe(0)
    expect(result.blockLen).toBe(0)
    expect(result.ms).toBeLessThan(1000)
  })

  test("an identical turn hits the recall LLM cache instead of calling again (H4)", () => {
    const result = runChild("cache")
    expect(result.callsAfterFirst).toBe(1)
    expect(result.callsAfterSecond).toBe(1)
    expect(result.sameBlock).toBe(true)
    expect(result.blockLen).toBeGreaterThan(0)
  })

  test("a 12s provider stall returns control within the configured rerank deadline", () => {
    // The stall scenario explicitly configures a 1200ms rerankTimeoutMs; the
    // generous default is 20s, but an explicit shorter deadline must cut a
    // 12s stalled provider promptly through the real hook.
    const result = runChild("stall")
    expect(result.ms).toBeLessThan(5500)
    expect(result.calls).toBe(1)
  }, 30_000)

  test("memory_write succeeds during a real /dream; SUMMARY.md stays small", () => {
    const result = runChild("dream")
    expect(result.writeContent).toContain("Remembered")
    expect(result.writeMs).toBeLessThan(1500)
    expect(result.dreamContent).toContain("Memory consolidated")
    expect(result.entryTexts.some((text: string) => text.includes("release channel"))).toBe(true)
    expect(result.entryTexts.some((text: string) => text.includes("bun run build:release"))).toBe(true)
    expect(result.statusAlive).toBe(false)
    expect(result.archived.find((item: any) => item.category === "status")?.reason).toBe("dream-pollution")
    expect(result.summaryFile.length).toBeLessThanOrEqual(6200)
    expect(result.tmpLeft).toBe(false)
  }, 30_000)
});
