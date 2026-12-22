// Out-of-process E2E driver for the regression suite.
//
// The plugin runtime is a module-level singleton (ctx, runtimeConfig, embedder,
// session caches) and OPENCODE_MEMORY_DIR is captured at import time, so running
// several plugin scenarios in the bun-test process would both leak state between
// scenarios and race other test files. Each scenario therefore runs in its own
// bun process with its own store directory and prints one JSON line.
import { mkdir, readdir, readFile, stat, writeFile } from "node:fs/promises"
import { join } from "node:path"

const DIR = process.env.OPENCODE_MEMORY_DIR ?? ""
const scenario = process.argv[2] ?? ""
if (!DIR) throw new Error("OPENCODE_MEMORY_DIR is required")

const H = await import("./plugin-harness.ts")
const storeMod = await import("../src/store.ts")
const plugin = (await import("../src/index.ts")).default

const out: Record<string, any> = {}
const RAW = H.projectDirRaw
const CANON = H.projectDirCanonical
const idleGenerate = async () => '{"selected":[]}'

async function exists(file: string): Promise<boolean> {
  try {
    await stat(file)
    return true
  } catch {
    return false
  }
}

if (scenario === "lock") {
  await mkdir(DIR, { recursive: true })
  await writeFile(join(DIR, ".lock"), JSON.stringify({ pid: 999999, ts: Date.now() }))
  let started = Date.now()
  out.deadPidValue = await storeMod.withLock(async () => 7)
  out.deadPidMs = Date.now() - started
  out.lockAfterDeadPid = await exists(join(DIR, ".lock"))
  await writeFile(join(DIR, ".lock"), JSON.stringify({ pid: process.pid, ts: Date.now() - 31_000 }))
  started = Date.now()
  out.oldTsValue = await storeMod.withLock(async () => "ok")
  out.oldTsMs = Date.now() - started
  out.lockAfterOldTs = await exists(join(DIR, ".lock"))
} else if (scenario === "corrupt") {
  await mkdir(DIR, { recursive: true })
  await writeFile(join(DIR, "store.json"), "{ this is definitely not json")
  const backup = {
    version: 2,
    summary: "backup summary",
    updatedAt: 1,
    entries: [
      {
        id: "bak1",
        text: "recovered backup entry",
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
    ],
    archived: [],
  }
  await writeFile(join(DIR, "store.json.bak"), JSON.stringify(backup))
  const recovered = await storeMod.getStore()
  out.ids = recovered.entries.map((e: any) => e.id)
  out.badFiles = (await readdir(DIR)).filter((name) => name.startsWith("store.json.bad.")).length
  await storeMod.writeStore({ ...recovered, summary: "new summary" })
  const bak = JSON.parse(await readFile(join(DIR, "store.json.bak"), "utf8"))
  out.bakSummary = bak.summary
  out.summaryFile = await readFile(join(DIR, "SUMMARY.md"), "utf8")
  out.tmpLeft = (await readdir(DIR)).includes("SUMMARY.md.tmp")
} else if (scenario === "tools") {
  H.seedStore(
    DIR,
    [
      {
        id: "p1",
        text: "The plugin repository uses bun test for the whole suite.",
        category: "project",
        scope: "project",
        projectID: CANON,
      },
      { id: "g1", text: "Always redact API keys before logging any request.", category: "workflow" },
    ],
    [],
    "GLOBAL RULES: redact secrets.",
  )
  const host = H.makeHost({ directory: RAW, generate: idleGenerate })
  host.defineSession("ses_tools")
  const cleanup = await plugin.setup(host.ctx)
  try {
    const ctx = H.toolCtx("ses_tools")
    const read = host.tools.get("memory_read")
    out.plain = (await read.execute({ query: "bun test" }, ctx)).content
    out.summaryQuery = (await read.execute({ query: "summary" }, ctx)).content
    out.inspectProject = (await host.tools.get("memory_inspect").execute({ show: "project" }, ctx)).content
    const before = H.readStoreFile(DIR).entries.length
    await host.tools.get("memory_write").execute(
      { fact: "The plugin repository uses bun test for the whole suite.", scope: "project", category: "project" },
      ctx,
    )
    out.entriesBeforeWrite = before
    out.entriesAfterWrite = H.readStoreFile(DIR).entries.length
  } finally {
    await cleanup?.()
  }
} else if (scenario === "options") {
  // v3.2: deterministic selection requires a genuinely strong calibrated
  // lexical signal (hits >= 2 && lexical >= 0.55). FTS5 IDF is ~0 on a 2-doc
  // corpus, so include realistic filler memories to exercise the strict path.
  const fillers = Array.from({ length: 60 }, (_, i) => ({
    id: "f" + i,
    text: `Unrelated note ${i} about office plants and weekend hiking trails.`,
    category: "other",
    scope: "global" as const,
  }))
  H.seedStore(DIR, [
    {
      id: "p1",
      text: "The plugin repository releases build command: bun run build:release.",
      category: "project",
      scope: "project",
      projectID: CANON,
    },
    {
      id: "p2",
      text: "bun test temporary memory directory",
      category: "project",
      scope: "project",
      projectID: CANON,
    },
    ...fillers,
  ])
  const host = H.makeHost({
    directory: RAW,
    options: { rerank: false, maxChars: 300, embeddingUrl: "http://127.0.0.1:1" },
    generate: idleGenerate,
  })
  host.defineSession("ses_opts")
  host.sessions.get("ses_opts").messages = [
    { type: "user", text: "What build command does this plugin repository use for releases?" },
  ]
  const cleanup = await plugin.setup(host.ctx)
  try {
    const { block, ms } = await H.fireContext(host, "ses_opts")
    out.calls = host.calls.length
    out.block = block
    out.blockLen = block.length
    out.ms = ms
  } finally {
    await cleanup?.()
  }
} else if (scenario === "model") {
  H.seedStore(DIR, [
    {
      id: "p1",
      text: "The plugin build command is bun run build:release.",
      category: "project",
      scope: "project",
      projectID: CANON,
    },
  ])
  const host = H.makeHost({
    directory: RAW,
    options: { rerank: true, rerankModel: "DAWNFM/rerank-mini", embeddingUrl: "http://127.0.0.1:1" },
    generate: async () => '{"selected":[1]}',
  })
  host.defineSession("ses_model")
  host.sessions.get("ses_model").messages = [
    { type: "user", text: "What build command does this plugin repository use for releases?" },
  ]
  const cleanup = await plugin.setup(host.ctx)
  try {
    await H.fireContext(host, "ses_model")
    out.calls = host.calls.length
    out.modelID = host.calls[0]?.modelID ?? null
    out.providerID = host.calls[0]?.providerID ?? null
  } finally {
    await cleanup?.()
  }
} else if (scenario === "stall") {
  H.seedStore(DIR, [
    {
      id: "p1",
      text: "The plugin build command is bun run build:release.",
      category: "project",
      scope: "project",
      projectID: CANON,
    },
  ])
  const host = H.makeHost({
    directory: RAW,
    options: {
      rerank: true,
      embeddingUrl: "http://127.0.0.1:1",
      // Explicit short deadline keeps the test fast; defaults are generous (20s/32s).
      rerankTimeoutMs: 1200,
      embedTimeoutMs: 1000,
      hookTimeoutMs: 1800,
    },
    generate: async () => {
      await new Promise((resolve) => setTimeout(resolve, 12_000))
      return '{"selected":[1]}'
    },
  })
  host.defineSession("ses_stall")
  host.sessions.get("ses_stall").messages = [
    { type: "user", text: "Which release build command does this plugin repository use for the nightly artifact?" },
  ]
  const cleanup = await plugin.setup(host.ctx)
  try {
    const { block, ms } = await H.fireContext(host, "ses_stall")
    out.ms = ms
    out.calls = host.calls.length
    out.block = block
  } finally {
    await cleanup?.()
  }
} else if (scenario === "subagent") {
  H.seedStore(DIR, [
    {
      id: "p1",
      text: "The plugin build command is bun run build:release.",
      category: "project",
      scope: "project",
      projectID: CANON,
    },
  ])
  const host = H.makeHost({
    directory: RAW,
    options: { rerank: true, embeddingUrl: "http://127.0.0.1:1" },
    generate: async () => '{"selected":[1]}',
  })
  host.defineSession("ses_sub", { parentID: "ses_parent" })
  host.sessions.get("ses_sub").messages = [
    { type: "user", text: "What build command does this plugin repository use for releases?" },
  ]
  const cleanup = await plugin.setup(host.ctx)
  try {
    const { block, ms } = await H.fireContext(host, "ses_sub")
    out.block = block
    out.blockLen = block.length
    out.calls = host.calls.length
    out.ms = ms
  } finally {
    await cleanup?.()
  }
} else if (scenario === "cache") {
  H.seedStore(DIR, [
    {
      id: "p1",
      text: "The plugin build command is bun run build:release.",
      category: "project",
      scope: "project",
      projectID: CANON,
    },
  ])
  const host = H.makeHost({
    directory: RAW,
    options: { rerank: true, embeddingUrl: "http://127.0.0.1:1" },
    generate: async () => '{"selected":[1]}',
  })
  host.defineSession("ses_cache")
  host.sessions.get("ses_cache").messages = [
    { type: "user", text: "What build command does this plugin repository use for releases?" },
  ]
  const cleanup = await plugin.setup(host.ctx)
  try {
    const first = await H.fireContext(host, "ses_cache")
    const callsAfterFirst = host.calls.length
    const second = await H.fireContext(host, "ses_cache")
    out.callsAfterFirst = callsAfterFirst
    out.callsAfterSecond = host.calls.length
    out.sameBlock = first.block === second.block
    out.blockLen = first.block.length
  } finally {
    await cleanup?.()
  }
} else if (scenario === "dream") {
  H.seedStore(DIR, [
    {
      id: "p1",
      text: "The plugin build command is bun run build:release.",
      category: "project",
      scope: "project",
      projectID: CANON,
    },
    {
      id: "s1",
      text: "Currently implementing the release notes draft.",
      category: "status",
      scope: "project",
      projectID: CANON,
    },
  ])
  const dreamGenerate = async (input: { prompt: string }) => {
    await new Promise((resolve) => setTimeout(resolve, 150))
    const prompt = input.prompt
    if (prompt.includes("SUMMARY.md")) {
      return (
        "# Memory Summary\n\n## Global Rules & Preferences\n- The plugin build command is bun run build:release.\n" +
        "\n## Gardening Stats\n- kept: 1\n- archived: 1\n- merged: 0\n- duplicates_removed: 0\n"
      )
    }
    if (prompt.includes("Entries (")) {
      const ids = [...prompt.matchAll(/^\[([^\]]+)\] scope=/gm)].map((m) => m[1])
      return JSON.stringify({ decisions: ids.map((id) => ({ id, action: "KEEP" })) })
    }
    return '{"merge":false}'
  }
  const host = H.makeHost({
    directory: RAW,
    options: { rerank: false, embeddingUrl: "http://127.0.0.1:1", dreamModel: "DAWNFM/dream-test" },
    generate: dreamGenerate,
  })
  host.defineSession("ses_dream")
  const cleanup = await plugin.setup(host.ctx)
  try {
    const dreaming = host.tools.get("memory_dream").execute({}, H.toolCtx("ses_dream"))
    await new Promise((resolve) => setTimeout(resolve, 60))
    const started = Date.now()
    const write = await host.tools.get("memory_write").execute(
      { fact: "The release channel for this plugin is nightly.", scope: "project", category: "project" },
      H.toolCtx("ses_dream"),
    )
    out.writeMs = Date.now() - started
    out.writeContent = write.content
    out.dreamContent = (await dreaming).content
    const saved = H.readStoreFile(DIR)
    out.entryTexts = saved.entries.map((e: any) => e.text)
    out.statusAlive = saved.entries.some((e: any) => e.category === "status")
    out.archived = (saved.archived ?? []).map((e: any) => ({ category: e.category, reason: e.archiveReason }))
    out.summaryFile = await readFile(join(DIR, "SUMMARY.md"), "utf8")
    out.tmpLeft = (await readdir(DIR)).includes("SUMMARY.md.tmp")
  } finally {
    await cleanup?.()
  }
} else {
  throw new Error("unknown scenario: " + scenario)
}

console.log("E2E_RESULT " + JSON.stringify(out))
// A stalled/failed provider may still be ticking; the report is complete.
process.exit(0)
