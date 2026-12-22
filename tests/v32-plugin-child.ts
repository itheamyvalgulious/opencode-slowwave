// Out-of-process driver for the v3.2 plugin/store scenarios. Each scenario
// runs in a fresh Bun process with its own OPENCODE_MEMORY_DIR so it can never
// share module-level state or touch the real host store.
import { mkdir, readFile, writeFile } from "node:fs/promises"
import { join } from "node:path"

const DIR = process.env.OPENCODE_MEMORY_DIR ?? ""
const scenario = process.argv[2] ?? ""
if (!DIR) throw new Error("OPENCODE_MEMORY_DIR is required")

const H = await import("./plugin-harness.ts")
const storeMod = await import("../src/store.ts")
const plugin = (await import("../src/index.ts")).default

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))
const out: Record<string, any> = {}

if (scenario === "state") {
  await mkdir(DIR, { recursive: true })
  const statePath = join(DIR, "state.json")
  await writeFile(
    statePath,
    JSON.stringify({
      sessions: { ses_a: 111 },
      inProgress: { ses_b: { targetTs: 222, startedAt: 333 } },
      injectedSessions: { old: 1 },
    }),
  )
  await storeMod.updateState((state) => {
    state.sessions.ses_c = 444
    state.inProgress.ses_d = { targetTs: 555, startedAt: 666 }
  })
  out.state1 = JSON.parse(await readFile(statePath, "utf8"))
  await storeMod.mergeInjectedSessions({ s1: 10, s2: 30, s3: 20 }, 2)
  out.state2 = JSON.parse(await readFile(statePath, "utf8"))
} else if (scenario === "warn") {
  H.seedStore(DIR, [
    {
      id: "p1",
      text: "The release build command is bun run build:release.",
      category: "project",
      scope: "project",
      projectID: H.projectDirCanonical,
    },
  ])
  const host = H.makeHost({
    directory: H.projectDirRaw,
    options: { rerank: true, embeddingUrl: "http://127.0.0.1:1" },
    generate: async () => {
      throw new Error("judge exploded")
    },
  })
  host.defineSession("ses_v32_warn")
  host.sessions.get("ses_v32_warn").messages = [
    { type: "user", text: "Which release build command does this plugin repository use for artifacts?" },
  ]
  const cleanup = await plugin.setup(host.ctx)
  const warnings: string[] = []
  const original = console.warn
  console.warn = (...args: unknown[]) => {
    warnings.push(args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" "))
  }
  try {
    const { block } = await H.fireContext(host, "ses_v32_warn")
    out.block = block
    out.calls = host.calls.length
    out.warnings = warnings
  } finally {
    console.warn = original
    await cleanup?.()
  }
} else if (scenario === "empty") {
  H.seedStore(DIR, [
    {
      id: "p1",
      text: "The release build command is bun run build:release.",
      category: "project",
      scope: "project",
      projectID: H.projectDirCanonical,
    },
  ])
  let calls = 0
  const host = H.makeHost({
    directory: H.projectDirRaw,
    options: { rerank: true, embeddingUrl: "http://127.0.0.1:1", debug: false },
    generate: async () => {
      calls++
      if (calls === 1) return ""
      return '{"selected":[1]}'
    },
  })
  host.defineSession("ses_v32_empty")
  host.sessions.get("ses_v32_empty").messages = [
    { type: "user", text: "Please inspect the plugin release artifact build command steps for nightly" },
  ]
  const cleanup = await plugin.setup(host.ctx)
  try {
    const first = await H.fireContext(host, "ses_v32_empty")
    out.firstBlock = first.block
    out.callsAfterFirst = host.calls.length
    const second = await H.fireContext(host, "ses_v32_empty")
    out.callsAfterSecond = host.calls.length
    out.secondBlock = second.block
  } finally {
    await cleanup?.()
  }
} else if (scenario === "full_timeout") {
  const server = Bun.serve({
    port: 0,
    async fetch(req) {
      const body = (await req.json()) as { input?: string[] }
      await sleep(350)
      const count = Array.isArray(body.input) ? body.input.length : 1
      const vec = new Array(1024).fill(0.01)
      return new Response(JSON.stringify({ embeddings: Array.from({ length: count }, () => vec) }), {
        headers: { "Content-Type": "application/json" },
      })
    },
  })
  try {
    H.seedStore(DIR, [
      {
        id: "p1",
        text: "The release build command is bun run build:release.",
        category: "project",
        scope: "project",
        projectID: H.projectDirCanonical,
      },
    ])
    const host = H.makeHost({
      directory: H.projectDirRaw,
      options: {
        embeddingProvider: "local-ollama",
        embeddingUrl: `http://127.0.0.1:${server.port}`,
        rerank: true,
        embedTimeoutMs: 1000,
        rerankTimeoutMs: 500,
        hookTimeoutMs: 2500,
      },
      generate: async () => {
        await sleep(250)
        return '{"selected":[1]}'
      },
    })
    host.defineSession("ses_v32_full_timeout")
    host.sessions.get("ses_v32_full_timeout").messages = [
      { type: "user", text: "Please confirm the nightly release artifact build command for this plugin" },
    ]
    const cleanup = await plugin.setup(host.ctx)
    try {
      const started = Date.now()
      const { block, ms } = await H.fireContext(host, "ses_v32_full_timeout")
      out.totalMs = Date.now() - started
      out.ms = ms
      out.calls = host.calls.length
      out.block = block
    } finally {
      await cleanup?.()
    }
  } finally {
    server.stop(true)
  }
} else if (scenario === "auto") {
  H.seedStore(
    DIR,
    [
      {
        id: "p1",
        text: "The release build command is bun run build:release.",
        category: "project",
        scope: "project",
        projectID: H.projectDirCanonical,
      },
    ],
    [],
    "KEEP THIS SUMMARY",
  )
  await writeFile(
    join(DIR, "state.json"),
    JSON.stringify({ sessions: {}, inProgress: {}, injectedSessions: { ses_acp_mark: 123 } }),
  )
  let mainCalls = 0
  let dedupCalls = 0
  const host = H.makeHost({
    directory: H.projectDirRaw,
    options: { auto: true, rerank: false, embeddingUrl: "http://127.0.0.1:1", dreamModel: "DAWNFM/dream-test" },
    generate: async (input: any) => {
      const prompt = String(input?.prompt ?? "")
      if (prompt.includes("You are the memory consolidation module")) {
        mainCalls++
        return JSON.stringify({
          new: [{ text: "Bun is the preferred runtime for this plugin's tests", category: "preferences", scope: "global" }],
          summary: "THIS SUMMARY MUST BE IGNORED",
        })
      }
      if (prompt.includes("deduplication checker")) {
        dedupCalls++
        return '{"duplicates":[]}'
      }
      return "{}"
    },
  })
  host.defineSession("ses_v32_auto", {})
  host.sessions.get("ses_v32_auto").messages = [
    { id: "m1", type: "user", text: "Record the durable bun runtime preference.", time: { created: 1000, completed: 1000 } },
  ]

  const eventQueue: any[] = []
  const pushEvent = (ev: any) => eventQueue.push(ev)
  host.ctx.event.subscribe = async function* ({ signal }: any) {
    while (!signal.aborted) {
      if (eventQueue.length) {
        yield eventQueue.shift()
        continue
      }
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 2)
        signal.addEventListener(
          "abort",
          () => {
            clearTimeout(timer)
            resolve()
          },
          { once: true },
        )
      })
    }
  }
  const idleEvent = { type: "session.idle", data: { sessionID: "ses_v32_auto" } }
  const cleanup = await plugin.setup(host.ctx)
  try {
    pushEvent(idleEvent)
    for (let i = 0; i < 100 && mainCalls === 0; i++) await sleep(10)
    out.mainCallsAfterFirst = mainCalls
    for (let i = 0; i < 50; i++) {
      const st = JSON.parse(await readFile(join(DIR, "state.json"), "utf8"))
      if (st.sessions?.ses_v32_auto === 1000 && !st.inProgress?.ses_v32_auto) break
      await sleep(10)
    }
    out.saved = H.readStoreFile(DIR)
    out.state1 = JSON.parse(await readFile(join(DIR, "state.json"), "utf8"))

    pushEvent(idleEvent)
    await sleep(30)
    out.mainCallsAfterCooldownSkip = mainCalls

    await sleep(90)
    pushEvent(idleEvent)
    await sleep(40)
    out.mainCallsAfterNoProgressSkip = mainCalls

    host.sessions.get("ses_v32_auto").messages = [
      { id: "m1", type: "user", text: "Record the durable bun runtime preference.", time: { created: 1000, completed: 1000 } },
      { id: "m2", type: "user", text: "Also record the pnpm constraint.", time: { created: 2000, completed: 2000 } },
    ]
    pushEvent(idleEvent)
    for (let i = 0; i < 100 && mainCalls < 2; i++) await sleep(10)
    out.mainCallsAfterProgress = mainCalls
    for (let i = 0; i < 50; i++) {
      const st = JSON.parse(await readFile(join(DIR, "state.json"), "utf8"))
      if (st.sessions?.ses_v32_auto === 2000) break
      await sleep(10)
    }
    out.state2 = JSON.parse(await readFile(join(DIR, "state.json"), "utf8"))
    out.dedupCalls = dedupCalls
  } finally {
    await cleanup?.()
  }
}

console.log("V32_RESULT " + JSON.stringify(out))
