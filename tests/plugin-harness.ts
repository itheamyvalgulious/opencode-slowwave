// Minimal in-process mock of the OpenCode 2.0.18 plugin context, shared by the
// regression tests. It exposes only the surface src/index.ts actually uses.
import fs from "node:fs"
import path from "node:path"

export type GenerateInput = { model?: any; prompt: string; signal?: AbortSignal }
export type ChatRec = { prompt: string; modelID: string | null; providerID: string | null; ms: number; ok: boolean; error?: string }

export type HostOptions = {
  directory?: string
  parentID?: string
  options?: Record<string, unknown>
  generate?: (input: GenerateInput) => Promise<string>
}

export function makeHost(opts: HostOptions = {}) {
  const hooks = new Map<string, Function>()
  const tools = new Map<string, any>()
  const commands = new Map<string, any>()
  const sessions = new Map<string, any>()
  const calls: ChatRec[] = []
  const prompts: any[] = []
  const directory = opts.directory ?? "/home/ithea/projects/opencode-plugins"

  const defineSession = (sessionID: string, info: any = {}) => {
    sessions.set(sessionID, { info: { location: { directory }, model: { providerID: "DAWNFM", id: "test-model" }, ...info } })
  }

  const ctx: any = {
    app: {},
    location: { directory },
    options: opts.options ?? {},
    agent: {}, aisdk: {}, integration: {}, mcp: {}, model: {}, permission: {}, plugin: {},
    provider: {}, reference: {}, rpc: {}, shell: {}, skill: {}, storage: {}, vcs: {}, websearch: {}, worktree: {},
    experimental: {},
    generate: {
      text: async (input: GenerateInput) => {
        const started = Date.now()
        const modelID = input?.model?.id ? String(input.model.id) : null
        const providerID = input?.model?.providerID ? String(input.model.providerID) : null
        // Record the ATTEMPT immediately: a stalled call must still be visible.
        const rec: ChatRec = {
          prompt: String(input?.prompt ?? ""),
          modelID,
          providerID,
          ms: 0,
          ok: false,
        }
        calls.push(rec)
        try {
          const text = opts.generate ? await opts.generate(input) : '{"selected":[]}'
          rec.ok = true
          rec.ms = Date.now() - started
          return { text }
        } catch (err) {
          rec.ok = false
          rec.ms = Date.now() - started
          rec.error = err instanceof Error ? err.message : String(err)
          throw err
        }
      },
    },
    event: {
      subscribe: async function* (arg: any) {
        await new Promise<void>((res) => { arg?.signal?.addEventListener("abort", () => res()) })
      },
    },
    session: {
      get: async (arg: any) => {
        const session = sessions.get(arg.sessionID)
        if (!session) throw new Error("session_not_found:" + arg.sessionID)
        return session.info
      },
      context: async (arg: any) => sessions.get(arg.sessionID)?.messages ?? [],
      prompt: async (input: any) => { prompts.push(input); return { ok: true } },
      hook: async (name: string, cb: Function) => { hooks.set(name, cb); return { dispose: async () => {} } },
    },
    tool: {
      list: async () => [...tools.values()],
      transform: async (cb: any) => {
        cb({
          add: (def: any) => { tools.set(def.name, def) },
          list: () => [...tools.values()],
          get: (id: string) => tools.get(id),
          update: () => {}, remove: () => {}, namespace: () => {},
        })
        return { dispose: async () => {} }
      },
    },
    command: {
      list: async () => [...commands.values()],
      reload: async () => {},
      transform: async (cb: any) => {
        cb({ add: (def: any) => { commands.set(def.name, def) } })
        return { dispose: async () => {} }
      },
    },
  }

  return { ctx, hooks, tools, commands, sessions, calls, prompts, defineSession }
}

export const projectDirCanonical = "/dat/projects/opencode-plugins"
export const projectDirRaw = "/home/ithea/projects/opencode-plugins"

export type SeedEntry = {
  id: string
  text: string
  category?: string
  scope?: "global" | "project"
  projectID?: string
  source?: "explicit" | "dreamed"
  tier?: "core" | "archival" | "temporary"
  status?: string
  weight?: number
  lastSeen?: number
}

export function seedStore(dir: string, entries: SeedEntry[], archived: any[] = [], summary = "") {
  const now = Date.now()
  const store = {
    version: 2,
    summary,
    updatedAt: now,
    entries: entries.map((entry) => ({
      category: "project",
      scope: "global",
      source: "explicit",
      tier: "core",
      status: "ACTIVE",
      weight: 3,
      created: now,
      lastSeen: now,
      sensitivity: "normal",
      ...entry,
    })),
    archived,
  }
  fs.mkdirSync(dir, { recursive: true })
  fs.writeFileSync(path.join(dir, "store.json"), JSON.stringify(store, null, 2))
  fs.writeFileSync(path.join(dir, "state.json"), JSON.stringify({ sessions: {}, inProgress: {}, injectedSessions: {} }))
  return store
}

export function readStoreFile(dir: string): any {
  return JSON.parse(fs.readFileSync(path.join(dir, "store.json"), "utf8"))
}

export function toolCtx(sessionID: string) {
  return { sessionID, agent: "build", messageID: "msg_tool", id: "call_1", signal: new AbortController().signal, progress: async () => {} }
}

export async function fireContext(host: any, sessionID: string) {
  const cb = host.hooks.get("context")
  if (!cb) throw new Error("context hook not registered")
  const event: any = { sessionID, agent: "build", model: { providerID: "DAWNFM", id: "test-model" }, system: [], messages: [], options: {} }
  const started = Date.now()
  await cb(event)
  const block = (event.system ?? []).map((part: any) => String(part?.text ?? "")).join("\n")
  return { block, ms: Date.now() - started }
}
