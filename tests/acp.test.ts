// ACP first-turn frozen injection + DREAM gates (v2.1).
//
// Verified hook shape: @opencode/plugin 2.0.18 SessionPrompt is
// { sessionID, messageID, prompt: { text, files?, agents?, skills? },
//   metadata?, delivery } — it carries NO model/provider, so ACP detection
// goes through session.get() (see getSessionInfo in src/index.ts). The logic
// below is the testable core of that hook.
import { describe, expect, test } from "bun:test"
import {
  createFirstTurnInjector,
  dreamDecision,
  isAcpProvider,
  isAcpSession,
  parseModelRef,
  shouldSkipDream,
  type FirstTurnInjectorDeps,
  type SessionInfo,
} from "../src/acp.ts"

const BLOCK = "<memory>\nnote\n</memory>"

function fakeDeps(overrides: Partial<FirstTurnInjectorDeps> = {}) {
  const state: { injectedSessions?: Record<string, number> } = { injectedSessions: {} }
  let saves = 0
  const deps: FirstTurnInjectorDeps = {
    getSessionInfo: async () => ({ providerID: "antigravity-acp", directory: "/p" }),
    getState: async () => state,
    saveState: async (next) => {
      saves += 1
      state.injectedSessions = next.injectedSessions
    },
    buildBlock: async () => BLOCK,
    now: () => 1234,
    ...overrides,
  }
  return { deps, state, saves: () => saves }
}

describe("parseModelRef", () => {
  test("parses provider/model and optional #variant", () => {
    expect(parseModelRef("dawnfm/deepseek-v4.1-flash-1017")).toEqual({
      providerID: "dawnfm",
      id: "deepseek-v4.1-flash-1017",
    })
    expect(parseModelRef("dawnfm/deepseek-v4.1-flash-1017#max")).toEqual({
      providerID: "dawnfm",
      id: "deepseek-v4.1-flash-1017",
      variant: "max",
    })
    expect(parseModelRef(" opencode-go/muse-ember-1.1-free ")).toEqual({
      providerID: "opencode-go",
      id: "muse-ember-1.1-free",
    })
  })

  test("keeps slashes inside the model id", () => {
    expect(parseModelRef("provider/org/model")).toEqual({ providerID: "provider", id: "org/model" })
  })

  test("rejects empty and malformed values", () => {
    for (const value of [undefined, null, "", "   ", "no-slash", "/model", "provider/", 42, {}]) {
      expect(parseModelRef(value)).toBeUndefined()
    }
  })
})

describe("ACP detection", () => {
  test("provider id is exact", () => {
    expect(isAcpProvider("antigravity-acp")).toBe(true)
    for (const id of ["antigravity", "antigravity-acp-v2", "opencode", undefined]) {
      expect(isAcpProvider(id)).toBe(false)
    }
  })

  test("session detection uses the model provider or the agy agent", () => {
    expect(isAcpSession({ providerID: "antigravity-acp" })).toBe(true)
    expect(isAcpSession({ model: { providerID: "antigravity-acp" } })).toBe(true)
    expect(isAcpSession({ agent: "agy-worker" })).toBe(true)
    expect(isAcpSession({ agent: "agy-director" })).toBe(true)
    expect(isAcpSession({ providerID: "dawnfm", agent: "general" })).toBe(false)
    expect(isAcpSession(undefined)).toBe(false)
  })
})

describe("DREAM gates", () => {
  test("subagent sessions are always skipped", () => {
    expect(shouldSkipDream({ parentID: "ses_root" })).toBe(true)
    expect(shouldSkipDream({})).toBe(false)
    expect(dreamDecision({ parentID: "ses_root", providerID: "dawnfm" })).toEqual({
      run: false,
      reason: "subagent",
    })
  })

  test("ACP sessions are skipped unless a DREAM model is configured", () => {
    expect(dreamDecision({ providerID: "antigravity-acp" })).toEqual({ run: false, reason: "acp-no-model" })
    expect(dreamDecision({ model: { providerID: "antigravity-acp" } }, { dreamModel: { providerID: "p", id: "m" } })).toEqual({
      run: true,
    })
    expect(dreamDecision({ providerID: "dawnfm" })).toEqual({ run: true })
    expect(dreamDecision(undefined)).toEqual({ run: true })
    // The session model resolved from session.get() can override the cached info.
    expect(dreamDecision({}, { sessionProviderID: "antigravity-acp" })).toEqual({
      run: false,
      reason: "acp-no-model",
    })
  })
})

describe("createFirstTurnInjector", () => {
  test("injects once on the first turn and preserves the user's message", async () => {
    const { deps, state } = fakeDeps()
    const inject = createFirstTurnInjector(deps)
    const event: { sessionID: string; prompt: { text: string } } = {
      sessionID: "ses_1",
      prompt: { text: "fix the failing test" },
    }
    expect(await inject(event)).toBe(true)
    expect(event.prompt.text).toBe(`${BLOCK}\n\nfix the failing test`)
    expect(state.injectedSessions?.ses_1).toBe(1234)

    const second = { sessionID: "ses_1", prompt: { text: "another turn" } }
    expect(await inject(second)).toBe(false)
    expect(second.prompt.text).toBe("another turn")
  })

  test("persisted state prevents re-injection across instances (restart)", async () => {
    const { deps, state } = fakeDeps()
    const first = createFirstTurnInjector(deps)
    await first({ sessionID: "ses_1", prompt: { text: "hello" } })
    expect(state.injectedSessions?.ses_1).toBe(1234)

    const afterRestart = createFirstTurnInjector(deps)
    const event = { sessionID: "ses_1", prompt: { text: "after restart" } }
    expect(await afterRestart(event)).toBe(false)
    expect(event.prompt.text).toBe("after restart")
  })

  test("non-ACP sessions are never injected", async () => {
    const { deps, state, saves } = fakeDeps({
      getSessionInfo: async () => ({ providerID: "dawnfm", directory: "/p" }),
    })
    const inject = createFirstTurnInjector(deps)
    const event = { sessionID: "ses_2", prompt: { text: "hello" } }
    expect(await inject(event)).toBe(false)
    expect(event.prompt.text).toBe("hello")
    expect(state.injectedSessions).toEqual({})
    expect(saves()).toBe(0)
  })

  test("a prompt already carrying <memory> is left untouched", async () => {
    const { deps } = fakeDeps()
    const inject = createFirstTurnInjector(deps)
    const text = `${BLOCK}\n\nforwarded prompt`
    const event = { sessionID: "ses_3", prompt: { text } }
    expect(await inject(event)).toBe(false)
    expect(event.prompt.text).toBe(text)
  })

  test("an empty block skips injection but marks the session checked (v3.2)", async () => {
    const { deps, state } = fakeDeps({ buildBlock: async () => undefined })
    const inject = createFirstTurnInjector(deps)
    const event = { sessionID: "ses_4", prompt: { text: "hello" } }
    expect(await inject(event)).toBe(false)
    expect(event.prompt.text).toBe("hello")
    // Persisted even on abstain so a plugin reload never retries on later turns.
    expect(state.injectedSessions).toEqual({ ses_4: 1234 })
  })

  test("concurrent first prompts inject exactly once", async () => {
    const { deps } = fakeDeps()
    const inject = createFirstTurnInjector(deps)
    const a = { sessionID: "ses_5", prompt: { text: "a" } }
    const b = { sessionID: "ses_5", prompt: { text: "b" } }
    const results = await Promise.all([inject(a), inject(b)])
    expect(results.filter(Boolean)).toHaveLength(1)
    // Exactly one prompt carries the block; the other stays byte-identical.
    const texts = [a.prompt.text, b.prompt.text]
    expect(texts).toContain(`${BLOCK}\n\na`)
    expect(texts).toContain("b")
  })

  test("a failing state save never breaks the injection", async () => {
    const { deps } = fakeDeps({
      saveState: async () => {
        throw new Error("disk full")
      },
    })
    const inject = createFirstTurnInjector(deps)
    const event = { sessionID: "ses_6", prompt: { text: "hello" } }
    expect(await inject(event)).toBe(true)
    expect(event.prompt.text.startsWith(BLOCK)).toBe(true)
  })

  test("the persisted map is bounded", async () => {
    const { deps, state } = fakeDeps({
      maxInjected: 2,
    })
    const inject = createFirstTurnInjector(deps)
    for (const id of ["s1", "s2", "s3"]) {
      await inject({ sessionID: id, prompt: { text: "x" } })
    }
    expect(Object.keys(state.injectedSessions ?? {})).toHaveLength(2)
  })
})

// The ACP signal is read from session.get(); this guards against a future
// refactor dropping either source of truth.
describe("SessionInfo contract", () => {
  test("accepts the shape produced by getSessionInfo", () => {
    const info: SessionInfo = {
      directory: "/p",
      parentID: undefined,
      providerID: "antigravity-acp",
      agent: "agy-worker",
      model: { providerID: "antigravity-acp" },
    }
    expect(isAcpSession(info)).toBe(true)
  })
})
