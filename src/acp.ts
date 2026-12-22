// ---------------------------------------------------------------------------
// ACP bridge (antigravity-acp provider) — pure, testable logic split out of
// src/index.ts so the hook wiring stays thin and this file can be unit-tested
// without the OpenCode runtime.
//
// Two behaviours live here:
//
//   1. First-turn frozen L0 injection. ACP turns are rendered by the `agy`
//      CLI, which does not run our `context` hook the way the native loop
//      does, so the memory block is prepended ONCE to the first user prompt
//      of the session. Idempotence is guarded three ways: an in-memory Set,
//      a persisted `state.injectedSessions[sessionID]` entry (survives
//      restarts / multiple plugin instances), and a `<memory>` marker check
//      on the prompt itself.
//
//   2. DREAM gate. Subagent sessions (parentID set) never consolidate, and
//      ACP sessions never auto-consolidate unless a dedicated dream model is
//      configured — a DREAM turn on agy would spawn an expensive external
//      agent for a task a cheap text model can do.
// ---------------------------------------------------------------------------

import type { ModelRef } from "./core.ts"

/** The provider id OpenCode uses for the Antigravity ACP integration. */
export const ACP_PROVIDER_ID = "antigravity-acp"

export type SessionInfo = {
  directory?: string
  parentID?: string
  providerID?: string
  agent?: string
  model?: { providerID?: string }
}

export function isAcpProvider(providerID: string | undefined): boolean {
  return providerID === ACP_PROVIDER_ID
}

// Session-level ACP detection. The `prompt` hook (SessionPrompt) carries only
// { sessionID, messageID, prompt, metadata, delivery } — no model — so the
// provider must come from session.get(). Two independent signals are accepted:
// the persisted session model's provider, and the agent id (`agy-*` agents are
// only ever used with antigravity-acp models, and the agent is set before the
// first prompt while the model may not be persisted yet).
export function isAcpSession(info: SessionInfo | undefined): boolean {
  if (!info) return false
  if (isAcpProvider(info.providerID) || isAcpProvider(info.model?.providerID)) return true
  const agent = info.agent?.toLowerCase() ?? ""
  return agent === "agy" || agent.startsWith("agy-") || agent.startsWith("agy_")
}

// DREAM must never run for a subagent session: those turns are spawned by
// another agent, are usually narrow tool work, and consolidating them would
// duplicate the parent's lessons while spending tokens on every fan-out.
export function shouldSkipDream(info: SessionInfo | undefined): boolean {
  return !!info?.parentID
}

export type DreamDecision = { run: true } | { run: false; reason: "subagent" | "acp-no-model" }

/**
 * Single DREAM gate used by the scheduler (cheap check) and consolidate()
 * (authoritative check). An ACP session without a dedicated DREAM model is
 * skipped: ctx.generate.text would otherwise spawn an expensive external
 * `agy` turn for every idle session.
 */
export function dreamDecision(
  info: SessionInfo | undefined,
  opts: { dreamModel?: ModelRef; sessionProviderID?: string } = {},
): DreamDecision {
  if (shouldSkipDream(info)) return { run: false, reason: "subagent" }
  const provider = opts.sessionProviderID ?? info?.providerID ?? info?.model?.providerID
  if (isAcpProvider(provider) && !opts.dreamModel) return { run: false, reason: "acp-no-model" }
  return { run: true }
}

/**
 * Parse "providerID/modelID" or "providerID/modelID#variant".
 * Returns undefined for empty/invalid input so callers can fall back.
 */
export function parseModelRef(value: unknown): ModelRef | undefined {
  if (typeof value !== "string") return undefined
  const raw = value.trim()
  if (!raw) return undefined
  const [ref, variant] = raw.split("#")
  if (!ref) return undefined
  const slash = ref.indexOf("/")
  if (slash <= 0 || slash === ref.length - 1) return undefined
  const providerID = ref.slice(0, slash).trim()
  const id = ref.slice(slash + 1).trim()
  if (!providerID || !id) return undefined
  const variantID = variant?.trim()
  return variantID ? { providerID, id, variant: variantID } : { providerID, id }
}

// ---------------------------------------------------------------------------
// First-turn injection
// ---------------------------------------------------------------------------

export type InjectedSessions = Record<string, number>

export type FirstTurnPromptEvent = {
  sessionID?: string
  prompt?: { text?: string }
  /**
   * Forward-compatible signal: SessionPrompt in @opencode/plugin 2.0.18 has
   * no model field, but if a future version adds one it is authoritative.
   */
  model?: { providerID?: string }
}

export type FirstTurnInjectorDeps = {
  getSessionInfo: (sessionID: string) => Promise<SessionInfo | undefined>
  getState: () => Promise<{ injectedSessions?: InjectedSessions }>
  saveState: (state: { injectedSessions?: InjectedSessions }) => Promise<void>
  /**
   * v3: the current user text is passed through so the block can be built by
   * the query-aware retriever instead of a static "top core facts" dump.
   */
  buildBlock: (sessionID: string, info: SessionInfo, promptText?: string) => Promise<string | undefined>
  now?: () => number
  /** Persisted id cap: oldest entries are trimmed beyond it. */
  maxInjected?: number
  log?: (level: "debug" | "info" | "warn" | "error", message: string, extra?: Record<string, unknown>) => void
  /**
   * v3.2: history-based first-turn check. After a hot reload an existing
   * multi-turn conversation has no in-memory/persisted marker, so this callback
   * (wired to the session message history in src/index.ts) detects count > 1
   * and skips injection immediately.
   */
  isFirstTurn?: (sessionID: string) => Promise<boolean>
}

const trimInjected = (injected: InjectedSessions, max: number): InjectedSessions => {
  const entries = Object.entries(injected)
  if (entries.length <= max) return injected
  entries.sort((a, b) => b[1] - a[1])
  return Object.fromEntries(entries.slice(0, max))
}

const MEMORY_ENVELOPE_RE = /<memory>[\s\S]*?<\/memory>/i
const MAX_DONE_SESSIONS = 2000

/**
 * Build the prompt-hook handler. Returns true when the block was injected.
 * The handler mutates `event.prompt.text` in place (the hook contract) and
 * keeps the user's own message intact after the block.
 */
export function createFirstTurnInjector(deps: FirstTurnInjectorDeps) {
  // Bounded insertion-ordered Set: an LRU-ish cap keeps memory flat in a
  // long-lived plugin process while still guarding thousands of sessions.
  const done = new Set<string>()
  const inFlight = new Set<string>()
  const now = deps.now ?? (() => Date.now())
  const maxInjected = deps.maxInjected ?? 1000

  const rememberDone = (sessionID: string) => {
    if (done.has(sessionID)) return
    if (done.size >= MAX_DONE_SESSIONS) {
      const oldest = done.values().next().value
      if (oldest) done.delete(oldest)
    }
    done.add(sessionID)
  }

  const persistChecked = async (
    sessionID: string,
    existing?: { injectedSessions?: InjectedSessions },
  ): Promise<void> => {
    try {
      const state = existing ?? (await deps.getState())
      if (state.injectedSessions?.[sessionID]) return
      state.injectedSessions = trimInjected(
        { ...(state.injectedSessions ?? {}), [sessionID]: now() },
        maxInjected,
      )
      await deps.saveState(state)
    } catch (err) {
      deps.log?.("warn", "acp l0 marker save failed", { sessionID, error: String(err) })
    }
  }

  return async function inject(event: FirstTurnPromptEvent): Promise<boolean> {
    const sessionID = event.sessionID
    const prompt = event.prompt
    if (!sessionID || !prompt) return false
    const text = String(prompt.text ?? "")
    if (!text) return false
    if (done.has(sessionID) || inFlight.has(sessionID)) return false
    // A prompt that already carries an actual <memory>...</memory> envelope
    // (e.g. replayed / forwarded) is never injected twice: double blocks are
    // pure token waste. A casual user mention of "<memory>" is NOT an envelope.
    if (MEMORY_ENVELOPE_RE.test(text)) {
      rememberDone(sessionID)
      return false
    }
    // Reserve the session BEFORE the first await so two concurrent prompts in
    // the same session cannot both inject. This is only in-flight state: a
    // transient lookup failure must NOT lock the session out of `done`.
    inFlight.add(sessionID)
    try {
      let info: SessionInfo | undefined
      try {
        info = await deps.getSessionInfo(sessionID)
      } catch (err) {
        deps.log?.("debug", "acp l0 skipped: session info unavailable", { sessionID, error: String(err) })
        return false
      }
      const acp = isAcpSession(info) || isAcpProvider(event.model?.providerID)
      if (!acp) {
        // A resolved non-ACP session can be remembered; an unresolved lookup
        // (info undefined) may be transient and must be retried next turn.
        if (info) rememberDone(sessionID)
        deps.log?.("debug", "acp l0 skipped: not an ACP session", {
          sessionID,
          providerID: info?.providerID ?? info?.model?.providerID,
          agent: info?.agent,
        })
        return false
      }
      let state: { injectedSessions?: InjectedSessions }
      try {
        state = await deps.getState()
      } catch (err) {
        deps.log?.("debug", "acp l0 skipped: state unavailable", { sessionID, error: String(err) })
        return false
      }
      if (state.injectedSessions?.[sessionID]) {
        rememberDone(sessionID)
        deps.log?.("debug", "acp l0 skipped: already injected (persisted)", { sessionID })
        return false
      }
      if (deps.isFirstTurn) {
        let first = true
        try {
          first = await deps.isFirstTurn(sessionID)
        } catch (err) {
          deps.log?.("debug", "acp l0 skipped: first-turn check unavailable", { sessionID, error: String(err) })
          return false
        }
        if (!first) {
          rememberDone(sessionID)
          await persistChecked(sessionID, state)
          deps.log?.("debug", "acp l0 skipped: not first turn", { sessionID })
          return false
        }
      }
      const block = await deps.buildBlock(sessionID, info ?? {}, text)
      if (!block) {
        // Turn 1 abstained: still mark the session checked so plugin reloads
        // never retry injection on later turns of the same conversation.
        rememberDone(sessionID)
        await persistChecked(sessionID, state)
        deps.log?.("debug", "acp l0 abstained on first turn (marked checked)", { sessionID })
        return false
      }

      prompt.text = `${block}\n\n${text}`
      rememberDone(sessionID)
      state.injectedSessions = trimInjected(
        { ...(state.injectedSessions ?? {}), [sessionID]: now() },
        maxInjected,
      )
      try {
        await deps.saveState(state)
      } catch (err) {
        // The injection stands: persistence is only a cross-instance guard.
        deps.log?.("warn", "acp l0 injected but state save failed", { sessionID, error: String(err) })
      }
      deps.log?.("debug", "acp l0 injected", { sessionID, chars: block.length })
      return true
    } finally {
      inFlight.delete(sessionID)
    }
  }
}
