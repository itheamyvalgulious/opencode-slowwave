// ---------------------------------------------------------------------------
// Deterministic time bounds for every model-facing operation.
//
// A chat turn must never inherit a provider stall: the recall reranker, the
// live query embedding and the whole context hook are each wrapped in a
// Promise.race with a hard deadline. The raced promise keeps running (there is
// no way to cancel an arbitrary promise) but its rejection is swallowed here so
// a late failure can never surface as an unhandled rejection.
// ---------------------------------------------------------------------------

export class TimeoutError extends Error {
  readonly ms: number
  constructor(label: string, ms: number) {
    super(label + " timed out after " + ms + "ms")
    this.name = "TimeoutError"
    this.ms = ms
  }
}

/** Settle with the promise, or reject with TimeoutError after ms. */
export function withTimeout<T>(promise: Promise<T>, ms: number, label = "operation"): Promise<T> {
  if (!(ms > 0) || !Number.isFinite(ms)) return promise
  return new Promise<T>((resolve, reject) => {
    let settled = false
    const timer = setTimeout(() => {
      if (settled) return
      settled = true
      reject(new TimeoutError(label, ms))
    }, ms)
    // Never keep a test process / CLI alive just for a guard timer.
    ;(timer as { unref?: () => void }).unref?.()
    promise.then(
      (value) => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        resolve(value)
      },
      (err) => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        reject(err)
      },
    )
  })
}

/** Like withTimeout, but resolves to the fallback instead of throwing. */
export async function withTimeoutOr<T>(promise: Promise<T>, ms: number, fallback: T, label = "operation"): Promise<T> {
  try {
    return await withTimeout(promise, ms, label)
  } catch {
    return fallback
  }
}

export function isTimeoutError(err: unknown): err is TimeoutError {
  return !!err && typeof err === "object" && (err as { name?: string }).name === "TimeoutError"
}
