// ---------------------------------------------------------------------------
// v3 — Credential-shaped token redaction for memory writes.
//
// Ported from oh-my-pi `memory-backend/redact.ts`: recall puts stored memories
// back into the prompt, so one leaked key reaches every later provider call.
// Everything that reaches the store (explicit memory_write, DREAM extraction,
// gardening COMPRESS output) is scrubbed here first.
//
// Covered: AWS access keys, GitHub/npm/Slack/Google prefixes, `sk-` style keys,
// `Authorization: Bearer ...`, PEM private keys, JWT triplets, keyword-anchored
// secrets (`password=...`, `token_...`, `api_key: ...`) and long hex tokens.
// ---------------------------------------------------------------------------

// Fixed-prefix provider tokens. Each is anchored on a literal, so it matches in
// one pass with no backtracking.
const PATTERNS: Array<[RegExp, string]> = [
  [/(?:AKIA|ASIA)[A-Z0-9]{16}/g, "aws_access_key"],
  [/(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}/g, "github_token"],
  [/github_pat_[A-Za-z0-9_]{20,}/g, "github_pat"],
  [/npm_[A-Za-z0-9]{30,}/g, "npm_token"],
  [/xox[baprs]-[A-Za-z0-9-]{10,}/g, "slack_token"],
  [/AIza[A-Za-z0-9_-]{30,}/g, "google_api_key"],
  [/sk-[A-Za-z0-9_-]{16,}/g, "sk_key"],
  [/-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g, "pem_private_key"],
  [/\bBearer\s+[A-Za-z0-9._~+/=-]{12,}/g, "bearer_token"],
  [/\b[0-9a-fA-F]{48,}\b/g, "hex_token"],
]

// Longest first, so `token_` wins over `tok` and reports the full match start.
const KEYWORDS = ["password", "secret", "token", "key", "tok", "sk", "pk", "rk"]
// A segment mixing letters and digits is credential-like at 12 characters.
// Letters alone need 16, which still catches `password-supersecretvalue` while
// leaving `authentication` and `configuration` alone.
const MIN_MIXED_SEGMENT = 12
const MIN_LETTERS_SEGMENT = 16

const isDelimiter = (code: number) => code === 45 || code === 95

function isCredentialSegment(length: number, letter: boolean, digit: boolean): boolean {
  if (!letter && !digit) return false
  if (letter && digit) return length >= MIN_MIXED_SEGMENT
  return length >= MIN_LETTERS_SEGMENT
}

const isTokenChar = (code: number) =>
  (code >= 48 && code <= 57) || (code >= 65 && code <= 90) || (code >= 97 && code <= 122) || isDelimiter(code)

function keywordStart(input: string, delimiter: number): number {
  for (const keyword of KEYWORDS) {
    const start = delimiter - keyword.length
    if (start >= 0 && input.startsWith(keyword, start)) return start
  }
  return -1
}

/**
 * Redact `secret_aB3dEfGh1JkLmN` style keyword-anchored secrets without
 * rescanning the tail once per candidate. Runs of token characters are split
 * into segments once, the credential-looking segments are flagged, and a suffix
 * sweep lets every delimiter be judged in constant time.
 */
function redactKeywordSecrets(input: string): string {
  let out = ""
  let copied = 0
  let index = 0
  while (index < input.length) {
    if (!isTokenChar(input.charCodeAt(index))) {
      index++
      continue
    }

    const runStart = index
    const starts: number[] = [runStart]
    const credential: boolean[] = []
    let length = 0
    let letter = false
    let digit = false
    while (index < input.length && isTokenChar(input.charCodeAt(index))) {
      const current = input.charCodeAt(index)
      if (isDelimiter(current)) {
        credential.push(isCredentialSegment(length, letter, digit))
        starts.push(index + 1)
        length = 0
        letter = false
        digit = false
      } else {
        length++
        if (current >= 48 && current <= 57) digit = true
        else letter = true
      }
      index++
    }
    credential.push(isCredentialSegment(length, letter, digit))
    const runEnd = index

    const suffix: boolean[] = Array.from({ length: credential.length + 1 }, () => false)
    for (let k = credential.length - 1; k >= 0; k--) suffix[k] = suffix[k + 1] || credential[k]!
    let redactedAt = -1
    for (let k = 1; k < starts.length; k++) {
      if (!suffix[k]) continue
      const start = keywordStart(input, starts[k]! - 1)
      if (start < 0 || start < copied || start < runStart) continue
      out += `${input.slice(copied, start)}[REDACTED]`
      copied = runEnd
      redactedAt = k
      break
    }
    void redactedAt
  }
  return copied === 0 ? input : out + input.slice(copied)
}

const MIN_JWT_SEGMENT = 16

/** Redact `header.payload.signature` tokens by anchoring on the dots. */
function redactJwts(input: string): string {
  let out = ""
  let copied = 0
  let dot = input.indexOf(".")
  while (dot > 0) {
    let start = dot
    while (start > copied && isTokenChar(input.charCodeAt(start - 1))) start--
    let middle = dot + 1
    while (middle < input.length && isTokenChar(input.charCodeAt(middle))) middle++
    let end = middle + 1
    while (end < input.length && isTokenChar(input.charCodeAt(end))) end++
    const looksLikeJwt =
      dot - start >= MIN_JWT_SEGMENT &&
      input.charCodeAt(middle) === 46 &&
      middle - dot - 1 >= MIN_JWT_SEGMENT &&
      end - middle - 1 >= MIN_JWT_SEGMENT
    if (looksLikeJwt) {
      out += `${input.slice(copied, start)}[REDACTED]`
      copied = end
      dot = input.indexOf(".", end)
      continue
    }
    dot = input.indexOf(".", dot + 1)
  }
  return copied === 0 ? input : out + input.slice(copied)
}

/** Scrub every credential-shaped token from a free-form memory text. */
export function redactMemorySecrets(input: string): string {
  if (!input) return ""
  let out = redactJwts(redactKeywordSecrets(String(input)))
  for (const [pattern, kind] of PATTERNS) {
    out = out.replace(pattern, `[REDACTED:${kind}]`)
  }
  return out
}

/** Alias kept for call sites that just want "scrub this string". */
export const redactSecrets = redactMemorySecrets

/** True when the text still carries something the scrubber recognises. */
export function containsSecret(input: string): boolean {
  return redactMemorySecrets(input) !== input
}

export type TextFieldHolder = {
  text?: unknown
  [k: string]: unknown
}

/**
 * Redact the text-bearing fields of a record in place (returns a new object
 * only when something changed). `target_id`/ids are never text-redacted.
 */
export function redactMemoryFields<T extends TextFieldHolder>(value: T): T {
  let out: T | undefined
  for (const field of ["text", "title", "reason"] as const) {
    const text = value[field]
    if (typeof text !== "string") continue
    const clean = redactMemorySecrets(text)
    if (clean === text) continue
    if (!out) out = { ...value }
    ;(out as Record<string, unknown>)[field] = clean
  }
  return out ?? value
}
