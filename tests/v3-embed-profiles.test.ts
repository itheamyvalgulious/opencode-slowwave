// ---------------------------------------------------------------------------
// v3.1 — dual embedding profiles (opencode-go / local-ollama / off)
//
// Covers:
//   * OpenAI-compatible /embeddings request shape, Cloudflare browser UA,
//     OAuth token read out of a real (temp) opencode.db via bun:sqlite,
//     401 -> invalidate + re-read retry, response .index sorting;
//   * Ollama /api/embed keep_alive + options.num_gpu;
//   * switching 3072-d <-> 1024-d <-> off without any cache/dimension
//     collision (separate cache files AND namespaced keys);
//   * automatic fallback on HTTP 503 and on a stalled primary;
//   * a LIVE round-trip against the sandbox Ollama (1024-d, keepAlive 2m).
//
// The store-backed modules read OPENCODE_MEMORY_DIR at import time, so the
// temp dir is created BEFORE the dynamic imports (same pattern as the other
// v3 suites).
// ---------------------------------------------------------------------------
import { afterAll, describe, expect, test } from "bun:test"
import { Database } from "bun:sqlite"
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

const tempDir = await mkdtemp(join(tmpdir(), "opencode-memory-v31-"))
process.env.OPENCODE_MEMORY_DIR = tempDir
process.env.OPENCODE_MEMORY_AUTO = "0"
delete process.env.OPENCODE_MEMORY_EMBEDDING_URL
delete process.env.OPENCODE_MEMORY_EMBEDDING_MODEL
delete process.env.OPENCODE_MEMORY_EMBEDDING_PROVIDER
delete process.env.OPENCODE_MEMORY_EMBEDDING_FALLBACK
delete process.env.OPENCODE_MEMORY_EMBEDDING_PROFILES
delete process.env.OPENCODE_DB_PATH
delete process.env.OPENCODE_MEMORY_RERANK

const config = await import("../src/config.ts")
const embedMod = await import("../src/embed.ts")

afterAll(async () => {
  await rm(tempDir, { recursive: true, force: true })
})

const OPENCODE_GO_URL = "https://opencode.ai/inference/go/openai/v1/embeddings"
const OLLAMA_URL = "http://127.0.0.1:11434/api/embed"

/** Deterministic exact-binary vector (survives the 5-decimal rounding). */
function vec(dim: number, seed: number): number[] {
  const out = new Array<number>(dim)
  for (let i = 0; i < dim; i++) out[i] = (((i + seed) % 9) - 4) / 8
  return out
}

function openAiResponse(vectors: number[][], order: "sorted" | "reversed" = "sorted"): string {
  const rows = vectors.map((embedding, index) => ({ index, embedding }))
  const data = order === "reversed" ? rows.slice().reverse() : rows
  return JSON.stringify({ object: "list", model: "gemini-embedding-2", data })
}

function ollamaResponse(vectors: number[][]): string {
  return JSON.stringify({ model: "qwen3-embedding:0.6b", embeddings: vectors })
}

type Captured = { url: string; headers: Record<string, string>; body: any }

function captureFetch(
  handler: (request: Captured, call: number) => Response | Promise<Response>,
): { fetchImpl: typeof fetch; requests: Captured[] } {
  const requests: Captured[] = []
  const fetchImpl = (async (input: any, init: any) => {
    const headers: Record<string, string> = {}
    const raw = init?.headers ?? {}
    if (typeof raw.forEach === "function" && !Array.isArray(raw)) raw.forEach((v: string, k: string) => (headers[k.toLowerCase()] = v))
    else for (const [k, v] of Object.entries(raw)) headers[k.toLowerCase()] = String(v)
    const request: Captured = {
      url: String(input),
      headers,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    }
    requests.push(request)
    return handler(request, requests.length)
  }) as unknown as typeof fetch
  return { fetchImpl, requests }
}

/** Create a throwaway OpenCode SQLite store holding an OAuth credential. */
function writeOpenCodeDb(file: string, access: string): void {
  const db = new Database(file, { create: true })
  db.run("CREATE TABLE IF NOT EXISTS credential (id INTEGER PRIMARY KEY AUTOINCREMENT, integration_id TEXT, value TEXT)")
  db.run("DELETE FROM credential WHERE integration_id = 'opencode'")
  db.run("INSERT INTO credential (integration_id, value) VALUES (?, ?)", [
    "opencode",
    JSON.stringify({ type: "oauth", access, refresh: "refresh-value", expires: Date.now() + 3_600_000 }),
  ])
  db.close()
}

function rotateAccess(file: string, access: string): void {
  const db = new Database(file)
  db.run("UPDATE credential SET value = ? WHERE integration_id = 'opencode'", [
    JSON.stringify({ type: "oauth", access, refresh: "refresh-value", expires: Date.now() + 3_600_000 }),
  ])
  db.close()
}

/* ------------------------------------------------------------------ */
/* opencode-go: OpenAI-compatible transport                            */
/* ------------------------------------------------------------------ */

describe("opencode-go transport", () => {
  test("POSTs {model,input}, sends the Cloudflare-safe UA and the OAuth bearer", async () => {
    const dbFile = join(tempDir, "oauth-a", "opencode.db")
    await mkdir(join(tempDir, "oauth-a"), { recursive: true })
    writeOpenCodeDb(dbFile, "token-alpha")

    const { fetchImpl, requests } = captureFetch(() =>
      new Response(openAiResponse([vec(3072, 0), vec(3072, 3)]), { status: 200 }),
    )
    const embedder = embedMod.createEmbedder({
      type: "openai",
      url: OPENCODE_GO_URL,
      model: "gemini-embedding-2",
      profile: "opencode-go",
      auth: "opencode-oauth",
      dbPath: dbFile,
      cache: false,
      fetchImpl,
    })
    const out = await embedder.embed(["alpha fact", "beta fact"])

    expect(requests.length).toBe(1)
    const request = requests[0]!
    expect(request.url).toBe(OPENCODE_GO_URL)
    expect(request.body).toEqual({ model: "gemini-embedding-2", input: ["alpha fact", "beta fact"] })
    expect(request.headers["user-agent"]).toBe(embedMod.BROWSER_USER_AGENT)
    expect(request.headers["user-agent"]).toContain("Mozilla/5.0")
    expect(request.headers["user-agent"]).toContain("Chrome/131")
    expect(request.headers["authorization"]).toBe("Bearer token-alpha")
    expect(request.headers["content-type"]).toBe("application/json")
    expect(out.length).toBe(2)
    expect(out[0]!.length).toBe(3072)
    expect(out[0]![0]).toBe(vec(3072, 0)[0]!)
    expect(embedder.mode()).toBe("openai")
    expect(embedder.describe?.()).toMatchObject({
      provider: "opencode-go",
      type: "openai",
      model: "gemini-embedding-2",
    })
  })

  test("sorts OpenAI data[] by .index instead of trusting array order", async () => {
    const dbFile = join(tempDir, "oauth-b", "opencode.db")
    await mkdir(join(tempDir, "oauth-b"), { recursive: true })
    writeOpenCodeDb(dbFile, "token-beta")
    const first = vec(3072, 1)
    const second = vec(3072, 2)
    const { fetchImpl } = captureFetch(() =>
      new Response(openAiResponse([first, second], "reversed"), { status: 200 }),
    )
    const embedder = embedMod.createEmbedder({
      type: "openai",
      url: OPENCODE_GO_URL,
      profile: "opencode-go",
      auth: "opencode-oauth",
      dbPath: dbFile,
      cache: false,
      fetchImpl,
    })
    const out = await embedder.embed(["one", "two"])
    expect(out[0]).toEqual(first)
    expect(out[1]).toEqual(second)
    expect(embedMod.parseOpenAiEmbeddings(JSON.parse(openAiResponse([first, second], "reversed")), 2)[0]).toEqual(first)
  })

  test("401 invalidates the cached token, re-reads the DB and retries once", async () => {
    const dbDir = join(tempDir, "oauth-c")
    await mkdir(dbDir, { recursive: true })
    const dbFile = join(dbDir, "opencode.db")
    writeOpenCodeDb(dbFile, "token-old")

    const logs: string[] = []
    const { fetchImpl, requests } = captureFetch((request, call) => {
      if (call === 1) {
        // Simulate a rotated credential: the DB now holds the fresh token.
        rotateAccess(dbFile, "token-new")
        return new Response("unauthorized", { status: 401 })
      }
      return new Response(openAiResponse([vec(3072, 5)]), { status: 200 })
    })
    const embedder = embedMod.createEmbedder({
      type: "openai",
      url: OPENCODE_GO_URL,
      profile: "opencode-go",
      auth: "opencode-oauth",
      dbPath: dbFile,
      cache: false,
      fetchImpl,
      log: (message, extra) => logs.push(message + " " + JSON.stringify(extra ?? {})),
    })
    const out = await embedder.embed(["refresh me"])
    expect(requests.length).toBe(2)
    expect(requests[0]!.headers["authorization"]).toBe("Bearer token-old")
    expect(requests[1]!.headers["authorization"]).toBe("Bearer token-new")
    expect(out[0]!.length).toBe(3072)
    // No credential may ever reach a log line.
    const text = logs.join("\n")
    expect(text).not.toContain("token-old")
    expect(text).not.toContain("token-new")
  })

  test("OAuth token cache honours the 60s TTL", async () => {
    const dbDir = join(tempDir, "oauth-d")
    await mkdir(dbDir, { recursive: true })
    const dbFile = join(dbDir, "opencode.db")
    writeOpenCodeDb(dbFile, "ttl-one")
    embedMod.invalidateOpencodeOAuthToken(dbFile)
    const at = 1_000_000
    expect(await embedMod.readOpencodeOAuthToken({ dbPath: dbFile, now: () => at })).toBe("ttl-one")
    rotateAccess(dbFile, "ttl-two")
    // 30s later: still the cached value.
    expect(await embedMod.readOpencodeOAuthToken({ dbPath: dbFile, now: () => at + 30_000 })).toBe("ttl-one")
    // 61s later: re-read.
    expect(await embedMod.readOpencodeOAuthToken({ dbPath: dbFile, now: () => at + 61_000 })).toBe("ttl-two")
  })

  test("a missing opencode.db degrades without crashing or leaking a token", async () => {
    expect(await embedMod.readOpencodeOAuthTokenFromDb(join(tempDir, "nope", "opencode.db"))).toBeUndefined()
    const { fetchImpl, requests } = captureFetch(() => new Response("nope", { status: 401 }))
    const embedder = embedMod.createEmbedder({
      type: "openai",
      url: OPENCODE_GO_URL,
      profile: "opencode-go",
      auth: "opencode-oauth",
      dbPath: join(tempDir, "nope", "opencode.db"),
      cache: false,
      fetchImpl,
      retries: 0,
    })
    const out = await embedder.embed(["no credential"])
    expect(out).toEqual([[]])
    expect(requests[0]!.headers["authorization"]).toBeUndefined()
    // OpenAI-compatible routes always carry the browser UA, credential or not.
    expect(requests[0]!.headers["user-agent"]).toBe(embedMod.BROWSER_USER_AGENT)
  })
})


/* ------------------------------------------------------------------ */
/* local-ollama: native /api/embed transport                           */
/* ------------------------------------------------------------------ */

describe("local-ollama transport", () => {
  test("appends /api/embed, sends keep_alive and options.num_gpu", async () => {
    const { fetchImpl, requests } = captureFetch(() => new Response(ollamaResponse([vec(1024, 2)])))
    const embedder = embedMod.createEmbedder({
      type: "ollama",
      url: "http://127.0.0.1:11434",
      model: "qwen3-embedding:0.6b",
      profile: "local-ollama",
      keepAlive: "2m",
      numGpu: 12,
      cache: false,
      fetchImpl,
    })
    const out = await embedder.embed(["ollama probe"])
    expect(requests[0]!.url).toBe(OLLAMA_URL)
    expect(requests[0]!.body.model).toBe("qwen3-embedding:0.6b")
    expect(requests[0]!.body.input).toEqual(["ollama probe"])
    expect(requests[0]!.body.keep_alive).toBe("2m")
    expect(requests[0]!.body.options).toEqual({ num_gpu: 12 })
    expect(out[0]!.length).toBe(1024)
    expect(embedder.mode()).toBe("ollama")
  })

  test("keep_alive defaults to 2m and omits options when numGpu is unset", async () => {
    const { fetchImpl, requests } = captureFetch(() => new Response(ollamaResponse([vec(1024, 4)])))
    const embedder = embedMod.createEmbedder({
      type: "ollama",
      url: OLLAMA_URL,
      model: "qwen3-embedding:0.6b",
      cache: false,
      fetchImpl,
    })
    await embedder.embed(["probe"])
    expect(requests[0]!.body.keep_alive).toBe("2m")
    expect("options" in requests[0]!.body).toBe(false)
  })
})

/* ------------------------------------------------------------------ */
/* switching providers without any cache / dimension collision          */
/* ------------------------------------------------------------------ */

describe("provider switching", () => {
  const cacheFile = join(tempDir, "switch", "embeddings.json")
  const profiles = config.resolveEmbeddingProfiles({}).profiles
  const counts = { openai: 0, ollama: 0 }

  const fetchImpl = (async (input: any, init: any) => {
    const url = String(input)
    const body = JSON.parse(String(init?.body ?? "{}"))
    const n = Array.isArray(body.input) ? body.input.length : 1
    if (url.startsWith("https://opencode.ai")) {
      counts.openai++
      return new Response(openAiResponse(Array.from({ length: n }, (_, i) => vec(3072, i))))
    }
    counts.ollama++
    return new Response(ollamaResponse(Array.from({ length: n }, (_, i) => vec(1024, i))))
  }) as unknown as typeof fetch

  const SAME = "the deployment pipeline runs the hardened build command"

  test("3072-d opencode-go and 1024-d local-ollama never share a cache entry", async () => {
    const go = embedMod.createProfiledEmbedder(
      { embeddingProvider: "opencode-go", embeddingProfiles: profiles },
      { fetchImpl, cacheFile },
    )
    const goVectors = await go.embed([SAME])
    expect(goVectors[0]!.length).toBe(3072)
    expect(counts.openai).toBe(1)

    const ollama = embedMod.createProfiledEmbedder(
      { embeddingProvider: "local-ollama", embeddingProfiles: profiles },
      { fetchImpl, cacheFile },
    )
    const ollamaVectors = await ollama.embed([SAME])
    expect(ollamaVectors[0]!.length).toBe(1024)
    expect(counts.ollama).toBe(1)

    // Same text, same model-free SHA, DIFFERENT vectors: cosine must not
    // pretend the two spaces are comparable.
    expect(embedMod.cosineSimilarity(goVectors[0], ollamaVectors[0])).toBe(0)
    expect(embedMod.cosineSimilarity(goVectors[0], goVectors[0])).toBeGreaterThan(0.99)

    // A fresh embedder for the same profile hits ITS cache: no extra HTTP.
    const goAgain = embedMod.createProfiledEmbedder(
      { embeddingProvider: "opencode-go", embeddingProfiles: profiles },
      { fetchImpl, cacheFile },
    )
    const cachedVectors = await goAgain.embed([SAME])
    expect(counts.openai).toBe(1)
    expect(cachedVectors[0]!.length).toBe(3072)
    expect(cachedVectors[0]).toEqual(goVectors[0]!)

    // Two isolated cache files, namespaced keys, matching widths.
    const goFile = JSON.parse(await readFile(embedMod.profileCacheFile(cacheFile, "opencode-go"), "utf8"))
    const ollamaFile = JSON.parse(await readFile(embedMod.profileCacheFile(cacheFile, "local-ollama"), "utf8"))
    const goKeys = Object.keys(goFile.vectors)
    const ollamaKeys = Object.keys(ollamaFile.vectors)
    expect(goKeys.length).toBe(1)
    expect(ollamaKeys.length).toBe(1)
    expect(goKeys[0]!.startsWith("opencode-go:gemini-embedding-2:")).toBe(true)
    expect(ollamaKeys[0]!.startsWith("local-ollama:qwen3-embedding:0.6b:")).toBe(true)
    expect(goFile.vectors[goKeys[0]!].v.length).toBe(3072)
    expect(ollamaFile.vectors[ollamaKeys[0]!].v.length).toBe(1024)
    expect(goKeys[0]!).not.toBe(ollamaKeys[0]!)
  })

  test("the namespaced cache key includes profile, model and the text hash", () => {
    const text = "same text"
    const key = embedMod.namespacedEmbeddingKey("opencode-go", "gemini-embedding-2", text)
    expect(key).toBe("opencode-go:gemini-embedding-2:" + embedMod.embeddingKey(text))
    expect(key).not.toBe(embedMod.namespacedEmbeddingKey("local-ollama", "qwen3-embedding:0.6b", text))
    expect(key).not.toBe(embedMod.namespacedEmbeddingKey("opencode-go", "another-model", text))
  })

  test("cosineSimilarity rejects mismatched widths instead of truncating", () => {
    expect(embedMod.cosineSimilarity([1, 0], [1, 0, 0])).toBe(0)
    expect(embedMod.cosineSimilarity(new Array(3072).fill(0.01), new Array(1024).fill(0.01))).toBe(0)
    expect(embedMod.cosineSimilarity([1, 0, 0], [1, 0, 0])).toBeCloseTo(1, 6)
  })
})

/* ------------------------------------------------------------------ */
/* off + automatic fallback                                            */
/* ------------------------------------------------------------------ */

describe("off and fallback", () => {
  const profiles = config.resolveEmbeddingProfiles({}).profiles

  test("embeddingProvider off performs zero HTTP calls", async () => {
    let calls = 0
    const fetchImpl = (async () => {
      calls++
      return new Response("{}")
    }) as unknown as typeof fetch
    const embedder = embedMod.createProfiledEmbedder(
      { embeddingProvider: "off", embeddingProfiles: profiles, embeddingFallback: "local-ollama" },
      { fetchImpl, cacheFile: join(tempDir, "off", "embeddings.json") },
    )
    const vectors = await embedder.embed(["a", "b"])
    const recall = await embedder.embedForRecall(["query", "entry"], { timeoutMs: 1500, syncBudget: 4 })
    expect(vectors).toEqual([[], []])
    expect(recall).toEqual([[], []])
    expect(calls).toBe(0)
    expect(embedder.mode()).toBe("lexical")
    expect(embedder.cacheSize()).toBe(0)
    expect(embedder.describe?.()).toMatchObject({ provider: "off", type: "off", disabled: true })
    embedder.flush()
  })

  test("an unknown provider name degrades to lexical instead of throwing", async () => {
    const logs: string[] = []
    const embedder = embedMod.createProfiledEmbedder(
      { embeddingProvider: "does-not-exist", embeddingProfiles: profiles },
      { log: (m) => logs.push(m), cacheFile: join(tempDir, "unknown", "embeddings.json") },
    )
    expect(await embedder.embed(["x"])).toEqual([[]])
    expect(embedder.mode()).toBe("lexical")
    expect(logs.join(" ")).toContain("not usable")
  })

  test("HTTP 503 on the primary falls back to local-ollama", async () => {
    const { fetchImpl, requests } = captureFetch((request) => {
      if (request.url.startsWith("https://opencode.ai")) return new Response("upstream unavailable", { status: 503 })
      return new Response(ollamaResponse([vec(1024, 1)]))
    })
    const embedder = embedMod.createProfiledEmbedder(
      {
        embeddingProvider: "opencode-go",
        embeddingProfiles: profiles,
        embeddingFallback: "local-ollama",
      },
      { fetchImpl, cacheFile: join(tempDir, "fallback-503", "embeddings.json"), retries: 0 },
    )
    const out = await embedder.embed(["fallback on 503"])
    expect(out[0]!.length).toBe(1024)
    expect(requests.some((r) => r.url.startsWith("https://opencode.ai"))).toBe(true)
    expect(requests.some((r) => r.url.indexOf("/api/embed") >= 0)).toBe(true)
    expect(embedder.mode()).toBe("ollama")
    expect(embedder.describe?.()).toMatchObject({
      provider: "opencode-go",
      type: "openai",
      model: "gemini-embedding-2",
      fallback: "local-ollama",
    })
  })

  test("a stalled primary still lets the live recall fall back inside 2500ms", async () => {
    const hang = (async () => {
      await new Promise(() => {})
      return new Response("{}")
    }) as unknown as typeof fetch
    const fallbackFetch = (async () => new Response(ollamaResponse([vec(1024, 7), vec(1024, 8)]))) as unknown as typeof fetch
    let calls = 0
    const fetchImpl = (async (input: any, init: any) => {
      if (String(input).startsWith("https://opencode.ai")) return hang(input, init)
      calls++
      return fallbackFetch(input, init)
    }) as unknown as typeof fetch
    const embedder = embedMod.createProfiledEmbedder(
      {
        embeddingProvider: "opencode-go",
        embeddingProfiles: profiles,
        embeddingFallback: "local-ollama",
      },
      {
        fetchImpl,
        cacheFile: join(tempDir, "fallback-timeout", "embeddings.json"),
        retries: 0,
        requestTimeoutMs: 400,
      },
    )
    const started = Date.now()
    const out = await embedder.embedForRecall(["live query", "cold entry"], { timeoutMs: 1200, syncBudget: 2 })
    const elapsed = Date.now() - started
    expect(elapsed).toBeLessThan(2500)
    expect(out.length).toBe(2)
    expect(out[0]!.length).toBe(1024)
    expect(calls).toBeGreaterThanOrEqual(1)
  })

  test("fallback defaults to none and an unusable fallback name is ignored", () => {
    const plain = embedMod.createProfiledEmbedder({ embeddingProvider: "opencode-go", embeddingProfiles: profiles })
    expect(plain.describe?.().fallback).toBeUndefined()
    const bogus = embedMod.createProfiledEmbedder({
      embeddingProvider: "opencode-go",
      embeddingProfiles: profiles,
      embeddingFallback: "not-a-profile",
    })
    expect(bogus.describe?.().fallback).toBeUndefined()
    const off = embedMod.createProfiledEmbedder({
      embeddingProvider: "opencode-go",
      embeddingProfiles: profiles,
      embeddingFallback: "off",
    })
    expect(off.describe?.().fallback).toBeUndefined()
  })
})


/* ------------------------------------------------------------------ */
/* config resolution                                                   */
/* ------------------------------------------------------------------ */

describe("embedding config", () => {
  test("ships both built-in profiles and a safe local default", () => {
    const cfg = config.resolveRuntimeConfig({}, {})
    expect(cfg.embeddingProvider).toBe("local-ollama")
    expect(Object.keys(cfg.embeddingProfiles).sort()).toEqual(["local-embeddinggemma2", "local-ollama", "opencode-go"])
    expect(cfg.embeddingProfiles["opencode-go"]).toMatchObject({
      type: "openai",
      url: "https://opencode.ai/inference/go/openai/v1/embeddings",
      model: "gemini-embedding-2",
      auth: "opencode-oauth",
    })
    expect(cfg.embeddingProfiles["local-ollama"]).toMatchObject({
      type: "ollama",
      url: "http://127.0.0.1:11434/api/embed",
      model: "qwen3-embedding:0.6b",
      keepAlive: "2m",
    })
    expect(cfg.embeddingFallback).toBeUndefined()
    // Legacy fields still resolved (backward compatible readers).
    expect(cfg.embeddingUrl).toBe("http://127.0.0.1:11434/api/embed")
    expect(cfg.embeddingModel).toBe("qwen3-embedding:0.6b")
  })

  test("opencode.json options select the provider, profiles and fallback", () => {
    const options = config.parsePluginOptions({
      embeddingProvider: "opencode-go",
      embeddingFallback: "local-ollama",
      embeddingProfiles: {
        "opencode-go": { dbPath: "/tmp/oauth.db", numGpu: 3, headers: { "X-Trace": "1" } },
        "my-ollama": { type: "ollama", url: "http://127.0.0.1:18099", model: "nomic-embed-text" },
      },
    })
    expect(options.embeddingProvider).toBe("opencode-go")
    expect(options.embeddingFallback).toBe("local-ollama")
    const cfg = config.resolveRuntimeConfig(options, {})
    expect(cfg.embeddingProvider).toBe("opencode-go")
    expect(cfg.embeddingFallback).toBe("local-ollama")
    // Overrides merge over the built-in instead of replacing it.
    expect(cfg.embeddingProfiles["opencode-go"]).toMatchObject({
      type: "openai",
      url: "https://opencode.ai/inference/go/openai/v1/embeddings",
      model: "gemini-embedding-2",
      auth: "opencode-oauth",
      dbPath: "/tmp/oauth.db",
      numGpu: 3,
      headers: { "X-Trace": "1" },
    })
    expect(cfg.embeddingProfiles["my-ollama"]).toEqual({
      type: "ollama",
      url: "http://127.0.0.1:18099",
      model: "nomic-embed-text",
    })
  })

  test("naming an opencode-go profile in the config makes it the default", () => {
    const cfg = config.resolveRuntimeConfig({
      embeddingProfiles: { "opencode-go": { dbPath: "/tmp/oauth.db" } },
    }, {})
    expect(cfg.embeddingProvider).toBe("opencode-go")
    const untouched = config.resolveRuntimeConfig({}, {})
    expect(untouched.embeddingProvider).toBe("local-ollama")
  })

  test("env vars override opencode.json", () => {
    const cfg = config.resolveRuntimeConfig(
      { embeddingProvider: "local-ollama", embeddingFallback: "local-ollama" },
      {
        OPENCODE_MEMORY_EMBEDDING_PROVIDER: "opencode-go",
        OPENCODE_MEMORY_EMBEDDING_FALLBACK: "local-ollama",
        OPENCODE_MEMORY_EMBEDDING_PROFILES: JSON.stringify({ "opencode-go": { dbPath: "/tmp/env.db" } }),
      },
    )
    expect(cfg.embeddingProvider).toBe("opencode-go")
    expect(cfg.embeddingFallback).toBe("local-ollama")
    expect(cfg.embeddingProfiles["opencode-go"]!.dbPath).toBe("/tmp/env.db")
  })

  test("a fallback identical to the active provider is dropped", () => {
    const cfg = config.resolveRuntimeConfig(
      { embeddingProvider: "local-ollama", embeddingFallback: "local-ollama" },
      {},
    )
    expect(cfg.embeddingFallback).toBeUndefined()
  })

  test("legacy embeddingUrl/embeddingModel still override local-ollama", () => {
    const cfg = config.resolveRuntimeConfig(
      { embeddingUrl: "http://127.0.0.1:18080/v1/embeddings", embeddingModel: "legacy-model" },
      {},
    )
    expect(cfg.embeddingProvider).toBe("local-ollama")
    expect(cfg.embeddingUrl).toBe("http://127.0.0.1:18080/v1/embeddings")
    expect(cfg.embeddingModel).toBe("legacy-model")
    expect(cfg.embeddingProfiles["local-ollama"]).toMatchObject({
      url: "http://127.0.0.1:18080/v1/embeddings",
      model: "legacy-model",
      keepAlive: "2m",
    })
    // The untouched built-in stays intact.
    expect(cfg.embeddingProfiles["opencode-go"]!.model).toBe("gemini-embedding-2")
  })

  test("off is a valid provider and a valid fallback", () => {
    const cfg = config.resolveRuntimeConfig(
      { embeddingProvider: "off", embeddingFallback: "off" },
      {},
    )
    expect(cfg.embeddingProvider).toBe("off")
    expect(cfg.embeddingFallback).toBeUndefined()
    const withOffFallback = config.resolveRuntimeConfig(
      { embeddingProvider: "opencode-go", embeddingFallback: "off" },
      {},
    )
    expect(withOffFallback.embeddingFallback).toBe("off")
  })
})

/* ------------------------------------------------------------------ */
/* LIVE: the sandbox Ollama must return real 1024-d vectors             */
/* ------------------------------------------------------------------ */

const liveUp = await (async () => {
  try {
    const res = await fetch("http://127.0.0.1:11434/api/tags", { signal: AbortSignal.timeout(2500) })
    return res.ok
  } catch {
    return false
  }
})()

describe("live ollama", () => {
  test.skipIf(!liveUp)("returns real 1024-d embeddings through the profiled embedder", async () => {
    const profiles = config.resolveEmbeddingProfiles({ legacyUrl: OLLAMA_URL, legacyModel: "qwen3-embedding:0.6b" }).profiles
    const embedder = embedMod.createProfiledEmbedder(
      { embeddingProvider: "local-ollama", embeddingProfiles: profiles },
      { cacheFile: join(tempDir, "live", "embeddings.json"), requestTimeoutMs: 20000 },
    )
    const text = "The deployment pipeline runs the hardened build command and flushes the token cache."
    const [first] = await embedder.embed([text])
    expect(first).toBeDefined()
    expect(first!.length).toBe(1024)
    expect(first!.filter((x) => Number.isFinite(x)).length).toBe(1024)
    expect(first!.some((x) => x !== 0)).toBe(true)

    // Same text -> identical vector (cache or model determinism).
    const [again] = await embedder.embed([text])
    expect(again!.length).toBe(1024)
    expect(embedMod.cosineSimilarity(first, again)).toBeGreaterThan(0.999)

    // A different sentence must be genuinely different but comparable.
    const [other] = await embedder.embed(["Unrelated note about coffee grinders and burr alignment."])
    expect(other!.length).toBe(1024)
    expect(embedMod.cosineSimilarity(first, other)).toBeLessThan(0.99)

    // Live recall path (query + one cold entry) inside the hook deadline.
    const started = Date.now()
    const recallVectors = await embedder.embedForRecall(
      ["how is the deployment pipeline built", text],
      { timeoutMs: 2500, syncBudget: 2 },
    )
    expect(Date.now() - started).toBeLessThan(4000)
    expect(recallVectors.length).toBe(2)
    expect(recallVectors[0]!.length).toBe(1024)
    embedder.flush()

    // keep_alive "2m" keeps the model resident between batches.
    const ps = await fetch("http://127.0.0.1:11434/api/ps", { signal: AbortSignal.timeout(5000) })
    expect(ps.ok).toBe(true)
    const psBody = (await ps.json()) as { models?: Array<{ name?: string; model?: string; expires_at?: string }> }
    const names = (psBody.models ?? []).map((m) => String(m.name ?? m.model ?? ""))
    expect(names.some((n) => n.indexOf("qwen3-embedding") >= 0)).toBe(true)
  })
})


/* ------------------------------------------------------------------ */
/* plugin wiring: load log + memory_inspect status                      */
/* ------------------------------------------------------------------ */

describe("plugin wiring", () => {
  const bootPlugin = async (options: Record<string, unknown>) => {
    const H = await import("./plugin-harness.ts")
    const plugin = (await import("../src/index.ts")).default
    const host = H.makeHost({ directory: H.projectDirRaw, options, generate: async () => '{"selected":[]}' })
    host.defineSession("ses_embed_profiles")
    const logged: string[] = []
    const original = console.log
    console.log = (...args: any[]) => {
      logged.push(args.map((a) => String(a)).join(" "))
    }
    let cleanup: any
    try {
      cleanup = await plugin.setup(host.ctx)
    } finally {
      console.log = original
    }
    const stats = (await host.tools.get("memory_inspect").execute({ show: "stats" }, H.toolCtx("ses_embed_profiles"))).content as string
    return { logged: logged.join("\n"), stats, cleanup }
  }

  test("logs provider+model on load and reports them in memory_inspect", async () => {
    const { logged, stats, cleanup } = await bootPlugin({ embeddingProvider: "local-ollama", rerank: false })
    try {
      expect(logged).toContain("embeddings active")
      expect(logged).toContain("local-ollama")
      expect(logged).toContain("qwen3-embedding:0.6b")
      expect(logged).toContain("1024")
      expect(stats).toContain("Embeddings: local-ollama (ollama, qwen3-embedding:0.6b, 1024-d)")
    } finally {
      await cleanup?.()
    }
  })

  test("opencode-go selection is visible on load and in memory_inspect (no secrets)", async () => {
    const { logged, stats, cleanup } = await bootPlugin({
      embeddingProvider: "opencode-go",
      embeddingFallback: "local-ollama",
      rerank: false,
    })
    try {
      expect(logged).toContain("opencode-go")
      expect(logged).toContain("gemini-embedding-2")
      expect(logged).toContain("fallback")
      expect(logged).not.toContain("Bearer")
      expect(stats).toContain("Embeddings: opencode-go (openai, gemini-embedding-2, 3072-d)")
      expect(stats).toContain("fallback local-ollama")
    } finally {
      await cleanup?.()
    }
  })

  test("embeddingProvider off is reported honestly", async () => {
    const { logged, stats, cleanup } = await bootPlugin({ embeddingProvider: "off", rerank: false })
    try {
      expect(logged).toContain("dense embeddings disabled")
      expect(stats).toContain("Embeddings: off / unavailable (provider off)")
    } finally {
      await cleanup?.()
    }
  })
})


describe("config rerank parity", () => {
  test("an explicit rerank option drives both rerank fields", () => {
    const withOption = config.resolveRuntimeConfig({ rerank: true }, {})
    expect(withOption.rerank).toBe(true)
    expect(withOption.recallRerank).toBe(true)

    const off = config.resolveRuntimeConfig({ rerank: false }, {})
    expect(off.rerank).toBe(false)
    expect(off.recallRerank).toBe(false)

    // No option: the env var still decides both fields.
    expect(config.resolveRuntimeConfig({}, { OPENCODE_MEMORY_RERANK: "1" }).rerank).toBe(true)
    expect(config.resolveRuntimeConfig({}, { OPENCODE_MEMORY_RERANK: "0" }).rerank).toBe(false)
  })
})
