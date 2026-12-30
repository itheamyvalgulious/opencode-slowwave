import { afterEach, describe, expect, test } from "bun:test"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"

import {
  BUILTIN_EMBEDDING_PROFILES,
  resolveEmbeddingProfiles,
  resolveRuntimeConfig,
} from "../src/config.ts"
import {
  findSlowwavePluginEntry,
  formatSlowwaveStatus,
  patchSlowwaveConfigFile,
} from "../src/config-file.ts"
import { createEmbedder, createProfiledEmbedder } from "../src/embed.ts"

const tempDirs: string[] = []

function makeTempDir(prefix = "slowwave-v33-"): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

describe("v3.3 local-embeddinggemma2 profile & asymmetric prefixes", () => {
  test("built-in local-embeddinggemma2 profile is registered with 768-d and task prefixes", () => {
    const p = BUILTIN_EMBEDDING_PROFILES["local-embeddinggemma2"]
    expect(p).toBeDefined()
    expect(p?.type).toBe("openai")
    expect(p?.url).toBe("http://127.0.0.1:11435/v1/embeddings")
    expect(p?.model).toBe("embeddinggemma-2:270m-bf16-text")
    expect(p?.dim).toBe(768)
    expect(p?.auth).toBe("none")
    expect(p?.queryPrefix).toBe("task: search result | query: ")
    expect(p?.documentPrefix).toBe("title: none | text: ")
  })

  test("overriding model on an existing profile resets dim to 0 (auto-detect) unless explicit dim is set", () => {
    const resolved = resolveEmbeddingProfiles({
      profiles: {
        "local-ollama": { model: "embeddinggemma-2:270m-bf16-text" },
      },
    })
    expect(resolved.profiles["local-ollama"]?.model).toBe("embeddinggemma-2:270m-bf16-text")
    expect(resolved.profiles["local-ollama"]?.dim).toBe(0)

    const legacy = resolveEmbeddingProfiles({
      legacyModel: "embeddinggemma-2:270m-bf16-text",
    })
    expect(legacy.profiles["local-ollama"]?.dim).toBe(0)

    const explicit = resolveEmbeddingProfiles({
      profiles: {
        "local-ollama": { model: "embeddinggemma-2:270m-bf16-text", dim: 768 },
      },
    })
    expect(explicit.profiles["local-ollama"]?.dim).toBe(768)
  })

  test("embedForRecall applies queryPrefix to query and documentPrefix to docs without double-prefixing", async () => {
    const dir = makeTempDir()
    const seenInputs: string[][] = []
    const fakeFetch = (async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { input: string[] }
      seenInputs.push(body.input)
      const data = body.input.map((t, index) => ({
        index,
        embedding: [t.startsWith("task: search result | query: ") ? 1 : 0, 0.5, 0.25, 0.125],
      }))
      return new Response(JSON.stringify({ data }), { status: 200 })
    }) as unknown as typeof fetch

    const embedder = createEmbedder({
      type: "openai",
      url: "http://127.0.0.1:11435/v1/embeddings",
      model: "embeddinggemma-2:270m-bf16-text",
      profile: "local-embeddinggemma2",
      dim: 4,
      queryPrefix: "task: search result | query: ",
      documentPrefix: "title: none | text: ",
      cacheFile: path.join(dir, "embeddings.json"),
      fetchImpl: fakeFetch,
      retries: 0,
    })

    // Index a document via embed()
    const docVecs = await embedder.embed(["proxy port 7891"])
    expect(docVecs[0]).toEqual([0, 0.5, 0.25, 0.125])
    expect(seenInputs[0]).toEqual(["title: none | text: proxy port 7891"])

    // cached() and missing() honor documentPrefix
    expect(embedder.cached(["proxy port 7891"])[0]).toEqual([0, 0.5, 0.25, 0.125])
    expect(embedder.missing(["proxy port 7891", "new doc"])).toEqual(["new doc"])

    // embedForRecall hits cache for "proxy port 7891", sends query with queryPrefix + cold doc with documentPrefix
    const recallVecs = await embedder.embedForRecall(["how to set proxy", "proxy port 7891", "new doc"], {
      syncBudget: 2,
    })
    expect(recallVecs[0]).toEqual([1, 0.5, 0.25, 0.125])
    expect(recallVecs[1]).toEqual([0, 0.5, 0.25, 0.125])
    expect(recallVecs[2]).toEqual([0, 0.5, 0.25, 0.125])
    expect(seenInputs[1]).toEqual([
      "task: search result | query: how to set proxy",
      "title: none | text: new doc",
    ])
  })

  test("probe() verifies live connectivity and auto-populates dim without polluting cache", async () => {
    const dir = makeTempDir()
    const fakeFetch = (async () => {
      return new Response(JSON.stringify({ data: [{ index: 0, embedding: [0.1, 0.2, 0.3] }] }), {
        status: 200,
      })
    }) as unknown as typeof fetch

    const cfg = resolveRuntimeConfig({
      embeddingProvider: "local-embeddinggemma2",
      embeddingProfiles: {
        "local-embeddinggemma2": { dim: 0 },
      },
    })
    const embedder = createProfiledEmbedder(cfg, {
      cacheFile: path.join(dir, "embeddings.json"),
      fetchImpl: fakeFetch,
      retries: 0,
    })
    const res = await embedder.probe?.(2000)
    expect(res?.ok).toBe(true)
    expect(res?.dim).toBe(3)
    expect(embedder.cacheSize()).toBe(0)
    expect(embedder.describe?.().dim).toBe(3)
  })
})

describe("v3.3 opencode.json config persistence & status formatting", () => {
  test("patchSlowwaveConfigFile updates dreamModel, rerankModel, embeddingProvider atomically with backup", () => {
    const dir = makeTempDir()
    const cfgPath = path.join(dir, "opencode.json")
    const original = {
      plugins: [
        "/dat/projects/opencode-plugins/other-plugin",
        {
          package: "/dat/projects/opencode-plugins/opencode-slowwave",
          options: {
            auto: true,
            rerank: true,
            dreamModel: "dawnfm/deepseek-v4.1-flash-1017",
            rerankModel: "dawnfm/deepseek-v4.1-flash-1017",
            embeddingProvider: "opencode-go",
            embeddingFallback: "local-ollama",
          },
        },
      ],
    }
    fs.writeFileSync(cfgPath, JSON.stringify(original, null, 2))

    // Dry run does not touch disk
    const dry = patchSlowwaveConfigFile(
      {
        dreamModel: "devin2api/swe-2-1-max",
        rerankModel: "devin2api/swe-2-1-max",
        embeddingProvider: "local-embeddinggemma2",
        embeddingFallback: "local-ollama",
      },
      { configPath: cfgPath, dryRun: true, now: 1700000000000 },
    )
    expect(dry.ok).toBe(true)
    expect(dry.dryRun).toBe(true)
    expect(dry.changes.length).toBe(3)
    expect(JSON.parse(fs.readFileSync(cfgPath, "utf8"))).toEqual(original)

    // Real write creates backup and persists cleanly
    const res = patchSlowwaveConfigFile(
      {
        dreamModel: "devin2api/swe-2-1-max",
        rerankModel: "devin2api/swe-2-1-max",
        embeddingProvider: "local-embeddinggemma2",
        embeddingFallback: "local-ollama",
      },
      { configPath: cfgPath, now: 1700000000000 },
    )
    expect(res.ok).toBe(true)
    expect(res.backupPath).toBe(`${cfgPath}.bak.slowwave-1700000000`)
    expect(fs.existsSync(res.backupPath!)).toBe(true)

    const saved = JSON.parse(fs.readFileSync(cfgPath, "utf8"))
    const entry = findSlowwavePluginEntry(saved.plugins)
    expect(entry?.options.dreamModel).toBe("devin2api/swe-2-1-max")
    expect(entry?.options.rerankModel).toBe("devin2api/swe-2-1-max")
    expect(entry?.options.embeddingProvider).toBe("local-embeddinggemma2")
    expect(res.runtime?.embeddingProvider).toBe("local-embeddinggemma2")
    expect(res.runtime?.dreamModel).toBe("devin2api/swe-2-1-max")
  })

  test("patchSlowwaveConfigFile rejects invalid model format and unknown embeddingProvider", () => {
    const dir = makeTempDir()
    const cfgPath = path.join(dir, "opencode.json")
    fs.writeFileSync(
      cfgPath,
      JSON.stringify({ plugins: ["/dat/projects/opencode-plugins/opencode-slowwave"] }, null, 2),
    )

    const badModel = patchSlowwaveConfigFile({ dreamModel: "no-slash-model" }, { configPath: cfgPath })
    expect(badModel.ok).toBe(false)
    expect(badModel.error).toContain("providerID/modelID")

    const badProvider = patchSlowwaveConfigFile({ embeddingProvider: "nonexistent-backend" }, { configPath: cfgPath })
    expect(badProvider.ok).toBe(false)
    expect(badProvider.error).toContain("Unknown embeddingProvider")

    // String plugin entry upgrades cleanly to object entry when valid patch applied
    const upgraded = patchSlowwaveConfigFile(
      { dreamModel: "devin2api/swe-2-1-max", embeddingProvider: "local-embeddinggemma2" },
      { configPath: cfgPath, now: 1700000001000 },
    )
    expect(upgraded.ok).toBe(true)
    const saved = JSON.parse(fs.readFileSync(cfgPath, "utf8"))
    expect(saved.plugins[0].package).toBe("/dat/projects/opencode-plugins/opencode-slowwave")
    expect(saved.plugins[0].options.dreamModel).toBe("devin2api/swe-2-1-max")
  })

  test("formatSlowwaveStatus includes models, embedding profile, cache coverage, and probe output", () => {
    const cfg = resolveRuntimeConfig({
      auto: true,
      rerank: true,
      dreamModel: "devin2api/swe-2-1-max",
      rerankModel: "devin2api/swe-2-1-max",
      embeddingProvider: "local-embeddinggemma2",
      embeddingFallback: "local-ollama",
    })
    const text = formatSlowwaveStatus({
      runtime: cfg,
      embedder: createProfiledEmbedder(cfg, { cache: false }),
      entries: [
        {
          id: "e1",
          text: "fact one",
          category: "workflow",
          scope: "global",
          weight: 2,
          lastSeen: Date.now(),
          source: "explicit",
          created: Date.now(),
          status: "ACTIVE",
        },
      ],
      archivedCount: 3,
      state: { sessions: { s1: 1798432944014 } },
      configPath: "/tmp/opencode.json",
      probe: {
        ok: true,
        latencyMs: 42,
        provider: "local-embeddinggemma2",
        model: "embeddinggemma-2:270m-bf16-text",
        dim: 768,
      },
    })
    expect(text).toContain("dreamModel:  devin2api/swe-2-1-max")
    expect(text).toContain("rerankModel: devin2api/swe-2-1-max")
    expect(text).toContain("provider:    local-embeddinggemma2")
    expect(text).toContain("model:       embeddinggemma-2:270m-bf16-text")
    expect(text).toContain("live probe:  OK (42ms, dim=768)")
    expect(text).toContain("active store coverage 0/1")
    expect(text).toContain("consolidated: 1 sessions")
  })
})

describe("v3.3 plugin wiring: memory_config, memory_inspect(status), /memory-status, /memory-config", () => {
  test("plugin registers memory_config + slash commands and hot-reloads config on set", async () => {
    const dir = makeTempDir()
    const cfgPath = path.join(dir, "opencode.json")
    fs.writeFileSync(
      cfgPath,
      JSON.stringify(
        {
          plugins: [
            {
              package: "/dat/projects/opencode-plugins/opencode-slowwave",
              options: {
                auto: true,
                rerank: true,
                dreamModel: "dawnfm/deepseek-v4.1-flash-1017",
                rerankModel: "dawnfm/deepseek-v4.1-flash-1017",
                embeddingProvider: "off",
              },
            },
          ],
        },
        null,
        2,
      ),
    )

    const script = `
      import plugin from "./src/index.ts"
      import { makeHost, toolCtx } from "./tests/plugin-harness.ts"
      const host = makeHost({
        options: {
          auto: true,
          rerank: true,
          dreamModel: "dawnfm/deepseek-v4.1-flash-1017",
          rerankModel: "dawnfm/deepseek-v4.1-flash-1017",
          embeddingProvider: "off",
        },
      })
      const cleanup = await plugin.setup(host.ctx)
      const toolNames = [...host.tools.keys()].sort()
      const cmdNames = [...host.commands.keys()].sort()
      const beforeStatus = (await host.tools.get("memory_inspect").execute({ show: "status" }, toolCtx("ses_v33"))).content
      const setOut = (await host.tools.get("memory_config").execute({
        action: "set",
        dreamModel: "devin2api/swe-2-1-max",
        rerankModel: "devin2api/swe-2-1-max",
        embeddingProvider: "local-embeddinggemma2",
        embeddingFallback: "local-ollama",
      }, toolCtx("ses_v33"))).content
      const afterStatus = (await host.tools.get("memory_config").execute({ action: "status" }, toolCtx("ses_v33"))).content
      await cleanup?.()
      console.log(JSON.stringify({ toolNames, cmdNames, beforeStatus, setOut, afterStatus }))
    `
    const proc = Bun.spawn([process.execPath, "-e", script], {
      cwd: path.resolve(import.meta.dir, ".."),
      env: {
        ...process.env,
        OPENCODE_SLOWWAVE_DIR: path.join(dir, "mem"),
        OPENCODE_SLOWWAVE_CONFIG_PATH: cfgPath,
        OPENCODE_SLOWWAVE_DREAM_MODEL: "",
        OPENCODE_MEMORY_DREAM_MODEL: "",
        OPENCODE_SLOWWAVE_RERANK_MODEL: "",
        OPENCODE_MEMORY_RERANK_MODEL: "",
        OPENCODE_SLOWWAVE_EMBEDDING_PROVIDER: "",
        OPENCODE_MEMORY_EMBEDDING_PROVIDER: "",
      },
      stdout: "pipe",
      stderr: "pipe",
    })
    const stdout = await new Response(proc.stdout).text()
    const stderr = await new Response(proc.stderr).text()
    const exit = await proc.exited
    if (exit !== 0) throw new Error(`child failed (${exit}): ${stderr}`)
    const jsonLine = stdout.trim().split("\n").filter((l) => l.startsWith("{")).pop()!
    const data = JSON.parse(jsonLine)
    expect(data.toolNames).toContain("memory_config")
    expect(data.cmdNames).toContain("memory-status")
    expect(data.cmdNames).toContain("memory-config")
    expect(data.beforeStatus).toContain("dreamModel:  dawnfm/deepseek-v4.1-flash-1017")
    expect(data.beforeStatus).toContain("provider:    off")
    expect(data.setOut).toContain("SlowWave configuration updated and reloaded in memory.")
    expect(data.afterStatus).toContain("dreamModel:  devin2api/swe-2-1-max")
    expect(data.afterStatus).toContain("rerankModel: devin2api/swe-2-1-max")
    expect(data.afterStatus).toContain("provider:    local-embeddinggemma2")
    expect(data.afterStatus).toContain("model:       embeddinggemma-2:270m-bf16-text")
  })
})
