import { describe, expect, test } from "bun:test"
import { readFileSync } from "node:fs"
import { join } from "node:path"
import {
  EMBEDDING_FALLBACK_ENV,
  EMBEDDING_PROFILES_ENV,
  EMBEDDING_PROVIDER_ENV,
  readEnv,
  resolveRuntimeConfig,
} from "../src/config.ts"
import { aliasesFromEnv } from "../src/scope.ts"

describe("SlowWave branding & env compatibility", () => {
  test("package.json declares opencode-slowwave and updated repo URLs", () => {
    const pkg = JSON.parse(readFileSync(join(import.meta.dir, "..", "package.json"), "utf8"))
    expect(pkg.name).toBe("opencode-slowwave")
    expect(pkg.repository.url).toBe("git+https://github.com/itheamyvalgulious/opencode-slowwave.git")
    expect(pkg.homepage).toBe("https://github.com/itheamyvalgulious/opencode-slowwave#readme")
  })

  test("exported embedding env constants use OPENCODE_SLOWWAVE_ prefix", () => {
    expect(EMBEDDING_PROVIDER_ENV).toBe("OPENCODE_SLOWWAVE_EMBEDDING_PROVIDER")
    expect(EMBEDDING_FALLBACK_ENV).toBe("OPENCODE_SLOWWAVE_EMBEDDING_FALLBACK")
    expect(EMBEDDING_PROFILES_ENV).toBe("OPENCODE_SLOWWAVE_EMBEDDING_PROFILES")
  })

  test("readEnv prefers OPENCODE_SLOWWAVE_* and falls back to OPENCODE_MEMORY_*", () => {
    expect(readEnv({ OPENCODE_SLOWWAVE_AUTO: "1", OPENCODE_MEMORY_AUTO: "0" }, "AUTO")).toBe("1")
    expect(readEnv({ OPENCODE_MEMORY_AUTO: "1" }, "AUTO")).toBe("1")
    expect(readEnv({ OPENCODE_SLOWWAVE_AUTO: "", OPENCODE_MEMORY_AUTO: "1" }, "AUTO")).toBe("1")
    expect(readEnv({}, "AUTO")).toBeUndefined()
  })

  test("resolveRuntimeConfig accepts OPENCODE_SLOWWAVE_* and prioritizes it over legacy OPENCODE_MEMORY_*", () => {
    const cfg = resolveRuntimeConfig(
      {},
      {
        OPENCODE_SLOWWAVE_AUTO: "1",
        OPENCODE_MEMORY_AUTO: "0",
        OPENCODE_SLOWWAVE_MAX_CHARS: "3200",
        OPENCODE_MEMORY_MAX_CHARS: "1200",
        OPENCODE_SLOWWAVE_DREAM_MODEL: "dawnfm/slowwave-dream",
        OPENCODE_MEMORY_DREAM_MODEL: "dawnfm/legacy-dream",
        OPENCODE_SLOWWAVE_EMBEDDING_PROVIDER: "opencode-go",
        OPENCODE_MEMORY_EMBEDDING_PROVIDER: "off",
        OPENCODE_SLOWWAVE_PATH_ALIASES: "/home/a=/dat/a",
        OPENCODE_MEMORY_PATH_ALIASES: "/home/b=/dat/b",
      },
    )
    expect(cfg.auto).toBe(true)
    expect(cfg.maxChars).toBe(3200)
    expect(cfg.dreamModel).toBe("dawnfm/slowwave-dream")
    expect(cfg.embeddingProvider).toBe("opencode-go")
    expect(cfg.pathAliases["/home/a"]).toBe("/dat/a")
    expect(cfg.pathAliases["/home/b"]).toBeUndefined()
  })

  test("resolveRuntimeConfig and aliasesFromEnv remain backward compatible with OPENCODE_MEMORY_*", () => {
    const cfg = resolveRuntimeConfig(
      {},
      {
        OPENCODE_MEMORY_AUTO: "1",
        OPENCODE_MEMORY_MAX_CHARS: "1800",
        OPENCODE_MEMORY_DREAM_MODEL: "dawnfm/legacy-dream",
        OPENCODE_MEMORY_EMBEDDING_PROVIDER: "off",
        OPENCODE_MEMORY_PATH_ALIASES: "/home/legacy=/dat/legacy",
      },
    )
    expect(cfg.auto).toBe(true)
    expect(cfg.maxChars).toBe(1800)
    expect(cfg.dreamModel).toBe("dawnfm/legacy-dream")
    expect(cfg.embeddingProvider).toBe("off")
    expect(cfg.pathAliases["/home/legacy"]).toBe("/dat/legacy")
    expect(aliasesFromEnv({ OPENCODE_MEMORY_PATH_ALIASES: "/home/x=/dat/x" })["/home/x"]).toBe("/dat/x")
    expect(
      aliasesFromEnv({
        OPENCODE_SLOWWAVE_PATH_ALIASES: "/home/new=/dat/new",
        OPENCODE_MEMORY_PATH_ALIASES: "/home/old=/dat/old",
      })["/home/new"],
    ).toBe("/dat/new")
  })
})
