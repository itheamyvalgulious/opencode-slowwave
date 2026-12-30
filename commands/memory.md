---
description: Manage SlowWave long-term memory (read, write, update, forget, inspect, status, model config)
---

Manage the user's long-term memory using the dedicated `memory_*` tools according to the request:

- **Status / health check (`status` / `状态`)**: call `memory_config` with `action: "status", probe: true` (or `memory_inspect` with `show: "status", probe: true`) to report active `dreamModel`, `rerankModel`, `embeddingProvider`/`model`/`url`, live probe latency & health, active cache coverage, and consolidation stats.
- **Model & config changes (`config` / `model` / `配置` / `模型`)**: call `memory_config` with `action: "set"` and the requested fields (`dreamModel`, `rerankModel`, `embeddingProvider`, `embeddingFallback`, `embeddingProfile`, `embeddingModel`, `embeddingUrl`, `embeddingDim`, `auto`, `rerank`, timeouts); changes are persisted to `opencode.json` with a backup and reloaded in memory immediately.
- **Read / search**: call `memory_read` with the query if provided; return a concise summary of matching facts.
- **Save (`remember <fact>`)**: call `memory_write`; if the user refers to the current project/repo, set `scope: "project"`.
- **Correct (`update <fact>`)**: call `memory_update` (look up id with `memory_read` first if not given; also resolves `CONFLICTED` or restores `ARCHIVED` entries).
- **Delete (`forget <text>`)**: call `memory_forget`.
- **Clear (`clear`)**: call `memory_clear`.
- **Provenance (`why <id>`)**: call `memory_why`.
- **Inspect (`stats`, `status`, `recent`, `conflicts`, `archived`, `project`, `surfaced`)**: call `memory_inspect` with the matching `show` view.
- **Feedback**: call `memory_useful` / `memory_irrelevant` with the entry `id`.

Reply in the same language as the user.
