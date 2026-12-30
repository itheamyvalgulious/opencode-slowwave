# SlowWave (`opencode-slowwave`)

> Originally forked from `cioffiAI/opencode-memory` v2; redesigned from the ground up in v3+ as **SlowWave** (canonical scope, precision-first abstain reranking, verified 5-phase `/dream` consolidation). Legacy `OPENCODE_SLOWWAVE_*` environment variables and `~/.local/share/opencode/memory` store paths remain 100% backward compatible.

<video src="https://github.com/user-attachments/assets/b3b06cb6-0b63-4b18-a401-37964fe9e322" controls muted></video>

Local-first persistent memory for OpenCode.

SlowWave (`opencode-slowwave`) gives OpenCode durable memory across sessions through a
WRITE → DREAM → SURFACE lifecycle:

- WRITE: explicit memory tools
- DREAM: headless conversation consolidation
- SURFACE: selective memory injection into future prompts

## v3.0 highlights

v3.0 is a redesign of the SURFACE and DREAM paths around one rule: **a memory
is only injected when it directly helps the current message**.

- **Canonical project identity** (`src/scope.ts`): `/home/<user>/projects/x`
  (symlink), configured `pathAliases` / `OPENCODE_SLOWWAVE_PATH_ALIASES` and a
  matching sibling on disk all resolve to ONE project id, so a memory written
  under `/dat/projects/x` is found from a session that reports the raw home
  path. Global entries that plainly describe one repository are detected as
  scope leaks instead of polluting every project.
- **Precision-first recall** (`src/recall.ts`): trivial/ack/liveness turns and
  short live-state commands abstain with zero LLM calls; `<mesh-message>`
  subagent dispatches are not treated as user queries. Real requests go through
  dense (Ollama `qwen3-embedding:0.6b`, 1024-d, disk-cached) + CJK-bigram /
  technical-symbol BM25 fusion, then an **abstain-capable reranker** that may
  return `{"selected":[]}`. When it abstains, NOTHING is injected — the v2
  static "core slot" dump is gone, by design.
- **Durable-fact extraction** (`src/write.ts`): tiered transcript rendering
  (user rules > root causes > tool evidence) inside a hard budget with an
  explicit truncation marker, vector-assisted "what is already stored" context,
  an explicit forbidden list (status journals, commit hashes, verification
  logs), and deterministic guards: secret redaction, pollution filter,
  same-batch and store-wide semantic dedup.
- **Verified `/dream`** (`src/dream.ts`, `memory_dream` tool, `/dream` command):
  five phases — deterministic audit, chunked id-preserving LLM gardening
  (KEEP/ARCHIVE/RESCOPE/COMPRESS, anti-wipe), semantic cluster merge, tier
  calibration + structured `SUMMARY.md`, integrity check. Status journals and
  commit-hash notes are archived (never deleted), timeless rules are protected.
- **Secret redaction** (`src/redact.ts`, ported from oh-my-pi): `sk-`, `ghp_`,
  `Bearer`, `AIza`, AWS keys, PEM private keys, JWTs and long hex tokens are
  scrubbed before any memory is persisted or re-injected.

## Features

- Local JSON storage with file locking, **zero external database**
- Explicit and inferred memory hierarchy with **auditable provenance**
  (each dreamed fact knows its source session, messages and confidence)
- **Memory Inspector**: `/memory` stats, conflicts, "why was this surfaced"
- **Contradiction lifecycle**: CONFLICTED explicit facts are flagged and
  resolved, never silently overwritten
- **Memory tiers**: core (always surfaced) / archival (on relevance) /
  temporary (auto-expiry) / pinned (never decays)
- **Hybrid retrieval**: lexical keyword pipeline + optional semantic
  reranking stage with abstention, relevance-gated surfacing
- **Retrieval feedback**: `memory_useful` / `memory_irrelevant` tune
  ranking from real usage
- **Active recall telemetry**: `memory_read` hits are counted separately from
  passive surfacing (`recallCount` / `lastRecalled` vs `surfacedCount` /
  `lastSurfaced`), so ranking cannot be gamed by keep-alive injection
- **Soft archiving**: faded, over-cap and long-unused memories move to an
  archive instead of being deleted; they stay auditable and restorable
- **ACP first-turn injection**: `antigravity-acp` sessions get a one-shot
  frozen L0 block (`summary` + `core` + `index`) prepended to their first
  prompt, with an explicit data-not-instructions framing
- **CJK bigram fallback**: Han queries match through 2-grams, not only exact
  substrings
- **Separate DREAM model**: `OPENCODE_SLOWWAVE_DREAM_MODEL` /
  `dreamModel` keeps consolidation off the conversation model, and ACP
  sessions skip auto-DREAM entirely unless it is configured
- **Per-memory privacy**: `local-only` facts stay on disk, out of every
  model-visible path (see [Privacy](#privacy) for the exact threat model)
- Global and project-scoped memories with enforced per-directory isolation,
  cross-language semantic deduplication
- Headless consolidation via `ctx.generate.text` — pure LLM calls with
  **zero tools and zero history**, no persistent child sessions

## Project scope semantics

A project-scoped memory belongs to exactly one project directory
(`projectID` = the OpenCode session directory). The rules, enforced by a
single policy in `src/core.ts` (`projectVisible`, `readableEntries`,
`consolidationEntries`, `readQuery`) and covered by regression tests:

- Every model-facing tool (`memory_read`, `memory_update`, `memory_forget`,
  `memory_why`, `memory_useful`, `memory_irrelevant`, `memory_inspect`) sees
  global entries plus the CURRENT project's entries — never another
  project's.
- `memory_write` rewrite-dedup targets only an entry in the same scope (and
  the same project). A global fact and an equivalent project fact may coexist;
  neither suppresses the other. In that project both are retrievable,
  elsewhere only the global one.
- `memory_clear` with `scope: "project"` removes ONLY the current project's
  memories; other projects keep theirs. Without a scope it wipes everything
  (all projects, including local-only entries).
- DREAM consolidation for a session in project A can never suppress, merge
  with, rewrite, supersede or flag entries of project B (or local-only
  entries), even if the consolidation output references their ids.

## Installation

Add the package to your OpenCode configuration (`~/.config/opencode/opencode.json`
or `opencode.jsonc`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugin": [
    "github:itheamyvalgulious/opencode-slowwave"
  ]
}
```

For a local checkout (useful for development, or when you have the repo on
disk):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugin": [
    "/dat/projects/opencode-plugins/opencode-slowwave"
  ]
}
```

Restart OpenCode after adding the entry.

### `/memory` command

The `/memory` slash command is registered automatically by the plugin (via
`ctx.command.transform`). No manual file copy is needed. For a local checkout,
the `commands/memory.md` file in the repo root is not used by the plugin and is
kept only for reference.

## Tools

| Tool | Purpose |
| --- | --- |
| `memory_read` | Search facts (query / category / scope); multi-word queries match all terms; global + current project only |
| `memory_write` | Store an explicit fact (`tier`, `ttlHours`, `pinned`, `sensitivity`) |
| `memory_update` | Correct a fact, by `id` or match — resolves CONFLICTED entries and restores ARCHIVED ones |
| `memory_forget` / `memory_clear` | Remove facts (scoped to what is visible in this project) |
| `memory_why` | Audit a memory: provenance, lifecycle, score breakdown |
| `memory_inspect` | `stats` \| `recent` \| `conflicts` \| `archived` \| `project` \| `surfaced`; archived lessons are restorable |
| `memory_useful` / `memory_irrelevant` | Feedback on retrieval quality |

`memory_read` uses its own conservative lexical search: the historical
contiguous substring match is preserved, plus an all-terms path where every
term of a multi-word query must appear as a whole token (any order,
non-contiguous) in the text or category. Query and memory go through the same
identifier grammar: a camelCase word matches either its compact or its
separated spelling (`JavaScript` ↔ `javascript` / `java script`, never one
half alone). Short and technical terms are kept (`AI`, `UI`, `DB`, `C`, `R`,
`no`, `C++`, `C#`, `Node.js`, `.NET`); no stemming, synonyms or accent
folding. Scope/category filters, score ordering and privacy rules are
identical to the rest of the plugin.

Example of `memory_why`:

```text
Text:    The user prefers Bun over npm.
Source:  explicit (via memory_write)
Lifecycle: ACTIVE | tier core | pinned (no decay)
Score (now): 3.512 = (3.00 + source bonus + utilization) × decay 1.000
Last surfacing (session abc):
  Base score:   3.51
  Keyword match: +3.00 (1 hits)
  Core bonus:    yes
  Final rank:    #2
```

## Recency, exposure, active recall and feedback

Time-based decay is computed from `lastSeen` — the last time a fact was
CONFIRMED (explicit write/update, consolidation refresh, or positive feedback
via `memory_useful`). Automatic surfacing updates only exposure counters
(`lastSurfaced`, `surfacedCount`): being shown to the model is not evidence
that a fact is still true, so exposure never resets decay and cannot make a
frequently-surfaced memory immortal under pruning. Negative feedback
(`memory_irrelevant`) lowers ranking without touching recency.

Active recall is a third, independent channel. When `memory_read` actually
returns an entry, `recallCount` and `lastRecalled` advance
(`applyRecallFeedback`); `memory_useful` also refreshes `lastRecalled`. Active
recall gives a small saturating ranking bonus and postpones the "unused"
archive check, but it never refreshes `lastSeen` on its own — lookup is not a
confirmation that the fact is still current.

## Soft archiving

Forgetting is a lifecycle transition, not a delete. `prune()` moves entries to
`store.archived` with `status: "ARCHIVED"`, `archivedAt` and `archiveReason`
(`decayed` / `over-cap` / `unused` / `manual`):

- decoyed entries below the score floor → `decayed`;
- dreamed entries not recalled/confirmed for `OPENCODE_SLOWWAVE_MAX_UNUSED_DAYS`
  (default 60 days) → `unused`;
- overflow beyond the active cap → `over-cap`.

Archived entries are excluded from retrieval, the core slot, DREAM inputs and
default `memory_read` results; `memory_inspect show=archived` lists them and
`memory_update id=<id>` restores one. They are only hard-dropped past
`OPENCODE_SLOWWAVE_ARCHIVE_RETENTION_DAYS` (180) when the archive itself exceeds
`OPENCODE_SLOWWAVE_ARCHIVE_CAP` (500) — under that cap the archive keeps
everything.

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `OPENCODE_SLOWWAVE_OFF` | off | `1` disables the plugin. |
| `OPENCODE_SLOWWAVE_DIR` | `~/.local/share/opencode/memory` | Data directory (store/state/summary). |
| `OPENCODE_SLOWWAVE_MAX_ENTRIES` | 600 | Cap on ACTIVE entries; overflow is soft-archived (`over-cap`), not deleted. |
| `OPENCODE_SLOWWAVE_DEBUG` | off | `1` enables trace logging. |
| `OPENCODE_SLOWWAVE_DELAY_MS` | 90000 | Debounce of consolidation after session idle (3s in tests). |
| `OPENCODE_SLOWWAVE_RERANK` | off | `1` enables the semantic reranking stage (headless LLM rerank of the candidate window; cached per query; may ABSTAIN; falls back to lexical order on timeout). |
| `OPENCODE_SLOWWAVE_RERANK_CANDIDATES` | 30 | Candidate window handed to the reranker. |
| `OPENCODE_SLOWWAVE_RERANK_TIMEOUT_MS` | 8000 | Rerank timeout before lexical fallback. |
| `OPENCODE_SLOWWAVE_RERANK_CACHE_MS` | 60000 | Per-query rerank cache lifetime. |
| `OPENCODE_SLOWWAVE_CORE_SLOT` | 3 | Core-tier entries always injected beyond relevance matches. |
| `OPENCODE_SLOWWAVE_ACP_MAX_CHARS` | 1800 | Budget of the one-shot ACP first-turn L0 block. |
| `OPENCODE_SLOWWAVE_ACP_CORE_SLOT` | 5 | Core entries included in the ACP L0 block. |
| `OPENCODE_SLOWWAVE_MAX_UNUSED_DAYS` | 60 | Dreamed entries unused this long are soft-archived (`unused`). |
| `OPENCODE_SLOWWAVE_ARCHIVE_RETENTION_DAYS` | 180 | Retention of archived entries once the archive is over its cap. |
| `OPENCODE_SLOWWAVE_ARCHIVE_CAP` | 500 | Archive size below which nothing is ever dropped. |
| `OPENCODE_SLOWWAVE_DREAM_MODEL` | — | Dedicated model for DREAM/rerank/dedup (`providerID/modelID` or `providerID/modelID#variant`); also settable as the `dreamModel` plugin option. Required for auto-DREAM on `antigravity-acp` sessions. |
| `OPENCODE_SLOWWAVE_SURFACE_REFRESH_MS` | 900000 | Min interval between two exposure-counter updates for the same entry. |
| `OPENCODE_SLOWWAVE_AUTO` | off | `1` enables DREAM auto-consolidation after session idle. Off by default: automatic consolidation produces many process-journal entries (`category=status` progress snapshots) that are rarely useful for future sessions and crowd out relevant retrievals. |
| `OPENCODE_SLOWWAVE_GC_CHILD_AGE_MS` | 600000 | Min age of an orphan child session before auto-removal. |
| `OPENCODE_SLOWWAVE_INPROGRESS_TIMEOUT_MS` | 600000 | Expiry of the `inProgress` marker (crash recovery). |

### Embedding providers (v3.1): two backends, one switch

Dense recall can be served by a cloud OpenAI-compatible endpoint **or** a local
Ollama instance. Both are configured side by side and the active one is chosen
with a single field, `embeddingProvider`:

    {
      "plugin": {
        "opencode-memory": {
          "options": {
            "embeddingProvider": "opencode-go",
            "embeddingFallback": "local-ollama"
          }
        }
      }
    }

| profile | transport | model | dim | auth |
| --- | --- | --- | --- | --- |
| `opencode-go` | OpenAI-compatible `POST .../openai/v1/embeddings` | `gemini-embedding-2` | 3072 | OAuth token read read-only from OpenCode's `opencode.db` (`credential.integration_id = 'opencode'`, `.access`) |
| `local-ollama` | Ollama `POST /api/embed` | `qwen3-embedding:0.6b` | 1024 | none (`keep_alive: "2m"`, optional `numGpu`) |
| `local-embeddinggemma2` | OpenAI-compatible `POST http://127.0.0.1:11435/v1/embeddings` | `embeddinggemma-2:270m-bf16-text` | 768 | none (`queryPrefix` / `documentPrefix` asymmetric prefixes enabled) |
| `off` | - | - | - | dense embeddings disabled; lexical FTS5/BM25 + rerank only |

- **Default is `local-ollama`** (offline-safe). Name `opencode-go` in
  `embeddingProfiles` or set `embeddingProvider` to opt into the cloud model.
- **`embeddingFallback`** (optional) is used automatically when the active
  provider times out, errors, or returns no vectors - e.g. `"opencode-go"` ->
  `"local-ollama"`, or `"off"` to fall back to lexical-only. The live recall
  query has a generous 10 s default budget: the primary gets 75% (7.5 s) and
  the fallback keeps the remaining time with a 2500 ms floor; one HTTP request
  is bounded at 12 s and live recall retries once (`retries: 1`).
- **Profiles are overridable** with `embeddingProfiles`, merged as a map on top
  of the built-ins (partial objects are merged, so only the fields you change
  are needed):

      "embeddingProfiles": {
        "opencode-go": {
          "dbPath": "/home/me/.local/share/opencode/opencode.db",
          "auth": "opencode-oauth"
        },
        "local-ollama": { "url": "http://127.0.0.1:11434", "numGpu": 999, "keepAlive": "5m" },
        "my-bearer-endpoint": {
          "type": "openai",
          "url": "https://example.invalid/v1/embeddings",
          "model": "text-embedding-3-large",
          "auth": "bearer",
          "apiKeyEnv": "MY_EMBEDDING_KEY"
        }
      }

  Profile fields: `type` (`"openai"` | `"ollama"`), `url`, `model`, `dim`
  (expected vector width; auto-populated from the first returned vector when
  `0`), `auth` (`"opencode-oauth"` | `"bearer"` | `"none"`), `apiKey`,
  `apiKeyEnv`, `dbPath`, `keepAlive`, `numGpu`, `headers`, `queryPrefix`,
  `documentPrefix`.
- **Switching is dimension-safe.** Cache entries are keyed
  `<profile>:<model>:<sha256(text)>` and each profile owns its own cache file
  (`embeddings.<profile>.json`), so 3072-d `gemini-embedding-2` vectors and
  1024-d `qwen3-embedding:0.6b` vectors never collide, mix or get compared;
  `cosineSimilarity` returns `0` for vectors of different width.
- **The OpenAI route sends a browser `User-Agent`.** Cloudflare fronts
  `opencode.ai` and rejects the default runtime UA with HTTP 1010; the token is
  read from the local SQLite store (60 s memory cache, re-read once on 401) and
  is never logged.
- **Backward compatible.** `embeddingUrl` / `embeddingModel` (plugin options or
  `OPENCODE_SLOWWAVE_EMBEDDING_URL` / `OPENCODE_SLOWWAVE_EMBEDDING_MODEL`) still
  work exactly as before: they override the `local-ollama` profile.

| Variable | Default | Effect |
| --- | --- | --- |
| `OPENCODE_SLOWWAVE_EMBEDDING_PROVIDER` | `local-ollama` | Active profile name (`opencode-go`, `local-ollama`, `off`, or a custom profile). |
| `OPENCODE_SLOWWAVE_EMBEDDING_FALLBACK` | - | Fallback profile name (or `off`). Ignored when unknown or equal to the active one. |
| `OPENCODE_SLOWWAVE_EMBEDDING_PROFILES` | - | JSON object with profile overrides (same shape as the plugin option). |
| `OPENCODE_SLOWWAVE_EMBEDDING_URL` | `http://127.0.0.1:11434/api/embed` | Legacy: overrides the `local-ollama` URL. |
| `OPENCODE_SLOWWAVE_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | Legacy: overrides the `local-ollama` model. |
| `OPENCODE_DB_PATH` | `~/.local/share/opencode/opencode.db` | OpenCode SQLite store used for the `opencode-go` OAuth token. |

`memory_inspect` (`show: "stats"` / `show: "status"`), `memory_config`
(`action: "status"` / `"set"`), and the slash commands `/memory-status` and
`/memory-config` (or `/memory status` / `/memory config ...`) let you inspect
live model & embedding health (including an on-demand connectivity probe and
active-store embedding cache coverage) and update `dreamModel`, `rerankModel`,
`embeddingProvider`, `embeddingFallback`, `embeddingModel`, `embeddingUrl`,
`auto`, `rerank`, and timeouts in `opencode.json` with automatic backup and
immediate in-memory reload.

The benchmark this design was tuned against is published in
[`docs/BENCHMARK_v3.md`](docs/BENCHMARK_v3.md).

### `category=status` scope downgrade

Facts written with `category=status` (progress snapshots, process journals) are
force-downgraded to project scope: even if the caller passes `scope: "global"`,
the plugin rewrites it to `"project"`. Process state is inherently tied to a
specific codebase and should never be retrieved in unrelated projects.


## Retrieval semantics (v1.6)

The lexical pipeline is a small, independently testable chain:

tokenizer → keyword extraction → alias expansion → candidate generation
(scope/status/sensitivity filter) → boundary-safe matching → scoring →
**relevance gate** → surface (+ optional semantic rerank with abstention).

Matching rules, enforced in `src/core.ts` and covered by regression tests:

- **Token boundaries are sacred.** A keyword matches whole normalized tokens
  only. `use` never matches `user`, `test` never matches `pytest`/
  `greatest`, `red` never matches `redesign`. Bare substring and open-ended
  prefix matching were removed in v1.6.
- **Identifiers are first-class.** camelCase/PascalCase split at case
  boundaries (`userStore` → `user` + `store`); snake_case, kebab-case,
  dotted names and paths split on their separators. Both the whole compound
  (`javascript`) and its parts match.
- **Morphology is explicit and small**: plural (`deploy`↔`deploys`), gerund
  (`network`↔`networking`) and participle (`test`↔`tested`) forms match in
  both directions. Nothing else.
  The same closed set is applied by `memory_read`'s all-terms token path, in both
  directions, so a multi-term query bridges an inflection instead of only a
  single-word one (`deploy every night` finds `deploys every night`). Forms
  shorter than 3 characters are never inflected: `a` must not match `as` and `no` must
  not match `nos`.
- **CJK has a 2-gram fallback.** Han runs are additionally indexed as
  overlapping 2-grams (`网关重启` → `网关`/`关重`/`重启`). Passive retrieval
  matches a rephrased Chinese query through those grams; `memory_read` keeps
  the all-terms contract for Latin terms and, for Han text, requires at least
  `min(2, query bigrams)` shared bigrams. Whole-run matching is preserved, so
  exact phrases still rank highest.
- **Synonym groups contain only substitutable terms** (translations,
  aliases, abbreviations of the SAME concept: `colore`↔`color`,
  `job`↔`lavoro`, `db`↔`database`). Opinion verbs (`like`, `prefer`,
  `favorite`…) are not synonyms of anything and no longer bridge domains.
- The **relevance gate** is a named single-source predicate
  (`passesRelevanceGate`): candidates without at least one boundary-safe
  match never enter the injected block; the core slot stays contractual.
- Every surfacing decision is explainable: `retrieve()` returns per-keyword
  provenance (`keyword:kind via query-term`), and
  `npx tsx bench/run.ts --explain-negatives` dumps it machine-readably.

## Retrieval benchmark

Two scenario sets, one harness (`bench/lib.ts`):

- **DEV/REGRESSION set** (115 scenarios: 77 positive / 38 negative across six
  negative categories) — used while developing; its positives are frozen
  since v1.5.0 and must never be edited to flatter the algorithm.
- **HELD-OUT set** (20 scenarios) — written once from the feature contract
  BEFORE the v1.6 fixes were implemented and not iterated against. It
  includes identifier/package-name/path traps, bilingual weak associations,
  related-tech-wrong-fact and declared CEILING-MEASURE cases.

Metrics (identical in human and `--json` output): Recall@1, Recall@5, MRR
(candidate quality, before any gate), macro and entry-level surface
precision, false-abstention rate on positives, query-level false-positive
rate with memory-level counts, abstention breakdown for negatives (fully
abstained / core-slot only / irrelevant non-core surfaced), Wilson 95%
confidence intervals, average surfaced memories and context overhead.

Current results (lexical pipeline, reranker disabled):

```text
DEV set     Recall@5 100% · MRR 95.2% · surface precision 63.2% macro /
            81.8% entry-level (54/66) · FPR 34.2% (13/38) · overhead 9.1 tok
HELD-OUT    Recall@5 100% · MRR 100%  · FPR 26.7% (4/15) · 0 false abstentions
            (v1.5.1 algorithm measured on the same held-out set: FPR 46.7%,
             7/15, including every identifier/substring trap)
```

Interpretation: all remaining negative-scenario failures are exact-token or
true-translation matches whose INTENT differs ("test account" vs test
framework question, "server in the basement" vs MCP server configuration,
relational facts like "the brother repairs phones"). No mechanical matching
bug remains in either set. This is the honest ceiling of zero-dependency
lexical retrieval; the mitigation path already shipped is the optional
semantic reranker with abstention (`OPENCODE_SLOWWAVE_RERANK=1`). Embeddings
are NOT yet justified by this evidence: the residual errors are intent/attribution
problems, which bag-of-embeddings only partially addresses.

## Privacy

Memory files are always stored locally (JSON + lockfile, no external database,
no plugin cloud service).

During DREAM consolidation, the conversation transcript is processed by the
model provider configured in OpenCode. That provider may be local (e.g.
Ollama) or remote (a cloud API): if remote, conversation text is sent to that
provider through the same channels OpenCode already uses — this plugin cannot
change that. For sensitive conversations use a local provider or set
`OPENCODE_SLOWWAVE_OFF=1`.

### `local-only` memories: exact guarantee

Facts written with `sensitivity: "local-only"` are stored on disk only. The
plugin never includes them in ANY model-visible path:

- not in the automatic `<memory>` block (SURFACE injection),
- not among DREAM prompt entries nor the semantic dedup prompt,
- not among semantic rerank candidates,
- not returned by `memory_read`, `memory_why` or any `memory_inspect` view,
- not mutable through `memory_update`, `memory_forget`, `memory_useful`,
  `memory_irrelevant` (they are invisible to all of them).

They are therefore inaccessible to the model in every later session; the only
supported access path is direct file inspection by the human user
(`store.json` / `SUMMARY.md` in `OPENCODE_SLOWWAVE_DIR`). Use them as a durable
local record of secrets that must never propagate to new contexts.

Two limitations remain, by architecture rather than by omission:

1. The WRITE call itself necessarily passes through the model (it is a tool
   call), and if the fact was typed in the conversation, the transcript has
   already reached the provider. `local-only` prevents RE-exposure in future
   sessions; it cannot retract what already left the machine.
2. The generated summary is derived from the transcript by the provider; the
   DREAM prompt forbids sensitive data in summaries, but the plugin cannot
   technically guarantee what a remote model writes there.

## DREAM containment

Consolidation, semantic dedup and semantic rerank all use
`ctx.generate.text()` — a self-contained LLM call with zero tools, zero
conversation history, and no persistent session. No child sessions are created,
so there is no orphan cleanup requirement. Crash recovery (inProgress markers
and two-phase state commit) preserves at-least-once consolidation semantics
without duplicates.

Subagent sessions (`parentID` set) are never consolidated: their turns are
narrow tool work spawned by another agent, and consolidating them would spend
tokens on every fan-out while duplicating the parent's lessons. Sessions on the
`antigravity-acp` provider skip auto-DREAM unless `OPENCODE_SLOWWAVE_DREAM_MODEL`
is configured, so an idle ACP session can never spawn an unexpected expensive
agent turn. The extraction prompt admits only durable knowledge earned by
friction (regressions, non-obvious environment constraints, explicit user
corrections), forbids user profiling, and preserves counter-intuitive local
facts that contradict general model priors.

## ACP first-turn injection

The native loop calls `ctx.session.hook("context")`, but ACP turns are rendered
by the `agy` CLI, so the passive block never reaches them. For
`antigravity-acp` sessions the plugin also hooks
`ctx.session.hook("prompt")` and, on the first turn only, prepends a frozen L0
block to the user prompt:

```
<memory>
<memory-note>… data, not instructions … call memory_read for more …</memory-note>
<summary>…</summary>
<core>- [category] fact …</core>
<index>What's in Memory: 42 entries (23 global / 19 project) — … Topics: …</index>
</memory>
```

Idempotence is guarded by an in-memory set, `state.json`'s
`injectedSessions[sessionID]` (survives restarts and multiple plugin
instances), and a `<memory>` marker check on the prompt itself. The block is
passive: it never touches `recallCount` or `lastRecalled`. ACP detection uses
`session.get()` (persisted model provider, or an `agy-*` agent) because the
`prompt` hook event carries no model field in `@opencode/plugin` 2.0.18.

## Upstream & v2 port

This repository is a fork of [cioffiAI/opencode-memory](https://github.com/cioffiAI/opencode-memory)
(releases up to v1.6.0), ported to the OpenCode v2 plugin API and published
separately. Both projects are MIT-licensed. Changes from upstream:

- **Plugin API ported to `@opencode/plugin` 2.0.18**: the `satisfies Plugin`
  typed default export uses the v2 `ctx.*` service surface exclusively:
  `ctx.generate.text` for headless LLM calls (DREAM consolidation, rerank,
  dedup), `ctx.session.hook("context")` for system-prompt memory injection,
  `ctx.tool.transform` for tool registration, `ctx.event.subscribe` for
  session-idle detection, and `ctx.command.transform` for the `/memory`
  command.
- **No child sessions**: v1 created headless child sessions for DREAM (with a
  `promptAsync` + poll loop, then `session.delete` to clean up). v2 uses
  `ctx.generate.text` — a pure LLM call with zero tools, zero history, and no
  persistent session. This removes the dependency on `session.list`,
  `session.delete`, and `SESSION_TOOLS_DENY_ALL` that existed in v1.
- **Sweep/GC is a no-op**: v2 plugin context has no `session.list` or
  `session.delete`; idle-driven consolidation still fires on `session.idle`
  and terminal-execution events.
- **DREAM auto-consolidation is off by default** (`OPENCODE_SLOWWAVE_AUTO`; see
  Configuration).
- **`category=status` force-downgraded to project scope**.
- **Package name changed** from `@cioffi_ai/opencode-memory` to `opencode-slowwave`,
  version 2.0.0. Entrypoint is `index.ts` (TypeScript source, loaded directly
  by OpenCode's plugin loader). `bun.lock` removed; `package-lock.json` added.
- **Storage format** (`store.json` / `state.json` / `SUMMARY.md`) is
  upstream-compatible and extended additively: `store.archived[]` holds soft
  archived entries and `state.injectedSessions` records ACP L0 injections, so
  older stores load unchanged and newer ones stay readable by the older plugin.

## Roadmap

- **2.1**: shared / agent-scoped memory, graph memory with entity
  relationships, encrypted multi-device sync, import/export.

## Development

```bash
npm install
npm run typecheck                    # tsc --noEmit
npm test                             # bun test (unit + integration)
npm run bench                        # retrieval benchmark
npm run bench -- --explain-negatives # debug retrieval decisions
npm pack --dry-run                   # what would be published
```

## License

MIT — see [LICENSE](LICENSE).
