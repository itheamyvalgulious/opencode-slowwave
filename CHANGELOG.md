# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [3.2.0] - 2026-12-22

### Fixed

- **FTS5 score calibration**: `SqliteFtsIndex` no longer max-normalises bm25
  scores (a single generic CJK bigram could score `1.0` and dominate fusion).
  It now uses the same `raw / (raw + 6)` saturating calibration as `Bm25Index`
  (`raw = max(0, -bm25())`). Recall `meta.lexical_engine` now reports the real
  engine (`sqlite-fts5` / `bm25`, never `none`).
- **Reranker precision**: an explicit LLM `{"selected":[]}` is respected and
  never resurrected by a deterministic fallback; reranker timeout / error /
  parse-error abstains instead of injecting blind top-2 candidates, logs an
  always-visible `warn` (error + elapsed ms) and records `rerank_used=false`,
  `rerank_status`, `rerank_error`, `rerank_ms`. The deterministic no-rerank
  path now requires a genuinely strong calibrated signal (`dense >= 0.62 &&
  lexical >= 0.25` or `hits >= 2 && lexical >= 0.55`), zero scope leak and at
  least 2 distinct meaningful query tokens (max 2 selected).
- **Query hygiene**: `<memory>...</memory>` envelopes are stripped from recall
  queries before embedding/FTS, and texts containing wrapper tags are
  stripped/skipped before embedding or caching.
- **No empty LLM caching**: `recallCallLLM` never caches empty completions.
- **Generous, consistent timeouts**: defaults are now `embedTimeoutMs=10000`
  (primary 75% = 7500 ms, fallback remaining with 2500 ms floor, per-request
  timeout 12000 ms, live recall `retries: 1`), `rerankTimeoutMs=20000`
  (passed in full — embed time is no longer subtracted), `hookTimeoutMs=32000`
  (auto-grows to `embed + rerank + 2000` unless explicitly set lower).
  `embedTimeoutMs`, `rerankTimeoutMs`, `hookTimeoutMs` and `debug` are exposed
  through `PluginOptions`, `parsePluginOptions`, `RuntimeConfig` and
  `OPENCODE_MEMORY_*` env vars. Store lock wait budget increased to ~10 s.
  Background consolidation / dedup LLM calls are bounded at 180 s.
- **Embedder hardening**: `profile.dim` is honored (`opencode-go` = 3072) and
  auto-populated from the first returned vector when configured as `0`; cache
  keys honor the embedder's configured `maxChars`; wrong-width cache vectors
  are ignored/pruned; permanent lexical lock-out after failures is replaced by
  a 60 s cooldown recovery; cache `flush()` stays atomic and dirty-gated.
- **Consolidation integrity**: `applyConsolidation` never overwrites
  `store.summary` / `SUMMARY.md` (only `memory_dream` owns it). It passes
  `pathAliases` into `consolidationEntries`, matches only `ACTIVE` entries,
  defaults auto-extracted facts to `project` scope whenever `projectID` is
  known (global only for clean cross-project rules), and dedups paraphrased
  CN/EN duplicates via normalized CJK-bigram + Latin-token overlap `>= 0.55`
  and optional vector cosine `>= 0.85`.
- **Auto-consolidation bans**: per-session 120 s cooldown + message timestamp
  progression check before queuing; all `state.json` writes go through locked
  read-merge-write `updateState` (never clobbering `injectedSessions` or
  concurrent sessions); `state.sessions[sessionID]` is persisted immediately
  after `writeStore` succeeds.
- **Scope isolation**: `detectScopeLeak` now catches `/home/<user>/<repo>`
  and `/home/<user>/Apps/<app>` paths (mapping `/home/<user>/projects/<repo>`
  through `pathAliases`), deictic project phrases (`该项目`/`本项目`/…) and
  single-engagement markers (game-asset/Godot/pixel-art acceptance,
  job-application tickets, browser handoff one-offs). Recall hard-excludes
  global leaks naming a different project and penalises ambiguous leaks by
  `-0.35` unless the query names the marker/topic.
- **Dream**: rescope logic never promotes a project entry with an unmapped
  repo path (e.g. `/home/ithea/attr-gamejam`) to global; D1 now merges
  conservative same-scope/project/category near-duplicates (cosine `>= 0.86`,
  or CJK-bigram/token overlap `>= 0.72` without vectors) with strict
  near-duplicate instructions, golden-anchor preservation and `explicit`
  provenance/max-weight retention; dead `clusterEntries` call removed.
- **ACP first-turn injection after hot reload**: optional `isFirstTurn`
  callback wired via session message history (`<= 1` message) skips an
  existing multi-turn conversation and marks it checked; transient
  `getSessionInfo` / `getState` failures no longer lock out retries; the
  persisted `injectedSessions` marker is written even when turn-1
  `buildBlock` abstains; `done` Set is capped at 2000 and
  `mergeInjectedSessions` enforces `maxInjected` (default 1000); the
  `<memory>` check now requires an actual `<memory>...</memory>` envelope.

### Added

- `tests/v32-prod-fixes.test.ts` (40 tests) covering FTS5 calibration against
  the real host `store.json` fixture, reranker abstain/timeout/error/parse
  semantics, timeout config, embedder dim/maxChars/cooldown/wrappers, locked
  state merge, scope leaks, D1 merge + rescope guard, ACP reload behavior and
  plugin wiring (warn visibility, empty-completion caching, full rerank budget).

### Tests updated

- `tests/v3-regressions.test.ts`: default timeout expectations updated to
  `10000` / `20000` / `32000`; the stall E2E scenario now sets an explicit
  short `rerankTimeoutMs`/`hookTimeoutMs` to test the deadline without waiting
  out the generous production defaults; the options scenario seeds filler
  memories so the strict calibrated deterministic selector has real signal.
- `tests/dedup.test.ts`: `applyConsolidation` summary test now asserts the
  summary is NOT overwritten.
- `tests/v3-embed-profiles.test.ts`: `opencode-go` stats now include `3072-d`.
- `tests/acp.test.ts`: an abstaining first turn now persists the checked marker.

## [3.1.0] - 2026-12-22

### Added

- Dual embedding providers with a single switch (`embeddingProvider`):
  `opencode-go` (OpenAI-compatible `/embeddings`, `gemini-embedding-2`, 3072-d,
  OAuth token read read-only from OpenCode's SQLite `opencode.db`, browser
  `User-Agent` so Cloudflare does not answer 1010) and `local-ollama`
  (`/api/embed`, `qwen3-embedding:0.6b`, 1024-d, `keep_alive: "2m"`, optional
  `numGpu`). `off` disables dense embeddings entirely (zero HTTP calls).
- `embeddingProfiles` map (user partial objects merged over the built-ins) and
  optional `embeddingFallback` (`opencode-go` -> `local-ollama`, or `off`).
  Env equivalents: `OPENCODE_MEMORY_EMBEDDING_PROVIDER`,
  `OPENCODE_MEMORY_EMBEDDING_FALLBACK`, `OPENCODE_MEMORY_EMBEDDING_PROFILES`.
- `src/embed.ts`: `createProfiledEmbedder`, OpenAI transport with 60 s token
  cache + single 401 re-read, `parseOpenAiEmbeddings` (`.index` ordering),
  `createDisabledEmbedder`, `profileCacheFile`.
- `memory_inspect show="stats"` and the load log now report the active
  embedding provider, model, dimension and fallback (never a credential).
- `docs/BENCHMARK_v3.md`: published v3 leaderboard (recall/write/dream).
- `tests/v3-embed-profiles.test.ts` (26 tests): request shape, Cloudflare UA,
  real `bun:sqlite` OAuth read, 401 refresh, index sorting, Ollama
  `keep_alive`/`num_gpu`, 3072 <-> 1024 <-> off switching, 503/timeout
  fallback, a live 1024-d Ollama round-trip and the plugin wiring.

### Changed

- Dense-embedding cache keys are namespaced `<profile>:<model>:<sha256(text)>`
  and each profile writes its own cache file, so switching providers can never
  return a vector of the wrong width.
- `cosineSimilarity` returns `0` for vectors of different length instead of
  comparing the first N components.
- The live recall query splits its 1500-2500 ms budget between the active
  provider (~60%) and the fallback, so a stalled cloud call still yields
  vectors inside the hook deadline.
- `embeddingUrl` / `embeddingModel` remain supported and now override the
  `local-ollama` profile (unchanged behaviour for existing installs).

## [3.0.0] — 2026-12-21

### Added

- `src/scope.ts`: canonical project identity (`canonicalizeDir`, `isProjectVisible`,
  `detectScopeLeak`) — symlink resolution, configurable path aliases
  (`pathAliases` / `OPENCODE_MEMORY_PATH_ALIASES`), sibling auto-mapping and the
  built-in `/home/<user>/projects` → `/dat/projects` rule.
- `src/redact.ts`: credential-shaped token redaction ported from oh-my-pi
  (`sk-`, `ghp_`, `Bearer`, `AIza`, AWS, PEM, JWT, keyword-anchored secrets).
- `src/embed.ts`: local Ollama embeddings (`qwen3-embedding:0.6b`, 1024-d,
  350-char prefix, batches ≤ 8) with a content-hash disk cache and graceful
  lexical-only fallback when Ollama is unreachable.
- `src/fts.ts`: CJK bigram + technical identifier tokenizer (single CJK chars are
  never indexed), rich CN/EN/mesh stopword list, bun:sqlite FTS5 index and a
  pure-JS BM25 fallback.
- `src/recall.ts`: precision-first hybrid retrieval with RRF + max-signal fusion,
  scoped filtering, a fast abstain gate and an abstain-capable LLM reranker that
  renders at most 4 selected entries in a compact `<memory>` block.
- `src/write.ts`: tiered transcript renderer, neighbour-aware extraction prompt
  with an explicit forbidden list, secret/pollution/dedup guards and truncation
  salvage.
- `src/dream.ts`: five-phase verified consolidation (`dreamStore` for D1,
  `dreamSessions` for D2) with anti-wipe batching, deterministic pollution
  archiving, cluster merge, SUMMARY.md regeneration and an integrity check.
- `memory_dream` tool and `/dream` slash command (`commands/dream.md`).

### Changed

- SURFACE is query-aware: no static core-slot dumping. Builds the block from the
  current user text (including ACP first-turn injection) and injects nothing
  when the reranker abstains.
- Plugin options are read from `opencode.json` (`auto`, `rerank`, `dreamModel`,
  `rerankModel`, `embeddingUrl`, `embeddingModel`, `pathAliases`, `maxChars`,
  `minSubstantiveChars`) alongside the existing env vars.
- New tests (`tests/v3.test.ts`, `tests/v3-dream.test.ts`) pin the scope,
  redaction, tokenizer, abstain, anti-wipe and project-isolation contracts.

## [2.1.2] — 2026-12-21

### Fixed

- **v2 message shape (critical)**: `consolidate()` and `sessionTopicQuery()` read the
  user text from `content[].text` only, but OpenCode v2 stores a USER message with a
  flat `text` field (assistant messages keep `content[]`). Every user turn was
  therefore dropped: DREAM consolidated an assistant-only transcript and the
  passive-retrieval query was always empty, so surfacing fell back to the core
  slot. New `messageText()` in `src/core.ts` accepts both shapes; verified live
  (DREAM went from `newFacts: 0` to `newFacts: 3` on the same transcript).
- **DREAM admission**: added friction rule 4 (friction REPORTED by the user, even
  with no tool run), an explicit "form is not a filter" clause ("context, not a
  task" / "for the record" does not make a lesson ineligible), and a no-op gate
  that can no longer swallow a real symptom -> cause -> fix.
- **Rerank timeout default** 4000ms -> 8000ms: a measured live rerank of six
  candidates exceeded 4s and silently took the lexical fallback.

### Tests

- `tests/message-shape.test.ts`: both message shapes, multi-part content,
  precedence, malformed input.

## [2.1.1] — 2026-12-21

### Fixed

- **`memory_read` multi-term morphology**: the all-terms token path had no
  inflection handling, so `"preference compiler"` or `"deploy every night"`
  missed a memory that said `prefers` / `deploys`, even though the
  single-word substring path bridged the same inflection. The token-AND path
  now applies the same explicit variant set as the ranking path
  (`inflectedForms`), in both directions, with a >=3 character guard so `a`
  never matches `as` and `no` never matches `nos`. It stays a closed
  set — no stemming, no prefix matching — and CJK bigram matching is untouched.
- `tests/read-query.test.ts`: seven positive inflection cases and four
  precision guards for the all-terms path (a closed, parent/child-only
  variant set: sibling inflections such as `retried` vs `retries` do not
  bridge, exactly as in the ranking path).

## [2.1.0] — 2026-12-21

Unified memory layer for `opencode-learning` + high-signal DREAM + ACP support.
Storage stays backward compatible (v2 stores are normalized on read).

### Added

- **Package subpath exports** `opencode-memory/store` and `opencode-memory/core`
  so other plugins (`opencode-learning`) can import the single store/core
  implementation instead of shipping their own memory layer.
- **Active recall telemetry** (`recallCount`, `lastRecalled`) recorded only when
  `memory_read` actively returns an entry (and refreshed by `memory_useful`),
  strictly separate from passive exposure (`surfacedCount`, `lastSurfaced`).
  Active recall gives a small saturating ranking bonus.
- **Soft archiving**: `prune()` moves decayed, over-cap and long-unused dreamed
  entries to `store.archived` (`status: "ARCHIVED"`, `archivedAt`,
  `archiveReason`) instead of deleting them. Archived entries are excluded from
  retrieval, the core slot, DREAM inputs and default `memory_read`, and can be
  listed with `memory_inspect show=archived` and restored with
  `memory_update id=…` (or by rewriting the same fact).
- **ACP first-turn frozen L0 injection** via `ctx.session.hook("prompt")`:
  one block per `antigravity-acp` session with summary, core memories and a
  "What's in Memory" index, guarded by an in-memory set plus
  `state.json`'s `injectedSessions` and a `<memory>` marker check.
- **Separate DREAM model** (`OPENCODE_MEMORY_DREAM_MODEL` / `dreamModel`
  option, `providerID/modelID[#variant]`) used for consolidation, dedup and
  rerank. ACP sessions skip auto-DREAM when it is not configured.
- **CJK 2-gram fallback** in tokenization, retrieval and `memory_read`, ported
  from `opencode-learning/memory.ts` (Han runs only; English word-boundary,
  camelCase and synonym matching unchanged).
- New configuration: `OPENCODE_MEMORY_ACP_MAX_CHARS` (1800),
  `OPENCODE_MEMORY_ACP_CORE_SLOT` (5), `OPENCODE_MEMORY_MAX_UNUSED_DAYS` (60),
  `OPENCODE_MEMORY_ARCHIVE_RETENTION_DAYS` (180),
  `OPENCODE_MEMORY_ARCHIVE_CAP` (500).

### Changed

- **`maxEntries` default raised from 400 to 600** (active cap) so the upcoming
  opencode-learning migration does not immediately hit the over-cap archive.
- **DREAM extraction prompt rewritten** around a friction admission law:
  only durable knowledge earned by friction (regressions/pitfalls, non-obvious
  environment constraints, explicit user corrections); one-shot decisions,
  status journals and things already in `GEMINI.md`/`AGENTS.md`/`README.md`
  are rejected; no user profiling; a no-op gate returns empty arrays; local
  facts that contradict model priors are explicitly protected; explicit
  entries are never deleted or overwritten (conflicts are reported only for
  newer explicit evidence); transcript content is data, not instructions, and
  secrets are redacted.
- **DREAM never runs for subagent sessions** (`parentID` set), at schedule time
  and again in `consolidate()`.
- **`memory_inspect`** now reports archived counts and recall telemetry, adds
  the `archived` view, and `memory_recent` shows recall counts.
- **Bounded rendering**: injected blocks are assembled by
  `renderBoundedBlock`, which only emits whole lines and always closes
  `</facts></memory>`; the previous `slice()` truncation could cut a rule or a
  tag in half. Memory content that itself contains a block tag (opening or
  closing) is neutralized, so a fact can neither close the block early nor
  open a fake nested one.
- Category aliases `decision`/`preference` are normalized to
  `decisions`/`preferences` before the `other` fallback, and `createdBy`
  accepts `"learn_finalize"`.
- Internal `src` imports use explicit `.ts` specifiers consistently.

### Tests

- `tests/cjk.test.ts` — CJK bigram tokenization, retrieval, `readQuery`,
  isolation and archive exclusion.
- `tests/category.test.ts` — category alias normalization and tier derivation.
- `tests/recall-archive.test.ts` — recall vs surface telemetry separation and
  soft-archive lifecycle (unused/decayed/over-cap/retention/restore).
- `tests/render.test.ts` — whole-line bounded rendering and ACP L0 block.
- `tests/acp.test.ts` — first-turn idempotent injection, restart persistence,
  concurrent prompts, DREAM gates and model-ref parsing.

## [1.6.0] — 2026-09-18

Retrieval Evaluation / Relevance. Retrieval semantics change (user-visible);
API compatible. No new features; no new packages (the plugin's runtime
dependency is now declared correctly, see below).

### Fixed

- **`memory_read` multi-term queries (issue #4).** `readQuery` keeps the
  legacy contiguous substring match and adds an all-terms whole-token path:
  `coffee morning` matches "coffee in the morning" (any order,
  non-contiguous) while short and technical terms are not dropped (`AI`,
  `UI`, `DB`, `C`, `R`, `no`, `C++`, `C#`, `Node.js`, `.NET`). No stemming,
  synonyms or accent folding; scope/category filters, score ordering and the
  privacy policy are unchanged. Covered by `tests/read-query.test.ts`.
- **Identifier tokenization is symmetric in `memory_read`.** Query and memory
  go through the same word grammar: a camelCase identifier matches its compact
  form OR all of its case-boundary parts, so `JavaScript` matches both
  "JavaScript" and "javascript"/"java script" and `userStore` matches
  "user store" (one half alone never satisfies it; query casing cannot change
  the outcome). Same coverage in `tests/read-query.test.ts`.
- **Unsafe substring matching removed.** The matcher now respects token
  boundaries: `use` no longer matches `user`, `test` no longer matches
  `pytest`/`greatest`, `red` no longer matches `redesign`. Confirmed by the
  v1.5.1 evidence file `bench/evidence/v1.5.1-fp-taxonomy.json`.
- **Synonym groups restricted to substitutable terms.** Opinion/preference
  verbs were removed from the color group (they bridged "color" queries to
  unrelated "favorite X" facts); `design` and `project` families are split;
  the standalone Italian word `banca` no longer expands to database terms;
  the dead phrase member `"sistema operativo"` was dropped.
- **camelCase identifiers tokenize correctly**: the boundary splitter only
  splits at lowercase→uppercase transitions ("RAM", "GB" stay whole;
  "userStore"/"JavaScript" produce both parts and the whole form).
- **Runtime dependency declared (issues #2/#3).** `@opencode-ai/plugin` is
  imported at load time by the published `dist/index.js`, so it moved from
  `devDependencies` to `dependencies`: a clean install of the tarball now
  resolves it. New release gate `bun run verify:package` (wired into
  `prepublishOnly`) builds, packs, installs the tarball outside the checkout,
  imports it by package name, asserts the nine `memory_*` tools are
  registered and calls `dispose()` to release the timers.

### Changed

- **Candidate generation is separated from surfacing relevance.**
  `retrieve()` returns high-recall candidates; a named single-source
  relevance gate (`passesRelevanceGate`) decides what enters the injected
  block, shared by the plugin and the benchmark harness.
- **Every match carries provenance** (`keyword`, `kind`
  exact/inflection/category, `direct`, `via` query term):
  `bun run bench --explain-negatives [--heldout] [--fp-only]` emits the full
  machine-readable taxonomy of what surfaced and why.
- **Morphology is explicit**: plural s/es/ies, gerund -ing and participle -ed
  match in both directions; nothing else does.
- **Reranker extracted to `src/rerank.ts`** with an injectable client:
  abstention, invalid-answer fallback, timeout fallback, per-query caching,
  zero-tool containment propagation and local-only filtering are unit-tested
  with deterministic fakes (`tests/reranker.test.ts`). Behavior unchanged.
- **Benchmark**: added Recall@1, entry-level surface precision with pooled
  counts, false-abstention rate on positives, memory-level FP counts,
  negative-outcome breakdown (abstained / core-only / non-core surfaced),
  Wilson 95% confidence intervals, average memories surfaced; separate
  HELD-OUT evaluation set (`bench/scenarios-heldout.ts`, `--heldout`)
  written before the fixes and not iterated against.

### Measured (lexical pipeline, reranker disabled)

| metric | v1.5.1 | v1.6.0 |
| --- | --- | --- |
| Recall@5 (dev) | 100% | 100% |
| MRR (dev) | 95.2% | 95.2% |
| Surface precision macro (dev) | 65.8% | 63.2% |
| FPR negative queries (dev) | 39.5% (15/38) | 34.2% (13/38) |
| FPR held-out | 46.7% (7/15) | 26.7% (4/15) |
| False abstentions (dev) | 26.0% (20/77) | 31.2% (24/77) |

The four new false abstentions (kw-02, pa-10, co-05, ob-05) all relied on the
removed substring behavior: `use` matching inside the universal "user" token
(kw-02, co-05, ob-05) and `uni` matching inside "university" (pa-10).
All 13 remaining dev-set failures are exact-token or true-translation matches
whose intent differs — documented as the lexical ceiling; embeddings are NOT
yet justified by this evidence.

## [1.5.1] — 2026-08-26

Trust-boundaries hardening release. No new features; every change tightens an
existing guarantee.

### Fixed

- **Project isolation enforced end-to-end.** `memory_read` previously returned
  project-scoped entries of ALL projects (no directory filter); the `project`
  inspector view listed other projects' entries; `memory_clear(scope="project")`
  deleted every project's memories, not just the current project's;
  `memory_update` / `memory_forget` / feedback tools could mutate another
  project's entries by id or text match. All lookups now go through a single
  visibility policy (`readableEntries` / `readQuery` / `clearProjectEntries` in
  `core.ts`): global + current project only. Regression-tested with two
  distinct directories plus global entries.
- **DREAM cross-project contamination.** Consolidation dedup searched the whole
  store: a fact extracted in project A could refresh/rewrite project B's
  dreamed entry, be suppressed by B's explicit entry via similarity or topic
  clash, or update/supersede/flag entries it was never shown. All consolidation
  lookups are now restricted to the consolidating session's visible set.
- **`memory_write` rewrite targeting.** A write with an explicit scope could
  overwrite a semantically similar entry from a DIFFERENT scope/project;
  rewrite-dedup is now same-scope + same-project only (global and equivalent
  project facts coexist by design).
- **Relevance gate silently defeated.** The word "user" (and "utente") was not
  in the retrieval stopword list while nearly every stored fact contains it, so
  any query mentioning "user" matched every entry and the keyword relevance
  gate introduced in 1.5.0 never actually gated anything. Found by the new
  falsifiable benchmark (negative-query FP rate dropped from 76.3% to 39.5%
  after the fix, Recall unchanged at 100%).

### Changed

- **Surfacing no longer refreshes recency.** Automatic exposure used to bump
  `lastSeen`, letting frequently surfaced memories stay artificially fresh
  (a self-reinforcing retrieval loop, immortal under pruning). Exposure is now
  recorded separately (`lastSurfaced`, `surfacedCount`) and never affects the
  score; only explicit confirmation (`memory_useful`, writes,
  consolidation refreshes) resets decay. Negative feedback never touches
  recency.
- **Semantic reranker can abstain.** With `OPENCODE_MEMORY_RERANK=1` the
  reranker may answer `{"order":[]}` when no candidate answers the question;
  abstention surfaces nothing beyond the core slot instead of forcing a
  ranking. Unparseable output still falls back to the deterministic lexical
  order. Rerank orphan children are now garbage-collected like consolidation
  ones.
- **Falsifiable benchmark.** `bench/run.ts` rewritten around a pure harness:
  the old "false-surface rate" counted unsupported surfacing AFTER the keyword
  gate had already filtered those entries (0.0% by construction). The suite now
  has 38 negative scenarios across six categories that can genuinely fail
  (clean no-match, hard lexical negatives, semantic distractors, cross-language
  collisions, project-isolation negatives, core-only queries) and reports
  separately candidate quality (Recall@5, MRR), surface precision, false-
  positive / abstention rate and context overhead. Positive scenarios are
  unchanged.

### Security

- **DREAM child sessions run with zero tools.** The headless consolidation,
  semantic-dedup and rerank sessions previously disabled only the five memory
  tools by name — shell, filesystem, network fetch, MCP and subagent tools
  remained available to a session processing untrusted conversation text.
  They are now created with a single wildcard denial (`tools: {"*": false}`),
  verified against OpenCode server source v1.18.0–v1.18.20 to remove the
  entire toolset from the model-visible request (allow-none). Crash recovery,
  orphan GC and at-least-once semantics are unchanged. A contract test pins
  the deny-all shape so per-tool enumerations cannot creep back.
- **Honest `local-only` privacy contract.** The previous claim "never leave
  the machine" was not enforceable: `memory_read` returned local-only entries
  as tool output (which reaches the provider), and the DREAM dedup prompt
  included them among existing entries. Local-only entries are now excluded
  from EVERY model-visible path: SURFACE injection, DREAM entries and dedup
  prompts, rerank candidates, all tool responses (`memory_read`,
  `memory_why`, `memory_inspect`) and all mutating tools. The documented
  access path is direct human inspection of `OPENCODE_MEMORY_DIR`; remaining
  limitations (the write call itself, prior transcript exposure, summary
  generation by the provider) are documented in the README threat model.

## [1.5.0] — 2026-08-11

### Added

- Time-based decay is now applied exactly once, in `score()`, computed from
  `lastSeen`: previously `prune()` decayed `weight` in place and `score()`
  decayed again, so forgetting depended on how often pruning ran rather than
  on elapsed time. `weight` is now a static importance baseline (never
  mutated); `prune()` only applies the floor to the score.
- Provenance: dreamed memories record `sourceSessionID`, `sourceMessageIDs`,
  `extractedAt` and `confidence`; explicit ones record `createdBy`. New
  `memory_why` tool explains where a memory comes from and why it ranks
  where it does.
- Memory Inspector: `memory_inspect` with `stats`, `recent`, `conflicts`,
  `project` and `surfaced` views, including the "why was this surfaced"
  breakdown (base score, keyword match, core bonus, final rank).
- Contradiction lifecycle: the consolidation reports conflicts against
  `explicit` entries (`conflicts` in DREAM output); entries become
  CONFLICTED instead of being silently overwritten, and `memory_update` /
  `memory_write` resolves them. Replaced dreamed entries become SUPERSEDED
  tombstones (grace-period pruned).
- Memory tiers: `core` (always surfaced), `archival` (on relevance),
  `temporary` (`expiresAt`, auto-removed), `pinned` (never decays). Legacy
  stores migrate their tiers from categories.
- Hybrid retrieval: pure `retrieve()` pipeline (scope filter + expanded
  keyword relevance + time score) with an optional semantic reranking stage
  (`OPENCODE_MEMORY_RERANK=1`) that reranks the candidate window through a
  headless LLM call (per-query cache, timeout fallback to lexical order).
  Surfacing is relevance-gated: off-topic queries surface nothing but the
  core slot.
- Retrieval feedback: `memory_useful` / `memory_irrelevant` update
  `useCount` / `lastUsed` / `helpfulCount` / `irrelevantCount`; the score
  integrates a bounded utilization bonus. Surfaced memories refresh
  `lastSeen` (debounced) so active memories stay alive by exposure.
- Per-memory privacy: `sensitivity` (`normal` | `private` | `local-only`);
  `local-only` facts are never surfaced to providers nor included in
  consolidation prompts.
- Evaluation suite: `bun run bench` — 90 scenarios (paraphrase, IT/EN,
  synonyms, distractors, contradictions, duplicates, project isolation,
  obsolete facts, false positives, none) measuring Recall@5, Precision@5,
  MRR, false-surface rate and context overhead per failure mode.
- Store schema v2 with automatic v1 → v2 migration on read.

### Changed

- DREAM prompt: contradictions are reported (task 4) instead of silently
  ignored; new facts may carry an optional 0–1 `confidence`.
- `memory_write` accepts `tier`, `ttlHours`, `pinned` and `sensitivity`;
  rewriting a CONFLICTED entry resolves it.
- Surfaced CONFLICTED entries are flagged in the memory block so the agent
  can offer to fix them.

## [1.1.0] — 2026-08-06

### Added

- Cross-language semantic deduplication: second-pass LLM check inside the
  headless consolidation session plus code-level guards (`findSimilar`,
  `topicClash`).
- Source hierarchy: `explicit` (user-stated) memories always win over
  `dreamed` (inferred) ones; conflicting facts never enter the summary.
- Selective topic-aware SURFACE: topic keywords extracted from the last user
  message, expanded with bilingual synonyms (EN/IT), permanent core of
  operative categories always included.
- Orphan child-session garbage collection (age + inactivity, cross-process
  exempt via `inProgress` markers).
- Two-phase state commit (`inProgress` marker + `lastCompletedTs`): at-least-
  once consolidation semantics without duplicates, crash recovery included.
- Guard against consolidating a session while the assistant response is still
  streaming (prevents double consolidation).

### Changed

- Unified weight specification: 3 (explicit) / 1 (dreamed) on creation,
  +0.5 per confirmation, cap 4 for all sources.
- Single category list (`user`, `project`, `workflow`, `preferences`,
  `decisions`, `status`, `environment`, `other`); legacy `general` entries are
  migrated to `other` on read.
- Store reads are always fresh from disk (no stale in-memory cache).

### Fixed

- Silent consolidation skip caused by a non-existent `info.time.updated` field
  (real fields: `info.time.completed` / `info.time.created`).
- `waitForReply` reading the first turn's answer on a second LLM turn (now
  filters by timestamp).
- Double consolidation triggered by the sweep while the response was still
  streaming.

## [1.0.0] — 2026-08-05

### Added

- Initial release candidate: WRITE tools, headless DREAM consolidation,
  SURFACE memory injection, local JSON storage with file locking.
