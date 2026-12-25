# SlowWave (`opencode-slowwave`) Memory Benchmark Leaderboard

> Note: `opencode_memory_v3` is the v3 architecture now branded as **SlowWave (`opencode-slowwave`)**; `baseline_v212` is the upstream `opencode-memory` v2.1.2 baseline.

Generated 2026-12-21T15:48:46.785Z from /workspace/bench/results.

Composite scores are 0..1 (higher is better). Recall: relevant x (1 - noise) on positive slices, abstention credit on negative/subagent-noise. Write: 0.45 lesson + 0.35 precision + 0.20 (1 - pollution). Dream D1: 0.40 anchors + 0.30 pollution + 0.15 summary + 0.15 (1 - over-pruning); D2: 0.40 lesson + 0.30 merge + 0.20 isolation + 0.10 (1 - noise).

## 1. Overall leaderboard

| system | recall | write | dream | mean | n_recall | n_write | judged r/w/d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| opencode_memory_v3 | 0.304 | 0.820 | 0.918 | 0.681 | 50 | 15 | 50/15/2 |
| baseline_v212 | 0.033 | 0.778 | 0.635 | 0.482 | 50 | 15 | 50/15/2 |
| mimo_code | 0.086 | 0.642 | 0.305 | 0.345 | 50 | 15 | 50/15/2 |
| hermes_agent | 0.020 | 0.461 | 0.513 | 0.331 | 50 | 15 | 50/15/2 |
| mem0 | 0.057 | 0.306 | 0.548 | 0.303 | 50 | 15 | 50/15/2 |
| oh_my_pi | 0.021 | 0.582 | 0.280 | 0.294 | 50 | 15 | 50/15/2 |
| codex | 0.043 | 0.350 | 0.402 | 0.265 | 50 | 15 | 50/15/2 |

## 2. Recall by slice

| system | project | global | negative | subagent_noise | abstain rate (neg) | mean injected chars | mean latency ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_v212 | 0.063 | 0.022 | 0.000 | 0.000 | 0.0% | 2222 | 36 |
| codex | 0.090 | 0.013 | 0.000 | 0.000 | 0.0% | 9916 | 2 |
| hermes_agent | 0.036 | 0.019 | 0.000 | 0.000 | 0.0% | 3312 | 2 |
| mem0 | 0.122 | 0.013 | 0.000 | 0.000 | 0.0% | 7215 | 2 |
| mimo_code | 0.014 | 0.000 | 0.400 | 0.000 | 50.0% | 964 | 5 |
| oh_my_pi | 0.042 | 0.009 | 0.000 | 0.000 | 0.0% | 20773 | 0 |
| opencode_memory_v3 | 0.240 | 0.158 | 0.500 | 0.500 | 100.0% | 366 | 305 |

Slice scores use the same composite as above; the abstain column is the share of negative/subagent-noise queries whose injected block was empty.

## 3. Write by stratum and deterministic signals

| system | complete | mid | large | xl | ops | pollution ops | dup-of-store | llm calls/track |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_v212 | 0.849 | 0.790 | 0.654 | 0.788 | 58 | 15.5% | 0 | 1.93 |
| codex | 0.518 | 0.287 | 0.200 | 0.428 | 4 | 0.0% | 0 | 1.00 |
| hermes_agent | 0.424 | 0.257 | 0.748 | 0.715 | 17 | 5.9% | 7 | 1.53 |
| mem0 | 0.212 | 0.336 | 0.418 | 0.235 | 19 | 0.0% | 0 | 5.93 |
| mimo_code | 0.726 | 0.453 | 0.816 | 0.783 | 35 | 0.0% | 0 | 1.00 |
| oh_my_pi | 0.679 | 0.450 | 0.703 | 0.608 | 26 | 3.8% | 0 | 1.60 |
| opencode_memory_v3 | 0.819 | 0.833 | 0.816 | 0.792 | 66 | 0.0% | 0 | 1.00 |

ops = ADD/UPDATE/DELETE operations emitted across tracks; pollution ops = share matching status/progress/verification phrasing; dup-of-store = operations whose token overlap with an existing entry is at least 0.8.

## 4. Dream

| system | D1 score | anchors kept | pollution out | over-pruned | D2 score | merged | project leaks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_v212 | 0.531 | 83.3% | 37.0% | 12 | 0.740 | 26 | 3 |
| codex | 0.300 | 0.0% | 100.0% | 149 | 0.505 | 20 | 0 |
| hermes_agent | 0.271 | 8.3% | 92.6% | 144 | 0.755 | 4 | 0 |
| mem0 | 0.568 | 100.0% | 0.0% | 0 | 0.528 | 0 | 0 |
| mimo_code | 0.490 | 0.0% | 100.0% | 12 | 0.120 | 0 | 0 |
| oh_my_pi | 0.300 | 0.0% | 100.0% | 149 | 0.260 | 3 | 0 |
| opencode_memory_v3 | 0.982 | 100.0% | 100.0% | 0 | 0.854 | 6 | 0 |

anchors kept / pollution out are measured deterministically from the golden-anchor and known-pollution ids in datasets/dream_inputs.json, independent of the judge.

Note: for a system with no dream pass (hermes caps and mem0 merges), removed ids mean "outside the kept set" - hermes only evicts from the injected 2200+1375 snapshot and never deletes, which the over-pruned column reflects.

## 5. Pairwise win / tie / loss matrix

### recall

| A \ B | baseline_v212 | codex | hermes_agent | mem0 | mimo_code | oh_my_pi | opencode_memory_v3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_v212 | — | 11/20/19 | 14/22/14 | 8/21/21 | 23/15/12 | 15/21/14 | 5/6/39 |
| codex | 19/20/11 | — | 18/20/12 | 14/19/17 | 25/12/13 | 21/20/9 | 8/3/39 |
| hermes_agent | 14/22/14 | 12/20/18 | — | 11/20/19 | 22/15/13 | 14/21/15 | 8/3/39 |
| mem0 | 21/21/8 | 17/19/14 | 19/20/11 | — | 26/13/11 | 23/21/6 | 7/5/38 |
| mimo_code | 12/15/23 | 13/12/25 | 13/15/22 | 11/13/26 | — | 12/12/26 | 1/14/35 |
| oh_my_pi | 14/21/15 | 9/20/21 | 15/21/14 | 6/21/23 | 26/12/12 | — | 6/4/40 |
| opencode_memory_v3 | 39/6/5 | 39/3/8 | 39/3/8 | 38/5/7 | 35/14/1 | 40/4/6 | — |

### write

| A \ B | baseline_v212 | codex | hermes_agent | mem0 | mimo_code | oh_my_pi | opencode_memory_v3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_v212 | — | 14/0/1 | 12/0/3 | 14/0/1 | 6/0/9 | 13/0/2 | 7/0/8 |
| codex | 1/0/14 | — | 3/4/8 | 8/1/6 | 1/3/11 | 4/0/11 | 0/0/15 |
| hermes_agent | 3/0/12 | 8/4/3 | — | 10/1/4 | 4/3/8 | 6/1/8 | 2/0/13 |
| mem0 | 1/0/14 | 6/1/8 | 4/1/10 | — | 2/2/11 | 4/0/11 | 0/0/15 |
| mimo_code | 9/0/6 | 11/3/1 | 8/3/4 | 11/2/2 | — | 11/0/4 | 6/1/8 |
| oh_my_pi | 2/0/13 | 11/0/4 | 8/1/6 | 11/0/4 | 4/0/11 | — | 1/0/14 |
| opencode_memory_v3 | 8/0/7 | 15/0/0 | 13/0/2 | 15/0/0 | 8/1/6 | 14/0/1 | — |

### dream

| A \ B | baseline_v212 | codex | hermes_agent | mem0 | mimo_code | oh_my_pi | opencode_memory_v3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_v212 | — | 2/0/0 | 1/0/1 | 1/0/1 | 2/0/0 | 2/0/0 | 0/0/2 |
| codex | 0/0/2 | — | 1/0/1 | 0/0/2 | 1/0/1 | 1/1/0 | 0/0/2 |
| hermes_agent | 1/0/1 | 1/0/1 | — | 1/0/1 | 1/0/1 | 1/0/1 | 0/0/2 |
| mem0 | 1/0/1 | 2/0/0 | 1/0/1 | — | 2/0/0 | 2/0/0 | 0/0/2 |
| mimo_code | 0/0/2 | 1/0/1 | 1/0/1 | 0/0/2 | — | 1/0/1 | 0/0/2 |
| oh_my_pi | 0/0/2 | 0/1/1 | 1/0/1 | 0/0/2 | 1/0/1 | — | 0/0/2 |
| opencode_memory_v3 | 2/0/0 | 2/0/0 | 2/0/0 | 2/0/0 | 2/0/0 | 2/0/0 | — |

Cells are wins/ties/losses for the row system against the column system, over the items both ran.

## 6. Candidate verdict: does opencode_memory_v3 beat or tie EVERY competitor?

| track | verdict | detail |
| --- | --- | --- |
| recall | **PASS** | BEATS OR TIES all compared competitors |
| write | **PASS** | BEATS OR TIES all compared competitors |
| dream | **PASS** | BEATS OR TIES all compared competitors |
| ALL THREE | **PASS** | candidate dominates on recall, write and dream |

## 7. Caveats and recorded fidelity deviations

- **No ground truth in the corpus.** All quality numbers come from the independent judge model; only the dream anchor/pollution counts are deterministic.
- **Who renders the injected block**: opencode-memory and hermes render their own block; mem0 returns a list, so its bullet rendering is the harness's. Context-overhead comparisons are therefore not apples-to-apples.
- **Decay**: only opencode-memory decays (exp(-days/45)); a fixture with stale lastSeen silently drops entries for it and no one else.
- **Injection budget**: 2400 chars (opencode-memory) / 2200+1375 (hermes) / top-20 list (mem0).
- **Judge independence**: the judge model (deepseek-v4.1-flash) differs from the worker model (deepseek-v4.1-flash-1017); every judged item is cached on disk, so a re-run cannot silently re-score.

### Per-system deviations recorded by the adapters

- **hermes_agent**
  - G1 memory_tool_store.py absent: MemoryStore (delimiter, char budget, batch atomicity) reimplemented
  - G2 persistence/conversation/search.py absent: FTS5 DDL + tokenizer ours (unicode61 over cjk-bigram+latin-word text)
  - G3 review-fork trigger/prompt + MemoryProvider.system_prompt_block absent: envelope ours, write policy = MEMORY_SCHEMA description
  - lineage root = session_id (fixture has no compression lineage)
  - session source derived from title keywords (fixture has no source column)
  - title-match leg omitted (needs persistence title index)
- **mem0**
  - S1 vector store absent: in-memory cosine store + BM25 built in the adapter
  - S2 scoring/lemmatization/entity_extraction absent: published weights + reimplemented tokenizer/entities
  - injection format: mem0 returns MemoryItem[]; the bullet list is rendered by the harness
  - no project/directory scoping: mem0 scopes by user_id/agent_id/run_id only

### Provenance

| system | worker model | judge model | last update |
| --- | --- | --- | --- |
| baseline_v212 | deepseek-v4.1-flash-1017 | deepseek-v4.1-flash | 2026-12-21T13:34:26.391Z |
| codex | deepseek-v4.1-flash-1017 | deepseek-v4.1-flash | 2026-12-21T13:37:26.178Z |
| hermes_agent | deepseek-v4.1-flash-1017 | deepseek-v4.1-flash | 2026-12-21T13:39:53.430Z |
| mem0 | deepseek-v4.1-flash-1017 | deepseek-v4.1-flash | 2026-12-21T13:41:47.365Z |
| mimo_code | deepseek-v4.1-flash-1017 | deepseek-v4.1-flash | 2026-12-21T13:38:20.393Z |
| oh_my_pi | deepseek-v4.1-flash-1017 | deepseek-v4.1-flash | 2026-12-21T13:36:06.681Z |
| opencode_memory_v3 | deepseek-v4.1-flash-1017 | deepseek-v4.1-flash | 2026-12-21T15:29:46.011Z |
