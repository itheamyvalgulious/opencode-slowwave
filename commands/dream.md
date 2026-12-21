---
description: Consolidate long-term memory (garden the store, merge duplicates, regenerate SUMMARY.md)
---

The user wants to consolidate their long-term memory. Run the `memory_dream` tool now.

What the pass does (all five phases run inside the tool):

1. Deterministic audit: every entry is canonicalised; status journals, commit-hash notes and project details stored as global are archived (never deleted — they move to the archive and stay restorable).
2. Gardening: a batched, id-preserving LLM pass may KEEP / ARCHIVE / RESCOPE / COMPRESS each entry. Timeless rules (preferences, environment facts, workflow rules, verified root causes) are never dropped on prose alone.
3. Cluster merge: semantically overlapping entries inside the same project are merged into one crisp canonical statement.
4. Tier calibration + SUMMARY.md regeneration (global rules, environment index, per-project map, honest gardening stats).
5. Integrity check: no duplicate text, no orphan ids, no empty summary, strict project isolation.

Rules for the agent:

- Do not call `memory_clear` or `memory_forget` as part of a dream.
- Report the tool's stats (kept / archived / merged) and the new summary to the user.
- If the user only asks what a dream would change, call `memory_dream` with `dry_run: true`.

Answer in the user's language.
