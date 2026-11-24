# Deviation note: Claude Haiku development backend (G25)

- **What:** `agent/claude_backend.py` adds a `claude` backend that calls the Anthropic Messages API (model `claude-haiku-5-5`, via `QA_CLAUDE_MODEL`). You run it with `scripts/eval_claude.py`, which takes the same arguments as `harness.evaluate`.
- **Dev only:** we use it only for fast M0 vs M2 runs with A0, and for labelling errors. Its results go under group id **G25C**, never G25. They are not submitted and are not in our 2x2 table.
- **Official numbers** all come from `--backend hf` with the pinned `Qwen/Qwen3-4B-Instruct-2507` in `harness/config.yaml`.
- **Differences from the fixed controls:** it is a different model with a different tokenizer. The API has no seed, so runs do not repeat exactly. Haiku 5.5 rejects `temperature` and `top_p`, so it samples at its own defaults, not 0.2 / 0.9. Thinking is off and `max_tokens` stays at 384.
- **Spend cap:** the key has a hard $2 limit. The backend writes every request's real usage to `results/claude_spend.json`. Before each request it checks the spend so far plus the worst case for that request (prompt x 1.35 + the full 384 output tokens). If that would go over `QA_CLAUDE_BUDGET_USD` (default $1.80), it stops with an error and sends nothing. Prices are $0.10 / $0.50 per million input / output tokens (Haiku 5.5, prompts up to 100K tokens).
- **Estimates** (`--estimate`, no API call, upper bounds):
  - smoke, 1 seed: 71 calls, **$0.027** (M0) and $0.025 (M2)
  - dev, 1 seed: 241 calls, **$0.094** (M0) and $0.087 (M2)
  - dev, 3 seeds, M0: $0.28
- **Our plan:** M0 and M2 on smoke and dev with 1 seed comes to about $0.23. That is well under the cap.

**Actual runs (2026-11-24):** M0+A0 and M2+A0 on dev, seeds 13/42/2026, plus the memory-size ablation (4 and 24 facts, seed 13). That was 8 runs and 1,929 requests, for a real spend of **$0.64** (`results/claude_spend_*.json`, one file per parallel chain via `QA_CLAUDE_SPEND_FILE`).
