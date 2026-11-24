# DEVIATIONS.md — Group G25

`harness/` is unchanged and so is `harness/config.yaml`. All official results (group id `G25`)
use `--backend hf` with the pinned `Qwen/Qwen3-4B-Instruct-2507`, the fixed retriever, the
fixed budgets and the three fixed seeds.

| Date | What we changed | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-11-24 | Added a **development-only** Claude backend (`agent/claude_backend.py`, `scripts/eval_claude.py`, model `claude-haiku-5-5`). It sends no `temperature`/`top_p` (the model rejects them) and has no seed. Details: `DEVIATIONS_claude_note.md`. | Our laptops have no GPU. The course API key let us iterate cheaply on the memory and label errors before the Colab runs. | Only runs under group id **G25C**. None of them are in our 2x2 table, results submission or leaderboard entry. |
| 2026-11-24 | DPO runs for **1 epoch** (config `epochs: 2` is applied to SFT). | Same as the instructor's starter notebook; DPO on top of SFT converges quickly and 2 epochs do not fit a free Colab session. | M0+A2, M2+A2 |
| 2026-11-24 | Memory-size experiment uses the env var `QA_M2_MAX_FACTS` (4 / 12 default / 24) inside our own memory code, with group ids `G25X4` and `G25X24`. `memory_budget_tokens` stays 768. | The assignment asks for one change inside our memory. This changes nothing that the config fixes. | Ablation table only |
