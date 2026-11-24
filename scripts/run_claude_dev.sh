#!/usr/bin/env bash
# Development runs with Claude Haiku (group G25C): M0 then M2 for one seed.
#   bash scripts/run_claude_dev.sh 13
# M0 runs first so the M2 run can compute its efficiency against the M0 tokens of the same seed.
set -euo pipefail
SEED=${1:?seed}
export QA_CLAUDE_SPEND_FILE="results/claude_spend_s${SEED}.json"   # one spend file per parallel chain
export QA_CLAUDE_BUDGET_USD=${QA_CLAUDE_BUDGET_USD:-0.50}
python scripts/eval_claude.py --group G25 --memory M0 --adapter A0 --split dev --seed "$SEED" --quiet
python scripts/eval_claude.py --group G25 --memory M2 --adapter A0 --split dev --seed "$SEED" --quiet
echo "done seed $SEED"
