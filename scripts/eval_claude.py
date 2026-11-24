"""Run harness.evaluate with the Claude development backend (DEV ONLY, logged as a deviation).

This is a thin wrapper. It takes exactly the same arguments as `python -m harness.evaluate`,
plugs our ClaudeBackend (agent/claude_backend.py) in as `--backend claude`, and then calls
the unchanged harness. Official results still come from `--backend hf` (Qwen3-4B).

Safety rules built in:
  * The group id is forced to end in "C" (G25 -> G25C), so Claude results can never be
    mixed up with our official results files.
  * Only adapter A0 is allowed (Claude cannot load our LoRA adapters).
  * Every request goes through the spend cap in agent/claude_backend.py
    (QA_CLAUDE_BUDGET_USD, default $1.80; running total in results/claude_spend.json).
  * --estimate prints the expected cost WITHOUT calling the API (no key needed).

Usage (from the repository root):
    # 1. what will it cost?  (no API call, no key needed)
    python scripts/eval_claude.py --group G25 --memory M2 --adapter A0 --split smoke --seed 13 --estimate

    # 2. the real run (cmd.exe; in Git Bash use `export`, in PowerShell `$env:QA_ANTHROPIC_API_KEY = '...'`)
    set QA_ANTHROPIC_API_KEY=sk-ant-...
    python scripts/eval_claude.py --group G25 --memory M0 --adapter A0 --split smoke --seed 13
    python scripts/eval_claude.py --group G25 --memory M2 --adapter A0 --split smoke --seed 13

    # quick check on 2 conversations
    python scripts/eval_claude.py --group G25 --memory M0 --adapter A0 --split dev --limit 2
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))    # so "harness" and "agent" import when run as scripts/eval_claude.py

import agent                                    # noqa: E402
import harness.backends as hb                   # noqa: E402
import harness.evaluate as he                   # noqa: E402
from agent import claude_backend as cb          # noqa: E402
from harness.backends import MockBackend        # noqa: E402
from harness.common import load_config          # noqa: E402

_original_make_backend = hb.make_backend


def make_backend(name=None, adapter=None, cfg=None):
    """Same as the harness's make_backend, plus one extra name: "claude"."""
    if (name or "").lower() == "claude":
        return cb.ClaudeBackend(cfg)
    return _original_make_backend(name, adapter, cfg)


def install_backend() -> None:
    # agent/__init__.py did `from harness.backends import make_backend`, so it holds its own
    # reference to the old function. We have to replace BOTH names.
    hb.make_backend = make_backend
    agent.make_backend = make_backend


# --------------------------------------------------------------------------- --estimate
class CountingMock(MockBackend):
    """The mock model, but it also counts how many calls are made and how big each prompt is."""

    def __init__(self):
        self.calls, self.prompt_tokens = 0, 0

    def generate(self, messages, seed):
        self.calls += 1
        self.prompt_tokens += self.count_tokens("\n".join(m["content"] for m in messages))
        return super().generate(messages, seed)


def count_calls(memory: str, sessions: list[dict], cfg: dict) -> CountingMock:
    """Run the real pipeline (memory, retrieval, prompt building) with the counting mock."""
    mock = CountingMock()
    bot = agent.LegalAgent(agent.get_memory(memory), mock, cfg=cfg)
    for sess in sessions:
        bot.reset(sess["session_id"])
        for ti, turn in enumerate(sess["turns"], 1):
            bot.respond(sess["session_id"], ti, turn["user"])
    return mock


def estimate(args, cfg: dict) -> None:
    sessions = he.load_sessions(args.split, args.questions, cfg)
    if args.limit:
        sessions = sessions[: args.limit]
    memory = args.memory.upper()
    try:
        mock = count_calls(memory, sessions, cfg)
    except NotImplementedError as e:
        print(f"note: {memory} is not implemented yet ({e}); estimating with M0 instead "
              "(the prompt size cap is the same, so the cost is similar).")
        memory = "M0"
        mock = count_calls(memory, sessions, cfg)

    model = os.environ.get("QA_CLAUDE_MODEL", cb.DEFAULT_MODEL)
    runs = 3 if args.all_seeds else 1
    calls = mock.calls * runs
    avg_prompt = mock.prompt_tokens / max(1, mock.calls)
    in_tokens = int(mock.prompt_tokens * runs * cb.TOKEN_SAFETY)          # with tokenizer safety margin
    out_tokens = calls * cfg["decoding"]["max_new_tokens"]                 # upper bound: every answer maxed out
    pin, pout = cb.price_per_mtok(model, int(avg_prompt * cb.TOKEN_SAFETY))
    in_usd, out_usd = in_tokens * pin / 1e6, out_tokens * pout / 1e6
    spent, budget = cb.SPEND.usd, cb.budget_usd()

    print(f"Estimate for {model}: split={args.split} memory={memory} sessions={len(sessions)} seeds={runs}")
    print(f"  model calls          : {calls}  (avg prompt ~{avg_prompt:.0f} tokens by the 4-char rule)")
    print(f"  input  (x{cb.TOKEN_SAFETY} margin): {in_tokens:>9,} tokens x ${pin}/MTok = ${in_usd:.4f}")
    print(f"  output (upper bound) : {out_tokens:>9,} tokens x ${pout}/MTok = ${out_usd:.4f}")
    print(f"  TOTAL (upper bound)  : ${in_usd + out_usd:.4f}")
    print(f"  already spent ${spent:.4f} of the ${budget:.2f} budget -> "
          f"{'fits' if spent + in_usd + out_usd <= budget else 'DOES NOT FIT'}")


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Read only the options this wrapper cares about; everything else goes to the harness as is.
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--group")
    p.add_argument("--memory", default="M0")
    p.add_argument("--adapter", default="A0")
    p.add_argument("--split", default="dev")
    p.add_argument("--questions", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--all-seeds", action="store_true")
    p.add_argument("--backend", default=None)
    mine, _ = p.parse_known_args(argv)
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        print("All other options are the same as: python -m harness.evaluate --help")
        return 0

    if mine.adapter.upper() != "A0":
        print("ERROR: the Claude backend is for A0 only (it cannot load a LoRA adapter).", file=sys.stderr)
        return 2
    cfg = load_config()
    if mine.estimate:
        estimate(mine, cfg)
        return 0

    # Force a separate group id ending in "C" so results never mix with official ones.
    if not mine.group:
        print("ERROR: --group is required, e.g. --group G25", file=sys.stderr)
        return 2
    if not mine.group.endswith("C"):
        new_group = mine.group + "C"
        i = argv.index("--group") if "--group" in argv else None
        if i is not None:
            argv[i + 1] = new_group
        else:                                   # written as --group=G25
            argv = [f"--group={new_group}" if a.startswith("--group=") else a for a in argv]
        mine.group = new_group
    print(f"[eval_claude] results will be written under group id {mine.group} (development only)")

    if mine.backend is None:                    # default backend for this script is claude
        argv += ["--backend", "claude"]
        mine.backend = "claude"
    if mine.backend.lower() == "claude" and not cb.api_key():
        # Fail before the harness creates any result/trace files.
        print("ERROR: no Anthropic API key. Set QA_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY), "
              "or use --estimate to see the cost without a key.", file=sys.stderr)
        return 2

    install_backend()
    try:
        he.main(argv)
    except RuntimeError as e:                   # spend cap, API error, missing key: one clear line
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"[eval_claude] Claude spend so far: ${cb.SPEND.usd:.4f} of ${cb.budget_usd():.2f} "
          f"({cb.SPEND.path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
