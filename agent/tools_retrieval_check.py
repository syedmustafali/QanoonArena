"""Offline check (no model needed): did the right document reach the prompt?

For every gold turn with citations, report whether all gold ids were in allowed_ids
(retrieved + memory) for each run. Works on mock runs too, because retrieval and memory
do not depend on the model.

    python -m agent.tools_retrieval_check --group G25 --split dev --seed 13
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from harness.common import ROOT, load_config, read_jsonl
from harness.evaluate import SPLIT_FILES


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)
    cfg = load_config()
    gold = {}
    for s in read_jsonl(ROOT / cfg["paths"]["data_dir"] / SPLIT_FILES[a.split]):
        for i, t in enumerate(s["turns"], 1):
            if t.get("gold") and t["gold"].get("citations"):
                gold[(s["session_id"], i)] = (s["type"], t["gold"])
    res = ROOT / cfg["paths"]["results_dir"]
    for fp in sorted(res.glob(f"{a.group}_*_{a.split}_s{a.seed}.pred.jsonl")):
        hit = collections.defaultdict(lambda: [0, 0])
        mem = [0, 0]
        toks = []
        for pr in read_jsonl(fp):
            k = (pr["session_id"], pr["turn"])
            if k not in gold:
                continue
            typ, g = gold[k]
            ok = all(c in pr["allowed_ids"] for c in g["citations"])
            hit[typ][0] += ok
            hit[typ][1] += 1
            if g.get("memory_dependent"):
                mem[0] += ok
                mem[1] += 1
            toks.append(pr["tokens_in"])
        by_type = ", ".join(f"{t} {x}/{n}" for t, (x, n) in sorted(hit.items()))
        print(f"{fp.name.split('_')[1]:8s} gold-doc in prompt: {by_type} | memory turns {mem[0]}/{mem[1]}"
              f" | avg prompt tokens {sum(toks) // max(1, len(toks))}")


if __name__ == "__main__":
    main()
