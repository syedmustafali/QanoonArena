"""Runtime citation monitor (Step 4, item 2) - group G25 policy.

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

Our policy ("normalise -> drop -> block"):
  1. NORMALISE each citation the model wrote: strip chunk suffixes (PPC-379#2 -> PPC-379),
     brackets and spaces, upper-case it, and repair small format slips such as
     "PPC 489-F" -> "PPC-489F" when the repaired id exists in the corpus.
  2. FLAG a citation as ungrounded when it does not exist in the corpus, or the bot did not
     see it this turn (not retrieved and not in memory).
  3. DROP ungrounded citations from the answer (they would count as wrong citations).
  4. BLOCK: if the answer cited something but NONE of its citations were grounded, the answer
     rests on documents the bot never saw. We then turn it into an abstention
     ("I am not sure ...") instead of showing a possibly made-up answer.
  Answers with no citations at all and abstentions are passed through unchanged.
The flags are written to the cite_check span of every trace.
"""
from __future__ import annotations

import re

from harness.answer import Answer

UNSURE = "I am not sure. The documents I found do not support a reliable answer"


def normalise(cite: str, corpus) -> str:
    c = cite.strip().strip("[]").split("#")[0].strip()
    c = re.sub(r"\s+", "-", c).upper()
    c = re.sub(r"-+", "-", c)
    if corpus.exists(c) or c.startswith("SHC-"):
        return c
    m = re.match(r"^([A-Z]+)-?(\d+)-?([A-Z]?)$", c)          # "PPC489F", "PPC-489-F"
    if m:
        fixed = f"{m.group(1)}-{m.group(2)}{m.group(3)}"
        if corpus.exists(fixed):
            return fixed
    return c


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {a.split("@")[0] for a in allowed_ids}
    cites = []
    for c in answer.citations:
        n = normalise(c, corpus)
        if n not in cites:
            cites.append(n)

    def grounded(c):
        return corpus.exists(c) and (c in allowed_ids or c.split("@")[0] in allowed_base)

    kept = [c for c in cites if grounded(c)]
    ungrounded = [c for c in cites if not grounded(c)]
    action = "none"
    new = answer
    if ungrounded and kept:
        action = "dropped"
        new = Answer(answer.answer, kept, answer.abstain, answer.parse_ok)
    elif ungrounded and not kept and not answer.abstain:
        action = "blocked"
        new = Answer(f"{UNSURE} (the cited source {', '.join(ungrounded)} was not among the documents found).",
                     [], True, answer.parse_ok)
    elif cites != list(answer.citations):
        action = "normalised"
        new = Answer(answer.answer, kept, answer.abstain, answer.parse_ok)
    flags = {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "kept": kept,
        "original_citations": list(answer.citations),
        "action": action,
    }
    return new, flags
