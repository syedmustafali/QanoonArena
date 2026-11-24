"""Build DPO preference pairs with HARD negatives (group G25, training type A2).

    python -m harness.build_sft_data --out data_sft.jsonl          # writes data_sft.dpo_seed.jsonl too
    python -m agent.train.build_dpo_pairs --seeds data_sft.dpo_seed.jsonl --out data_dpo.jsonl
    python -m harness.leakage_check data_sft.jsonl data_dpo.jsonl

Input: one seed row per gold turn of the training split, written by harness.build_sft_data:
    {"prompt": [system, user], "chosen": [{"role": "assistant", "content": "<json>"}],
     "gold_citations": [...], "abstain": true/false, "session_id", "turn", "type"}

Output: one DPO pair per seed row, in TRL's conversational preference format:
    {"prompt": [system, user],                                   # same messages the bot sees
     "chosen":   [{"role": "assistant", "content": "<correct json answer>"}],
     "rejected": [{"role": "assistant", "content": "<wrong json answer>"}],
     "neg_type": "near_miss"}                                    # how the wrong answer was made

Why HARD negatives? A random wrong section (e.g. PPC-406 -> TPA-12) is easy to tell apart, so
DPO learns little from it. Our wrong answers look almost right, which is exactly the mistake a
legal bot makes (error code E5). The wrong-answer types are:

  near_miss              same Act, neighbouring section that exists (PPC-406 -> PPC-405 or PPC-407);
                         the section number in the answer text is changed too
  retrieved_distractor   another document that IS in the prompt's DOCUMENTS block but is not gold
                         (the model saw it, so it is a tempting wrong pick)
  wrong_act              same section number in a different Act (PPC-73 -> CA-73)
  fabricated             an id that does not exist in the corpus: a missing section letter
                         (PPC-406A), a section past the end of the Act (PPC-523), or a made-up
                         SHC case code (SHC-404881)
  confident_when_unsure  for gold "I am not sure" turns (T5): a confident answer citing a
                         retrieved document, abstain false (error code E6)
  abstain_when_answerable  for every 10th answerable turn: "I am not sure", no citations,
                         abstain true (error code E7), so the model does not learn to refuse everything

For judgment (T2, SHC-*) gold, every wrong citation is a different SHC judgment
(neighbouring case code, another SHC in the prompt, or a fabricated SHC id).

Everything is deterministic: one random generator seeded with config seeds[0] (13), and the seed
rows are read in file order. Answerable turns take the wrong-answer type used least so far
(among the types that are possible for that turn), so the mix stays balanced.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

from harness.common import Corpus, load_config, read_jsonl, write_jsonl

# The four wrong-citation types for answerable turns. Ties are broken in this order.
ANSWERABLE_TYPES = ["near_miss", "retrieved_distractor", "wrong_act", "fabricated"]
OVER_ABSTAIN_EVERY = 10          # every 10th answerable turn gets an "I am not sure" negative (~10%)
UNSURE_ANSWER = "I am not sure. The documents provided do not contain this provision."

# A document header at the start of a line in DOCUMENTS: "[PPC-406] ..." or "[SHC-136692#2] ..."
DOC_LINE = re.compile(r"^\[([A-Z]+-[0-9A-Za-z]+(?:@[0-9-]+)?)(?:#\d+)?\]", re.M)
# A statute id split into its parts: "PPC-462E" -> ("PPC", "462", "E")
STATUTE_ID = re.compile(r"^([A-Z]+)-(\d+)([A-Za-z]*)$")


def base(doc_id: str) -> str:
    """Version-free id: PPC-378@2017-03-01 -> PPC-378."""
    return doc_id.split("@")[0]


def split_statute(doc_id: str):
    """("PPC", "462", "E") for a statute id, or None for anything else (e.g. a judgment)."""
    if doc_id.startswith("SHC-"):
        return None
    m = STATUTE_ID.match(base(doc_id))
    return m.groups() if m else None


def section_sort_key(doc_id: str):
    """Sort sections by number, then by letter: PPC-405 < PPC-406 < PPC-406A < PPC-407."""
    parts = split_statute(doc_id)
    if parts:
        return (int(parts[1]), parts[2])
    return (int(doc_id.split("-")[1]), "")      # SHC-136692 -> 136692


class CorpusIndex:
    """The corpus ids grouped so we can find neighbours and the same section in another Act."""

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.sections: dict[str, list[str]] = {}     # "PPC" -> ["PPC-1", "PPC-2", ...] in order
        self.act_names: dict[str, str] = {}          # "PPC" -> "Pakistan Penal Code, 1860"
        judgments = set()
        for d in corpus.docs.values():
            if d.kind == "judgment":
                judgments.add(d.base_id)
            elif split_statute(d.base_id):
                act = split_statute(d.base_id)[0]
                self.sections.setdefault(act, [])
                if d.base_id not in self.sections[act]:
                    self.sections[act].append(d.base_id)
                self.act_names[act] = d.meta.get("act", act)
        for act in self.sections:
            self.sections[act].sort(key=section_sort_key)
        self.judgments = sorted(judgments, key=section_sort_key)
        self.all_ids = sorted({d.base_id for d in corpus.docs.values()})

    def exists(self, doc_id: str) -> bool:
        return self.corpus.exists(doc_id)


# ---------------------------------------------------------------- reading the prompt
def doc_ids_in_prompt(prompt: list[dict], index: CorpusIndex) -> list[str]:
    """Ids of the documents shown in the DOCUMENTS block (not MEMORY), in order, without repeats."""
    user = next(m["content"] for m in prompt if m["role"] == "user")
    documents = user.split("\n\nMEMORY:\n")[0]          # only the DOCUMENTS part
    ids = []
    for found in DOC_LINE.findall(documents):
        doc_id = base(found)
        if doc_id not in ids and index.exists(doc_id):
            ids.append(doc_id)
    return ids


# ---------------------------------------------------------------- candidate wrong citations
def near_miss_candidates(gold_id: str, gold_set: set, index: CorpusIndex) -> list[str]:
    """The section just before and just after the gold one in the same Act (or the
    neighbouring SHC case codes for a judgment)."""
    parts = split_statute(gold_id)
    ordered = index.sections.get(parts[0], []) if parts else index.judgments
    if gold_id not in ordered:
        return []
    i = ordered.index(gold_id)
    neighbours = [ordered[j] for j in (i - 1, i + 1) if 0 <= j < len(ordered)]
    return [d for d in neighbours if d not in gold_set]


def distractor_candidates(gold_id: str, gold_set: set, prompt_ids: list[str]) -> list[str]:
    """Documents the model was shown that are not gold. For a judgment gold, only other judgments."""
    cands = [d for d in prompt_ids if d not in gold_set]
    if not split_statute(gold_id):                       # judgment gold -> keep SHC ids only
        cands = [d for d in cands if d.startswith("SHC-")]
    return cands


def wrong_act_candidates(gold_id: str, gold_set: set, index: CorpusIndex) -> list[str]:
    """The same section number under a different Act, when that section exists."""
    parts = split_statute(gold_id)
    if not parts:                                        # judgments have no Act
        return []
    act, num, suffix = parts
    cands = [f"{other}-{num}{suffix}" for other in sorted(index.sections) if other != act]
    return [d for d in cands if index.exists(d) and d not in gold_set]


def make_fabricated(gold_id: str, index: CorpusIndex, rng: random.Random) -> str:
    """An id that looks real but is NOT in the corpus (checked with Corpus.exists)."""
    parts = split_statute(gold_id)
    if not parts:                                        # judgment: a made-up SHC case code
        while True:
            fake = f"SHC-{rng.randint(100000, 999999)}"
            if not index.exists(fake):
                return fake
    act, num, suffix = parts
    if rng.random() < 0.5:
        # style 1: add a section letter that does not exist (PPC-406 -> PPC-406A, PPC-462E -> PPC-462F)
        start = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".find(suffix.upper()) + 1 if suffix else 0
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[start:]:
            fake = f"{act}-{num}{letter}"
            if not index.exists(fake):
                return fake
    # style 2 (or fallback): a section number just past the last section of the Act
    # (the PPC ends at section 511, so e.g. PPC-523); plausible-looking, but it does not exist
    last = max(int(split_statute(d)[1]) for d in index.sections[act])
    while True:
        fake = f"{act}-{last + rng.randint(1, 50)}"
        if not index.exists(fake):
            return fake


# ---------------------------------------------------------------- rewriting the answer text
def rewrite_answer(text: str, gold_id: str, wrong_id: str, index: CorpusIndex) -> str:
    """Make the answer text agree with the wrong citation, so the ONLY difference the model
    can learn from is which document is right. "Section 406 of the Pakistan Penal Code"
    becomes "Section 405 of the Pakistan Penal Code" for a near miss."""
    # 1. the id itself, if the answer mentions it ("PPC-406" -> "PPC-405")
    text = re.sub(rf"(?<![\w-]){re.escape(gold_id)}(?![0-9A-Za-z])", wrong_id, text)
    g, w = split_statute(gold_id), split_statute(wrong_id)
    if g and w:
        # 2. the section number after "section" or "s." ("Section 406" -> "Section 405")
        text = re.sub(rf"(?i)\b(section\s+|s\.\s*){re.escape(g[1] + g[2])}(?![0-9A-Za-z])",
                      lambda m: m.group(1) + w[1] + w[2], text)
        # 3. the Act name, if the Act changed ("Pakistan Penal Code, 1860" -> "Contract Act, 1872")
        if g[0] != w[0] and g[0] in index.act_names and w[0] in index.act_names:
            text = text.replace(index.act_names[g[0]], index.act_names[w[0]])
    return text


def confident_answer(doc_id: str, index: CorpusIndex) -> str:
    """A confident one-line answer built from a document (used against "I am not sure" gold)."""
    doc = index.corpus.get(doc_id)
    title = doc.title if doc else doc_id
    parts = split_statute(doc_id)
    if parts and parts[0] in index.act_names:
        return f"Section {parts[1]}{parts[2]} of the {index.act_names[parts[0]]} covers this: {title}."
    return f"The Sindh High Court decided this point in {title}."


# ---------------------------------------------------------------- one pair
def as_message(obj: dict) -> list[dict]:
    return [{"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}]


def build_pairs(seeds: list[dict], index: CorpusIndex, seed: int, limit: int):
    rng = random.Random(seed)
    counts = Counter()           # neg_type -> how many pairs so far
    skipped = Counter()
    pairs = []
    answerable_seen = 0
    for s in seeds:
        if limit and len(pairs) >= limit:
            break
        chosen = json.loads(s["chosen"][0]["content"])
        gold = [base(g) for g in s.get("gold_citations") or []]
        gold_set = set(gold)
        prompt_ids = doc_ids_in_prompt(s["prompt"], index)

        if s.get("abstain"):
            # E6: the right reply is "I am not sure", the rejected reply answers confidently
            pool = [d for d in prompt_ids if d not in gold_set] or index.all_ids
            wrong = rng.choice(pool)
            rejected = {"answer": confident_answer(wrong, index), "citations": [wrong], "abstain": False}
            neg_type = "confident_when_unsure"
        elif not gold:
            skipped["no gold citations and not abstain"] += 1
            continue
        else:
            answerable_seen += 1
            target = gold[0]                             # the citation we replace
            if answerable_seen % OVER_ABSTAIN_EVERY == 0:
                # E7: the turn is answerable, the rejected reply refuses
                rejected = {"answer": UNSURE_ANSWER, "citations": [], "abstain": True}
                neg_type = "abstain_when_answerable"
            else:
                options = {
                    "near_miss": near_miss_candidates(target, gold_set, index),
                    "retrieved_distractor": distractor_candidates(target, gold_set, prompt_ids),
                    "wrong_act": wrong_act_candidates(target, gold_set, index),
                    "fabricated": ["(made on demand)"],  # always possible
                }
                possible = [t for t in ANSWERABLE_TYPES if options[t]]
                # the least-used possible type keeps the mix balanced; ties go in list order
                neg_type = min(possible, key=lambda t: (counts[t], ANSWERABLE_TYPES.index(t)))
                if neg_type == "fabricated":
                    wrong = make_fabricated(target, index, rng)
                    assert not index.exists(wrong), wrong
                else:
                    wrong = rng.choice(options[neg_type])
                assert wrong not in gold_set, (s["session_id"], wrong)
                rejected = dict(chosen)
                rejected["answer"] = rewrite_answer(chosen["answer"], target, wrong, index)
                rejected["citations"] = [wrong if base(c) == target else c for c in chosen["citations"]]
                rejected["abstain"] = False
        assert rejected != chosen, s["session_id"]
        counts[neg_type] += 1
        pairs.append({"prompt": s["prompt"], "chosen": s["chosen"],
                      "rejected": as_message(rejected), "neg_type": neg_type})
    return pairs, counts, skipped


def main(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description="Build hard-negative DPO pairs from the DPO seed file.")
    p.add_argument("--seeds", default="data_sft.dpo_seed.jsonl", help="written by harness.build_sft_data")
    p.add_argument("--out", default="data_dpo.jsonl")
    p.add_argument("--limit", type=int, default=cfg["training"]["max_train_examples"],
                   help="most pairs to write (config max_train_examples)")
    p.add_argument("--seed", type=int, default=cfg["seeds"][0], help="random seed (config seeds[0])")
    a = p.parse_args(argv)

    seeds = read_jsonl(a.seeds)
    index = CorpusIndex(Corpus())
    pairs, counts, skipped = build_pairs(seeds, index, a.seed, a.limit)
    write_jsonl(a.out, pairs)

    print(f"read {len(seeds)} seed rows from {a.seeds}; wrote {len(pairs)} DPO pairs to {a.out} "
          f"(seed {a.seed}, limit {a.limit})")
    for reason, n in skipped.items():
        print(f"  skipped {n}: {reason}")
    print("pairs per negative type:")
    for t in ANSWERABLE_TYPES + ["abstain_when_answerable", "confident_when_unsure"]:
        print(f"  {t:<26}{counts[t]:>6}")


if __name__ == "__main__":
    main()
