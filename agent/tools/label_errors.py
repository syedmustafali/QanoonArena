"""Step 4 error labeller: SUGGEST an E1..E8 code for every failed turn.

Run from the repository root:
    python -m agent.tools.label_errors --group G25 --split dev --n 60
    python -m agent.tools.label_errors --group G25 --split dev --n 60 --out ERRORS.csv --force

(If `python -m` fails because someone is mid-edit in agent/graph.py, the same file also
runs directly:  python agent/tools/label_errors.py --group G25 --split dev --n 60)

The codes are only a FIRST GUESS made by simple rules. Every note starts with "auto:" so we
remember to open the answer, check the code by hand, and rewrite the note in our own words.

What it reads (never changes them):
    results/<group>_<config>_<split>_s<seed>.csv          scored turns (correct, parse_ok, ...)
    results/<group>_<config>_<split>_s<seed>.pred.jsonl   the bot's answer + retrieved ids per turn
    results/<group>_<config>_<split>_s<seed>.json         manifest (gives the run_id of the trace)
    traces/<run_id>.jsonl                                 optional: the memory text the bot saw
    harness/data/dev.jsonl (or smoke.jsonl, or --questions)   the gold answers

What it writes:
    ERRORS.csv                     --n failures, spread over versions and families (round-robin)
    ERRORS_all_candidates.csv      every failure, same columns

Error codes (harness/FORMAT.md section 7) and the rule we use, checked in this order:
    E8  answer was not valid JSON                     parse_ok == 0
    E6  answered when it should have abstained       abstain expected, not abstained
    E7  abstained when it could have answered        abstained, not expected
    E1  did not find the right document              no gold citation among the retrieved ids
    E2  old/wrong version of the law (T4)             gold doc retrieved, but the year keyword is missing
    E3  forgot a fact from an earlier message        memory-dependent turn, key fact not in memory text
    E4  used a wrong fact from memory                memory names a different section/case, answer misses gold
    E5  cited something that does not support it     a cited id is not a gold id, or is ungrounded
The first rule that matches is the primary code; the second one (if any) is the secondary code.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Allow "python agent/tools/label_errors.py" as well as "python -m agent.tools.label_errors".
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.common import norm_text, read_jsonl  # noqa: E402  (shared harness helpers, read-only)
from harness.metrics import keywords_hit          # noqa: E402  (the same keyword rule the scorer uses)

SPLIT_FILES = {"dev": "dev.jsonl", "smoke": "smoke.jsonl", "train": "train.jsonl", "example": "example_sessions.jsonl"}
OUT_COLUMNS = ["config", "seed", "session_id", "turn", "code", "secondary_code", "note"]

# Looks like a document id inside free text: PPC-379, PPC-489F, CPC-151, SHC-140894
DOC_ID = re.compile(r"\b[A-Z]{2,4}-\d+[A-Z]?\b")


# ----------------------------------------------------------------------------- small helpers
def base_id(doc_id: str) -> str:
    """'PPC-378@2017-03-01#2' -> 'PPC-378' (drop the version and the chunk number)."""
    return doc_id.split("#")[0].split("@")[0].strip().upper()


def section_number(doc_id: str) -> str:
    """'PPC-489F' -> '489f' (the part after the dash), used to spot 'section 489F' in text."""
    return base_id(doc_id).split("-", 1)[-1].lower()


def contains_word(text: str, word: str) -> bool:
    """True if `word` appears in `text` as a whole word (so '17' does not match '170')."""
    return re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text) is not None


def load_gold(split: str, questions: str | None) -> dict[tuple[str, int], dict]:
    """{(session_id, turn): {"gold": ..., "family": ..., "turns": [...]}} for every marked turn."""
    if questions:
        path = Path(questions)
    elif split in SPLIT_FILES:
        path = ROOT / "harness" / "data" / SPLIT_FILES[split]
    else:
        raise SystemExit(f"For split '{split}' pass the question file with --questions.")
    gold = {}
    for sess in read_jsonl(path):
        for t, turn in enumerate(sess["turns"], 1):
            if turn.get("gold"):
                gold[(sess["session_id"], t)] = {"gold": turn["gold"], "family": sess.get("type", ""),
                                                 "turns": sess["turns"]}
    return gold


def load_memory_texts(trace_path: Path | None) -> dict[tuple[str, int], str]:
    """{(session_id, turn): memory text} from a trace file, or {} if there is no trace.

    Each turn has a root span named 'turn' (it carries session_id and turn) and a child span
    'memory_read' whose attributes.text is what memory put into the prompt. The child points
    to its root with parent_id; both also share the same trace_id.
    """
    if trace_path is None or not trace_path.exists():
        return {}
    spans = read_jsonl(trace_path)
    turn_by_span, turn_by_trace = {}, {}
    for sp in spans:
        if sp.get("name") == "turn":
            key = (sp["attributes"].get("session_id"), int(sp["attributes"].get("turn", 0)))
            turn_by_span[sp["span_id"]] = key
            turn_by_trace[sp["trace_id"]] = key
    texts = {}
    for sp in spans:
        if sp.get("name") == "memory_read":
            key = turn_by_span.get(sp.get("parent_id")) or turn_by_trace.get(sp.get("trace_id"))
            if key:
                texts[key] = sp.get("attributes", {}).get("text") or ""
    return texts


def find_trace(manifest_path: Path, stem: str) -> Path | None:
    """The trace of this exact run (run_id from the manifest), else the newest trace for the stem."""
    if manifest_path.exists():
        run_id = json.loads(manifest_path.read_text(encoding="utf-8")).get("run_id")
        if run_id and (ROOT / "traces" / f"{run_id}.jsonl").exists():
            return ROOT / "traces" / f"{run_id}.jsonl"
    candidates = sorted((ROOT / "traces").glob(f"{stem}_*.jsonl"))
    return candidates[-1] if candidates else None


# ----------------------------------------------------------------------------- the rules
def fact_in_memory(memory: str, gold: dict, turns: list[dict]) -> bool:
    """Did memory carry the key fact? We accept any of:
       - a gold citation id (PPC-17) or its section number written as a word ('17'),
       - a gold answer keyword,
       - at least half of the longer words (4+ letters) of the earlier turn(s) the question depends on."""
    text = norm_text(memory)
    if not text:
        return False
    for cite in gold.get("citations") or []:
        if base_id(cite).lower() in text or contains_word(text, section_number(cite)):
            return True
    if gold.get("answer_keywords") and keywords_hit(memory, gold["answer_keywords"]):
        return True
    for t in gold.get("depends_on_turns") or []:
        if 1 <= t <= len(turns):
            words = {w for w in re.findall(r"[a-z0-9]+", norm_text(turns[t - 1]["user"])) if len(w) >= 4}
            if words and sum(contains_word(text, w) for w in words) >= len(words) / 2:
                return True
    return False


def suggest_codes(row: dict, pred: dict, info: dict, memory: str | None) -> list[tuple[str, str]]:
    """Every rule that matches this failed turn, as (code, reason), in priority order."""
    gold, family = info["gold"], info["family"]
    ans = pred.get("answer", {})
    answer_text = ans.get("answer", "")
    cited = [base_id(c) for c in ans.get("citations", [])]
    gold_ids = {base_id(c) for c in gold.get("citations") or []}
    retrieved = {base_id(r) for r in pred.get("retrieved", [])}
    codes = []

    if int(row["parse_ok"]) == 0:
        codes.append(("E8", "reply was not valid JSON"))
    if int(row["abstain_expected"]) and not int(row["abstained"]):
        codes.append(("E6", "should abstain but answered"))
    if int(row["abstained"]) and not int(row["abstain_expected"]):
        codes.append(("E7", "abstained but gold has an answer"))
    if gold_ids and not (gold_ids & retrieved):
        codes.append(("E1", f"gold {'/'.join(sorted(gold_ids))} not in retrieved"))
    if family == "T4" and gold_ids & retrieved:
        years = [k for k in gold.get("answer_keywords", []) if re.fullmatch(r"\d{4}", k.split("|")[0].strip())]
        if years and not keywords_hit(answer_text, years):
            codes.append(("E2", f"gold doc retrieved but year {'/'.join(years)} missing from answer"))
    if gold.get("memory_dependent") and memory is not None:
        if not memory.strip():
            codes.append(("E3", "memory-dependent turn but memory text was empty"))
        elif not fact_in_memory(memory, gold, info["turns"]):
            codes.append(("E3", "key fact from an earlier turn not found in memory text"))
    if memory and memory.strip() and gold_ids and not (gold_ids & set(cited)):
        wrong_in_memory = {base_id(i) for i in DOC_ID.findall(memory)} - gold_ids
        if wrong_in_memory:
            codes.append(("E4", f"memory holds {'/'.join(sorted(wrong_in_memory)[:3])}, not gold"))
    wrong_cites = [c for c in cited if c not in gold_ids]
    if wrong_cites or int(row["ungrounded_cites"]) > 0:
        detail = f"cited {'/'.join(wrong_cites[:3])} not in gold" if wrong_cites else "ungrounded citation"
        codes.append(("E5", detail))

    if not codes:   # fallback when no rule fired
        codes.append(("E5", "cites wrong document") if wrong_cites else ("E1", "no rule matched; check retrieval"))
    return codes


# ----------------------------------------------------------------------------- main work
def collect_failures(group: str, split: str, gold: dict) -> list[dict]:
    """One dict per failed turn across every results csv of this group and split."""
    failures = []
    for csv_path in sorted((ROOT / "results").glob(f"{group}_*_{split}_s*.csv")):
        stem = csv_path.name[: -len(".csv")]
        pred_path = csv_path.with_name(stem + ".pred.jsonl")
        preds = {(p["session_id"], int(p["turn"])): p for p in read_jsonl(pred_path)} if pred_path.exists() else {}
        memory_texts = load_memory_texts(find_trace(csv_path.with_name(stem + ".json"), stem))
        if not preds:
            print(f"warning: {pred_path.name} missing, citation-based rules will be weak")
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            failed = int(row["correct"]) == 0 or int(row["ungrounded_cites"]) > 0 or int(row["parse_ok"]) == 0
            key = (row["session_id"], int(row["turn"]))
            if not failed or key not in gold:
                continue
            # memory text: from the trace if we have it; '' if the csv says 0 memory tokens; else unknown (None)
            if key in memory_texts:
                memory = memory_texts[key]
            elif int(row["mem_tokens"] or 0) == 0:
                memory = ""
            else:
                memory = None
            codes = suggest_codes(row, preds.get(key, {}), gold[key], memory)
            failures.append({
                "config": row["config"], "seed": int(row["seed"]), "session_id": key[0], "turn": key[1],
                "family": row["family"], "code": codes[0][0],
                "secondary_code": codes[1][0] if len(codes) > 1 else "",
                "note": "auto: " + codes[0][1] + (f"; also {codes[1][0]}: {codes[1][1]}" if len(codes) > 1 else ""),
            })
    return failures


def pick_spread(failures: list[dict], n: int) -> list[dict]:
    """Choose n rows round-robin over (config, family) groups, so every version and family is covered.

    Inside a group we take each (session, turn) once before repeating it for another seed.
    Everything is sorted, so the same inputs always give the same choice."""
    groups: dict[tuple, list[dict]] = {}
    for f in failures:
        groups.setdefault((f["config"], f["family"]), []).append(f)
    for key, rows in groups.items():
        seen = Counter()
        ordered = []
        for r in sorted(rows, key=lambda r: (r["seed"], r["session_id"], r["turn"])):
            seen[(r["session_id"], r["turn"])] += 1
            ordered.append((seen[(r["session_id"], r["turn"])], r["session_id"], r["turn"], r["seed"], r))
        groups[key] = [item[-1] for item in sorted(ordered, key=lambda item: item[:4])]
    picked, i = [], 0
    keys = sorted(groups)
    while len(picked) < n and any(i < len(groups[k]) for k in keys):
        for k in keys:
            if i < len(groups[k]) and len(picked) < n:
                picked.append(groups[k][i])
        i += 1
    return sorted(picked, key=lambda r: (r["config"], r["seed"], r["session_id"], r["turn"]))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def print_counts(title: str, rows: list[dict]) -> None:
    counts = Counter(r["code"] for r in rows)
    print(f"{title} ({len(rows)} rows): " + ", ".join(f"{c}={counts[c]}" for c in sorted(counts)))


def main(argv=None):
    p = argparse.ArgumentParser(description="Suggest E1-E8 labels for failed turns (verify every one by hand)")
    p.add_argument("--group", required=True, help="e.g. G25")
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, default=60, help="how many rows to put in ERRORS.csv")
    p.add_argument("--questions", default=None, help="gold question file when the split is not dev/smoke")
    p.add_argument("--out", default="ERRORS.csv")
    p.add_argument("--force", action="store_true", help="overwrite --out even if it exists (it may hold hand edits!)")
    args = p.parse_args(argv)

    out = ROOT / args.out
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists and may contain your hand-checked labels. "
                         "Use --force to overwrite it, or pass a different --out.")
    gold = load_gold(args.split, args.questions)
    failures = collect_failures(args.group, args.split, gold)
    if not failures:
        raise SystemExit(f"No failed turns found in results/{args.group}_*_{args.split}_s*.csv")

    all_path = out.with_name(out.stem + "_all_candidates.csv")
    write_csv(all_path, sorted(failures, key=lambda r: (r["config"], r["seed"], r["session_id"], r["turn"])))
    chosen = pick_spread(failures, args.n)
    write_csv(out, chosen)

    print_counts("all failures", failures)
    print_counts("chosen for ERRORS.csv", chosen)
    by_config = Counter(r["config"] for r in chosen)
    by_family = Counter(r["family"] for r in chosen)
    print("chosen per version: " + ", ".join(f"{k}={v}" for k, v in sorted(by_config.items())))
    print("chosen per family:  " + ", ".join(f"{k}={v}" for k, v in sorted(by_family.items())))
    print(f"wrote {out}\nwrote {all_path}\nNow check every row by hand and rewrite the 'auto:' notes.")


if __name__ == "__main__":
    main()
