"""M2: Structured fact memory (group G25).

The bot keeps a small TABLE of key case facts per conversation instead of raw turns:

    {"type": "section", "value": "PPC-460", "label": "Pakistan Penal Code, 1860, section 460: ...",
     "turn": 1, "importance": 1.0, "confidence": 0.95, "status": "active"}
    {"type": "date",    "value": "2026-02-05", "turn": 1, ...}
    {"type": "party",   "value": "tenant Mr. Kamran", "turn": 1, ...}
    {"type": "offence", "value": "dishonoured cheque", "turn": 1, ...}

Write (memory_write node, AFTER the answer):
  1. Extract candidate facts from the USER message with rules (no model call -> 0 extra tokens).
  2. Score each candidate: importance = type prior x extraction confidence. Candidates below
     KEEP_THRESHOLD are dropped (small talk, style requests, filler).
  3. If the message is a correction ("sorry, it was 5 March, not 3 March"), every older
     ACTIVE fact of the same type is marked "replaced" and the new one gets confidence 1.0.
  4. Same type + same value again -> the old row is refreshed (turn, mentions) instead of duplicated.
  5. From the bot's own answer we keep only grounded citations (passed cite_check), and only
     for turns where the user gave case facts, as low-importance "cited" rows.
  Never stored: retrieved documents, tool output, raw bot text, style/politeness requests.

Read (memory_read node, BEFORE the answer):
  score = 0.5 * importance + 0.3 * relevance(query, fact) + 0.2 * recency
  (the Lecture 10 memory-scoring formula). The top MAX_FACTS active facts that fit in the
  token budget are rendered as a compact table. Replaced facts are shown only as a short
  "(corrected, earlier said: ...)" note so the model does not use them.
  The retrieval hint adds the remembered section / topic / case words to the search query,
  but only when the new message leans on earlier context ("this section", "my matter", ...)
  or carries no legal facts of its own.

Experiment knob (Step 5, memory size): env var QA_M2_MAX_FACTS (default 12).
"""
from __future__ import annotations

import os
import re
from datetime import date

from .base import Memory, MemoryRead

# ------------------------------------------------------------------ settings
KEEP_THRESHOLD = 0.35          # facts with importance x confidence below this are never stored
W_IMPORTANCE, W_RELEVANCE, W_RECENCY = 0.5, 0.3, 0.2
RECENCY_DECAY = 0.85           # recency = 0.85 ** (turns since the fact was last mentioned)

TYPE_PRIOR = {                 # how much each kind of fact matters for a legal answer
    "section": 1.0, "case": 0.95, "topic": 0.9, "offence": 0.9, "act": 0.7,
    "date": 0.8, "party": 0.75, "amount": 0.6, "place": 0.45, "cited": 0.5,
}

ACTS = {  # phrase found in user text -> (corpus code, full name)
    "pakistan penal code": ("PPC", "Pakistan Penal Code, 1860"), "ppc": ("PPC", "Pakistan Penal Code, 1860"),
    "penal code": ("PPC", "Pakistan Penal Code, 1860"),
    "code of civil procedure": ("CPC", "Code of Civil Procedure, 1908"), "cpc": ("CPC", "Code of Civil Procedure, 1908"),
    "contract act": ("CA", "Contract Act, 1872"),
    "limitation act": ("LA", "Limitation Act, 1908"),
    "specific relief act": ("SRA", "Specific Relief Act, 1877"),
    "transfer of property act": ("TPA", "Transfer of Property Act, 1882"),
    "arms act": ("AA", "Arms Act, 1878"),
    # not in the corpus: remembered so the bot can say it does not have them
    "code of criminal procedure": ("CrPC", "Code of Criminal Procedure, 1898"),
    "cr.p.c": ("CrPC", "Code of Criminal Procedure, 1898"), "crpc": ("CrPC", "Code of Criminal Procedure, 1898"),
}

OFFENCES = [  # (regex, label) - first matches win; order from specific to general
    (r"cheque\w*\b.*\b(bounc|dishono|return\w* unpaid)|(bounc|dishono)\w*.*cheque", "dishonoured cheque"),
    (r"\b(handed|entrusted|gave)\b.*\b(spent|used|kept|misused|misappropriat)\w*\b.*\b(himself|herself|themsel)",
     "criminal breach of trust (entrusted money misused)"),
    (r"breach of trust|misappropriat|embezzl", "criminal breach of trust"),
    (r"\b(snatch\w*|robb\w*|robbery)\b", "robbery / snatching"),
    (r"\bdacoit\w*", "dacoity"),
    (r"\b(stole|stolen|theft|steal\w*|took away)\b", "theft"),
    (r"\b(cheat\w*|fraud\w*|deceiv\w*)\b", "cheating"),
    (r"\b(murder\w*|qatl|killed)\b", "qatl / murder"),
    (r"\b(hurt|injur\w*|assault\w*|beat|attacked)\b", "hurt / assault"),
    (r"\b(kidnap\w*|abduct\w*)\b", "kidnapping / abduction"),
    (r"\b(house.?break\w*|trespass\w*|broke into)\b", "trespass / house-breaking"),
    (r"\b(set .* on fire|arson|mischief|damag\w*)\b", "mischief / damage to property"),
    (r"\b(forg\w*|counterfeit\w*|fake document)\b", "forgery"),
    (r"\bdefam\w*", "defamation"),
    (r"\b(threat\w*|intimidat\w*)\b", "criminal intimidation"),
    (r"\bextort\w*", "extortion"),
    (r"\b(bail(ee|or|ment))\b", "bailment"),
    (r"\b(tenant|landlord|lease|rent)\b", "lease / tenancy"),
    (r"\b(mortgag\w*)\b", "mortgage"),
    (r"\b(agreement|contract)\b.*\b(broke|breach|refus|fail)\w*", "breach of contract"),
    (r"\b(weapon|pistol|gun|firearm|licen[cs]e)\b", "arms / licence"),
]

PARTY_ROLES = (r"tenant|landlord|neighbou?r|friend|brother-in-law|sister-in-law|brother|sister|cousin|uncle|"
               r"father|mother|son|daughter|wife|husband|employee|former employee|employer|business partner|"
               r"partner|manager|servant|driver|client|buyer|seller|shopkeeper|contractor|agent|guarantor|surety")
MONTHS = ("january february march april may june july august september october november december").split()
MON_RE = "|".join(m.capitalize() for m in MONTHS) + "|" + "|".join(m[:3].capitalize() for m in MONTHS)
CITIES = ("karachi lahore islamabad rawalpindi hyderabad quetta peshawar multan faisalabad sukkur larkana "
          "saddar clifton gulshan-e-iqbal gulshan defence malir korangi nazimabad").split()

CORRECTION = re.compile(
    r"\b(correct(ion)?|sorry|i meant|my mistake|i was wrong|let me fix|to clarify|actually)\b|"
    r"\bnot\s+[^,.;]{1,40},?\s+but\b|,\s*not\s+(on\s+)?\d", re.I)
ANAPHORA = re.compile(
    r"\b(this|that|the same|my|above|earlier|before|previous|at the start|i told you|i mentioned|"
    r"it|its|he|she|they|him|her)\b", re.I)
STYLE_ONLY = re.compile(r"^(please\s+)?(keep|make|use|give|answer|reply|be)\b.*\b(short|brief|simple|clear|"
                        r"language|words|concise)\b", re.I)
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of to in on at for and or is was were be been i my me we our you your he she it they "
            "this that with from by as about what which who whom how did does do has have had please".split())

_CORPUS = None


def _corpus():
    """Load the law documents once (used only to turn 'section 460 PPC' into the id PPC-460 and its title)."""
    global _CORPUS
    if _CORPUS is None:
        from harness.common import Corpus
        _CORPUS = Corpus()
    return _CORPUS


def _words(text: str) -> set[str]:
    return {w for w in _TOKEN.findall(text.lower()) if w not in _STOP and len(w) > 1}


def _max_facts() -> int:
    try:
        return max(1, int(os.environ.get("QA_M2_MAX_FACTS", "12")))
    except ValueError:
        return 12


# ------------------------------------------------------------------ extraction (rules only)
def _find_act(text: str):
    low = text.lower()
    for phrase in sorted(ACTS, key=len, reverse=True):       # longest phrase first
        if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", low):
            return ACTS[phrase]
    return None


def extract_facts(text: str, last_act: tuple | None = None) -> list[dict]:
    """Return candidate facts found in one user message, each with a confidence in [0, 1]."""
    facts: list[dict] = []
    act = _find_act(text)

    def add(ftype, value, conf, label=""):
        facts.append({"type": ftype, "value": value, "label": label or value, "confidence": conf})

    if act:
        add("act", act[0], 0.9, act[1])

    # sections: "section 460 of the PPC", "s. 489-F PPC", "PPC-460", "sections 405 and 406"
    for m in re.finditer(r"\b(?:sections?|s\.)\s*(\d+[A-Z]?(?:-[A-Z])?)", text, flags=re.I):
        num = m.group(1).upper().replace("-", "")
        use_act = act or last_act
        if use_act and use_act[0] != "CrPC":
            doc_id = f"{use_act[0]}-{num}"
            doc = _corpus().get(doc_id)
            if doc:
                add("section", doc_id, 0.95, f"{use_act[1]}, section {num}: {doc.title}")
            else:
                add("section", doc_id, 0.6, f"{use_act[1]}, section {num} (NOT in the documents)")
        elif use_act:
            add("section", f"{use_act[0]} s.{num}", 0.6, f"{use_act[1]}, section {num} (NOT in the documents)")
        else:
            add("section", f"section {num}", 0.5, f"section {num} (Act not stated)")
    for m in re.finditer(r"\b(PPC|CPC|CA|LA|SRA|TPA|AA)-(\d+[A-Z]?)\b", text):
        doc_id = f"{m.group(1)}-{m.group(2)}"
        doc = _corpus().get(doc_id)
        add("section", doc_id, 0.95 if doc else 0.5, f"{doc_id}: {doc.title}" if doc else f"{doc_id} (NOT in the documents)")

    # topic: "a matter about <topic>" / "my matter concerns <topic>"
    m = re.search(r"\b(?:matter|case|issue|problem|question)\s+(?:about|regarding|concerning|of|on)\s+([^.?!]+)", text, re.I)
    if m:
        topic = re.split(r"\.\s|\bit happened\b", m.group(1), flags=re.I)[0].strip(" ,")
        if len(topic) > 3:
            add("topic", topic[:160], 0.9)

    # offence / legal situation, skipping negated mentions ("he did not steal")
    low = text.lower()
    for pat, label in OFFENCES:
        mm = re.search(pat, low)
        if mm and not re.search(r"\b(not|never|didn't|did not|no)\s+(\w+\s+){0,2}$", low[: mm.start()]):
            add("offence", label, 0.8)
            break

    # dates -> ISO (keeps the original words in the label)
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MON_RE})\w*,?\s+(\d{{4}})\b", text):
        _add_date(add, m.group(0), m.group(3), m.group(2), m.group(1))
    for m in re.finditer(rf"\b({MON_RE})\w*\s+(\d{{1,2}}),?\s+(\d{{4}})\b", text):
        _add_date(add, m.group(0), m.group(3), m.group(1), m.group(2))
    for m in re.finditer(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", text):
        try:
            d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            add("date", d.isoformat(), 0.85, m.group(0))
        except ValueError:
            pass

    # parties: "my tenant, Mr. Kamran", "my friend Bilal", "Mr. X"
    for m in re.finditer(rf"\b(?:[Mm]y|[Oo]ur|[Tt]he|[Hh]is|[Hh]er)\s+({PARTY_ROLES})\b(?:,?\s+((?:Mr\.|Mrs\.|Ms\.|Dr\.)?\s?[A-Z][a-z]+(?:\s[A-Z][a-z]+)?))?", text):
        role, name = m.group(1), (m.group(2) or "").strip()
        add("party", f"{role} {name}".strip(), 0.85 if name else 0.7)
    for m in re.finditer(r"\b(?:Mr|Mrs|Ms|Dr)\.\s?[A-Z][a-z]+(?:\s[A-Z][a-z]+)?", text):
        if not any(m.group(0) in f["value"] for f in facts if f["type"] == "party"):
            add("party", m.group(0), 0.75)

    # money amounts
    for m in re.finditer(r"\b(?:Rs\.?|PKR|rupees)\s?([\d,]+(?:\.\d+)?)(\s?(lac|lakh|crore|million))?", text, re.I):
        add("amount", f"Rs. {m.group(1)}{m.group(2) or ''}", 0.8)

    # judgments: "X v. Y", "Criminal Appeal No. 184 of 2014", "Suit No. 424/2006"
    for m in re.finditer(r"\b([A-Z][\w.&'\- ]{2,60}?)\s+v(?:s)?\.?\s+([A-Z][\w.&'\- ]{2,60}?)(?=\s*[(,.?]|$)", text):
        first = re.sub(r"^(In|What|Did|The case of)\s+", "", m.group(1).strip())
        add("case", f"{first} v. {m.group(2).strip()}", 0.85)
    for m in re.finditer(r"\b((?:Criminal|Cr\.?|Civil|First|Second|Constitutional|Const\.?)?\s?(?:Appeal|Petition|Suit|Revision|Application|J\.?M\.?|C\.?P\.?)"
                         r"\s?(?:No\.?)?\s?\d+\s?(?:of|/)\s?\d{4})", text, re.I):
        add("case", m.group(1).strip(), 0.8)

    # places (low importance)
    for c in CITIES:
        if re.search(r"\b" + re.escape(c) + r"\b", low):
            add("place", c.title(), 0.8)
    return facts


def _add_date(add, words, year, month, day):
    mi = [m[:3] for m in MONTHS].index(month[:3].lower()) + 1
    try:
        add("date", date(int(year), mi, int(day)).isoformat(), 0.9, words)
    except ValueError:
        pass


# ------------------------------------------------------------------ the memory
class FactMemory(Memory):
    code = "M2"
    backend = None
    seed = 13

    def __init__(self):
        self.facts: dict[str, list[dict]] = {}
        self.turn_no: dict[str, int] = {}

    def reset(self, session_id):
        self.facts[session_id] = []
        self.turn_no[session_id] = 0

    # ---------------------------------------------------------------- scoring
    @staticmethod
    def _relevance(query: str, fact: dict) -> float:
        q = _words(query)
        f = _words(f"{fact['value']} {fact['label']} {fact['type']}")
        overlap = len(q & f) / max(1, min(len(q), len(f))) if q and f else 0.0
        ql = query.lower()
        # the question names what it needs even when no word overlaps
        if fact["type"] == "section" and re.search(r"\b(section|amend|this law|provision|history|citation)\b", ql):
            overlap = max(overlap, 0.9)
        if fact["type"] in ("topic", "offence") and re.search(r"\b(matter|applies|apply|what happened|my case|offence)\b", ql):
            overlap = max(overlap, 0.9)
        if fact["type"] == "date" and re.search(r"\b(when|date|time|year|in force|limitation)\b", ql):
            overlap = max(overlap, 0.8)
        if fact["type"] == "party" and re.search(r"\b(who|against|person|party|he|she|they)\b", ql):
            overlap = max(overlap, 0.7)
        if fact["type"] == "case" and re.search(r"\b(case|judgment|court|appeal|decided|outcome)\b", ql):
            overlap = max(overlap, 0.9)
        return min(1.0, overlap)

    def _score(self, session_id: str, query: str, fact: dict) -> float:
        age = max(0, self.turn_no.get(session_id, 0) - fact["turn"])
        recency = RECENCY_DECAY ** age
        importance = fact["importance"] * fact["confidence"]
        return W_IMPORTANCE * importance + W_RELEVANCE * self._relevance(query, fact) + W_RECENCY * recency

    # ---------------------------------------------------------------- read
    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        table = self.facts.get(session_id, [])
        active = [f for f in table if f["status"] == "active"]
        if not active:
            return MemoryRead()
        ranked = sorted(active, key=lambda f: self._score(session_id, query, f), reverse=True)[: _max_facts()]

        header = "CASE FACTS the user gave earlier (a later correction replaces the earlier fact):"
        lines, used, kept = [header], count_tokens(header) + 1, []
        for f in ranked:
            line = self._render(f, table)
            t = count_tokens(line) + 1
            if used + t > budget_tokens:
                continue          # skip facts that do not fit; smaller ones further down may still fit
            lines.append(line)
            used += t
            kept.append(f)

        doc_ids = sorted({f["value"] for f in kept if f["type"] in ("section", "cited") and _corpus().exists(f["value"])})
        return MemoryRead(
            text="\n".join(lines),
            doc_ids=doc_ids,
            items=[{k: f[k] for k in ("type", "value", "turn", "status")} | {"score": round(self._score(session_id, query, f), 3)}
                   for f in kept],
            retrieval_hint=self._hint(query, kept),
        )

    @staticmethod
    def _render(f: dict, table: list[dict]) -> str:
        val = f["label"] if f["type"] in ("section", "date", "act") else f["value"]
        if f["type"] == "date":
            val = f"{f['value']} ({f['label']})"
        line = f"- {f['type']}: {val} [turn {f['turn']}]"
        old = [o["value"] for o in table if o.get("replaced_by") == f["id"]]
        if old:
            line += f" (corrected; earlier said: {'; '.join(old)[:80]} - do not use)"
        if f["type"] == "cited":
            line = f"- section cited in an earlier answer: {f['label']} [turn {f['turn']}]"
        return line

    @staticmethod
    def _hint(query: str, kept: list[dict]) -> str:
        """Extra search words, only when the new message depends on earlier context."""
        own = [x for x in extract_facts(query) if x["type"] in ("section", "topic", "case", "offence")]
        leans_back = bool(ANAPHORA.search(query)) or not own
        if not leans_back:
            return ""
        parts = []
        for f in kept:
            if f["type"] == "section" and own and any(o["type"] == "section" for o in own):
                continue      # the message names its own section; do not mix in the old one
            if f["type"] in ("section", "topic", "case", "offence"):
                parts.append(f["label"] if f["type"] == "section" else f["value"])
        return " ".join(parts)[:400]

    # ---------------------------------------------------------------- write
    def write(self, session_id, turn, user_msg, answer, state):
        table = self.facts.setdefault(session_id, [])
        self.turn_no[session_id] = turn
        if STYLE_ONLY.search(user_msg.strip()):
            return [{"turn": turn, "stored": "nothing (style request only)"}]

        last_act = next(((f["value"], f["label"]) for f in reversed(table)
                         if f["type"] == "act" and f["status"] == "active"), None)
        is_correction = bool(CORRECTION.search(user_msg))
        written = []
        cands = extract_facts(user_msg, last_act)
        if is_correction and not cands and len(user_msg) > 40:
            # a correction that re-tells the event in free words: keep the corrected account itself
            cands.append({"type": "topic", "value": user_msg.strip()[:200], "label": "", "confidence": 0.85})

        for c in cands:
            importance = TYPE_PRIOR[c["type"]]
            conf = 1.0 if is_correction else c["confidence"]
            if importance * conf < KEEP_THRESHOLD:
                continue
            same = next((f for f in table if f["status"] == "active" and f["type"] == c["type"]
                         and f["value"].lower() == c["value"].lower()), None)
            if same:                                   # mentioned again: refresh, do not duplicate
                same["turn"], same["mentions"] = turn, same["mentions"] + 1
                same["confidence"] = max(same["confidence"], conf)
                written.append({"turn": turn, "type": c["type"], "value": c["value"], "action": "refreshed"})
                continue
            fact = {"id": f"{session_id}:{turn}:{len(table)}", "type": c["type"], "value": c["value"],
                    "label": c["label"] or c["value"], "turn": turn, "importance": importance,
                    "confidence": conf, "mentions": 1, "status": "active", "source": "user"}
            if is_correction:
                for old in table:
                    if old["status"] == "active" and old["type"] == c["type"] and old["turn"] < turn \
                            and (c["type"] != "party" or old["value"].split()[0] == c["value"].split()[0]):
                        old["status"], old["replaced_by"] = "replaced", fact["id"]
                        written.append({"turn": turn, "type": old["type"], "value": old["value"], "action": "replaced"})
                # an offence/topic correction also retires the other kind of event description
                if c["type"] in ("offence", "topic"):
                    other = "topic" if c["type"] == "offence" else "offence"
                    for old in table:
                        if old["status"] == "active" and old["type"] == other and old["turn"] < turn:
                            old["status"], old["replaced_by"] = "replaced", fact["id"]
            table.append(fact)
            written.append({"turn": turn, "type": c["type"], "value": c["value"], "action": "added",
                            "score": round(importance * conf, 3)})

        # grounded citations from the bot's answer, only when this turn carried case facts
        flags = state.get("cite_flags") or {}
        bad = set(flags.get("ungrounded") or [])
        if cands and answer is not None and not answer.abstain:
            for cid in answer.citations:
                if cid in bad or not _corpus().exists(cid):
                    continue
                if any(f["value"] == cid for f in table if f["status"] == "active"):
                    continue
                doc = _corpus().get(cid)
                table.append({"id": f"{session_id}:{turn}:{len(table)}", "type": "cited", "value": cid,
                              "label": f"{cid}: {doc.title if doc else ''}", "turn": turn,
                              "importance": TYPE_PRIOR["cited"], "confidence": 0.8, "mentions": 1,
                              "status": "active", "source": "assistant"})
                written.append({"turn": turn, "type": "cited", "value": cid, "action": "added"})
        if not written:
            written.append({"turn": turn, "stored": "nothing (no case facts)"})
        return written
