# MEMORY.md — Group G25, memory type M2 (fact memory)

Code: `agent/memory/m2_facts.py`. Switch it off with `--memory M0`; nothing else in the graph
changes (the `memory_read` / `memory_write` nodes call whichever `Memory` object is plugged in).

## 1. What our memory stores
A per-conversation **table of typed case facts**. Each row:
`{id, type, value, label, turn, importance, confidence, mentions, status (active|replaced), replaced_by, source}`.

| type | example value | type prior (importance) |
| --- | --- | --- |
| section | `PPC-460` (label: Act, section number and title from the corpus) | 1.00 |
| case | `Natiq Ali Lashari v. Rashid Khan`, `Criminal Appeal No. 184 of 2014` | 0.95 |
| topic | `care to be taken by bailee` (from "a matter about ...") | 0.90 |
| offence | `dishonoured cheque`, `criminal breach of trust` | 0.90 |
| date | `2025-03-04` (ISO, with the user's words kept in the label) | 0.80 |
| party | `tenant Mr. Kamran`, `brother-in-law` | 0.75 |
| act | `PPC` (Pakistan Penal Code, 1860) | 0.70 |
| amount | `Rs. 350,000` | 0.60 |
| cited | a grounded citation from an earlier bot answer | 0.50 |
| place | `Karachi` | 0.45 |

Extraction uses rules only (regular expressions + a corpus look-up of section ids), so it
costs **0 model tokens** and gives the same result every time (seed-independent).

## 2. Write policy
| Question | Our rule |
| --- | --- |
| What is written to memory? | Facts of the types above found in the **user** message, plus grounded citations from the bot's answer on turns where the user gave case facts. |
| When is it written (every turn, only when a fact is found, ...)? | After every answer (`memory_write` node), but a row is only added when a fact is found. Turns with no facts write nothing. |
| What is never written? | Retrieved documents and search results, the raw bot answer text, ungrounded or non-existent citations (flagged by `cite_check`), abstentions, style or politeness requests ("please keep your answer short"), small talk. |
| How is a new item scored before it is kept? | `keep score = type prior × extraction confidence`; kept only if ≥ 0.35. Repeated facts (same type and value) refresh `turn` and `mentions` instead of making a duplicate row. |
| What happens when the user corrects an earlier fact? | Correction cues ("sorry", "correction", "I meant", "actually", "X, not Y", "not X but Y") mark the message as a correction. Every older **active** fact of the same type is set to `status=replaced` with `replaced_by` = the new row (for parties, only the same role). The new fact gets confidence 1.0. Correcting the offence also retires the old topic, and the reverse. A correction that only re-tells the event in free words is stored as a new topic. |

## 3. Read policy
| Question | Our rule |
| --- | --- |
| What is read back for a new message? | Only **active** facts, rendered as a short "CASE FACTS" table. A replaced fact appears only as `(corrected; earlier said: X - do not use)` next to its replacement. |
| How is it ordered or ranked? | Lecture-10 formula: `score = 0.5·importance + 0.3·relevance + 0.2·recency`. Importance = prior × confidence. Relevance = word overlap with the new message, plus boosts when the message asks for that kind of fact ("this section" → section, "my matter" → topic/offence, "when" → date). Recency = 0.85^(turns since last mention). The top `QA_M2_MAX_FACTS` rows (default 12) are kept. |
| What is dropped first when it does not fit `memory_budget_tokens`? | The lowest-scoring rows. Rows are added in score order and any row that would overflow the 768-token budget is skipped (a smaller, lower-ranked row may still fit). |
| What do we add to `retrieval_hint`, and why? | The remembered section label (Act + section + title), topic, offence and case name. This is added **only** when the new message points back to earlier turns ("this section", "my matter", pronouns) or has no legal facts of its own, so a new self-contained question is not polluted. Section ids in memory are returned in `doc_ids`, so citing them counts as grounded. |

## 4. State versus memory
Retrieved documents, BM25 scores, the full prompt, raw model output and citation-check flags
live only in the LangGraph `TurnState` and the trace spans. They are tool outputs, change every
turn and would fill the 768-token budget. Memory keeps only facts the user stated.

**Measured effect (offline, no model needed — `python -m agent.tools_retrieval_check`, dev, seed 13):**

| | gold doc reaches the prompt: T3 | T4 | all memory-dependent turns | avg prompt tokens |
| --- | --- | --- | --- | --- |
| M0 (window of 2 turns) | 11/20 | 15/20 | 26/40 | 1593 |
| **M2 (fact table)** | **20/20** | **20/20** | **40/40** | **1303** |

**Measured end-to-end (Claude Haiku dev backend, group `G25C`, dev, 3 seeds; `python -m harness.summarize --group G25C`):**
M0+A0 score 54.75 [47.7, 60.9], memory recall 0.05. **M2+A0 score 75.66 [69.4, 81.7], memory recall 0.53**, 19% fewer tokens per turn.
The official Qwen numbers come from the Colab notebook.

## 5. Three example conversations
Produced by running the memory code (full dump: `report/memory_examples.txt`). Bot answers come
from the model run; the memory contents below are exactly what the `memory_read` /
`memory_write` spans record.

### Example 1: memory working normally (T3 style, fact 4 turns back)
| Turn | User | memory_write |
| --- | --- | --- |
| 1 | I need help with a matter about care to be taken by bailee. It happened on 4 March 2025. | added topic, offence=bailment, date=2025-03-04 |
| 2 | The other person involved is my brother-in-law. | added party=brother-in-law |
| 3 | A few people from the area saw what happened. | nothing (no case facts) |
| 4 | Please keep your answer short. | nothing (style request only) |
| 5 | Based on what I told you at the start, which section of the Contract Act, 1872 applies to my matter? | — |

Memory read at turn 5: `topic: care to be taken by bailee`, `offence: bailment`, `date: 2025-03-04`, `party: brother-in-law`.
Retrieval hint `care to be taken by bailee bailment` → top-5 `CA-151, CA-153, CA-152, CA-158, CA-148` (gold **CA-151** is ranked 1st).
M0 baseline sees only turns 3–4 → top-5 `SHC-135973, SHC-122208, SHC-137410, SHC-122208, CA-17` (gold missing → E3).

### Example 2: the user corrects an earlier fact
| Turn | User | memory_write |
| --- | --- | --- |
| 1 | My friend Bilal stole Rs. 350,000 from my house in Saddar, Karachi on 10 September 2026. | added offence=theft, date, party=friend Bilal, amount, places |
| 2 | Sorry, I need to correct that. He did not take it from my house. I handed him the Rs. 350,000 myself so that he could buy a used car for me, and he spent the money on himself instead. | **replaced offence=theft**; added offence=criminal breach of trust; refreshed amount |
| 3–4 | We have known each other since university. / I have not gone to the police yet. | nothing |
| 5 | Going by the corrected facts, which section of the Pakistan Penal Code, 1860 sets the punishment for what Bilal did? | — |

Memory read at turn 5 starts with
`offence: criminal breach of trust (entrusted money misused) [turn 2] (corrected; earlier said: theft - do not use)`.
Retrieved: `PPC-405, PPC-407, PPC-408, PPC-406` — the gold **PPC-406** is in the prompt, and theft (PPC-379) is not.

### Example 3: a case where our memory still fails, and why
| Turn | User | memory_write |
| --- | --- | --- |
| 1 | Someone hit my car with his motorbike outside my shop on 2 May 2026. The other person involved is my neighbour. | added date, party=neighbour (**no offence found**) |
| 2 | No wait, it was my cousin who did it, the neighbour only watched. | added party=cousin; **neighbour refreshed, not replaced** |
| 3 | Which section of the Pakistan Penal Code, 1860 covers what my cousin did? | — |

Why it fails: (a) "No wait" is not in our list of correction cues, so both parties stay active
and the table is ambiguous (E4 risk). (b) "hit my car" matches none of our offence patterns, so
no offence or topic is stored and the retrieval hint is empty. The model has to guess the event (E1/E3).
Rule-based extraction is cheap and repeatable, but it only knows the phrasings we wrote rules for.
An LLM extraction step would fix this at the cost of extra tokens (efficiency is 15% of the score).
