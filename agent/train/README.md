# G25 training data (A2: QLoRA SFT, then DPO)

This folder holds the code that builds our Step 3 training data. All three data files are
written to the repository root and can be rebuilt with the commands below. Every step is
deterministic: the same commands always give byte-identical files.

## Commands (run from the repository root)

```bash
python -m harness.build_sft_data --out data_sft.jsonl                              # SFT data + DPO seeds
python -m agent.train.build_dpo_pairs --seeds data_sft.dpo_seed.jsonl --out data_dpo.jsonl
python -m harness.leakage_check data_sft.jsonl data_dpo.jsonl                      # must print OK
```

The Colab notebook `notebooks/G25_train_and_run.ipynb` runs the same three commands.
`agent/train/make_notebook.py` regenerates that notebook (`python -m agent.train.make_notebook`).

## Step 1: SFT data (`data_sft.jsonl`), from the fixed harness

`harness.build_sft_data` walks every session of `harness/data/train.jsonl`. For every gold turn
it builds the exact prompt the chatbot sends at run time (fixed system prompt, BM25 top-5
documents, earlier turns as MEMORY with the M0 window) and the target reply in the required JSON
answer format. It stops at `max_train_examples` (2000) from `harness/config.yaml`; the training
split has 1851 gold turns, so all of them are used.

| Type | Gold turns | Abstain |
| --- | ---: | --- |
| T1 statute | 800 | no |
| T2 judgment | 358 | no |
| T3 multi-turn | 199 | no |
| T4 amendment | 307 | no |
| T5 should refuse | 187 | yes |
| **total** | **1851** | |

The same script writes `data_sft.dpo_seed.jsonl`: the same 1851 prompts with the correct reply
as `chosen`, plus `gold_citations`, `abstain`, `session_id`, `turn` and `type`.

## Step 2: DPO pairs (`data_dpo.jsonl`), our code

`agent/train/build_dpo_pairs.py` adds a **rejected** reply to every seed row. Output rows are in
TRL's conversational preference format:
`{"prompt": [system, user], "chosen": [assistant], "rejected": [assistant], "neg_type": ...}`.
The notebook passes only `prompt`, `chosen` and `rejected` to the DPO trainer; `neg_type` is
there so we can count and audit the pairs.

The starter notebook made rejected replies by citing a **random** section. That is too easy (a
model can tell PPC-406 from TPA-12 without reading anything), so DPO learns little. Our rejected
replies are **hard negatives**: they look almost right, which is the real mistake a legal bot
makes (E5, E6, E7).

| `neg_type` | How the rejected reply is made | Example | Error code |
| --- | --- | --- | --- |
| `near_miss` | Same Act, the section just before or after the gold one that exists in the corpus. The section number in the answer text is changed too. For SHC gold: the neighbouring SHC case code. | PPC-118 -> PPC-119 | E5 |
| `retrieved_distractor` | A document id that appears in the prompt's DOCUMENTS block (`[ID]` or `[ID#n]` at a line start) but is not gold. For SHC gold only other SHC ids are used. | TPA-12 -> TPA-28 | E1/E5 |
| `wrong_act` | The same section number under a different Act, when it exists. The Act name in the answer text is changed too. Not possible for SHC gold. | CPC-4 -> CA-4 | E5 |
| `fabricated` | An id that does not exist (checked with `harness.common.Corpus().exists`): a missing section letter (PPC-406A), a section number just past the end of the Act (PPC-517), or a made-up SHC case code (SHC-404881). | PPC-462N -> PPC-553 | E5 |
| `confident_when_unsure` | For gold "I am not sure" turns (T5): a confident answer that cites a document from the prompt, with `abstain: false`. | abstain -> "Section 5 of the PPC covers this" [PPC-5] | E6 |
| `abstain_when_answerable` | For every 10th answerable turn (about 10%): "I am not sure..." with no citations and `abstain: true`, so DPO does not teach the model to refuse everything. | PPC-16 -> abstain | E7 |

Rules that keep the data clean and balanced:

- The rejected reply keeps the chosen answer text and changes only what has to change (the
  citation, and the section number or Act name where the text names them). So the main
  difference between chosen and rejected is **which document is right**.
- For answerable turns the script uses the type that has been used **least so far** among the
  types that are possible for that turn (ties go in the order near_miss, retrieved_distractor,
  wrong_act, fabricated). This keeps the four types balanced.
- One random generator, seeded with `seeds[0] = 13` from `harness/config.yaml`, makes every
  choice; seed rows are read in file order. Re-running gives the same file.
- Rows with no gold citations that are not abstain turns are skipped (there are none in the
  current training split).
- At most `max_train_examples` (2000) pairs are written (`--limit`).
- The script checks that no rejected citation is a gold citation, that every fabricated id is
  really missing from the corpus, and that rejected is never equal to chosen.

## Counts (current files)

1851 seed rows -> **1851 DPO pairs**, 0 skipped.

| `neg_type` | T1 | T2 | T3 | T4 | T5 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| near_miss | 154 | 127 | 36 | 58 | 0 | **375** |
| retrieved_distractor | 223 | 32 | 46 | 74 | 0 | **375** |
| wrong_act | 225 | 0 | 54 | 95 | 0 | **374** |
| fabricated | 124 | 172 | 34 | 44 | 0 | **374** |
| abstain_when_answerable | 74 | 27 | 29 | 36 | 0 | **166** |
| confident_when_unsure | 0 | 0 | 0 | 0 | 187 | **187** |

Fabricated ids by style: 172 made-up SHC case codes, 104 missing section letters, 98 sections
past the end of an Act. T2 has few `retrieved_distractor` pairs because most T2 prompts show only
chunks of the gold judgment, so there is no other SHC id to pick.

## Leakage

`python -m harness.leakage_check data_sft.jsonl data_dpo.jsonl` prints
`OK: no overlap with evaluation questions.` Both files only use prompts built from the training
split; the DPO pairs reuse the SFT prompts unchanged.
