# MODEL_CARD.md — Group G25, training type A2 (QLoRA SFT, then DPO)

> Fields marked **[fill after Colab]** are written by `notebooks/G25_train_and_run.ipynb`
> (it saves them to `report/training_log.json` and `report/figures/`). Copy them in here.

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | **[fill after Colab]** — notebook copies `adapters/a2` to `MyDrive/qanoonarena/G25/` |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (stage 1, adapter `adapters/a1`), then DPO on top of it (stage 2, adapter `adapters/a2`) |
| Adapter hash (from the run manifest `adapter_hash`) | **[fill after Colab]** (`results/G25_M0+A2_dev_s13.json`) |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split (exact run-time prompt: system prompt + BM25 top-5 + M0 memory) |
| Number of SFT examples | 1851 (all gold turns of the train split; cap 2000): T1 800, T2 358, T3 199, T4 307, T5 187 |
| Leakage check passed (paste the output line) | `OK: no overlap with evaluation questions.` (`python -m harness.leakage_check data_sft.jsonl data_dpo.jsonl`) |
| A2 only: number of preference pairs | 1851 (`python -m agent.train.build_dpo_pairs --seeds data_sft.dpo_seed.jsonl --out data_dpo.jsonl`) |
| A2 only: how the rejected answers were made | Hard negatives (`agent/train/build_dpo_pairs.py`, seed 13, deterministic). The chosen answer text is kept and only the citation changes, with the section number or Act name updated in the text. Types: **near_miss** (adjacent section of the same Act, 375), **retrieved_distractor** (a non-gold id shown in the prompt's DOCUMENTS, 375), **wrong_act** (same number, other Act, 374), **fabricated** (id not in the corpus, 374), **abstain_when_answerable** (refuses an answerable question, 166), **confident_when_unsure** (T5: confident answer citing a distractor, 187). Full description: `agent/train/README.md`. |

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | SFT 2 (config `epochs`); DPO 1 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05, target q,k,v,o,gate,up,down projections |
| Learning rate (SFT) | 2e-4, cosine, warm-up 3%, effective batch 8 (1 × grad-accum 8) |
| DPO beta and learning rate (A2) | beta 0.1, lr 5e-5, reference = SFT model with the adapter switched off (TRL `ref_model=None`) |
| Max sequence length | 2048 (DPO max prompt 1792) |
| Seed | 13 |
| Quantisation | 4-bit NF4, double quant, fp16 compute |

## Cost
| Item | Value |
| --- | --- |
| GPU (e.g. Colab T4 16 GB) | **[fill after Colab]** (`training_log.json: gpu`) |
| Training time (wall clock) | SFT **[ ]** min + DPO **[ ]** min |
| GPU-hours | **[ ]** |

## Training curves
![SFT loss](report/figures/sft_loss.png)
![DPO loss](report/figures/dpo_loss.png)
![DPO reward margin](report/figures/dpo_margin.png)

## Results on the practice set (mean of 3 seeds)
Paste from `python -m harness.summarize --group G25 --split dev`.

| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | | | |
| M0+A2 | | | |
| M2+A0 | | | |
| M2+A2 | | | |

## Known failure cases
Fill from `ERRORS.csv` (rows with config `M0+A2` / `M2+A2`; `python -m agent.tools.label_errors` proposes codes, a group member must confirm each one).

| Session / turn | What the model said | Code |
| --- | --- | --- |
| | | |
| | | |
| | | |

## Intended use and limits
Student research prototype for AI-4016. It is not legal advice; every answer shows the harness
disclaimer. It is trained only on the course corpus (7 Acts and a set of Sindh High Court
judgments), so anything outside them should get "I am not sure".
