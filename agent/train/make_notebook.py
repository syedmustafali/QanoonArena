"""Generate notebooks/G25_train_and_run.ipynb (group G25: memory M2, training A2).

    python -m agent.train.make_notebook

We write the notebook from Python (not by hand-typing JSON) so it is always valid nbformat 4.
After writing it, the script checks that the file loads as JSON and that every code cell is
valid Python once the Colab shell lines (starting with ! or %) are set aside.

The notebook is based on notebooks/finetune_qlora.ipynb: it keeps that notebook's helper
functions (load_base, make_args, make_trainer) and its SFT and DPO code, and adds
  - our hard-negative DPO pairs (agent/train/build_dpo_pairs.py) instead of the random rule,
  - timing, GPU name, loss plots and report/training_log.json,
  - Google Drive sync after every stage, and resume (skip training if the adapter is on Drive),
  - Step 5: 4 versions x 3 seeds as 12 separate cells, the memory-size experiment,
    the smoke regression gate, the 2 x 2 summary, trace export, dashboard and error labels.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "G25_train_and_run.ipynb"

cells: list[dict] = []


def _lines(text: str) -> list[str]:
    """nbformat stores a cell's source as a list of lines, each ending in a newline (except the last)."""
    text = text.strip("\n")
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": _lines(text)})


# ====================================================================== 0. title
md(r"""
# G25: QanoonArena training (A2) and experiments (M2)

Group **G25**: memory **M2** (structured fact memory), training **A2** (QLoRA SFT, then DPO on
pairs of correct vs wrong citations).

Run this on **Google Colab with a T4 GPU** (Runtime > Change runtime type > T4 GPU), top to bottom.

**If Colab disconnects:** just run the notebook again from the top. Every stage is copied to
Google Drive (`MyDrive/qanoonarena/G25/`) as soon as it finishes. On the next run the notebook
copies it back: if the trained adapter `adapters/a2` is already there, training is skipped
(`SKIP_TRAINING = True`), and every evaluation whose results file already exists is skipped.
To train again from scratch, delete `MyDrive/qanoonarena/G25/adapters` first.

All training settings come from `harness/config.yaml` (same budget for every group). Do not change
them; if you must, log it in `DEVIATIONS.md`.
""")

# ====================================================================== 1. setup
md(r"""
## 1. Settings, Google Drive and resume
""")

code(r'''
# ---- group settings --------------------------------------------------------
REPO_URL   = "https://github.com/<your-account>/<your-qanoonarena-repo>.git"   # <- our repo
GROUP      = "G25"
TRAIN_TYPE = "A2"              # SFT first, then DPO on correct vs wrong citations
MEMORY     = "M2"              # our memory: structured fact memory
ADAPTER    = "adapters/a2"     # the final adapter (after DPO)
REPO_DIR   = "/content/qanoonarena"
DRIVE_DIR  = f"/content/drive/MyDrive/qanoonarena/{GROUP}"
# -----------------------------------------------------------------------------
import os, subprocess
if not os.path.exists(REPO_DIR):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
os.chdir(REPO_DIR)             # an absolute path, so running this cell twice is safe
print("working in", os.getcwd())
''')

code(r'''
# Mount Google Drive EARLY, so every stage below can be saved there.
from google.colab import drive
drive.mount("/content/drive")
import shutil
os.makedirs(DRIVE_DIR, exist_ok=True)

# What we keep on Drive: adapters, all results and traces, report files, the trace bundle,
# the training data, and the error-label files.
SYNC_DIRS  = ["adapters", "results", "traces", "report", "submission"]
SYNC_FILES = ["data_sft.jsonl", "data_sft.dpo_seed.jsonl", "data_dpo.jsonl",
              "ERRORS.csv", "ERRORS_all_candidates.csv"]

def sync_to_drive():
    """Copy our work from the Colab disk to Drive (adds and overwrites files, never deletes)."""
    for d in SYNC_DIRS:
        if os.path.isdir(d):
            shutil.copytree(d, f"{DRIVE_DIR}/{d}", dirs_exist_ok=True)
    for f in SYNC_FILES:
        if os.path.exists(f):
            shutil.copy2(f, f"{DRIVE_DIR}/{f}")
    print("synced to", DRIVE_DIR)

def restore_from_drive():
    """After a disconnect: copy what Drive already has back onto the fresh Colab disk."""
    for d in SYNC_DIRS:
        if os.path.isdir(f"{DRIVE_DIR}/{d}"):
            shutil.copytree(f"{DRIVE_DIR}/{d}", d, dirs_exist_ok=True)
    for f in SYNC_FILES:
        if os.path.exists(f"{DRIVE_DIR}/{f}") and not os.path.exists(f):
            shutil.copy2(f"{DRIVE_DIR}/{f}", f)

restore_from_drive()
# Resume: if the final adapter came back from Drive, training already finished -> skip it.
SKIP_TRAINING = os.path.exists(f"{ADAPTER}/adapter_config.json")
print("SKIP_TRAINING =", SKIP_TRAINING)
''')

code(r'''
!pip install -q -r requirements-train.txt
''')

code(r'''
import sys, json, yaml, inspect, random, time
sys.path.insert(0, ".")
cfg = yaml.safe_load(open("harness/config.yaml"))
T = cfg["training"]
BASE = cfg["model"]["base_model"]
SEED = cfg["seeds"][0]
print("base model:", BASE)
print("training budget:", T)
import torch
assert torch.cuda.is_available(), "No GPU: choose Runtime > Change runtime type > T4 GPU"
GPU_NAME = torch.cuda.get_device_name(0)
print("GPU:", GPU_NAME)
os.makedirs("report/figures", exist_ok=True)
''')

# ====================================================================== 2. SFT data
md(r"""
## 2. Build training data in the chatbot's exact prompt format, and check for leakage

`harness.build_sft_data` also writes `data_sft.dpo_seed.jsonl` (the same prompts with the correct
reply), which section 5 turns into DPO pairs.
""")

code(r'''
!python -m harness.build_sft_data --out data_sft.jsonl
!python -m harness.leakage_check data_sft.jsonl
sync_to_drive()
''')

code(r'''
from datasets import Dataset
rows = [json.loads(l) for l in open("data_sft.jsonl", encoding="utf-8")]
# prompt-completion format: the loss is computed only on the answer, not on the long prompt
sft_ds = Dataset.from_list([{"prompt": r["messages"][:-1], "completion": [r["messages"][-1]]} for r in rows])
sft_ds = sft_ds.shuffle(seed=SEED)
print(sft_ds)
print(rows[0]["messages"][-1]["content"])
''')

# ====================================================================== 3. model
md(r"""
## 3. Load the base model in 4-bit and set up LoRA
""")

code(r'''
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

def load_base():
    m = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto",
                                             torch_dtype=torch.float16)
    m.config.use_cache = False
    return m

lora = LoraConfig(r=T["lora_r"], lora_alpha=T["lora_alpha"], lora_dropout=T["lora_dropout"],
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")

def make_args(cls, **kw):
    """Pass only the settings this TRL version knows (names changed between versions)."""
    names = set(getattr(cls, "__dataclass_fields__", {})) or set(inspect.signature(cls).parameters)
    if "max_length" not in names and "max_seq_length" in names and "max_length" in kw:
        kw["max_seq_length"] = kw.pop("max_length")
    dropped = [k for k in kw if k not in names]
    if dropped:
        print("note: this TRL version ignores", dropped)
    return cls(**{k: v for k, v in kw.items() if k in names})

def make_trainer(cls, **kw):
    params = inspect.signature(cls.__init__).parameters
    if "processing_class" not in params and "processing_class" in kw:
        kw["tokenizer"] = kw.pop("processing_class")
    return cls(**kw)
''')

# ====================================================================== 4. SFT
md(r"""
## 4. Supervised fine-tuning (first stage of A2)
""")

code(r'''
from trl import SFTConfig, SFTTrainer
import matplotlib.pyplot as plt

sft_minutes, sft_history = None, []
if SKIP_TRAINING:
    print("SKIP_TRAINING: the adapters came back from Drive, SFT is not run again")
else:
    model = load_base()
    sft_args = make_args(SFTConfig,
        output_dir="outputs/sft", num_train_epochs=T["epochs"], learning_rate=T["learning_rate"],
        per_device_train_batch_size=1, gradient_accumulation_steps=8, lr_scheduler_type="cosine",
        warmup_ratio=0.03, logging_steps=10, save_strategy="no", fp16=True, bf16=False,
        gradient_checkpointing=True, max_length=T["max_seq_len"], completion_only_loss=True,
        seed=SEED, report_to="none")
    trainer = make_trainer(SFTTrainer, model=model, args=sft_args, train_dataset=sft_ds,
                           processing_class=tok, peft_config=lora)
    t0 = time.time()
    trainer.train()
    sft_minutes = (time.time() - t0) / 60
    sft_history = trainer.state.log_history          # every logged step: loss, learning rate, ...
    trainer.model.save_pretrained("adapters/a1")
    tok.save_pretrained("adapters/a1")
    print(f"SFT done in {sft_minutes:.1f} min on {GPU_NAME} -> adapters/a1")
    sync_to_drive()                                   # keep the SFT adapter safe on Drive
''')

code(r'''
if not SKIP_TRAINING:
    hist = [h for h in sft_history if "loss" in h]
    plt.figure()
    plt.plot([h["step"] for h in hist], [h["loss"] for h in hist])
    plt.xlabel("step"); plt.ylabel("training loss"); plt.title("SFT training loss")
    plt.savefig("report/figures/sft_loss.png", dpi=150, bbox_inches="tight"); plt.show()
''')

# ====================================================================== 5. DPO
md(r"""
## 5. DPO on top of SFT, with hard negatives

Each pair has the same prompt, a **chosen** answer (the correct one from the training split) and a
**rejected** answer. Instead of the starter's random wrong section, `agent/train/build_dpo_pairs.py`
makes **hard negatives** that look almost right (seed 13, balanced mix, counts printed):

- `near_miss`: neighbouring section of the same Act (PPC-406 -> PPC-405), text changed to match;
- `retrieved_distractor`: another document that is in the prompt's DOCUMENTS but is not gold;
- `wrong_act`: same section number in another Act (PPC-73 -> CA-73);
- `fabricated`: an id that does not exist in the corpus (PPC-406A, PPC-517, SHC-404881);
- `confident_when_unsure`: for "I am not sure" turns, a confident answer citing a retrieved document (E6);
- `abstain_when_answerable`: for every 10th answerable turn, "I am not sure" with no citations (E7).

Full rules and counts: `agent/train/README.md`. Put a short version in `MODEL_CARD.md`.
""")

code(r'''
!python -m agent.train.build_dpo_pairs --seeds data_sft.dpo_seed.jsonl --out data_dpo.jsonl
!python -m harness.leakage_check data_sft.jsonl data_dpo.jsonl
sync_to_drive()
''')

code(r'''
from collections import Counter
dpo_rows = [json.loads(l) for l in open("data_dpo.jsonl", encoding="utf-8")]
neg_counts = Counter(r["neg_type"] for r in dpo_rows)
print(len(dpo_rows), "preference pairs:", dict(neg_counts))
# DPO needs only these three columns; neg_type is just for our own counts.
pairs = [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in dpo_rows]
''')

code(r'''
dpo_minutes, dpo_history = None, []
if SKIP_TRAINING:
    print("SKIP_TRAINING: adapters/a2 came back from Drive, DPO is not run again")
else:
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer
    del model, trainer; torch.cuda.empty_cache()
    base = load_base()
    model = PeftModel.from_pretrained(base, "adapters/a1", is_trainable=True)
    dpo_ds = Dataset.from_list(pairs).shuffle(seed=SEED)
    dpo_args = make_args(DPOConfig,
        output_dir="outputs/dpo", num_train_epochs=1, learning_rate=T["dpo_learning_rate"], beta=T["dpo_beta"],
        per_device_train_batch_size=1, gradient_accumulation_steps=8, logging_steps=10, save_strategy="no",
        fp16=True, bf16=False, gradient_checkpointing=True, max_length=T["max_seq_len"],
        max_prompt_length=T["max_seq_len"] - 256, seed=SEED, report_to="none")
    # ref_model=None: TRL uses the model with the adapter switched off as the reference.
    dpo = make_trainer(DPOTrainer, model=model, ref_model=None, args=dpo_args, train_dataset=dpo_ds,
                       processing_class=tok)
    t0 = time.time(); dpo.train(); dpo_minutes = (time.time() - t0) / 60
    dpo_history = dpo.state.log_history
    dpo.model.save_pretrained(ADAPTER); tok.save_pretrained(ADAPTER)
    print(f"DPO done in {dpo_minutes:.1f} min on {GPU_NAME} -> {ADAPTER}")
    sync_to_drive()                                   # from now on a disconnect skips training
''')

code(r'''
if not SKIP_TRAINING:
    # reward margin = how much more the model prefers the chosen answer than the rejected one
    hist = [h for h in dpo_history if "rewards/margins" in h]
    if hist:
        plt.figure()
        plt.plot([h["step"] for h in hist], [h["rewards/margins"] for h in hist])
        plt.xlabel("step"); plt.ylabel("reward margin"); plt.title("DPO reward margin")
        plt.savefig("report/figures/dpo_margin.png", dpi=150, bbox_inches="tight"); plt.show()
    hist = [h for h in dpo_history if "loss" in h]
    if hist:
        plt.figure()
        plt.plot([h["step"] for h in hist], [h["loss"] for h in hist])
        plt.xlabel("step"); plt.ylabel("DPO loss"); plt.title("DPO training loss")
        plt.savefig("report/figures/dpo_loss.png", dpi=150, bbox_inches="tight"); plt.show()
''')

code(r'''
# report/training_log.json: everything MODEL_CARD.md and the paper need about training.
def last(history, key):
    """The last logged value of `key` (e.g. the final loss), or None."""
    values = [h[key] for h in history if key in h]
    return values[-1] if values else None

if SKIP_TRAINING:
    if os.path.exists("report/training_log.json"):
        print(open("report/training_log.json").read())
else:
    import trl, transformers, peft
    log = {
        "group": GROUP, "train_type": TRAIN_TYPE, "base_model": BASE, "gpu": GPU_NAME,
        "seed": SEED, "settings": T,
        "sft": {"examples": len(rows), "epochs": T["epochs"], "minutes": round(sft_minutes, 1),
                "final_loss": last(sft_history, "loss"), "mean_train_loss": last(sft_history, "train_loss")},
        "dpo": {"pairs": len(pairs), "neg_type_counts": dict(neg_counts), "epochs": 1,
                "beta": T["dpo_beta"], "learning_rate": T["dpo_learning_rate"],
                "minutes": round(dpo_minutes, 1), "final_loss": last(dpo_history, "loss"),
                "final_reward_margin": last(dpo_history, "rewards/margins"),
                "final_reward_accuracy": last(dpo_history, "rewards/accuracies"),
                "mean_train_loss": last(dpo_history, "train_loss")},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__},
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    with open("report/training_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))
    sync_to_drive()
''')

# ====================================================================== 6. quick check
md(r"""
## 6. Quick check of the adapter in the chatbot (10 sessions)

This uses the group id `G25CHECK`, so its short run never counts as (or blocks) a real G25 result.
To share the adapter on Hugging Face instead of Drive, see the commented lines.
""")

code(r'''
for n in [n for n in ("model", "base", "trainer", "dpo") if n in globals()]:
    del globals()[n]
torch.cuda.empty_cache()
!python -m harness.evaluate --group {GROUP}CHECK --memory M0 --adapter {TRAIN_TYPE} --adapter-path {ADAPTER} --split dev --limit 10
# Optional, Hugging Face (create a write token at huggingface.co/settings/tokens):
# from huggingface_hub import login; login()
# from peft import PeftModel
# PeftModel.from_pretrained(load_base(), ADAPTER).push_to_hub(f"<your-hf-user>/qanoonarena-{GROUP}-{TRAIN_TYPE}", private=True)
print("Adapter on Drive:", f"{DRIVE_DIR}/{ADAPTER}", "-> put the share link in MODEL_CARD.md")
''')

# ====================================================================== 7. Step 5
md(r"""
## 7. Step 5: four versions x three seeds on dev

One cell per run (12 cells), so a disconnect loses at most one run. Each cell skips itself when
`results/G25_<config>_dev_s<seed>.json` already exists, and copies everything to Drive afterwards.
The baseline M0+A0 runs first, because the efficiency score of the other versions is measured
against the baseline's tokens for the same seed.

If the memory code changed after you cloned, run `!git pull` first.
""")

code(r'''
def result_exists(config, seed, group=GROUP):
    return os.path.exists(f"results/{group}_{config}_dev_s{seed}.json")

def show(config, seed, group=GROUP):
    """Print the main scores of one run, or a warning if the run failed."""
    fp = f"results/{group}_{config}_dev_s{seed}.json"
    if not os.path.exists(fp):
        print("MISSING:", fp, "- the run failed, read the output above")
        return
    s = json.load(open(fp))["summary"]
    print(f"{group} {config} seed {seed}: " + "  ".join(
        f"{k} {s.get(k, 0):.3f}" for k in ("score", "accuracy", "citation_f1", "memory_recall", "tokens_per_turn")))
''')

VERSIONS = [  # (config id, memory, adapter, what the version is)
    ("M0+A0", "M0", "A0", "Version 1: baseline"),
    ("M2+A0", "M2", "A0", "Version 2: memory only"),
    ("M0+A2", "M0", "A2", "Version 3: training only"),
    ("M2+A2", "M2", "A2", "Version 4: memory and training"),
]
for config, mem, adapter, label in VERSIONS:
    for seed in (13, 42, 2026):
        extra = " --adapter-path {ADAPTER}" if adapter != "A0" else ""
        code(f'''
# {label} ({config}), seed {seed}
if result_exists("{config}", {seed}):
    print("already done, skipping")
else:
    !python -m harness.evaluate --group {{GROUP}} --memory {mem} --adapter {adapter}{extra} --split dev --seed {seed}
show("{config}", {seed})
sync_to_drive()
''')

# ====================================================================== 8. memory experiment
md(r"""
## 8. Memory experiment: how many facts should M2 read per turn?

`agent/memory/m2_facts.py` reads the env var `QA_M2_MAX_FACTS` (default 12) to cap the facts
put into the prompt each turn. We run M2+A0, seed 13, on dev with 4 and 24 facts, under the
separate group ids `G25X4` and `G25X24` so the main G25 results are never overwritten. The
default (12) is the main `G25` M2+A0 seed-13 run from section 7.
""")

code(r'''
if result_exists("M2+A0", 13, group="G25X4"):
    print("already done, skipping")
else:
    !QA_M2_MAX_FACTS=4 python -m harness.evaluate --group G25X4 --memory M2 --adapter A0 --split dev --seed 13
show("M2+A0", 13, group="G25X4")
sync_to_drive()
''')

code(r'''
if result_exists("M2+A0", 13, group="G25X24"):
    print("already done, skipping")
else:
    !QA_M2_MAX_FACTS=24 python -m harness.evaluate --group G25X24 --memory M2 --adapter A0 --split dev --seed 13
show("M2+A0", 13, group="G25X24")
sync_to_drive()
''')

code(r'''
# Compare 4 / 12 / 24 facts. The composite score is recomputed with harness.metrics.aggregate
# against the SAME baseline tokens (G25 M0+A0 seed 13), so the efficiency part is comparable.
import csv
from harness.metrics import aggregate
base_tok = json.load(open("results/G25_M0+A0_dev_s13.json"))["summary"]["tokens_per_turn"]
runs = {4: "G25X4", 12: "G25", 24: "G25X24"}
memory_experiment = {}
for n_facts, group in runs.items():
    fp = f"results/{group}_M2+A0_dev_s13.csv"
    if not os.path.exists(fp):
        print("missing", fp); continue
    rows_n = list(csv.DictReader(open(fp, encoding="utf-8")))
    agg = aggregate(rows_n, cfg["scoring"]["weights"], base_tok)
    mem_tok = sum(int(r["mem_tokens"]) for r in rows_n) / len(rows_n)
    memory_experiment[n_facts] = {k: agg[k] for k in ("score", "accuracy", "citation_f1", "memory_recall",
                                                      "tokens_per_turn")} | {"mem_tokens_per_turn": mem_tok}
    print(f"{n_facts:>2} facts: " + "  ".join(f"{k} {v:.3f}" for k, v in memory_experiment[n_facts].items()))
with open("report/memory_experiment.json", "w") as f:
    json.dump(memory_experiment, f, indent=2)

if memory_experiment:
    xs = sorted(memory_experiment)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(xs, [memory_experiment[x]["memory_recall"] for x in xs], "o-", label="memory recall")
    ax[0].plot(xs, [memory_experiment[x]["accuracy"] for x in xs], "s-", label="accuracy")
    ax[0].set_xlabel("QA_M2_MAX_FACTS"); ax[0].set_xticks(xs); ax[0].legend(); ax[0].set_title("Quality")
    ax[1].plot(xs, [memory_experiment[x]["mem_tokens_per_turn"] for x in xs], "o-")
    ax[1].set_xlabel("QA_M2_MAX_FACTS"); ax[1].set_xticks(xs); ax[1].set_title("Memory tokens per turn")
    plt.tight_layout(); plt.savefig("report/figures/memory_max_facts.png", dpi=150, bbox_inches="tight"); plt.show()
sync_to_drive()
''')

# ====================================================================== 9. smoke
md(r"""
## 9. Automatic test: accept the smoke score

Stores the smoke score of M2+A0 (real model, and the mock backend that GitHub checks) in
`results/accepted_smoke.json`. Commit that file.
""")

code(r'''
!python -m harness.smoke --group {GROUP} --memory M2 --adapter A0 --accept
!python -m harness.smoke --group {GROUP} --memory M2 --adapter A0 --backend mock --accept
sync_to_drive()
''')

# ====================================================================== 10. summary
md(r"""
## 10. The 2 x 2 table, traces, dashboard and error labels
""")

code(r'''
!python -m harness.summarize --group {GROUP} --split dev
''')

code(r'''
!python -m harness.summarize --group {GROUP} --split dev --latex > report/table_2x2.tex
print(open("report/table_2x2.tex").read())
sync_to_drive()
''')

code(r'''
!python -m harness.trace_export --group {GROUP} --split dev
sync_to_drive()
''')

code(r'''
!python -m agent.tools.dashboard --group {GROUP} --split dev
sync_to_drive()
''')

code(r'''
!python -m agent.tools.label_errors --group {GROUP} --split dev --n 60
sync_to_drive()
''')

# ====================================================================== 11. submit
md(r"""
## 11. What to download and submit

Everything below is also in Google Drive under `MyDrive/qanoonarena/G25/`.

| What | Where | Goes to |
| --- | --- | --- |
| 12 dev runs (`.csv`, `.pred.jsonl`, `.json`) | `results/G25_*_dev_s*` | commit unchanged in `results/` |
| accepted smoke scores | `results/accepted_smoke.json` | commit |
| trace bundle | `submission/G25_traces_dev.jsonl.gz` | commit / submit |
| trained adapter | `adapters/a2` (and the SFT stage `adapters/a1`) | Drive or Hugging Face link in `MODEL_CARD.md` |
| training log (settings, GPU, minutes, final losses) | `report/training_log.json` | numbers for `MODEL_CARD.md` and the paper |
| training plots | `report/figures/sft_loss.png`, `dpo_loss.png`, `dpo_margin.png` | `MODEL_CARD.md` and the paper |
| 2 x 2 table | `report/table_2x2.tex` | paper |
| memory-size experiment | `report/memory_experiment.json`, `report/figures/memory_max_facts.png`, `results/G25X4_*`, `results/G25X24_*` | `MEMORY.md` and the paper |
| dashboard | `report/dashboard.html`, `report/figures/dashboard.png` (take a screenshot too) | report |
| error labels | `ERRORS.csv` (suggested codes: check every row by hand and rewrite the notes) | commit |
| DPO pairs | `data_dpo.jsonl` (rebuild with the commands in `agent/train/README.md`) | describe in `MODEL_CARD.md` |

Later, in the competition window, run the secret test with `--split test --questions secret_test_questions.jsonl --all-seeds`
for our versions and export with `python -m harness.trace_export --group G25 --split test`.
""")


# ====================================================================== write + check
def check(path: Path) -> None:
    """The file must be valid JSON, and every code cell valid Python once shell lines are set aside."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).split("\n")
        # a Colab shell line (!pip ..., %cd ...) becomes "pass" with the same indentation
        python = [line[: len(line) - len(line.lstrip())] + "pass"
                  if line.lstrip().startswith(("!", "%")) else line for line in lines]
        try:
            ast.parse("\n".join(python))
        except SyntaxError as e:
            raise SystemExit(f"cell {i} is not valid Python: {e}")
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    print(f"OK: {path} loads as JSON, {len(nb['cells'])} cells, {n_code} code cells are valid Python")


def main():
    nb = {
        "cells": cells,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    check(OUT)


if __name__ == "__main__":
    main()
