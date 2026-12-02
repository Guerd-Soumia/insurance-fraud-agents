# Insurance Fraud Agents

Multi-agent system that audits car insurance claims using three kinds of evidence: **the photo**, **the written report** and **the policy/claim data**. A rule-based decision layer combines them and answers `NORMAL`, `REVIEW` or `INSUFFICIENT_EVIDENCE`, always with an explanation a human reviewer can read.

> Project 7: Decentralised Insurance Fraud Detection (Kaggle: Car Insurance Claim Fraud Detection + Vehicle Damage Image Dataset).

---

## How it works

```
                 +--------------+
 photo  -------> | ImageAgent   |  CNN (MobileNetV2)      -> damage severity (minor / moderate / severe)
                 +--------------+
 report -------> | TextAgent    |  local LLM (Ollama)     -> claimed severity + red flags (JSON)
                 +--------------+
 claim data ---> | TabularAgent |  Random Forest          -> fraud probability
                 +--------------+
                        |  (messages written to a shared Blackboard)
                        v
                 +--------------+
                 | decide()     |  deterministic rules, no LLM
                 +--------------+
                        |
                        v
        NORMAL  |  REVIEW  |  INSUFFICIENT_EVIDENCE   (+ flags, notes, full evidence)
```

**Design rules**

- Every agent returns an `unavailable` message with the reason if anything is missing or fails. Nothing is ever invented.
- The decision layer is plain Python: same input, same decision, every time.
- The Random Forest is the only model trained on real fraud labels, so it is the only one that can trigger a `REVIEW` alone.
- Photo and report are compared: a gap of 2 severity levels (e.g. report says *minor*, photo shows *severe*) raises a flag. A gap of 1 level is only a note, because the CNN confuses neighbouring levels often.
- Red flags written by the LLM are shown to the reviewer but never decide anything (small local models can hallucinate).
- The claim text is treated as untrusted input (prompt-injection safe prompt).

## Project structure

```
insurance-fraud-agents/
├── demo.py                    # analyse one claim from the command line
├── requirements.txt
├── src/
│   ├── pipeline.py            # Claim dataclass + analyze_claim()
│   ├── agents/
│   │   ├── base.py            # AgentMessage, Blackboard
│   │   ├── evidence.py        # ImageAgent, TextAgent, TabularAgent
│   │   └── decision.py        # rule-based decision layer
│   └── models/
│       ├── train_tabular.py   # trains the Random Forest
│       └── train_cnn.py       # trains the MobileNetV2 severity model
├── models/                    # trained models (tracked with Git LFS)
│   ├── rf_pipeline.pkl
│   ├── rf_threshold.json
│   └── cnn_severity.pt
├── reports/                   # metrics of each model (JSON)
├── tests/test_pipeline.py     # 15 tests, no model files or Ollama needed
└── data/raw/                  # datasets (NOT in Git, see below)
    ├── tabular/fraud_oracle.csv
    ├── images/data3a/{training,validation}/{01-minor,02-moderate,03-severe}
    └── text/{train,test}_claims.csv
```

## Installation

Requirements: Python 3.10+, [Git LFS](https://git-lfs.com), [Ollama](https://ollama.com) (only for the text agent).

```powershell
git clone https://github.com/Guerd-Soumia/insurance-fraud-agents.git
cd insurance-fraud-agents
git lfs pull                       # downloads the real model files

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull qwen2.5:3b             # model used by the text agent
```

Linux / macOS: activate with `source .venv/bin/activate`.

## Data

The datasets are not stored in Git (see `.gitignore`). Download them from Kaggle and place them like this:

| Data | Used by | Location |
|---|---|---|
| Car insurance claims (`fraud_oracle.csv`, 15 420 rows, 6% fraud) | Random Forest | `data/raw/tabular/` |
| Car damage images (3 severity classes, 1 383 train / 248 validation) | CNN | `data/raw/images/data3a/` |
| Claim text reports (`train_claims.csv`, `test_claims.csv`) | available for text experiments | `data/raw/text/` |

## Usage

### Analyse a claim

```powershell
python demo.py --image "data/raw/images/data3a/validation/03-severe/<file>.JPEG" `
               --description "The car was completely crushed in a head-on collision."
```

Output: the decision, the flags, a one-line summary per agent and the full JSON.

The demo uses a fixed sample row of claim data (`SAMPLE_TABULAR` in `demo.py`). That sample scores about 23.5%, just above the 23% threshold, so the demo returns `REVIEW`. Edit the sample values to see a `NORMAL` case.

### From Python

```python
from src.pipeline import Claim, analyze_claim

claim = Claim("C-001", "Small dent on the rear bumper.", "photo.jpg", {...})  # 32 tabular features
result = analyze_claim(claim)
print(result["decision"], result["flags"])
```

### Retrain the models

```powershell
python src/models/train_tabular.py          # ~1 min
python src/models/train_cnn.py --smoke      # quick check of the setup
python src/models/train_cnn.py              # full training, 6 epochs (~16 min on CPU)
```

### Tests

```powershell
python -m pytest -q
```

## Results

**Tabular fraud model: Random Forest** (20% stratified test set, 3 084 claims, threshold chosen by cross-validation on the train set only, F2 score to favour recall)

| Metric | Value |
|---|---|
| ROC-AUC | 0.836 |
| PR-AUC | 0.235 (random baseline 0.06) |
| Recall | 0.924 (171 of 185 frauds found) |
| Precision | 0.133 |

The model catches almost all frauds but also flags many honest claims (1 117 false positives). This is a deliberate trade-off: it is a **triage tool that decides which claims a human should look at**, not an automatic accuser.

**Damage severity CNN: MobileNetV2 (transfer learning)**, 6 epochs, validation set of 248 images

| Class | Precision | Recall | F1 |
|---|---|---|---|
| minor | 0.86 | 0.82 | 0.84 |
| moderate | 0.52 | 0.67 | 0.58 |
| severe | 0.78 | 0.64 | 0.70 |
| **accuracy** | | | **0.71** |

Most errors are between neighbouring classes (e.g. 33 severe photos predicted as moderate), which is why the decision layer only flags gaps of 2 levels.

## Limitations (please read)

- **The combined decision has no measured accuracy.** No public dataset links claim text, photo and policy data for the same claim, so the rules in `decision.py` are design choices, not a trained model.
- The CNN is trained on only ~1 400 images and reaches 71% accuracy; the *moderate* class is the weakest.
- The text agent depends on a small local LLM (`qwen2.5:3b`). It can misread a report; that is why its red flags are informational only.
- The tabular dataset is a known benchmark with a low fraud rate and limited signal (PR-AUC 0.23). Do not use these results as proof of real-world performance.
- This is an academic project, not a production system. Real fraud decisions must stay with a human.

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:3b` | model used by the text agent |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server address |

## Troubleshooting

- **`... is a Git LFS pointer, not the real model`**: run `git lfs pull`.
- **Text agent shows `unavailable`**: start Ollama (`ollama serve`) and check `ollama list` contains the model.
- **`ModuleNotFoundError: src`**: run commands from the project root.
