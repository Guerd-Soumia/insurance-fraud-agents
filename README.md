Got it. You want the **exact original text of your README** (with the 32 fields, etc.), but with **only the Live Demo section added**, and nothing else changed. 

Here is that exact code block. Just copy this and replace your current `README.md`:

```markdown
# Insurance Fraud Agents

A multi-agent system that audits car insurance claims by combining three independent sources of evidence: the **damage photo**, the **written claim report** and the **structured claim data**. A deterministic decision layer merges the evidence and returns `NORMAL`, `REVIEW` or `INSUFFICIENT_EVIDENCE`, together with the reasons behind the decision.

The system is designed as a **triage tool**: it prioritises claims for human review and does not make final fraud determinations.

## 🚀 Live Demo

**You can access the deployed Streamlit interface here:**
👉 **[https://insurance-fraud-agents.streamlit.app/](https://insurance-fraud-agents.streamlit.app/)**

> ⚠️ **Important Note for Testing the Live Demo:** 
> The interface is deployed on Streamlit Cloud, but the Text Agent (Transformer) uses a local Large Language Model for privacy. To test the LLM agent, you **must have [Ollama](https://ollama.com/) running on your computer** with the model pulled (`ollama pull qwen2.5:3b`). 
> 
> If Ollama is not running locally, the app will still work perfectly for the CNN and Random Forest agents, and the decision rules will still function, but the Text Agent will show as `unavailable`.

## Contents

- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Models and results](#models-and-results)
- [Decision rules](#decision-rules)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)

## Architecture

```mermaid
flowchart LR
    P[Damage photo] --> CA[CNN agent<br/>MobileNetV2]
    R[Claim report] --> TA[Transformer agent<br/>local LLM via Ollama]
    D[Claim data] --> RA[Random Forest agent]
    CA --> B[(Blackboard)]
    TA --> B
    RA --> B
    B --> DL[Decision layer<br/>deterministic rules]
    DL --> O[NORMAL / REVIEW /<br/>INSUFFICIENT_EVIDENCE]
```

| Agent | Input | Model | Output |
|---|---|---|---|
| `CNNAgent` | Photo of the vehicle | MobileNetV2 (transfer learning) | Damage severity: minor, moderate or severe, with class probabilities |
| `TransformerAgent` | Free-text claim report | Local transformer LLM (`qwen2.5:3b` via Ollama) | Claimed severity and any red flags, as validated JSON |
| `RandomForestAgent` | 32 policy and claim fields | Random Forest | Fraud probability |

Each agent lives in its own module under `src/agents/`.

Design principles:

- **Fail safe.** An agent that cannot run returns an `unavailable` status with the reason. No value is ever fabricated, and the decision layer reports what is missing.
- **Deterministic decisions.** The final decision is plain Python with no LLM involved: the same input always produces the same output.
- **Explainable evidence.** Every decision includes flags, notes and the full per-agent evidence as JSON.
- **Untrusted text.** The claim report is treated as untrusted input, and the LLM prompt instructs the model never to follow instructions found inside it.

## Quickstart

Requirements: Python 3.10 or later, [Git LFS](https://git-lfs.com) and, for the text agent, [Ollama](https://ollama.com).

```bash
git clone https://github.com/Guerd-Soumia/insurance-fraud-agents.git
cd insurance-fraud-agents
git lfs pull

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull qwen2.5:3b
python -m pytest -q                # 15 tests, no models or Ollama required
```

`requirements.txt` pins the exact versions used during development (Python 3.14, Windows).

### Data

The datasets are not stored in the repository. Download them from Kaggle and place them as follows:

| Dataset | Used for | Location |
|---|---|---|
| Car insurance claims (`fraud_oracle.csv`, 15,420 rows, 6.0% fraud) | Tabular model | `data/raw/tabular/` |
| Vehicle damage severity images (1,383 train / 248 validation) | Image model | `data/raw/images/data3a/` |
| Claim text reports (`train_claims.csv`, 674 rows, 73 fraud) | Text baseline | `data/raw/text/` |

Trained models are included in the repository (tracked with Git LFS), so the datasets are only needed to retrain.

## Usage

### Command line

The demo ships with three scenarios:

```bash
# Consistent claim: low-risk data, minor photo, minor report
python demo.py --case normal --image data/raw/images/data3a/validation/01-minor/0003.JPEG \
               --description "Small dent on the rear bumper."

# Suspicious claim: report says minor, photo shows severe, high-risk data
python demo.py --case review --image <path to a severe-damage photo> \
               --description "Just a tiny scratch on the bumper."

# No evidence supplied
python demo.py --case insufficient
```

Example output:

```
DECISION: REVIEW
Flags:
  - tabular fraud probability 23.5% reaches the threshold 23%
  - report claims minor damage but the photo shows severe

Evidence:
  cnn            [ok] photo shows severe damage (confidence 94%)
  transformer    [ok] report claims minor damage
  random_forest  [ok] fraud probability 23.5% (threshold 23%)
```

Add `--json` to print the complete structured result.

### Python API

```python
from src.pipeline import Claim, analyze_claim

claim = Claim(
    claim_id="C-001",
    description="Small dent on the rear bumper.",
    image_path="photo.jpg",
    tabular_features={...},          # the claim fields of fraud_oracle.csv, minus the target and policy number
)
result = analyze_claim(claim)

print(result["decision"])            # NORMAL | REVIEW | INSUFFICIENT_EVIDENCE
print(result["flags"], result["notes"], result["missing"])
```

### Retraining

```bash
python src/models/train_tabular.py   # Random Forest, about 1 minute
python src/models/train_cnn.py       # MobileNetV2, 6 epochs, about 16 minutes on CPU
python src/models/train_text.py      # text baseline, repeated cross-validation
```

## Models and results

### Tabular fraud model: Random Forest

Stratified 80/20 split (12,336 train / 3,084 test). The decision threshold was selected by 5-fold cross-validation on the training set only, maximising the F2 score to favour recall.

| Metric | Value |
|---|---|
| ROC-AUC | 0.836 |
| PR-AUC | 0.235 (random baseline: 0.060) |
| Recall | 0.924 (171 of 185 fraudulent claims) |
| Precision | 0.133 |
| Threshold | 0.23 |

The model is tuned for recall: it finds most fraudulent claims at the cost of many false alarms (1,117 of 2,899 legitimate claims flagged). This is acceptable for triage, where a human reviews every flagged claim, but not for automatic rejection.

### Image model: MobileNetV2

Fine-tuned for 6 epochs and evaluated on the 248-image validation set.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Minor | 0.86 | 0.82 | 0.84 | 82 |
| Moderate | 0.52 | 0.67 | 0.58 | 75 |
| Severe | 0.78 | 0.64 | 0.70 | 91 |
| **Accuracy** | | | **0.71** | 248 |

Most errors occur between neighbouring classes (for example, 33 severe photos predicted as moderate). The decision layer accounts for this by only flagging photo and report disagreements of two levels or more.

### Text model: Naive Bayes baseline

A TF-IDF and Naive Bayes classifier was evaluated with 5x5 repeated stratified cross-validation on the 674 training reports. The provided `test_claims.csv` contains no fraudulent claims, so it cannot be used for evaluation.

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Naive Bayes | 0.449 (± 0.084) | 0.126 (± 0.038) |
| Random baseline | 0.500 | 0.108 |

The report text carries no usable fraud signal in this dataset: performance is at the random baseline. The Naive Bayes model is therefore **not** part of the decision rules. The text agent instead uses an LLM to extract the claimed damage severity, which is cross-checked against the photo.

## Decision rules

The decision layer (`src/agents/decision.py`) applies three rules:

| Rule | Behaviour |
|---|---|
| Tabular probability | If the fraud probability reaches the saved threshold, add a flag. The Random Forest is the only model trained on real fraud labels. |
| CNN and transformer agreement | If the severity claimed in the report and the severity observed in the photo differ by two levels or more, add a flag. A one-level difference is recorded as a note only. |
| LLM red flags | Shown to the reviewer as notes and never used to decide, because small language models can invent them. |

The outcome is `REVIEW` if there is at least one flag, `NORMAL` if the tabular model ran and found none, and `INSUFFICIENT_EVIDENCE` otherwise.

## Project structure

```
.
├── demo.py                      Command-line demo with three scenarios
├── requirements.txt
├── src/
│   ├── pipeline.py              Claim dataclass and analyze_claim()
│   ├── agents/
│   │   ├── base.py              AgentMessage and Blackboard
│   │   ├── common.py            Helpers shared by the agents
│   │   ├── cnn_agent.py         CNNAgent: damage severity from the photo
│   │   ├── transformer_agent.py TransformerAgent: semantic analysis of the report
│   │   ├── random_forest_agent.py  RandomForestAgent: fraud probability
│   │   └── decision.py          Rule-based decision layer
│   └── models/
│       ├── train_tabular.py     Random Forest training
│       ├── train_cnn.py         MobileNetV2 training
│       └── train_text.py        Text baseline and cross-validation
├── models/                      Trained models (Git LFS)
├── reports/                     Metrics for each model (JSON)
├── tests/test_pipeline.py       Unit tests for agents and decision rules
└── data/raw/                    Datasets (not tracked)
```

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:3b` | Model used by the text agent |
| `OLLAMA_URL` | `http://localhost:11434` | Address of the Ollama server |

## Limitations

- **The combined decision has no measured accuracy.** No public dataset links the photo, report and policy data of the same claim, so the decision rules are design choices rather than a trained model.
- The image model reaches 71% accuracy on three classes and is weakest on the *moderate* class.
- The tabular model has low precision (13%), and the dataset is a benchmark with limited signal; its results should not be read as real-world performance.
- The text dataset has only 73 fraudulent claims and showed no learnable signal. The text agent relies on a small local LLM that can misread a report, which is why its red flags are informational only.
- This is an academic prototype. Fraud decisions must remain with a human reviewer.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `... is a Git LFS pointer, not the real model` | Run `git lfs pull` |
| Text agent reports `unavailable` | Start Ollama and check that `ollama list` shows `qwen2.5:3b` |
| `ModuleNotFoundError: src` | Run all commands from the project root |

## Author

Guerd Soumia. Academic project: *Decentralised Insurance Fraud Detection*.
```
