
# 🛡️ Insurance Fraud Agents

##  Project Overview
This repository contains an academic multi-agent system designed to audit car insurance claims. The core problem this project solves is that insurance fraud costs companies billions of dollars annually. Traditional manual review is slow and prone to human error, while simple machine learning models often lack context. 

To solve this, we designed a **Decentralised Insurance Fraud Detection** system. Instead of relying on a single model, the system combines three independent sources of evidence:
1. **Visual Evidence:** The damage photo of the vehicle.
2. **Textual Evidence:** The written claim report by the policyholder.
3. **Structured Evidence:** The tabular data containing the 32 policy and claim fields (e.g., age, deductible, driver rating).

A deterministic decision layer merges the outputs of all three agents. The system returns `NORMAL`, `REVIEW`, or `INSUFFICIENT_EVIDENCE`, along with the exact reasons. 

**Crucial Context:** This system is designed as a **triage tool**, not an automated judge. It prioritises suspicious claims for human review and does not make final fraud determinations. It is built to "fail safe"—if an agent cannot run, it returns an `unavailable` status rather than inventing a value.

---

##  Live Demo & Teacher Instructions

**You can access the deployed Streamlit interface here:**
 **[https://insurance-fraud-agents.streamlit.app/](https://insurance-fraud-agents.streamlit.app/)**

> ⚠️ **IMPORTANT INSTRUCTIONS FOR THE TEACHER / REVIEWER:**
> The interface is deployed on the Streamlit Cloud. However, to protect privacy and avoid API costs, the **Text Agent (Transformer)** uses a local Large Language Model (LLM) via Ollama.
> 
> **To test the Text Agent on the Live Demo, you MUST:**
> 1. Install [Ollama](https://ollama.com/) on your computer.
> 2. Run the command `ollama pull qwen2.5:3b` in your terminal.
> 3. Keep Ollama running in the background.
> 
> *If Ollama is not running locally, the interface will still load and work perfectly for the CNN (image) and Random Forest (tabular) agents. The decision rules will still function, but the Text Agent panel will display `unavailable`. Nothing is ever invented.*

---

##  Architecture

The system uses a "Blackboard" architecture. Each agent writes its findings to a central blackboard, and a deterministic decision layer reads the blackboard to make the final call.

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
