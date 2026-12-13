# LLM Security Guardrails & Prompt Injection Firewall

An enterprise AI Engineering security gateway built with **Python**, **Scikit-Learn (Calibrated TF-IDF Classifier)**, **Matplotlib**, and **Streamlit** that inspects incoming prompts for **prompt injection, roleplay jailbreaks, and system-prompt extraction** prior to inference and redacts **sensitive PII and API credentials** from model outputs in real time.

🚀 **Live Demo:** [Try the LLM Guardrails Firewall Here](https://oscar-llm-guardrails.streamlit.app/)

## Two-Stage LLM Security Architecture
```mermaid
flowchart LR
    A["Incoming User Prompt"] --> B["Input Guardrail<br/>Calibrated TF-IDF + Adversarial Regex"]
    B -->|Risk >= Threshold| C["BLOCKED<br/>Pre-Inference Rejection"]
    B -->|Risk < Threshold| D["LLM Inference Payload"]
    D --> E["Output Guardrail<br/>PII & Secret Key Redaction"]
    E --> F["ALLOW or SANITIZED Response"]
```

## Project Structure
* `src/guardrails_engine.py` — Trains a sigmoid-calibrated `LogisticRegression` classifier on sublinear TF-IDF word n-grams combined with deterministic adversarial pattern detectors (`Instruction Override`, `System Prompt Extraction`, `Control Token Spoofing`, `Roleplay Jailbreak`) and enforces post-inference regex redaction for API secrets, emails, credit cards, and national IDs.
* `app.py` — Interactive Streamlit security console featuring preset adversarial attack tests, adjustable risk thresholds, threat score decomposition charts, and audit logs.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Hybrid ML + Heuristic Input Defense:** Combines calibrated probabilistic classification with deterministic signature matching so both novel paraphrases and known jailbreak control tokens (`<<SYS>>`, `[INST]`, `DAN`) are intercepted.
* **Zero-Leakage Output Sanitization:** Automatically masks exposed credentials (`sk-...`, `AKIA...`, `ghp_...`) and personal identifiers before responses reach end users.
* **Configurable Policy Thresholding:** Enables security teams to tune false-positive vs. false-negative tolerance dynamically for high-compliance enterprise deployments.

<img width="935" height="412" alt="image" src="https://github.com/user-attachments/assets/6d310408-790f-413a-bf7e-59ad8947a004" />
