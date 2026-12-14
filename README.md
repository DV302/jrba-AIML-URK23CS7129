
# Malligai Fibernet – Churn Prediction & Support Ticket Classifier

**Student:** V. Devesh  
**Register Number:** URK23CS7129  
**Repository:** `jrba-aiml-URK23CS7129` (lowercase: `jrba-aiml-urk23cs7129`)

Practical AI/ML assessment project for Malligai Fibernet (MFN), a regional broadband provider in Madurai. The project cleans billing/customer data, builds and audits churn prediction models (including leakage and fairness checks), classifies English/Tanglish support tickets with a human-review fallback, and validates helper utilities with automated tests.

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Commands

Run all commands from the top folder of the repository:

| Command | Purpose | Output |
| :--- | :--- | :--- |
| `python prep.py [path]` | Load and clean `data/customers.csv` (8 cleaning rules) and generate EDA charts | Prints summary counts; writes `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | Train and evaluate baseline, logistic regression, balanced logistic, decision tree, and leakage experiment; check group fairness | Prints model metrics, 5-fold CV F1, and fairness report; writes `out/metrics.json` |
| `python tickets.py "<ticket text>"` | Train TF-IDF + Multinomial Naive Bayes classifier on `data/tickets.csv` and predict ticket category or route low-confidence tickets to human support | Prints `<category> (<p>)` or `needs_human (<p>) - send to a support agent` |

## Running Tests

```bash
python -m pytest -v
```

# jrba-AIML-URK23CS7129
JRBA Section B Practical Assessment - AI/ML Developer
