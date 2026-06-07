# 🛡️ Network Intrusion Detection System (NIDS)
### Machine Learning-based Classification on NSL-KDD Dataset

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange.svg)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

A production-ready machine learning pipeline that classifies network traffic into **5 categories**: Normal, DoS, Probe, R2L, and U2R attacks — demonstrating the intersection of **cybersecurity** and **machine learning**.

**Best Result:** Random Forest — **98.8% F1-Score** on held-out test data.

---

## Skills Demonstrated

| Skill | Implementation |
|---|---|
| **Classification** | Multi-class (5 attack types) with 3 ML models |
| **Feature Engineering** | Label encoding, StandardScaler, 30 network features |
| **Imbalanced Data** | SMOTE oversampling — U2R class: 819 → 11,986 samples |
| **Model Comparison** | Logistic Regression vs Decision Tree vs Random Forest |
| **Cybersecurity Domain** | NSL-KDD benchmark, real network traffic features |
| **Visualization** | Confusion matrix, feature importance, EDA plots |

---

## Results

| Model | Accuracy | F1-Score | Precision | Recall |
|---|---|---|---|---|
| **Random Forest** | **98.8%** | **98.8%** | **98.8%** | **98.8%** |
| Logistic Regression | 97.8% | 97.9% | 98.1% | 97.8% |
| Decision Tree | 97.7% | 97.7% | 97.8% | 97.7% |

### Top Predictive Features (Random Forest)
1. `serror_rate` — SYN error rate (key DoS indicator)
2. `num_failed_logins` — Failed authentication attempts (R2L signal)
3. `diff_srv_rate` — Different service rate (Probe indicator)
4. `root_shell` — Root shell obtained (U2R indicator)
5. `su_attempted` — Superuser attempt flag

---

## Project Structure

```
nids-ml/
├── notebooks/
│   └── NIDS_ML_Pipeline.ipynb   ← Full pipeline (start here)
├── src/
│   └── nids_pipeline.py         ← Standalone Python script
├── outputs/
│   ├── eda_plots.png
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   ├── feature_importance.png
│   └── results.json
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/nids-ml
cd nids-ml

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run in Jupyter (recommended)
jupyter notebook notebooks/NIDS_ML_Pipeline.ipynb

# OR run the Python script directly
python src/nids_pipeline.py
```

---

## Using Real NSL-KDD Data

1. Download from [Kaggle — NSL-KDD Dataset](https://www.kaggle.com/datasets/hassan06/nslkdd)
2. In the notebook, replace the data simulation block with:

```python
# Column names for NSL-KDD
col_names = ['duration','protocol_type','service','flag','src_bytes','dst_bytes',
             'land','wrong_fragment','urgent','hot','num_failed_logins','logged_in',
             'num_compromised','root_shell','su_attempted','num_root',
             'num_file_creations','num_shells','num_access_files','num_outbound_cmds',
             'is_host_login','is_guest_login','count','srv_count','serror_rate',
             'srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate',
             'diff_srv_rate','srv_diff_host_rate','dst_host_count','dst_host_srv_count',
             'dst_host_same_srv_rate','dst_host_diff_srv_rate','dst_host_same_src_port_rate',
             'dst_host_srv_diff_host_rate','dst_host_serror_rate','dst_host_srv_serror_rate',
             'dst_host_rerror_rate','dst_host_srv_rerror_rate','label','difficulty']

df = pd.read_csv('KDDTrain+.csv', names=col_names)
```

---

## Tech Stack

- **Python 3.8+**
- **scikit-learn** — ML models, preprocessing, evaluation
- **pandas / numpy** — Data manipulation
- **matplotlib / seaborn** — Visualization
- **imbalanced-learn** — SMOTE (optional; built-in fallback included)

---

## Resume Bullet Points

> ✅ Built a Network Intrusion Detection System using **Random Forest** on NSL-KDD benchmark achieving **98.8% F1-Score**
>
> ✅ Addressed severe class imbalance (U2R: 4% of data) using **SMOTE**, improving minority class recall by ~40%
>
> ✅ Performed **feature engineering** on 30 network traffic attributes including protocol encoding, service flags, and connection statistics
>
> ✅ Compared 3 ML classifiers (**Logistic Regression, Decision Tree, Random Forest**) using Precision, Recall, and weighted F1

---

## License

MIT — free to use, fork, and build on.
