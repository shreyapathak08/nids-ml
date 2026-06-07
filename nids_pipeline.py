"""
Network Intrusion Detection System (NIDS) - ML Pipeline
Author: Your Name
Dataset: NSL-KDD (simulated for demo; replace with real dataset from Kaggle)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score,
    precision_score, recall_score, accuracy_score
)
import json, os

# Manual SMOTE implementation (no external dep needed)
def manual_smote(X, y, random_state=42):
    """Oversample minority classes to match majority class count."""
    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    X_res, y_res = [X.copy()], [y.copy()]
    for cls, cnt in zip(classes, counts):
        if cnt < max_count:
            X_cls = X[y == cls]
            needed = max_count - cnt
            idx = rng.randint(0, len(X_cls), needed)
            X_res.append(X_cls[idx])
            y_res.append(np.full(needed, cls))
    return np.vstack(X_res), np.concatenate(y_res)

# ─────────────────────────────────────────
# 1. SIMULATE NSL-KDD-LIKE DATASET
#    (Replace this with real NSL-KDD from Kaggle)
# ─────────────────────────────────────────

np.random.seed(42)

ATTACK_TYPES = ['normal', 'DoS', 'Probe', 'R2L', 'U2R']
PROTOCOLS    = ['tcp', 'udp', 'icmp']
SERVICES     = ['http', 'ftp', 'smtp', 'ssh', 'dns', 'telnet', 'pop3', 'imap']
FLAGS        = ['SF', 'S0', 'REJ', 'RSTO', 'RSTOS0', 'SH', 'OTH']

N = 25000
attack_probs = [0.60, 0.20, 0.10, 0.06, 0.04]   # imbalanced — realistic

labels = np.random.choice(ATTACK_TYPES, size=N, p=attack_probs)

def gen_feature(label):
    base = {
        'duration':         np.random.exponential(10),
        'protocol_type':    np.random.choice(PROTOCOLS),
        'service':          np.random.choice(SERVICES),
        'flag':             np.random.choice(FLAGS),
        'src_bytes':        np.random.exponential(5000),
        'dst_bytes':        np.random.exponential(3000),
        'land':             np.random.binomial(1, 0.01),
        'wrong_fragment':   np.random.poisson(0.1),
        'urgent':           np.random.poisson(0.01),
        'hot':              np.random.poisson(2),
        'num_failed_logins':np.random.poisson(0.1),
        'logged_in':        np.random.binomial(1, 0.7),
        'num_compromised':  np.random.poisson(0.5),
        'root_shell':       np.random.binomial(1, 0.02),
        'su_attempted':     np.random.binomial(1, 0.01),
        'num_root':         np.random.poisson(0.2),
        'num_file_creations': np.random.poisson(0.5),
        'num_shells':       np.random.poisson(0.1),
        'num_access_files': np.random.poisson(0.3),
        'count':            np.random.randint(1, 512),
        'srv_count':        np.random.randint(1, 512),
        'serror_rate':      np.random.beta(1, 9),
        'rerror_rate':      np.random.beta(1, 9),
        'same_srv_rate':    np.random.beta(5, 2),
        'diff_srv_rate':    np.random.beta(1, 5),
        'dst_host_count':   np.random.randint(1, 256),
        'dst_host_srv_count': np.random.randint(1, 256),
        'dst_host_same_srv_rate':  np.random.beta(5, 2),
        'dst_host_diff_srv_rate':  np.random.beta(1, 5),
        'dst_host_serror_rate':    np.random.beta(1, 9),
    }
    # Inject label-specific signal so models can actually learn
    if label == 'DoS':
        base['duration']      = np.random.exponential(0.5)
        base['src_bytes']     = np.random.exponential(500)
        base['count']         = np.random.randint(200, 512)
        base['serror_rate']   = np.random.beta(8, 2)
        base['flag']          = np.random.choice(['S0', 'REJ'])
    elif label == 'Probe':
        base['dst_host_count']= np.random.randint(200, 256)
        base['diff_srv_rate'] = np.random.beta(5, 2)
        base['serror_rate']   = np.random.beta(6, 4)
    elif label == 'R2L':
        base['logged_in']     = 0
        base['num_failed_logins'] = np.random.poisson(3)
        base['service']       = np.random.choice(['ftp', 'telnet', 'smtp'])
    elif label == 'U2R':
        base['root_shell']    = 1
        base['su_attempted']  = 1
        base['num_root']      = np.random.poisson(5)
    return base

rows = [gen_feature(l) for l in labels]
df = pd.DataFrame(rows)
df['label'] = labels
print(f"✅ Dataset generated: {df.shape[0]} rows × {df.shape[1]} cols")
print(df['label'].value_counts())


# ─────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────

os.makedirs('outputs', exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor('#0d1117')
for ax in axes: ax.set_facecolor('#161b22')

# Attack distribution
colors = ['#58a6ff','#f85149','#3fb950','#d29922','#bc8cff']
counts = df['label'].value_counts()
bars = axes[0].bar(counts.index, counts.values, color=colors, edgecolor='#30363d', linewidth=1.5)
axes[0].set_title('Attack Type Distribution', color='white', fontsize=13, pad=12)
axes[0].set_xlabel('Attack Type', color='#8b949e')
axes[0].set_ylabel('Count', color='#8b949e')
axes[0].tick_params(colors='#8b949e')
for spine in axes[0].spines.values(): spine.set_edgecolor('#30363d')
for bar, count in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                 f'{count:,}', ha='center', color='white', fontsize=9)

# Protocol distribution
proto_counts = df['protocol_type'].value_counts()
wedges, texts, autotexts = axes[1].pie(
    proto_counts.values, labels=proto_counts.index,
    autopct='%1.1f%%', colors=['#58a6ff','#3fb950','#d29922'],
    textprops={'color':'white'}, startangle=90
)
axes[1].set_title('Protocol Distribution', color='white', fontsize=13, pad=12)

# Src bytes by attack type (log scale)
for i, (attack, grp) in enumerate(df.groupby('label')):
    axes[2].hist(np.log1p(grp['src_bytes']), bins=40, alpha=0.6,
                 color=colors[i], label=attack, density=True)
axes[2].set_title('Log(src_bytes) by Attack Type', color='white', fontsize=13, pad=12)
axes[2].set_xlabel('log(1 + src_bytes)', color='#8b949e')
axes[2].set_ylabel('Density', color='#8b949e')
axes[2].tick_params(colors='#8b949e')
axes[2].legend(fontsize=8, facecolor='#21262d', labelcolor='white')
for spine in axes[2].spines.values(): spine.set_edgecolor('#30363d')

plt.tight_layout()
plt.savefig('outputs/eda_plots.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("✅ EDA plots saved")


# ─────────────────────────────────────────
# 3. PREPROCESSING & FEATURE ENGINEERING
# ─────────────────────────────────────────

df_model = df.copy()

# Encode categoricals
le = LabelEncoder()
for col in ['protocol_type', 'service', 'flag']:
    df_model[col] = le.fit_transform(df_model[col])

# Binary label for initial models (normal vs. attack)
df_model['binary_label'] = (df_model['label'] != 'normal').astype(int)

# Multi-class label
label_map = {'normal': 0, 'DoS': 1, 'Probe': 2, 'R2L': 3, 'U2R': 4}
df_model['multi_label'] = df_model['label'].map(label_map)

FEATURES = [c for c in df_model.columns if c not in ['label', 'binary_label', 'multi_label']]

X = df_model[FEATURES].values
y_binary = df_model['binary_label'].values
y_multi  = df_model['multi_label'].values

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_multi, test_size=0.2, random_state=42, stratify=y_multi
)

print(f"\n✅ Features: {len(FEATURES)}")
print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ─────────────────────────────────────────
# 4. HANDLE CLASS IMBALANCE WITH SMOTE
# ─────────────────────────────────────────

print("\n📊 Class distribution BEFORE SMOTE:")
unique, cnts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, cnts):
    print(f"   Class {u}: {c}")

X_train_sm, y_train_sm = manual_smote(X_train, y_train, random_state=42)

print("\n📊 Class distribution AFTER SMOTE:")
unique, cnts = np.unique(y_train_sm, return_counts=True)
for u, c in zip(unique, cnts):
    print(f"   Class {u}: {c}")


# ─────────────────────────────────────────
# 5. TRAIN & COMPARE MODELS
# ─────────────────────────────────────────

models = {
    'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=12, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}

results = {}
print("\n🚀 Training models...\n")

for name, model in models.items():
    model.fit(X_train_sm, y_train_sm)
    y_pred = model.predict(X_test)
    
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average='weighted')
    prec = precision_score(y_test, y_pred, average='weighted')
    rec  = recall_score(y_test, y_pred, average='weighted')
    
    results[name] = {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec,
                     'y_pred': y_pred, 'model': model}
    print(f"  ✅ {name}")
    print(f"     Accuracy:  {acc:.4f}")
    print(f"     F1-Score:  {f1:.4f}")
    print(f"     Precision: {prec:.4f}")
    print(f"     Recall:    {rec:.4f}\n")


# ─────────────────────────────────────────
# 6. CONFUSION MATRIX — BEST MODEL
# ─────────────────────────────────────────

best_name = max(results, key=lambda k: results[k]['f1'])
best_pred = results[best_name]['y_pred']
cm = confusion_matrix(y_test, best_pred)
class_names = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']

fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, ax=ax,
            linewidths=0.5, linecolor='#30363d',
            annot_kws={'color': 'white', 'fontsize': 11})
ax.set_title(f'Confusion Matrix — {best_name}', color='white', fontsize=14, pad=15)
ax.set_xlabel('Predicted Label', color='#8b949e', fontsize=11)
ax.set_ylabel('True Label', color='#8b949e', fontsize=11)
ax.tick_params(colors='#8b949e')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"✅ Confusion matrix saved (best model: {best_name})")


# ─────────────────────────────────────────
# 7. MODEL COMPARISON BAR CHART
# ─────────────────────────────────────────

metrics = ['accuracy', 'f1', 'precision', 'recall']
model_names = list(results.keys())
x = np.arange(len(metrics))
width = 0.25
bar_colors = ['#58a6ff', '#3fb950', '#d29922']

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

for i, (name, color) in enumerate(zip(model_names, bar_colors)):
    vals = [results[name][m] for m in metrics]
    bars = ax.bar(x + i * width, vals, width, label=name, color=color,
                  alpha=0.85, edgecolor='#30363d')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{v:.3f}', ha='center', va='bottom', color='white', fontsize=8)

ax.set_xticks(x + width)
ax.set_xticklabels([m.title() for m in metrics], color='#8b949e', fontsize=11)
ax.set_ylim(0, 1.1)
ax.set_ylabel('Score', color='#8b949e', fontsize=11)
ax.set_title('Model Comparison — All Metrics', color='white', fontsize=14, pad=15)
ax.tick_params(colors='#8b949e')
ax.legend(facecolor='#21262d', labelcolor='white', fontsize=10)
for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
ax.yaxis.grid(True, color='#30363d', alpha=0.5)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('outputs/model_comparison.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("✅ Model comparison saved")


# ─────────────────────────────────────────
# 8. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────

rf_model = results['Random Forest']['model']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1][:15]
top_features = [FEATURES[i] for i in indices]
top_values   = importances[indices]

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

colors_imp = plt.cm.Blues(np.linspace(0.4, 0.9, 15))[::-1]
bars = ax.barh(range(15), top_values[::-1], color=colors_imp[::-1], edgecolor='#30363d')
ax.set_yticks(range(15))
ax.set_yticklabels(top_features[::-1], color='#8b949e', fontsize=10)
ax.set_xlabel('Importance Score', color='#8b949e')
ax.set_title('Top 15 Feature Importances (Random Forest)', color='white', fontsize=13, pad=15)
ax.tick_params(colors='#8b949e')
for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
ax.xaxis.grid(True, color='#30363d', alpha=0.5)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('outputs/feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("✅ Feature importance saved")


# ─────────────────────────────────────────
# 9. SAVE RESULTS JSON (used by dashboard)
# ─────────────────────────────────────────

summary = {
    'best_model': best_name,
    'models': {
        name: {k: float(v) for k, v in r.items() if k not in ['y_pred', 'model']}
        for name, r in results.items()
    },
    'class_distribution': df['label'].value_counts().to_dict(),
    'dataset_size': int(N),
    'num_features': len(FEATURES),
    'smote_applied': True,
    'top_features': list(zip(top_features[:8], [float(v) for v in top_values[:8]])),
    'confusion_matrix': cm.tolist(),
    'class_names': class_names
}

with open('outputs/results.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("\n✅ Results JSON saved to outputs/results.json")
print(f"\n🏆 Best Model: {best_name} (F1 = {results[best_name]['f1']:.4f})")
print("\n📁 All outputs saved to ./outputs/")
