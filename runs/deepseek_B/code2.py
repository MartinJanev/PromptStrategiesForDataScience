import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, balanced_accuracy_score)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

cat_order = ["No Debt", "Mild", "Moderate", "Severe"]

# ---------------------------------------------------------------
# Figure 1 (unchanged): Target distribution -- kept to document the
# Severe-class sparsity (25 rows) that drives the reframing below.
# ---------------------------------------------------------------
# Figure 1
fig, ax = plt.subplots(figsize=(7, 4))
order = df["sleep_debt_category"].value_counts().index
sns.countplot(data=df, x="sleep_debt_category", order=order, ax=ax, palette="viridis")
ax.set_title("Figure 1: Distribution of sleep_debt_category")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width()/2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
plt.tight_layout(); plt.show()

# ---------------------------------------------------------------
# Figure 2 (unchanged): Numeric features vs target.
# ---------------------------------------------------------------
# Figure 2
num_feats = ["total_sleep_hours", "sleep_efficiency_pct", "sleep_onset_latency_min",
             "awakenings_count", "next_day_fatigue_score", "rem_sleep_pct", "deep_sleep_pct"]
fig, axes = plt.subplots(3, 3, figsize=(15, 11)); axes = axes.ravel()
for i, col in enumerate(num_feats):
    sns.boxplot(data=df, x="sleep_debt_category", y=col, order=cat_order,
                ax=axes[i], palette="Set2")
    axes[i].set_title(col, fontsize=10)
    axes[i].tick_params(axis="x", rotation=30, labelsize=8)
for j in range(len(num_feats), len(axes)):
    axes[j].axis("off")
fig.suptitle("Figure 2: Numeric features vs sleep_debt_category", y=1.01)
plt.tight_layout(); plt.show()

# ---------------------------------------------------------------
# Figure 3 (unchanged): Categorical features vs target.
# ---------------------------------------------------------------
# Figure 3
cat_feats = ["gender", "chronotype", "occupation", "primary_app_category", "blue_light_filter_on"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9)); axes = axes.ravel()
for i, col in enumerate(cat_feats):
    ct = pd.crosstab(df[col], df["sleep_debt_category"], normalize="index")
    ct = ct.reindex(columns=cat_order, fill_value=0)
    ct.plot(kind="bar", stacked=True, ax=axes[i], colormap="viridis", legend=(i == 0))
    axes[i].set_title(col, fontsize=10)
    axes[i].tick_params(axis="x", rotation=30, labelsize=8)
axes[-1].axis("off")
fig.suptitle("Figure 3: Categorical features vs sleep_debt_category (normalized)", y=1.01)
plt.tight_layout(); plt.show()

# ---------------------------------------------------------------
# Figure 4 (unchanged): Correlation heatmap.
# ---------------------------------------------------------------
# Figure 4
num_cols = df.select_dtypes(include=[np.number]).columns.drop("user_id")
corr = df[num_cols].copy()
corr["target_ord"] = df["sleep_debt_category"].map(
    {"No Debt": 0, "Mild": 1, "Moderate": 2, "Severe": 3})
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
            annot_kws={"size": 6}, ax=ax)
ax.set_title("Figure 4: Correlation matrix (numeric features + ordinal target)")
plt.tight_layout(); plt.show()

# ---------------------------------------------------------------
# Figure 5 (unchanged): Cyclical bedtime check.
# ---------------------------------------------------------------
# Figure 5
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df["bedtime_hour"], bins=48, ax=axes[0], color="steelblue")
axes[0].set_title("Figure 5a: bedtime_hour distribution (cyclic wrap-around)")
sns.boxplot(data=df, x="sleep_debt_category", y="bedtime_hour", order=cat_order,
            ax=axes[1], palette="Set2")
axes[1].set_title("Figure 5b: bedtime_hour vs debt class")
axes[1].tick_params(axis="x", rotation=30, labelsize=8)
plt.tight_layout(); plt.show()

# ===============================================================
# CHANGED ANALYSIS based on results:
#  (a) Two targets: 3-class (Severe collapsed into Moderate) because
#      25 Severe rows cannot support a 4th class.
#  (b) Two feature sets: "leaky" (all) and "leakage-free" (drops the
#      definitional sleep columns) to quantify how much is label
#      re-derivation vs genuine behavioral signal.
#  (c) Pruned near-zero-signal columns identified in Fig 3/4.
#  (d) Metrics: macro-F1 + balanced accuracy + per-class report.
# ===============================================================

def build_features(df, leakage_free=False):
    X = df.drop(columns=["user_id", "sleep_debt_category"]).copy()
    for col in ["bedtime_hour", "caffeine_last_hour"]:
        X[col + "_sin"] = np.sin(2 * np.pi * X[col] / 24)
        X[col + "_cos"] = np.cos(2 * np.pi * X[col] / 24)
        X = X.drop(columns=[col])
    # keep only chronotype among categoricals (others inert per Fig 3)
    X = pd.get_dummies(X, columns=["chronotype"])
    X["blue_light_filter_on"] = X["blue_light_filter_on"].astype(int)
    # prune near-zero-signal columns (Fig 3/4)
    drop_inert = ["gender_Female", "gender_Male", "gender_Non-Binary",
                  "primary_app_category_E-Reading", "primary_app_category_Gaming",
                  "primary_app_category_Messaging", "primary_app_category_News",
                  "primary_app_category_Short-Form Video", "primary_app_category_Social Media",
                  "primary_app_category_Streaming",
                  "occupation_Freelancer", "occupation_Professional", "occupation_Retired",
                  "occupation_Student", "occupation_Unemployed",
                  "screen_brightness_pct", "room_temperature_f", "ambient_noise_db",
                  "rem_sleep_pct", "deep_sleep_pct"]
    X = X.drop(columns=[c for c in drop_inert if c in X.columns], errors="ignore")
    if leakage_free:
        X = X.drop(columns=[c for c in ["total_sleep_hours", "sleep_efficiency_pct",
                                        "sleep_onset_latency_min",
                                        "next_day_fatigue_score"] if c in X.columns])
    return X

# 3-class target: collapse Severe -> Moderate
y3 = df["sleep_debt_category"].replace({"Severe": "Moderate"})
order3 = ["No Debt", "Mild", "Moderate"]

results = {}
for label, leak in [("with_leaky_features", False), ("leakage_free", True)]:
    X = build_features(df, leakage_free=leak)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y3, test_size=0.2, random_state=42, stratify=y3)
    m = HistGradientBoostingClassifier(class_weight="balanced", random_state=42)
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    results[label] = (m, X_te, y_te, pred)
    print(f"\n=== {label} (3-class) ===")
    print("Macro-F1:", round(f1_score(y_te, pred, average="macro"), 4))
    print("Balanced accuracy:", round(balanced_accuracy_score(y_te, pred), 4))
    print(classification_report(y_te, pred, digits=3))

# ---------------------------------------------------------------
# Figure 6 (new): Confusion matrix for the 3-class, leakage-free model
# -- the honest generalization check the original run was missing.
# ---------------------------------------------------------------
# Figure 6
m, X_te, y_te, pred = results["leakage_free"]
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_te, pred, labels=order3)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=order3,
            yticklabels=order3, ax=ax)
ax.set_title("Figure 6: Confusion matrix (3-class, leakage-free)")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.show()

# ---------------------------------------------------------------
# Figure 7 (new): Comparison of leaky vs leakage-free performance
# -- quantifies how much of the near-perfect score was label re-derivation.
# ---------------------------------------------------------------
# Figure 7
labels = ["with_leaky_features", "leakage_free"]
macro_f1 = [f1_score(results[k][2], results[k][3], average="macro") for k in labels]
bal_acc = [balanced_accuracy_score(results[k][2], results[k][3]) for k in labels]
x = np.arange(len(labels)); w = 0.35
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - w/2, macro_f1, w, label="Macro-F1")
ax.bar(x + w/2, bal_acc, w, label="Balanced accuracy")
ax.set_xticks(x); ax.set_xticklabels(["Leaky features", "Leakage-free"])
ax.set_ylim(0, 1.05); ax.set_title("Figure 7: Leaky vs leakage-free performance")
ax.legend()
plt.tight_layout(); plt.show()