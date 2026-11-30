import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# ---------------------------------------------------------------
# Figure 1: Target distribution
# Q: How imbalanced is sleep_debt_category?
# Bar chart chosen (4 nominal levels); pie rejected (harder to compare).
# ---------------------------------------------------------------
# Figure 1
fig, ax = plt.subplots(figsize=(7, 4))
order = df["sleep_debt_category"].value_counts().index
sns.countplot(data=df, x="sleep_debt_category", order=order, ax=ax, palette="viridis")
ax.set_title("Figure 1: Distribution of sleep_debt_category")
ax.set_xlabel("Sleep debt category")
ax.set_ylabel("Count")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width()/2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 2: Numeric features vs target
# Q: Do numeric features separate the 4 classes?
# Grouped boxplots (continuous x categorical target); overlaid hist rejected.
# ---------------------------------------------------------------
# Figure 2
num_feats = ["total_sleep_hours", "sleep_efficiency_pct", "sleep_onset_latency_min",
             "awakenings_count", "next_day_fatigue_score", "rem_sleep_pct", "deep_sleep_pct"]
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
axes = axes.ravel()
cat_order = ["No Debt", "Mild", "Moderate", "Severe"]
for i, col in enumerate(num_feats):
    sns.boxplot(data=df, x="sleep_debt_category", y=col, order=cat_order,
                ax=axes[i], palette="Set2")
    axes[i].set_title(col, fontsize=10)
    axes[i].set_xlabel("")
    axes[i].tick_params(axis="x", rotation=30, labelsize=8)
for j in range(len(num_feats), len(axes)):
    axes[j].axis("off")
fig.suptitle("Figure 2: Numeric features vs sleep_debt_category", y=1.01)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 3: Categorical features vs target (normalized stacked bars)
# Q: Does class proportion shift across categorical levels?
# 100% stacked bars (nominal x target); chi-square heatmap rejected.
# ---------------------------------------------------------------
# Figure 3
cat_feats = ["gender", "chronotype", "occupation", "primary_app_category", "blue_light_filter_on"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.ravel()
for i, col in enumerate(cat_feats):
    ct = pd.crosstab(df[col], df["sleep_debt_category"], normalize="index")
    ct = ct.reindex(columns=cat_order, fill_value=0)
    ct.plot(kind="bar", stacked=True, ax=axes[i], colormap="viridis", legend=(i == 0))
    axes[i].set_title(col, fontsize=10)
    axes[i].set_ylabel("Proportion")
    axes[i].tick_params(axis="x", rotation=30, labelsize=8)
axes[-1].axis("off")
fig.suptitle("Figure 3: Categorical features vs sleep_debt_category (normalized)", y=1.01)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 4: Correlation heatmap (numeric + ordinal target)
# Q: Which numeric features are collinear / correlated with target?
# Heatmap chosen (16 numeric cols); full pairplot rejected (unreadable).
# ---------------------------------------------------------------
# Figure 4
num_cols = df.select_dtypes(include=[np.number]).columns.drop("user_id")
corr = df[num_cols].copy()
target_ord = {"No Debt": 0, "Mild": 1, "Moderate": 2, "Severe": 3}
corr["target_ord"] = df["sleep_debt_category"].map(target_ord)
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
            annot_kws={"size": 6}, ax=ax)
ax.set_title("Figure 4: Correlation matrix (numeric features + ordinal target)")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 5: Cyclical bedtime check
# Q: Is bedtime_hour cyclic/bimodal and related to class?
# Boxplot + KDE; treating bedtime as linear rejected (wrap-around).
# ---------------------------------------------------------------
# Figure 5
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df["bedtime_hour"], bins=48, ax=axes[0], color="steelblue")
axes[0].set_title("Figure 5a: bedtime_hour distribution (cyclic wrap-around)")
sns.boxplot(data=df, x="sleep_debt_category", y="bedtime_hour", order=cat_order,
            ax=axes[1], palette="Set2")
axes[1].set_title("Figure 5b: bedtime_hour vs debt class")
axes[1].tick_params(axis="x", rotation=30, labelsize=8)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Preprocessing decisions (justified in text):
#  - keep outliers (ranges physiologically plausible; trees robust)
#  - one-hot nominal cats; bool kept; cyclic sin/cos for hour columns
#  - class_weight='balanced' instead of SMOTE
#  - metric: macro-F1 (imbalance) + balanced accuracy, not plain accuracy
# ---------------------------------------------------------------
X = df.drop(columns=["user_id", "sleep_debt_category"]).copy()
y = df["sleep_debt_category"]

for col in ["bedtime_hour", "caffeine_last_hour"]:
    X[col + "_sin"] = np.sin(2 * np.pi * X[col] / 24)
    X[col + "_cos"] = np.cos(2 * np.pi * X[col] / 24)
    X = X.drop(columns=[col])

X = pd.get_dummies(X, columns=["gender", "chronotype", "occupation", "primary_app_category"])
X["blue_light_filter_on"] = X["blue_light_filter_on"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Figure 6: Model evaluation (confusion matrix)
# Q: Where does the recommended model confuse classes?
# Confusion matrix chosen to show per-class recall on imbalanced data.
# ---------------------------------------------------------------
# Figure 6
model = HistGradientBoostingClassifier(class_weight="balanced", random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred, labels=cat_order)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cat_order,
            yticklabels=cat_order, ax=ax)
ax.set_title("Figure 6: Confusion matrix (HistGradientBoosting)")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.show()

print("Macro-F1:", f1_score(y_test, y_pred, average="macro"))
print(classification_report(y_test, y_pred, digits=3))