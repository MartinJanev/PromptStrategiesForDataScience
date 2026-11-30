# EDA Plan for `sleep_debt_category` Prediction

Below I walk through the exploratory analysis step by step. For each figure and each analysis decision I state **(1)** the question it answers, **(2)** why the chart/decision fits these specific columns, and **(3)** an alternative I rejected and why. All code is in a single block at the end.

---

## 1. Target variable: distribution & imbalance

**Question:** How is `sleep_debt_category` distributed across its 4 classes, and is there class imbalance?

**Why:** `sleep_debt_category` is a nominal categorical target with 4 levels (No Debt / Mild / Moderate / Severe). A count plot (bar chart) is the canonical way to show frequency per category; the `describe(include='all')` output already tells us `Mild` has 4393 of 8500 rows (~52%), so I expect strong imbalance.

**Alternative rejected:** A pie chart — rejected because comparing 4 slices is harder than comparing bar heights, and pie charts hide the absolute counts we need to reason about class weighting.

---

## 2. Numeric features vs target (boxplots)

**Question:** Do the numeric features (`total_sleep_hours`, `sleep_efficiency_pct`, `sleep_onset_latency_min`, `awakenings_count`, `next_day_fatigue_score`, `rem_sleep_pct`, `deep_sleep_pct`) separate the 4 debt classes?

**Why:** All these columns are continuous `float64`/`int64` and the target is categorical with 4 groups, so grouped boxplots per class are the right tool — they show median shift *and* spread/outlier structure per class, which matters for choosing a model (tree vs linear) and for spotting leakage.

**Alternative rejected:** Overlaid histograms — harder to read with 4 overlapping distributions; boxplots compare medians and IQR compactly.

**Leakage note:** `next_day_fatigue_score`, `total_sleep_hours`, and `sleep_efficiency_pct` are physiologically almost definitional for "sleep debt." I keep them in EDA but flag them as potential leakage — the model recommendation discusses this.

---

## 3. Categorical features vs target (stacked/normalized bar)

**Question:** How does class proportion vary across `gender`, `chronotype`, `occupation`, `primary_app_category`, and `blue_light_filter_on`?

**Why:** These are nominal `str`/`bool` columns; a normalized (100%) stacked bar per level shows conditional class distribution and reveals whether e.g. Night Owls skew toward Severe debt. Absolute counts would be confounded by unequal group sizes, so normalized bars are better.

**Alternative rejected:** Chi-square heatmap of p-values — loses the direction/magnitude of the effect; the visual proportion shift is more informative for feature selection.

---

## 4. Relationships between features (correlation heatmap)

**Question:** Which numeric features are collinear, and which correlate with the target (encoded ordinally for EDA only)?

**Why:** We have ~16 numeric columns; a Pearson correlation heatmap on the numeric subset (+ ordinal-encoded target) exposes multicollinearity (e.g., `total_sleep_hours` vs `sleep_efficiency_pct`) that informs model choice and whether to drop/regularize.

**Alternative rejected:** Pairplot of all numeric features — 16×16 scatter matrix is unreadable at 8500 rows; the heatmap summarizes pairwise linear association compactly.

---

## 5. Feature–feature structure worth checking (bedtime cyclic)

**Question:** Is `bedtime_hour` (0–24, wrapping) related to debt class, and does its raw encoding make sense?

**Why:** `bedtime_hour` is cyclical (23.5 ≈ 1.25 in clock terms) but stored as a raw float from 0–24, and the mean (13.88) is meaningless because of wrap-around. A boxplot by class plus the observation of wrap-around motivates a **sine/cosine transform** decision.

**Alternative rejected:** Treating `bedtime_hour` as linear — the EDA shows the bimodal/wrapped distribution, so a cyclic encoding is justified.

---

## 6. Outliers & preprocessing decisions

**Question:** Are there extreme values needing treatment, and how do I handle the target imbalance and categorical encoding?

**Why/decisions:**
- Numeric ranges from `describe` are physiologically plausible (no impossible values like negative sleep hours), so I **do not clip outliers** — tree models are robust to them, and dropping rows would lose real signal. Alternative rejected: IQR clipping — would distort `caffeine_intake_mg` (max 500 is realistic) and `screen_time` (240 min is realistic).
- **Encoding:** one-hot for nominal `gender`/`chronotype`/`occupation`/`primary_app_category` (low cardinality, ≤7 levels); keep `blue_light_filter_on` as bool. Alternative rejected: target/label encoding — unnecessary at this cardinality and risks ordinal assumptions.
- **Imbalance:** use `class_weight='balanced'` rather than resampling, so we don't discard the majority `Mild` class. Alternative rejected: SMOTE — synthetic rows on mixed types add noise and complexity for little gain here.
- **Cyclic transform:** `bedtime_hour` and `caffeine_last_hour` → sin/cos pairs.

---

## 7. Model recommendation & metric

**Question:** Which model and which evaluation metric fit this data?

**Why:** Target is **4-class, imbalanced, mixed numeric+categorical**, with likely non-linear interactions (chronotype × bedtime × caffeine) and possible feature redundancy. **Gradient Boosting (HistGradientBoostingClassifier or RandomForest)** is the best fit: handles mixed types, non-linearity, imbalance via `class_weight`, and is robust to outliers/scaling. A linear/logistic baseline is reasonable but will miss interactions.

**Metric:** Because classes are imbalanced (Mild ≈ 52%), **accuracy is misleading**. Recommend **macro-averaged F1** as the primary metric (treats all 4 classes equally — important since Severe/No Debt are the clinically meaningful minority), reported alongside a **confusion matrix** and **balanced accuracy**. Alternative rejected: plain accuracy — a majority-class predictor would score ~52% while being useless for Severe debt detection.

---

```python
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
```

**Summary of recommendations**

- **Model:** `HistGradientBoostingClassifier` with `class_weight='balanced'` (or `RandomForestClassifier(class_weight='balanced')` as a close alternative). Justification: mixed types, non-linear interactions (chronotype × bedtime × caffeine), outlier-robust, native imbalance handling.
- **Metric:** **Macro-averaged F1** (primary), with a confusion matrix and balanced accuracy for per-class recall — because the target is imbalanced (Mild ≈ 52%) and misclassifying Severe/No Debt is the costly error that plain accuracy would hide.
- **Watch for leakage:** `total_sleep_hours`, `sleep_efficiency_pct`, and `next_day_fatigue_score` are near-definitional of sleep debt; run a second evaluation without them to confirm the model isn't just learning the label's formula.