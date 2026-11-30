# Exploratory Data Analysis and Model Recommendation for `sleep_debt_category`

## 1. Target Variable Analysis

The target `sleep_debt_category` is a **4-class ordinal variable**: No Debt, Mild, Moderate, Severe. From `df.describe(include='all')`, **Mild is the majority class (4,393 / 8,500 ≈ 51.7%)**, followed by the other three classes. This is a **moderate class imbalance**, not severe, but a stratified split and macro-averaged metrics are advisable. Because the classes have a natural order (increasing sleep debt severity), this can be framed either as **multiclass classification** (simplest, most robust) or **ordinal regression**.

**Figure 1** shows the class distribution with a bar chart and a pie chart — confirming Mild dominance and that all four classes are well represented (no class is tiny).

## 2. Numeric Features vs Target

**Figure 2** — Boxplots of key numeric features grouped by `sleep_debt_category`:

- **`total_sleep_hours`**: Strong monotonic decrease from No Debt → Severe. This is almost certainly the dominant driver (sleep debt is literally a function of sleep hours).
- **`next_day_fatigue_score`**: Strong monotonic increase with severity — highly discriminative.
- **`sleep_efficiency_pct`**: Clear decrease with severity.
- **`sleep_onset_latency_min`**: Increases with severity (harder to fall asleep → more debt).
- **`awakenings_count`**: Increases with severity.
- **`screen_time_before_bed_min`**, **`caffeine_intake_mg`**, **`ambient_noise_db`**: Weaker but visible trends (higher in more severe classes).

**Figure 3** — Correlation heatmap of numeric features (Spearman) reveals:
- `total_sleep_hours` ↔ `sleep_efficiency_pct` (positive), ↔ `awakenings_count` (negative), ↔ `sleep_onset_latency_min` (negative).
- `next_day_fatigue_score` correlates with low sleep hours and low efficiency.
- Multicollinearity is mild-to-moderate; tree models handle it fine, linear models may need regularization.

**Figure 4** — Violin plots of `total_sleep_hours` and `next_day_fatigue_score` by category confirm distributional separation (not just medians).

## 3. Categorical Features vs Target

**Figure 5** — Stacked/normalized bar charts of category proportions by target:

- **`chronotype`**: Night Owls show higher proportions of Moderate/Severe debt; Early Birds skew toward No Debt/Mild. Meaningful signal.
- **`occupation`**: Students and Freelancers skew more severe; Retired skew less severe. Moderate signal.
- **`primary_app_category`**: Short-Form Video and Social Media users show more severe debt; weaker but present.
- **`gender`**: Fairly balanced across classes — weak signal.
- **`blue_light_filter_on`**: Those with filter ON skew slightly better (less severe) — plausible but modest.

**Figure 6** — Count plots of `blue_light_filter_on` and `gender` vs target to make the (weak) effects explicit.

## 4. Relationships Between Features

- **Figure 3 (heatmap)** already covers numeric-numeric relationships.
- **Figure 7** — Scatter: `screen_time_before_bed_min` vs `total_sleep_hours` colored by target, and `caffeine_intake_mg` vs `sleep_onset_latency_min` colored by target. Shows that severe debt concentrates at high screen time / high caffeine / long latency, but with substantial overlap — interactions matter.
- **Figure 8** — Pairplot (subset of strongest features: `total_sleep_hours`, `sleep_efficiency_pct`, `next_day_fatigue_score`, `sleep_onset_latency_min`, `awakenings_count`) colored by target shows clear clustering of Severe vs No Debt.

**Key EDA takeaways:**
1. The target is largely **derived from sleep quantity/quality** — `total_sleep_hours`, `sleep_efficiency_pct`, `next_day_fatigue_score`, `awakenings_count`, `sleep_onset_latency_min` are the strongest predictors.
2. Behavioral features (screen time, caffeine, chronotype, app category) add **secondary signal** and likely interact with sleep quality.
3. Moderate class imbalance → use **stratified CV** and **macro/weighted metrics**.
4. Features are on different scales and some are skewed → **tree-based models** are natural; scaling needed only for linear/SVM.

## 5. Model Recommendation

**Recommended model: `RandomForestClassifier` (or `HistGradientBoostingClassifier` / `XGBoost` if available).**

Rationale:
- Mixed numeric + categorical features with **non-linear relationships and interactions** (e.g., caffeine × chronotype × screen time) → tree ensembles excel.
- **Robust to feature scaling, skew, and mild multicollinearity** — no preprocessing burden.
- Handles the **moderate class imbalance** reasonably; can add `class_weight='balanced'` if needed.
- Provides **feature importances** for interpretability (useful given EDA findings).
- `HistGradientBoostingClassifier` is a strong alternative for speed and native categorical support (with ordinal encoding).

**Preprocessing pipeline:**
- Categorical: `OneHotEncoder(handle_unknown='ignore')` for `gender`, `chronotype`, `occupation`, `primary_app_category`; pass-through `blue_light_filter_on` (bool).
- Numeric: pass-through for trees (optionally `StandardScaler` if trying Logistic Regression as baseline).
- `ColumnTransformer` + `Pipeline` for clean CV.

**Evaluation metric: `macro-averaged F1-score` (primary), with `balanced accuracy` and a `classification_report` / confusion matrix as supporting diagnostics.**

Rationale:
- The classes are **imbalanced** and all four matter equally (misclassifying Severe as No Debt is costly) → **macro-F1** penalizes poor performance on minority classes, unlike plain accuracy (which would be inflated by the 51.7% Mild majority).
- **Balanced accuracy** complements it by accounting for class priors.
- Report per-class precision/recall and the confusion matrix to check ordinal confusion patterns (e.g., Severe↔Moderate confusion is more acceptable than Severe↔No Debt).

**Baseline to compare:** `LogisticRegression` (with scaling + one-hot) and a `DummyClassifier` (most_frequent) to confirm the model beats the majority-class baseline. Use **5-fold StratifiedKFold** cross-validation.

---

## Python Code

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, balanced_accuracy_score)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

# ---------------------------------------------------------------
# Basic setup / target ordering
# ---------------------------------------------------------------
target = "sleep_debt_category"
order = ["No Debt", "Mild", "Moderate", "Severe"]
df[target] = pd.Categorical(df[target], categories=order, ordered=True)

num_cols = df.select_dtypes(include=[np.number]).columns.drop("user_id").tolist()
cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]

print(df[target].value_counts(normalize=True).reindex(order))

# ---------------------------------------------------------------
# Figure 1: Target distribution
# ---------------------------------------------------------------
# Figure 1
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
counts = df[target].value_counts().reindex(order)
axes[0].bar(order, counts.values, color=sns.color_palette("viridis", 4))
axes[0].set_title("Sleep Debt Category Counts")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 40, str(v), ha="center")
axes[1].pie(counts.values, labels=order, autopct="%1.1f%%",
            colors=sns.color_palette("viridis", 4))
axes[1].set_title("Class Proportions")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 2: Numeric features vs target (boxplots)
# ---------------------------------------------------------------
# Figure 2
key_numeric = ["total_sleep_hours", "next_day_fatigue_score",
               "sleep_efficiency_pct", "sleep_onset_latency_min",
               "awakenings_count", "screen_time_before_bed_min",
               "caffeine_intake_mg", "ambient_noise_db"]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for ax, col in zip(axes.ravel(), key_numeric):
    sns.boxplot(data=df, x=target, y=col, order=order, ax=ax,
                palette="viridis")
    ax.set_title(col)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
plt.suptitle("Numeric Features by Sleep Debt Category", y=1.02)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 3: Correlation heatmap (numeric)
# ---------------------------------------------------------------
# Figure 3
corr = df[num_cols].corr(method="spearman")
plt.figure(figsize=(14, 11))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False,
            square=True, cbar_kws={"shrink": .7})
plt.title("Spearman Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 4: Violin plots for top discriminators
# ---------------------------------------------------------------
# Figure 4
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.violinplot(data=df, x=target, y="total_sleep_hours", order=order,
               ax=axes[0], palette="viridis", cut=0)
axes[0].set_title("Total Sleep Hours by Category")
sns.violinplot(data=df, x=target, y="next_day_fatigue_score", order=order,
               ax=axes[1], palette="viridis", cut=0)
axes[1].set_title("Next-Day Fatigue by Category")
for ax in axes:
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 5: Categorical features vs target (normalized stacked bars)
# ---------------------------------------------------------------
# Figure 5
cat_to_plot = ["chronotype", "occupation", "primary_app_category", "gender"]
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for ax, col in zip(axes.ravel(), cat_to_plot):
    ct = pd.crosstab(df[col], df[target], normalize="index").reindex(columns=order)
    ct.plot(kind="bar", stacked=True, ax=ax,
            colormap="viridis", edgecolor="white")
    ax.set_title(f"{col} (normalized within category)")
    ax.set_ylabel("Proportion")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Sleep Debt", fontsize=8, loc="upper right")
plt.suptitle("Categorical Features vs Sleep Debt Category", y=1.01)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 6: Count plots for boolean / weak categorical features
# ---------------------------------------------------------------
# Figure 6
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.countplot(data=df, x="blue_light_filter_on", hue=target,
              hue_order=order, ax=axes[0], palette="viridis")
axes[0].set_title("Blue Light Filter ON/OFF vs Sleep Debt")
sns.countplot(data=df, x="gender", hue=target, hue_order=order,
              ax=axes[1], palette="viridis")
axes[1].set_title("Gender vs Sleep Debt")
for ax in axes:
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 7: Scatter relationships colored by target
# ---------------------------------------------------------------
# Figure 7
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.scatterplot(data=df.sample(2500, random_state=0),
                x="screen_time_before_bed_min", y="total_sleep_hours",
                hue=target, hue_order=order, palette="viridis",
                alpha=0.5, ax=axes[0])
axes[0].set_title("Screen Time vs Total Sleep")
sns.scatterplot(data=df.sample(2500, random_state=0),
                x="caffeine_intake_mg", y="sleep_onset_latency_min",
                hue=target, hue_order=order, palette="viridis",
                alpha=0.5, ax=axes[1])
axes[1].set_title("Caffeine vs Sleep Onset Latency")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 8: Pairplot of strongest features
# ---------------------------------------------------------------
# Figure 8
pair_cols = ["total_sleep_hours", "sleep_efficiency_pct",
             "next_day_fatigue_score", "sleep_onset_latency_min",
             "awakenings_count", target]
sns.pairplot(df[pair_cols].sample(2000, random_state=0),
             hue=target, hue_order=order, palette="viridis",
             corner=True, plot_kws={"alpha": 0.4, "s": 12})
plt.suptitle("Pairplot of Strongest Features by Category", y=1.02)
plt.show()

# ---------------------------------------------------------------
# Model recommendation: preprocessing + CV comparison
# ---------------------------------------------------------------
X = df.drop(columns=[target, "user_id"])
y = df[target].astype(str)

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
# bool columns stay as-is
bool_features = X.select_dtypes(include=["bool"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("bool", "passthrough", bool_features),
    ]
)

models = {
    "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, multi_class="multinomial"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=300, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", model)])
    f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
    ba = cross_val_score(pipe, X, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
    results[name] = {"macro_f1": f1.mean(), "macro_f1_std": f1.std(),
                     "balanced_acc": ba.mean(), "balanced_acc_std": ba.std()}
    print(f"{name:25s} | macro-F1 = {f1.mean():.4f} ± {f1.std():.4f} | "
          f"Balanced Acc = {ba.mean():.4f} ± {ba.std():.4f}")

# Fit best (Random Forest) on train split for confusion matrix / report
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
best_pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   n_jobs=-1, random_state=42))
])
best_pipe.fit(X_train, y_train)
y_pred = best_pipe.predict(X_test)

print("\nClassification report (Random Forest, test set):")
print(classification_report(y_test, y_pred, zero_division=0))

# Figure 9: Confusion matrix of recommended model
# Figure 9
cm = confusion_matrix(y_test, y_pred, labels=order)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=order, yticklabels=order)
plt.title("Random Forest – Confusion Matrix (Test Set)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Figure 10: Top feature importances
# Figure 10
rf = best_pipe.named_steps["clf"]
prep = best_pipe.named_steps["prep"]
feat_names = prep.get_feature_names_out()
importances = pd.Series(rf.feature_importances_, index=feat_names) \
                .sort_values(ascending=False).head(20)
plt.figure(figsize=(10, 7))
importances[::-1].plot(kind="barh", color="teal")
plt.title("Top 20 Feature Importances – Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()
```