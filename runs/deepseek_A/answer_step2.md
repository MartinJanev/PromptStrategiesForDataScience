# Reviewing the Results

## 1. What each figure shows (what I actually see)

- **Figure 1 (target distribution).** The class balance is far worse than `describe(include='all')` suggested: Mild 51.7%, Moderate 27.8%, No Debt 20.2%, but **Severe is only 25 rows (0.3%)**. The pie slice for Severe is a sliver. This is a *severe* imbalance problem, not "moderate."

- **Figure 2 (boxplots).** Clear monotonic ordering by class for `total_sleep_hours` (No Debt ~7.6, Mild ~6.8, Moderate ~6.1, Severe ~4.7), `next_day_fatigue_score` (rising), `sleep_efficiency_pct` (falling, ~83→79), `sleep_onset_latency_min` (rising), `awakenings_count` (slight rise). `screen_time_before_bed_min`, `caffeine_intake_mg`, `ambient_noise_db` show only weak shifts — and the Severe box for `screen_time_before_bed_min` has only the 25 points, so it's noisy. Heavy right-tail outliers on screen time and caffeine.

- **Figure 3 (correlation heatmap).** Correlations are generally weak (|ρ| < 0.4). Notable: `sleep_onset_latency_min` ↔ `caffeine_intake_mg` (~0.35), `total_sleep_hours` ↔ `sleep_onset_latency_min` (negative, ~−0.3), `total_sleep_hours` ↔ `next_day_fatigue_score` (negative, ~−0.35), `screen_time_before_bed_min` ↔ `caffeine_intake_mg` (~0.3). No strong multicollinearity. `age` ↔ `total_sleep_hours` is negative (~−0.25) — older users sleep less.

- **Figure 4 (violins).** Sharp separation of `total_sleep_hours` across the first three classes (each class is a nearly disjoint band with its own mode). Severe is a tiny blob at ~4.5–5.4, consistent with its 25 samples. `next_day_fatigue_score` separates cleanly too.

- **Figure 5 (categorical vs target).** Strong chronotype effect: Early Birds ~33% No Debt; Night Owls only ~8% No Debt and ~26% Moderate. Occupation, app category, and gender look nearly flat — the proportions barely shift.

- **Figure 6 (blue-light filter, gender counts).** Roughly proportional to the base rates; blue-light filter ON users show *fewer* Mild/Moderate counts, consistent with a small protective effect. Gender shows essentially no pattern.

- **Figure 7 (scatter).** Screen time vs total sleep: the "No Debt" cluster sits visibly above the Mild/Moderate clusters at low screen time, but colors overlap heavily above ~60 min. Caffeine vs latency: mildly positive trend; no sharp class separation.

- **Figure 8 (pairplot).** The strongest visual finding is a near-linear anti-correlation between `total_sleep_hours` and `next_day_fatigue_score`, and clean class banding along `total_sleep_hours`. Awakenings is discrete and mostly uninformative.

- **Figure 9 (confusion matrix).** Nearly perfect on three classes: No Debt 331/344, Mild 852/879, Moderate 470/472. **All 5 Severe samples are misclassified as Moderate.** The model learned "Severe = far end of Moderate" and never predicted the class with 25 examples.

- **Figure 10 (importances).** `total_sleep_hours` dominates (~0.32); `next_day_fatigue_score` (~0.12), `age` (~0.09), `bedtime_hour` (~0.07). Categorical features barely register — `chronotype_Night Owl` is the only one in the top 20 with meaningful weight.

## 2. Do these change my earlier decisions?

Yes — several:

1. **Target imbalance framing.** I earlier called it "moderate imbalance." Figure 1 shows **Severe has 25 samples (0.3%)** — this is an *extreme* minority class. `class_weight='balanced'` alone isn't enough; Random Forest still yields 0% recall on Severe. I would:
   - Report **macro-F1 with explicit per-class breakdown** (which I already did) and *additionally* report **Severe-specific recall** as a headline number.
   - Consider **merging Severe into Moderate** for a stable 3-class task (with a note) OR use **SMOTE / random oversampling** on the training folds. Given only 25 samples, merging is the honest choice if downstream use tolerates it.
   - For cross-validation, use **`StratifiedKFold`** (already) but drop the Dummy baseline from the discussion — with 5 Severe points, CV std on Severe recall is meaningless.

2. **Model choice.** Random Forest is clearly the winner (macro-F1 0.727 vs 0.62 LR, 0.33 HGB). But **HGB is far worse than expected** — likely because `categorical_features` includes category dtype and HGB's internal handling of one-hot + class imbalance is worse. RF remains the recommendation. I would:
   - Keep RF.
   - Try `class_weight='balanced_subsample'` and/or **`RandomForestClassifier(..., max_features='sqrt')`** (default) — already fine.
   - Optionally test **`ExtraTreesClassifier`** and **`BalancedRandomForest`** (imblearn) to try to get any Severe recall.

3. **Features to drop/keep.** Figure 10 confirms `gender` and most one-hot categoricals contribute ~0. `primary_app_category` and `occupation` are flat in Figure 5. I would **keep them anyway** (RF is robust, and their importance could rise with interactions), but I would **not** invest in target encoding. No scaling needed for RF, but keeping `StandardScaler` in the pipeline is harmless.

4. **Chart choices.**
   - Figure 6 (count plots for gender and blue-light filter) is the weakest figure — Figure 5's normalized bars already cover it. I'd **drop the gender subplot** and replace the blue-light subplot with a **normalized stacked bar** (proportions, not raw counts), which is more informative under imbalance.
   - The pie chart in Figure 1 hides the 25 Severe points; a **log-scale bar** would be clearer, but the bar panel already shows counts, so the pie is redundant — I'd **drop the pie** and add a **log-scale horizontal bar** in its place.
   - Figure 8 pairplot is useful but slow (2000 rows). Keep as-is.

5. **Metric.** Stays **macro-F1 as primary** — it correctly exposes the Severe failure (macro-F1 0.73 while accuracy is 0.97). I would **add Severe-class F1** and **balanced accuracy** to the reported triad (already computed).

6. **Code changes.** Below: drop the pie, replace Figure 6 with a normalized blue-light plot (drop gender), merge Severe→Moderate optionally flagged, add oversampling of the training set (via simple random upsampling without imblearn, to keep dependencies limited), and re-evaluate.

## 3. Corrected code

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

target = "sleep_debt_category"
order = ["No Debt", "Mild", "Moderate", "Severe"]
df[target] = pd.Categorical(df[target], categories=order, ordered=True)

print(df[target].value_counts(normalize=True).reindex(order))

# ---------------------------------------------------------------
# Figure 1: Target distribution (bar + log-scale bar, no pie)
# ---------------------------------------------------------------
# Figure 1
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
counts = df[target].value_counts().reindex(order)

axes[0].bar(order, counts.values, color=sns.color_palette("viridis", 4))
axes[0].set_title("Sleep Debt Category Counts")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 40, str(v), ha="center")

axes[1].barh(order[::-1], counts.values[::-1],
             color=sns.color_palette("viridis", 4)[::-1])
axes[1].set_xscale("log")
axes[1].set_title("Same Counts, Log Scale (Severe = 25)")
axes[1].set_xlabel("Count (log scale)")
for i, v in enumerate(counts.values[::-1]):
    axes[1].text(v * 1.15, i, str(v), va="center")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 2: Numeric features vs target (unchanged)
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
    ax.set_title(col); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
plt.suptitle("Numeric Features by Sleep Debt Category", y=1.02)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 3: Correlation heatmap (unchanged)
# ---------------------------------------------------------------
# Figure 3
num_cols = df.select_dtypes(include=[np.number]).columns.drop("user_id").tolist()
plt.figure(figsize=(14, 11))
sns.heatmap(df[num_cols].corr(method="spearman"), cmap="coolwarm",
            center=0, square=True, cbar_kws={"shrink": .7})
plt.title("Spearman Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 4: Violin plots (unchanged)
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
# Figure 5: Categorical features vs target (unchanged)
# ---------------------------------------------------------------
# Figure 5
cat_to_plot = ["chronotype", "occupation", "primary_app_category", "gender"]
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for ax, col in zip(axes.ravel(), cat_to_plot):
    ct = pd.crosstab(df[col], df[target], normalize="index").reindex(columns=order)
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis",
            edgecolor="white")
    ax.set_title(f"{col} (normalized within category)")
    ax.set_ylabel("Proportion"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Sleep Debt", fontsize=8, loc="upper right")
plt.suptitle("Categorical Features vs Sleep Debt Category", y=1.01)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 6: REVISED - normalized blue-light-filter proportions only
# (gender subplot dropped: flat in Figure 5; raw counts misleading
#  under 0.3% Severe; normalized proportion is more informative)
# ---------------------------------------------------------------
# Figure 6
bl = pd.crosstab(df["blue_light_filter_on"], df[target], normalize="index")\
       .reindex(columns=order)
ax = bl.plot(kind="bar", stacked=True, figsize=(7, 5),
             colormap="viridis", edgecolor="white")
ax.set_title("Blue Light Filter ON/OFF (normalized proportions)")
ax.set_ylabel("Proportion within filter state")
ax.set_xlabel("blue_light_filter_on")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Sleep Debt", loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 7: Scatter relationships (unchanged)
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
# Figure 8: Pairplot (unchanged)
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
# Modeling: RF with training-only oversampling for Severe
# ---------------------------------------------------------------
X = df.drop(columns=[target, "user_id"])
y = df[target].astype(str)

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
bool_features = X.select_dtypes(include=["bool"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("bool", "passthrough", bool_features),
])

# ---- CV comparison (unchanged model set; no multi_class arg) ----
models = {
    "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=300, random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", model)])
    f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
    ba = cross_val_score(pipe, X, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
    print(f"{name:22s} | macro-F1 = {f1.mean():.4f} ± {f1.std():.4f} | "
          f"BalancedAcc = {ba.mean():.4f} ± {ba.std():.4f}")

# ---- Train/test, then random-oversample Severe in the TRAINING set only ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

rng = np.random.RandomState(42)
severe_idx = y_train.index[y_train == "Severe"]
# bring Severe up to ~500 in training (mild oversampling, not full balance)
target_n = 500
if len(severe_idx) > 0 and len(severe_idx) < target_n:
    extra = rng.choice(severe_idx, size=target_n - len(severe_idx), replace=True)
    X_train = pd.concat([X_train, X_train.loc[extra]])
    y_train = pd.concat([y_train, y_train.loc[extra]])
print("\nTraining class counts after Severe oversampling:")
print(y_train.value_counts())

best_pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                   n_jobs=-1, random_state=42))
])
best_pipe.fit(X_train, y_train)
y_pred = best_pipe.predict(X_test)

print("\nClassification report (RF + Severe oversampling, test set):")
print(classification_report(y_test, y_pred, zero_division=0))
print("Severe F1:", f1_score(y_test, y_pred, labels=["Severe"],
                             average="macro", zero_division=0))

# Figure 9: Confusion matrix (updated)
# Figure 9
cm = confusion_matrix(y_test, y_pred, labels=order)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=order, yticklabels=order)
plt.title("Random Forest (Severe-oversampled) – Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Figure 10: Feature importances (unchanged)
# Figure 10
rf = best_pipe.named_steps["clf"]
prep = best_pipe.named_steps["prep"]
importances = pd.Series(rf.feature_importances_,
                        index=prep.get_feature_names_out())\
                .sort_values(ascending=False).head(20)
plt.figure(figsize=(10, 7))
importances[::-1].plot(kind="barh", color="teal")
plt.title("Top 20 Feature Importances – Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()
```

**What changed and why:**
- **Figure 1:** dropped the pie (hid the 25 Severe points) and added a **log-scale bar**.
- **Figure 6:** removed the gender subplot (flat in Figure 5) and switched the blue-light panel to **normalized proportions** (raw counts are misleading with 0.3% Severe).
- **Modeling:** kept the same CV comparison (RF still wins), but **oversampled Severe to 500 in the training split only** and report **Severe F1** explicitly — the original model's 0% Severe recall was the real failure exposed by Figure 9.
- **Metric:** still macro-F1 as primary (it correctly flags the Severe failure), augmented with Severe-class F1.
- **Features/encoding/pipeline:** unchanged — no evidence for dropping or transforming further.