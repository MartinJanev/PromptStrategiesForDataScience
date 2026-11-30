# EDA and model recommendation for `sleep_debt_category`

I haven't run any of this, because `df` isn't available to me here. The code is written against the schema and `describe()` output you gave. Where I say "expect" or "look for", that is a hypothesis for the plots to confirm or reject.

## Analysis decisions

**Decision A: drop `user_id`**
1. *Question:* Does any column carry no predictive signal and risk being memorised?
2. *Why:* `user_id` is a unique int64 running 1–8500, so it is an identifier and not a measurement. A tree model can split on it and overfit, and it adds nothing to a linear model.
3. *Alternative:* Keep it as a proxy for row order or time. I rejected that because the data description gives no sign that the ID encodes time.

**Decision B: transform `bedtime_hour` into a "shifted" bedtime**
1. *Question:* Is `bedtime_hour` usable as a number as it stands?
2. *Why:* `describe()` shows a mean of 13.9, a median of 22.2 and a 25th percentile of 1.09. The data are a mix of people going to bed before midnight (about 22–24) and after it (about 0–3). Hour 23.9 and hour 0.1 are 12 minutes apart but numerically 23.8 apart, so the raw column is misleading. I use `bedtime_shifted = h + 24 if h < 12 else h`, which gives a continuous scale (22 → 28 means 10 pm → 4 am).
3. *Alternative:* sin/cos cyclical encoding. It is the right tool for a full 24-hour cycle. Here bedtimes cover only a window of the clock (roughly 20:00–04:00), so the shift keeps one interpretable feature instead of two. I would use sin/cos only if `caffeine_last_hour` and `bedtime_hour` were being combined into a circular difference.

**Decision C: flag likely target leakage and evaluate two feature sets**
1. *Question:* Which columns are causes or pre-sleep behaviours, and which are outcomes of the same night?
2. *Why:* `sleep_debt_category` almost certainly comes from `total_sleep_hours`. In the head rows, 5.67 h is Moderate, 6.31 and 6.98 are Mild, and 7.42 and 7.67 are No Debt. `sleep_efficiency_pct`, `awakenings_count`, `sleep_onset_latency_min`, `rem_sleep_pct`, `deep_sleep_pct` and `next_day_fatigue_score` are also measured after or during sleep. I will therefore compare an "all features" model with a "pre-sleep features only" model (behaviour, environment and demographics). The all-features model shows how well the label can be reconstructed. The pre-sleep model is the only one that is useful for prediction or intervention.
3. *Alternative:* Silently drop every outcome column. I rejected that because it hides the finding and removes the chance to check whether the target is a deterministic function of sleep hours.

**Decision D: keep outliers (no removal)**
1. *Question:* Should extreme values in `caffeine_intake_mg` (max 500), `screen_time_before_bed_min` (max 240), `physical_activity_min` (max 180), `awakenings_count` (max 11) and `age` (max 65) be removed?
2. *Why:* They are right-skewed counts and amounts within plausible ranges, not impossible values. They may also be genuine signal, such as heavy caffeine users. Tree-based models are insensitive to them. For logistic regression I use `StandardScaler`, and I would add a `log1p` transform for the skewed columns if that model were chosen.
3. *Alternative:* IQR clipping or winsorising. I rejected it as the default because it throws away real information on a clean, simulated-looking dataset, and I would use it only for the linear baseline.

**Decision E: encoding**
1. *Question:* How should the text columns (`gender`, `chronotype`, `occupation`, `primary_app_category`) and the boolean `blue_light_filter_on` enter the model?
2. *Why:* They are nominal with 2–7 levels each, so one-hot encoding is cheap (about 20 columns) and does not impose a false order. `chronotype` has a loose order (Early Bird < Intermediate < Night Owl), but the relationship to debt may not be monotone.
3. *Alternative:* Ordinal or label encoding. I rejected it for the nominal columns because the integer order would be arbitrary. The target is the one column I do encode ordinally (0–3).

**Decision F: class imbalance**
1. *Question:* Is the target imbalanced enough to need correction?
2. *Why:* "Mild" is 4393 of 8500 (51.7%). The other three classes share the remaining 48.3%. That is moderate imbalance, and Severe is probably the smallest class. I use `class_weight="balanced"` and stratified splits, with no resampling.
3. *Alternative:* SMOTE or random oversampling. I rejected it because the data are mixed numeric and categorical, so synthetic points would be invalid for the one-hot columns. Resampling also adds noise when there are about 8,500 real rows.

## Visualizations

**Figure 1: target distribution (count plot)**
1. *Question:* How many rows fall into each of No Debt / Mild / Moderate / Severe, and is the imbalance severe?
2. *Why this chart:* The target is a 4-level ordinal categorical, so a bar chart of counts, with percentages annotated and the bars in logical order, is the natural choice. The order matters because the classes are ranked.
3. *Alternative:* A pie chart. I rejected it because comparing slice angles is harder than bar heights, and the small classes would be hard to read.

**Figure 2: `bedtime_hour` before and after shifting (two histograms)**
1. *Question:* Is the raw `bedtime_hour` bimodal around midnight, and does the shift fix it?
2. *Why this chart:* `bedtime_hour` is continuous float64, so histograms with a KDE show the distribution shape. Placing the raw and shifted versions side by side justifies Decision B. The `describe()` numbers (median 22.2 vs mean 13.9) already hint at two clusters.
3. *Alternative:* A boxplot. I rejected it because it would hide the two peaks and show only quartiles.

**Figure 3: numeric features vs target (grid of boxplots)**
1. *Question:* Which numeric features differ between the debt classes in location and spread?
2. *Why this chart:* There are 16 numeric features, a 4-class ordinal target, and several skewed variables (`caffeine_intake_mg`, `screen_time_before_bed_min`, `physical_activity_min`). Boxplots by class show medians, spread and outliers per class in a compact grid, and are robust to skew. Each feature gets its own y-axis because the units differ (mg, %, °F, dB).
3. *Alternative:* Violin plots or overlaid KDEs. I rejected them because 16 panels × 4 densities is visually cluttered, and boxplots show the median shift directly.

**Figure 4: feature relevance ranking (mutual information bar chart)**
1. *Question:* Which numeric features carry the most information about the target, including non-linear information?
2. *Why this chart:* A sorted horizontal bar chart of mutual information gives one number per feature, which boxplots cannot give across 16 variables. Mutual information also captures non-monotone effects. It should confirm the leakage suspicion if `total_sleep_hours` dominates.
3. *Alternative:* ANOVA F-scores or Pearson correlation with the encoded target. I rejected them because they assume linear, roughly normal relationships, and the target is ordinal.

**Figure 5: categorical features vs target (100% stacked bars)**
1. *Question:* Does the mix of debt categories change across `gender`, `chronotype`, `occupation`, `primary_app_category` and `blue_light_filter_on`?
2. *Why this chart:* The groups have different sizes (for example Professional is 2980 rows), so row-normalised stacked bars compare proportions fairly. Raw counts would mostly show group size. Differences from the overall distribution in Figure 1 are what matter.
3. *Alternative:* Grouped count bars, or a chi-square table. I rejected the grouped bars because the sample sizes distort the comparison. I rejected the table because it gives p-values without showing which categories drive the difference.

**Figure 6: relationships between features (Spearman correlation heatmap)**
1. *Question:* Which features are correlated with each other (multicollinearity), and which with the encoded target?
2. *Why this chart:* A heatmap fits a dense matrix of 16 numeric features plus the target. I use Spearman because the target is ordinal, `awakenings_count` is a count, and many features are skewed. Spearman measures monotone association without assuming normality. I mask the upper triangle to halve the clutter.
3. *Alternative:* A seaborn pairplot. I rejected it because 17 variables give 289 panels, which are unreadable and slow on 8500 rows. The heatmap is also easier to scan for pairs above |0.7|.

**Figure 7: `total_sleep_hours` vs `sleep_efficiency_pct`, coloured by class (scatter)**
1. *Question:* Do the classes separate along the sleep-duration axis, as the leakage hypothesis predicts? Is any separation visible in sleep efficiency?
2. *Why this chart:* Both axes are continuous float64, and the colour shows the class. Vertical bands by class would mean `total_sleep_hours` almost defines the target. I use small, transparent markers to handle the 8500 overlapping points.
3. *Alternative:* A hexbin or 2D KDE. I rejected it because it cannot carry the class colour, and the class boundaries are the point of the plot.

**Figure 8: cross-validated model comparison (grouped bar chart)**
1. *Question:* How much do the model choice and the feature set (all features vs pre-sleep only) change macro-F1?
2. *Why this chart:* Two models × two feature sets give four scores. A grouped bar chart shows both effects at once, and the gap between the all-features and pre-sleep bars shows the leakage effect.
3. *Alternative:* A table of scores. I rejected it because the gap is the message, and it is quicker to see in a chart. I would also not use a ROC curve here, since it is binary-oriented and this target has four classes.

## Model and metric recommendation

**Model: gradient-boosted trees (`HistGradientBoostingClassifier`, `class_weight="balanced"`), with multinomial logistic regression as the baseline.**
1. *Question:* Which model fits a 4-class ordinal target with 8,500 rows, mixed feature types, skew, and possibly threshold-like relationships?
2. *Why:* Boosted trees handle thresholds and interactions without scaling or outlier treatment. Sleep-debt classes are probably cut-points on continuous variables, which trees model well. They train in seconds at this size and handle skewed features directly. Logistic regression is the interpretable baseline, and the gap between the two shows how non-linear the problem is.
3. *Alternative:* Random Forest, a neural network, or an ordinal regression model. Random Forest is a reasonable second choice, but boosting usually scores higher on tabular data of this kind. A neural network is overkill for 8500 rows and needs more tuning. Ordinal regression such as `mord` respects the class order, but it assumes monotone effects and is not in the allowed library list.

**Metric: macro-averaged F1, with quadratic weighted kappa (QWK) as a secondary metric and a confusion matrix to inspect.**
1. *Question:* How should the model be scored when the classes are imbalanced and ordered?
2. *Why:* Macro-F1 gives the small classes (probably Severe) the same weight as Mild, so a model that mostly predicts Mild is not rewarded. QWK penalises Severe-vs-No-Debt mistakes more than adjacent-class mistakes, which matches the ordering. It is available as `cohen_kappa_score(weights="quadratic")`.
3. *Alternative:* Accuracy. I rejected it because always predicting Mild would score about 52%. Micro-F1 equals accuracy for single-label problems, so it has the same flaw. Plain log-loss is useful for calibration but hard to interpret per class.

**Validation:** Use stratified 5-fold CV, with preprocessing inside the `Pipeline` to avoid fold leakage. Report both feature sets from Decision C, and use the pre-sleep set for any claim about prevention.

## Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import classification_report, cohen_kappa_score, f1_score

sns.set_theme(style="whitegrid")
ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
TARGET = "sleep_debt_category"

# ---------- Preparation (Decisions A, B, E) ----------
df = df.copy()
df = df.drop(columns=["user_id"])                                   # Decision A
df[TARGET] = pd.Categorical(df[TARGET], categories=ORDER, ordered=True)
df["target_code"] = df[TARGET].cat.codes
# Decision B: unwrap bedtime across midnight
df["bedtime_shifted"] = np.where(df["bedtime_hour"] < 12,
                                 df["bedtime_hour"] + 24, df["bedtime_hour"])

num_cols = ["age", "bedtime_shifted", "screen_time_before_bed_min",
            "screen_brightness_pct", "caffeine_intake_mg", "caffeine_last_hour",
            "physical_activity_min", "room_temperature_f", "ambient_noise_db",
            "sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
            "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
            "next_day_fatigue_score"]
cat_cols = ["gender", "chronotype", "occupation", "primary_app_category",
            "blue_light_filter_on"]

# Figure 1
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x=TARGET, order=ORDER, color="#4C78A8", ax=ax)
total = len(df)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.0f}\n({p.get_height() / total:.1%})",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.set_title("Figure 1: Distribution of sleep_debt_category")
ax.set_ylabel("Count")
ax.set_ylim(0, df[TARGET].value_counts().max() * 1.15)
plt.tight_layout()
plt.show()

# Figure 2
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df["bedtime_hour"], bins=48, kde=True, ax=axes[0], color="#F58518")
axes[0].set_title("Raw bedtime_hour (wraps at midnight)")
sns.histplot(df["bedtime_shifted"], bins=48, kde=True, ax=axes[1], color="#54A24B")
axes[1].set_title("Shifted bedtime (22 -> 28 = 10pm -> 4am)")
fig.suptitle("Figure 2: Bedtime before and after unwrapping midnight")
plt.tight_layout()
plt.show()

# Figure 3
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for ax, c in zip(axes.ravel(), num_cols):
    sns.boxplot(data=df, x=TARGET, y=c, order=ORDER, ax=ax,
                fliersize=1.5, palette="viridis")
    ax.set_xlabel("")
    ax.set_title(c, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Figure 3: Numeric features by sleep debt category", y=1.0)
plt.tight_layout()
plt.show()

# Figure 4
mi = mutual_info_classif(df[num_cols], df["target_code"], random_state=0)
mi = pd.Series(mi, index=num_cols).sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
mi.plot(kind="barh", color="#4C78A8", ax=ax)
ax.set_title("Figure 4: Mutual information with sleep_debt_category")
ax.set_xlabel("Mutual information (nats)")
plt.tight_layout()
plt.show()

# Figure 5
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for ax, c in zip(axes.ravel(), cat_cols):
    ct = pd.crosstab(df[c], df[TARGET], normalize="index")[ORDER]
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", legend=False)
    ax.set_title(c)
    ax.set_xlabel("")
    ax.set_ylabel("Share of rows")
    ax.tick_params(axis="x", rotation=30)
for ax in axes.ravel()[len(cat_cols):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.95, 0.15), title="Sleep debt")
fig.suptitle("Figure 5: Sleep debt mix within each categorical feature")
plt.tight_layout()
plt.show()

# Figure 6
corr = df[num_cols + ["target_code"]].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
            cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Figure 6: Spearman correlations (target_code: 0 = No Debt ... 3 = Severe)")
plt.tight_layout()
plt.show()

# Figure 7
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=df, x="total_sleep_hours", y="sleep_efficiency_pct",
                hue=TARGET, hue_order=ORDER, palette="viridis",
                s=10, alpha=0.4, ax=ax)
ax.set_title("Figure 7: Sleep duration vs efficiency, coloured by sleep debt")
ax.legend(title="Sleep debt", markerscale=2)
plt.tight_layout()
plt.show()

# Figure 8
y = df["target_code"]
outcome_cols = ["total_sleep_hours", "sleep_efficiency_pct", "awakenings_count",
                "sleep_onset_latency_min", "rem_sleep_pct", "deep_sleep_pct",
                "next_day_fatigue_score"]
feature_sets = {
    "All features": num_cols + cat_cols,
    "Pre-sleep only": [c for c in num_cols if c not in outcome_cols] + cat_cols,
}

def make_pipe(model, cols):
    nums = [c for c in cols if c in num_cols]
    cats = [c for c in cols if c in cat_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
    ])
    return Pipeline([("pre", pre), ("model", model)])

models = {
    "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced",
                                                           random_state=0),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for fs_name, cols in feature_sets.items():
    X = df[cols].copy()
    X["blue_light_filter_on"] = X["blue_light_filter_on"].astype(str) if "blue_light_filter_on" in X else None
    for m_name, m in models.items():
        s = cross_val_score(make_pipe(m, cols), X, y, cv=cv,
                            scoring="f1_macro", n_jobs=-1)
        rows.append({"Feature set": fs_name, "Model": m_name, "Macro-F1": s.mean()})
res = pd.DataFrame(rows)
print(res)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=res, x="Feature set", y="Macro-F1", hue="Model", palette="viridis", ax=ax)
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_title("Figure 8: 5-fold CV macro-F1 by model and feature set")
plt.tight_layout()
plt.show()

# ---------- Final hold-out check of the recommended model (pre-sleep features) ----------
cols = feature_sets["Pre-sleep only"]
X = df[cols].copy()
X["blue_light_filter_on"] = X["blue_light_filter_on"].astype(str)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
best = make_pipe(HistGradientBoostingClassifier(class_weight="balanced", random_state=0), cols)
best.fit(Xtr, ytr)
pred = best.predict(Xte)
print(classification_report(yte, pred, target_names=ORDER))
print("Macro-F1:", f1_score(yte, pred, average="macro"))
print("QWK:", cohen_kappa_score(yte, pred, weights="quadratic"))
```

One thing to check first: in Figure 7, if the classes form clean vertical bands along `total_sleep_hours`, the label is essentially a binned version of that column. In that case the all-features score in Figure 8 will be close to perfect, and only the pre-sleep score says anything about the behaviours that drive sleep debt.