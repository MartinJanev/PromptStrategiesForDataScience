I couldn't run this analysis. The attached file holds only the task description and summary statistics, not the rows themselves, because `df` exists only in your environment. Everything below comes from the schema, `describe()` and the five sample rows. Statements about what the figures will show are hypotheses to check when you run the code.

## What the summary already shows

**Target (Figure 1).** `sleep_debt_category` has four ordered levels: No Debt < Mild < Moderate < Severe. "Mild" is the most common class (4,393 of 8,500, about 52%), so the classes are imbalanced. Severe is probably the rarest, so plain accuracy would be misleading.

**Data issues to fix before modelling.**
- `bedtime_hour` wraps around midnight. The mean is 13.9, the median is 22.2 and the 25th percentile is 1.09, so values like 23.9 and 0.06 are only minutes apart. I recode it by adding 24 to values below 12, which puts bedtimes on a continuous scale from 18 to 36.
- `user_id` is an identifier and carries no signal, so I drop it.
- The sample rows suggest `total_sleep_hours` almost determines the label: 5.67 h is Moderate, 6.31 h and 6.98 h are Mild, and 7.42 h and 7.67 h are No Debt. If the label is derived from it, using it makes the model trivially accurate and useless for prediction.
- `sleep_efficiency_pct`, `sleep_onset_latency_min`, `awakenings_count`, `rem_sleep_pct`, `deep_sleep_pct` and `next_day_fatigue_score` are measured after or during sleep. They are consequences of the sleep night, not behaviours you could act on.

**Numeric features vs target (Figures 2–3).** I expect `total_sleep_hours` and `sleep_efficiency_pct` to separate the classes strongly. `next_day_fatigue_score` should rise with severity. Behavioural features (`screen_time_before_bed_min`, `caffeine_intake_mg`, `caffeine_last_hour`, `bedtime_hour`) should show smaller shifts.

**Categorical features vs target (Figure 4).** The plots show the share of each debt level within each category of `chronotype`, `occupation`, `gender`, `primary_app_category` and `blue_light_filter_on`. Night Owls, heavy-screen app categories and a blue-light filter being off are my guesses for the largest differences.

**Relationships between features (Figures 5–6).** A correlation heatmap will show how tightly the sleep-outcome features cluster. A scatter of sleep hours against efficiency, coloured by class, shows how separable the classes are.

## Model and metric recommendation

**Model:** a gradient-boosted tree classifier, `HistGradientBoostingClassifier` with `class_weight="balanced"`.
- The data is mixed tabular with likely non-linear effects and interactions.
- It needs no scaling and handles skew well.
- It is fast on 8,500 rows.
- Use multinomial logistic regression as an interpretable baseline.

**Metric:** macro-averaged F1 as the headline number, with quadratic weighted kappa (QWK) alongside it.
- Macro-F1 weights the rare Severe class equally with Mild, which accuracy does not.
- The target is ordinal, so confusing Severe with No Debt is worse than confusing Mild with Moderate. QWK penalises errors by distance.

**Validation:** stratified 5-fold cross-validation, run in two modes:
1. **All features**, to see the ceiling. If it is near perfect, `total_sleep_hours` is leaking the label.
2. **Behavioural features only**, excluding the sleep-outcome features, for a model that predicts debt from habits and environment. Figure 7 compares the two.

## Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, cohen_kappa_score, accuracy_score

sns.set_theme(style="whitegrid")
target = "sleep_debt_category"
order = ["No Debt", "Mild", "Moderate", "Severe"]
order = [o for o in order if o in df[target].unique()]
code_map = {c: i for i, c in enumerate(order)}

d = df.copy()
d[target] = pd.Categorical(d[target], categories=order, ordered=True)
# bedtime wraps around midnight -> put on continuous scale (18h..36h)
d["bedtime_adj"] = np.where(d["bedtime_hour"] < 12, d["bedtime_hour"] + 24, d["bedtime_hour"])
d["blue_light_filter_on"] = d["blue_light_filter_on"].astype(int)

num_cols = ["age", "bedtime_adj", "screen_time_before_bed_min", "screen_brightness_pct",
            "caffeine_intake_mg", "caffeine_last_hour", "physical_activity_min",
            "room_temperature_f", "ambient_noise_db", "sleep_onset_latency_min",
            "total_sleep_hours", "rem_sleep_pct", "deep_sleep_pct", "awakenings_count",
            "sleep_efficiency_pct", "next_day_fatigue_score"]
cat_cols = ["gender", "chronotype", "occupation", "primary_app_category", "blue_light_filter_on"]

# Figure 1
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
counts = d[target].value_counts().reindex(order)
sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax[0], palette="viridis")
for i, v in enumerate(counts.values):
    ax[0].text(i, v, f"{v}\n({v/len(d):.1%})", ha="center", va="bottom")
ax[0].set_title("Target distribution"); ax[0].set_ylabel("Count"); ax[0].set_xlabel("")
ax[1].pie(counts.values, labels=counts.index.astype(str), autopct="%1.1f%%", startangle=90)
ax[1].set_title("Class share")
plt.tight_layout(); plt.show()

# Figure 2
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for ax, c in zip(axes.ravel(), num_cols):
    sns.boxplot(data=d, x=target, y=c, order=order, ax=ax, palette="viridis", fliersize=1)
    ax.set_title(c); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
plt.suptitle("Numeric features by sleep debt category", y=1.0)
plt.tight_layout(); plt.show()

# Figure 3
key = ["total_sleep_hours", "sleep_efficiency_pct", "next_day_fatigue_score", "bedtime_adj"]
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, c in zip(axes.ravel(), key):
    for lvl in order:
        sns.kdeplot(d.loc[d[target] == lvl, c], ax=ax, label=lvl, fill=True, alpha=0.25)
    ax.set_title(f"Density of {c} by class"); ax.legend(title="Debt")
plt.tight_layout(); plt.show()

# Figure 4
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for ax, c in zip(axes.ravel(), cat_cols):
    ct = pd.crosstab(d[c], d[target], normalize="index")[order]
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", width=0.8)
    ax.set_title(f"{c}: class mix within category"); ax.set_ylabel("Proportion")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Debt", fontsize=8)
axes.ravel()[-1].axis("off")
plt.tight_layout(); plt.show()

# Figure 5
corr = d[num_cols + []].assign(target_code=d[target].map(code_map).astype(float)).corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
plt.title("Correlation matrix (target_code = ordinal encoding of debt)")
plt.tight_layout(); plt.show()

# Figure 6
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
sns.scatterplot(data=d.sample(min(3000, len(d)), random_state=0), x="total_sleep_hours",
                y="sleep_efficiency_pct", hue=target, hue_order=order, palette="viridis",
                s=15, alpha=0.7, ax=ax[0])
ax[0].set_title("Sleep hours vs efficiency")
sns.scatterplot(data=d.sample(min(3000, len(d)), random_state=0), x="screen_time_before_bed_min",
                y="bedtime_adj", hue=target, hue_order=order, palette="viridis",
                s=15, alpha=0.7, ax=ax[1])
ax[1].set_title("Screen time vs adjusted bedtime")
plt.tight_layout(); plt.show()

# Modelling setup
y = d[target].map(code_map).astype(int).values
outcome_cols = ["total_sleep_hours", "sleep_efficiency_pct", "sleep_onset_latency_min",
                "awakenings_count", "rem_sleep_pct", "deep_sleep_pct", "next_day_fatigue_score"]
behav_num = [c for c in num_cols if c not in outcome_cols]

def build(num, cat):
    X = pd.concat([d[num], pd.get_dummies(d[cat].astype(str), drop_first=True).astype(int)], axis=1)
    return X

X_all = build(num_cols, cat_cols)
X_beh = build(behav_num, cat_cols)
skf = StratifiedKFold(5, shuffle=True, random_state=42)

models = {
    "LogReg (balanced)": make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced")),
    "HistGB (balanced)": HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
}
rows = []
for fs_name, X in [("All features", X_all), ("Behavioural only", X_beh)]:
    for m_name, m in models.items():
        pred = cross_val_predict(m, X, y, cv=skf)
        rows.append({"features": fs_name, "model": m_name,
                     "accuracy": accuracy_score(y, pred),
                     "macro_F1": f1_score(y, pred, average="macro"),
                     "QWK": cohen_kappa_score(y, pred, weights="quadratic")})
res = pd.DataFrame(rows)
print(res.round(3))

# Figure 7
res_m = res.melt(id_vars=["features", "model"], value_vars=["accuracy", "macro_F1", "QWK"])
g = sns.catplot(data=res_m, x="variable", y="value", hue="model", col="features",
                kind="bar", height=4.5, aspect=1.2, palette="viridis")
g.set_titles("{col_name}"); g.set_axis_labels("", "CV score"); g.set(ylim=(0, 1))
plt.tight_layout(); plt.show()

# Figure 8
from sklearn.inspection import permutation_importance
best = HistGradientBoostingClassifier(class_weight="balanced", random_state=42).fit(X_beh, y)
pi = permutation_importance(best, X_beh, y, scoring="f1_macro", n_repeats=5, random_state=0)
imp = pd.Series(pi.importances_mean, index=X_beh.columns).sort_values().tail(15)
plt.figure(figsize=(8, 6))
imp.plot(kind="barh", color="teal")
plt.title("Permutation importance (behavioural-only model, macro-F1 drop)")
plt.tight_layout(); plt.show()
```

Figures 7 and 8 go beyond the required coverage. They show the leakage comparison and which habits matter once the outcome features are excluded. The permutation importance in Figure 8 is computed on the training data, so treat it as a rough ranking.