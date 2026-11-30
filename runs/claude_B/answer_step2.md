Your results change a few of my earlier decisions. The biggest is that "Severe" has 25 rows, not the moderate imbalance I assumed. The corrected code is at the end.

## 1. What each figure shows

**Figure 1 (target).** Mild has 4393 rows (51.7%), Moderate 2361 (27.8%), No Debt 1721 (20.2%) and Severe 25 (0.3%). Severe is not a rare class in the usual sense. It is too small to learn from or evaluate. My earlier description of "moderate imbalance" was wrong about it.

**Figure 2 (bedtime).** The raw column has two clusters, 21–24 h and 0–3.5 h, with nothing between 5 and 20 h. After shifting, it is a single smooth hump from about 20.8 to 27.5, slightly right-skewed. The transformation worked.

**Figure 3 (numeric vs target).**
- `total_sleep_hours` is the strongest separator, with medians of about 7.6, 6.8, 5.9 and 4.7 h from No Debt to Severe. The class boxes overlap by roughly an hour around the 6 h and 7 h boundaries, so the label is not a plain cut-off on sleep hours.
- `bedtime_shifted` rises steadily with debt, with medians of about 23.0, 23.6, 24.5 and 25.4. `next_day_fatigue_score` also rises clearly.
- `sleep_onset_latency_min` and `caffeine_intake_mg` show a modest upward shift.
- `age` is nearly identical for the first three classes. Severe is younger (median about 21), but that is 25 people.
- `screen_brightness_pct`, `room_temperature_f`, `physical_activity_min`, `deep_sleep_pct` and `awakenings_count` look flat. Noise, REM %, efficiency, screen time and caffeine timing show at most small shifts.

**Figure 4 (mutual information).** `total_sleep_hours` scores about 0.55, `next_day_fatigue_score` about 0.18 and `bedtime_shifted` about 0.075. `sleep_onset_latency_min` is about 0.02, and everything else is near zero. Values below about 0.01 are estimator noise. This measure is univariate, so it cannot show interactions such as age with sleep hours.

**Figure 5 (categorical vs target).**
- `chronotype` is the only strong categorical. Early Birds are about 33% No Debt and about 13% Moderate. Night Owls are about 9% No Debt and about 43% Moderate.
- `primary_app_category` and `gender` show small differences. For example, E-Reading has the highest No Debt share (about 26%) and Non-Binary a slightly higher Moderate share.
- `occupation` and `blue_light_filter_on` look flat, at about 20% vs 21% No Debt for the filter.
- Severe is invisible as a stacked segment because it is 0.3% of rows.

**Figure 6 (correlations).**
- The pre-sleep features are essentially uncorrelated with each other (|ρ| ≤ 0.03), so there is no multicollinearity among them.
- The post-sleep variables are tied together: sleep efficiency vs awakenings is −0.60, fatigue vs sleep hours −0.68, and latency vs sleep efficiency −0.48.
- `sleep_onset_latency_min` correlates with screen time (0.32), caffeine (0.36), caffeine timing (0.19) and noise (0.17). It looks like a mediator between behaviours and sleep loss.
- Target correlations: total sleep −0.71, fatigue 0.54, bedtime 0.37, latency 0.21.
- **Age has ρ = −0.53 with `total_sleep_hours` but about 0 (−0.01) with the target.** That pattern is what you would see if debt is sleep relative to an age-dependent need. This is a hypothesis, and I test it below.

**Figure 7 (sleep hours vs efficiency).** The classes sit in overlapping vertical bands along `total_sleep_hours`: Moderate mostly below about 6–7 h, Mild about 6–8 h, No Debt above about 7 h, and Severe below about 5.5 h. Efficiency does not separate the classes at all. The overlap between 6 and 8 h means the label depends on something besides sleep hours.

**Figure 8 (CV model comparison).**
- With all features, gradient boosting reaches 0.874 macro-F1 and logistic regression 0.676. The gap suggests non-linear or threshold structure that the linear model misses.
- Pre-sleep features only give 0.332 and 0.300. This is low, and the 4-class macro-F1 is capped by Severe, which scores 0.
- On the hold-out split, accuracy is 0.46, below the 0.517 you get by always predicting Mild. Balanced class weights trade accuracy for recall. QWK is 0.30.
- The hold-out has only 5 Severe rows, so its Severe F1 and the macro-F1 it feeds are close to meaningless.
- There is no baseline in the figure. I added one, because 0.33 cannot be read without it.

## 2. Do the results change my decisions?

| Decision | Verdict | Why |
|---|---|---|
| A: drop `user_id` | Unchanged | Nothing suggests an ordering signal. |
| B: shift `bedtime_hour` | Unchanged | Figure 2 confirms the problem and the fix. Bedtime is the strongest pre-sleep predictor. |
| C: leakage split | Kept and sharpened | `total_sleep_hours` is effectively the label (MI 0.55). Fatigue and latency are consequences. I add two diagnostic feature sets (below). |
| D: keep outliers | Unchanged | Outliers are plausible values, and boosted trees ignore them. |
| E: one-hot encoding | Unchanged | `chronotype` looks monotone in Figure 5, but with 3 levels one-hot loses nothing. |
| **F: class imbalance** | **Changed** | Severe has 25 rows, so `class_weight="balanced"` gives it about 85× the weight of Mild, which just fits noise. Each CV fold holds about 5 Severe rows. |
| Model: boosting + logistic baseline | Kept, with tuning | Boosting wins clearly with the leaky features. On pre-sleep features the two are close, so I regularise the booster. |
| Metric: macro-F1 + QWK | Kept, computed differently | 25% of a 4-class macro-F1 comes from a class that can't be scored. I use the merged target and add accuracy vs a dummy baseline. |

**New decision G: merge Moderate and Severe into "Moderate/Severe" for modelling.**
1. *Question:* How do we evaluate when one class has 25 rows?
2. *Why:* Severe is 0.3% of rows and about 5 rows per fold, so its F1 is undefined or noisy. The merged class has 2386 rows (28.1%), and the order No Debt < Mild < Moderate/Severe is kept. Every Severe row has about 5.5 h of sleep or less, so Severe can still be flagged by a simple rule on `total_sleep_hours` if you need it.
3. *Alternatives:* Keep four classes with weights. Rejected because the Severe score would be pure noise. Drop Severe rows. Rejected because it discards real cases and the model could never predict them. Oversample Severe. Rejected because 25 rows copied 100 times is memorisation, and SMOTE breaks the one-hot columns.

**New decision H: test whether age sets the sleep need.**
1. *Question:* Does the label depend on sleep hours relative to age?
2. *Why:* Age has ρ = −0.53 with sleep hours and about 0 with the target, and the classes overlap in Figure 7. I add feature sets "`total_sleep_hours` only" and "`total_sleep_hours` + `age`", plus a "no `total_sleep_hours`" set to see how much fatigue and latency recover.
3. *Alternative:* Build a hand-crafted "age-adjusted sleep gap" feature. Rejected until the data support it, because I would be guessing the need curve.

**New decision I: regularise the booster and add baselines.**
1. *Question:* How do we keep a booster from overfitting a weak signal, and how do we read 0.33?
2. *Why:* Pre-sleep signal is weak, so I use a small learning rate, 15 leaves, L2 regularisation and early stopping. I add a stratified-random dummy baseline and repeated 5×2 stratified CV for stable estimates.
3. *Alternative:* Tune with a grid search. Rejected for now, because the feature-set question matters far more than the hyperparameters.

## 3. New and changed figures

**Figure 3 (changed).** Same boxplot grid, but each class label now shows its n, so readers don't over-trust the Severe box (n = 25). I kept boxplots because the features are skewed and the medians carry the message. The alternative of dropping Severe from the grid was rejected because its shift is consistent with the trend.

**Figure 4 (changed).** Mutual information now uses the 3-class target, so Severe's 25 rows no longer drive the estimates. The chart type stays, because it ranks 16 features in one view.

**Figure 5 (changed).** It now uses the merged target, so the third segment is visible. The alternative of keeping 4 classes was rejected because Severe was an invisible sliver.

**Figure 7 (changed).** Severe points are drawn on top, larger and outlined, so the 25 points can be seen.

**Figure 8 (changed).** The data are unchanged: macro-F1 by model and feature set. It now has 5 feature sets, error bars from repeated CV, and a dashed dummy baseline. Grouped bars are still the best way to show the model and feature-set effects together. A table would hide the gap between the sets.

**Figure 9 (new): age vs `total_sleep_hours`, coloured by class.**
1. *Question:* Do the class boundaries shift with age?
2. *Why this chart:* Both variables are continuous, and the colour carries the class. A tilt in the colour boundaries would confirm the "age-dependent need" hypothesis from the correlations.
3. *Alternative:* A boxplot of age by class. Rejected because the three main classes have the same age distribution, so it would hide the interaction.

**Figure 10 (new): `bedtime_shifted` and `total_sleep_hours` by chronotype.**
1. *Question:* Is the chronotype effect in Figure 5 carried by bedtime and sleep duration?
2. *Why this chart:* It compares a 3-level categorical with two continuous variables, so side-by-side boxplots fit. The question is whether chronotype adds information beyond bedtime.
3. *Alternative:* A chi-square table. Rejected because it gives a p-value without showing the direction or size of the effect.

**Figure 11 (new): row-normalised confusion matrix of the pre-sleep boosting model (out-of-fold predictions).**
1. *Question:* When the model errs, are the errors adjacent classes (acceptable for an ordinal target) or far ones?
2. *Why this chart:* A confusion-matrix heatmap shows error structure that a single score hides. Row normalisation is needed because Mild dominates.
3. *Alternative:* Raw counts. Rejected because the Mild row would swamp the others.

## 4. Corrected code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, cross_val_predict)
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (make_scorer, cohen_kappa_score, confusion_matrix,
                             classification_report, f1_score, accuracy_score)

sns.set_theme(style="whitegrid")
ORDER4 = ["No Debt", "Mild", "Moderate", "Severe"]
ORDER3 = ["No Debt", "Mild", "Moderate/Severe"]
TARGET = "sleep_debt_category"

# ---------- Preparation (Decisions A, B, E, G) ----------
df = df.copy().drop(columns=["user_id"])                       # Decision A
df[TARGET] = pd.Categorical(df[TARGET], categories=ORDER4, ordered=True)
df["target4"] = df[TARGET].cat.codes
df["target3"] = df["target4"].clip(upper=2)                    # Decision G: merge Moderate+Severe
df["target3_label"] = pd.Categorical(df["target3"].map(dict(enumerate(ORDER3))),
                                     categories=ORDER3, ordered=True)
df["bedtime_shifted"] = np.where(df["bedtime_hour"] < 12,      # Decision B
                                 df["bedtime_hour"] + 24, df["bedtime_hour"])
df["blue_light_filter_on"] = df["blue_light_filter_on"].astype(str)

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
sns.countplot(data=df, x=TARGET, order=ORDER4, color="#4C78A8", ax=ax)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.0f}\n({p.get_height() / len(df):.1%})",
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
n_per = df[TARGET].value_counts()
xlabels = [f"{c}\n(n={n_per[c]})" for c in ORDER4]
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for ax, c in zip(axes.ravel(), num_cols):
    sns.boxplot(data=df, x=TARGET, y=c, hue=TARGET, order=ORDER4, hue_order=ORDER4,
                palette="viridis", legend=False, fliersize=1.5, ax=ax)
    ax.set_xticks(range(4))
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_xlabel("")
    ax.set_title(c, fontsize=10)
fig.suptitle("Figure 3: Numeric features by sleep debt category (Severe n=25: read with care)", y=1.0)
plt.tight_layout()
plt.show()

# Figure 4
mi = mutual_info_classif(df[num_cols], df["target3"], random_state=0)
mi = pd.Series(mi, index=num_cols).sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
mi.plot(kind="barh", color="#4C78A8", ax=ax)
ax.set_title("Figure 4: Mutual information with 3-class sleep debt\n(values < ~0.01 are noise)")
ax.set_xlabel("Mutual information (nats)")
plt.tight_layout()
plt.show()

# Figure 5
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for ax, c in zip(axes.ravel(), cat_cols):
    ct = pd.crosstab(df[c], df["target3_label"], normalize="index")[ORDER3]
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", legend=False)
    ax.set_title(c)
    ax.set_xlabel("")
    ax.set_ylabel("Share of rows")
    ax.tick_params(axis="x", rotation=30)
for ax in axes.ravel()[len(cat_cols):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.95, 0.15), title="Sleep debt")
fig.suptitle("Figure 5: Sleep debt mix within each categorical feature (Moderate+Severe merged)")
plt.tight_layout()
plt.show()

# Figure 6
corr = df[num_cols + ["target4"]].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
            cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Figure 6: Spearman correlations (target4: 0 = No Debt ... 3 = Severe)")
plt.tight_layout()
plt.show()

# Figure 7
fig, ax = plt.subplots(figsize=(8, 6))
main = df[df[TARGET] != "Severe"]
sns.scatterplot(data=main, x="total_sleep_hours", y="sleep_efficiency_pct",
                hue=TARGET, hue_order=ORDER4[:3], palette="viridis",
                s=10, alpha=0.4, ax=ax)
sev = df[df[TARGET] == "Severe"]
ax.scatter(sev["total_sleep_hours"], sev["sleep_efficiency_pct"], s=40,
           color="#FDE725", edgecolor="black", linewidth=0.8, label="Severe (n=25)", zorder=5)
ax.set_title("Figure 7: Sleep duration vs efficiency, coloured by sleep debt")
ax.legend(title="Sleep debt", markerscale=1.5)
plt.tight_layout()
plt.show()

# ---------- Modelling setup (Decisions C, G, H, I) ----------
y3 = df["target3"]
outcome_cols = ["total_sleep_hours", "sleep_efficiency_pct", "awakenings_count",
                "sleep_onset_latency_min", "rem_sleep_pct", "deep_sleep_pct",
                "next_day_fatigue_score"]
pre_sleep = [c for c in num_cols if c not in outcome_cols] + cat_cols
feature_sets = {
    "total_sleep_hours only": ["total_sleep_hours"],
    "total_sleep_hours + age": ["total_sleep_hours", "age"],
    "All features": num_cols + cat_cols,
    "All except total_sleep_hours": [c for c in num_cols + cat_cols if c != "total_sleep_hours"],
    "Pre-sleep only": pre_sleep,
}

def make_pipe(model, cols):
    nums = [c for c in cols if c in num_cols]
    cats = [c for c in cols if c in cat_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
    ])
    return Pipeline([("pre", pre), ("model", model)])

def get_models():
    return {
        "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            l2_regularization=1.0, early_stopping=True,
            class_weight="balanced", random_state=0),
    }

scoring = {"f1": "f1_macro",
           "qwk": make_scorer(cohen_kappa_score, weights="quadratic")}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0)

# Dummy baseline
dummy = cross_validate(make_pipe(DummyClassifier(strategy="stratified", random_state=0),
                                 feature_sets["All features"]),
                       df[feature_sets["All features"]], y3, cv=cv, scoring=scoring, n_jobs=-1)
dummy_f1 = dummy["test_f1"].mean()
print(f"Dummy (stratified) macro-F1: {dummy_f1:.3f}, QWK: {dummy['test_qwk'].mean():.3f}")
print(f"Majority-class accuracy: {y3.value_counts(normalize=True).max():.3f}")

rows = []
for fs_name, cols in feature_sets.items():
    for m_name, m in get_models().items():
        r = cross_validate(make_pipe(m, cols), df[cols], y3, cv=cv,
                           scoring=scoring, n_jobs=-1)
        rows.append({"Feature set": fs_name, "Model": m_name,
                     "F1": r["test_f1"].mean(), "F1_std": r["test_f1"].std(),
                     "QWK": r["test_qwk"].mean()})
res = pd.DataFrame(rows)
print(res.round(3))

# Figure 8
piv = res.pivot(index="Feature set", columns="Model", values="F1").loc[list(feature_sets)]
err = res.pivot(index="Feature set", columns="Model", values="F1_std").loc[list(feature_sets)]
fig, ax = plt.subplots(figsize=(11, 5))
piv.plot(kind="bar", yerr=err, capsize=3, ax=ax, colormap="viridis", rot=15)
ax.axhline(dummy_f1, color="red", linestyle="--", label=f"Dummy baseline ({dummy_f1:.2f})")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Macro-F1 (3-class)")
ax.set_title("Figure 8: Repeated 5x2 CV macro-F1 by feature set and model")
ax.legend()
plt.tight_layout()
plt.show()

# Figure 9
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=main, x="age", y="total_sleep_hours", hue=TARGET,
                hue_order=ORDER4[:3], palette="viridis", s=10, alpha=0.4, ax=ax)
ax.scatter(sev["age"], sev["total_sleep_hours"], s=40, color="#FDE725",
           edgecolor="black", linewidth=0.8, label="Severe (n=25)", zorder=5)
ax.set_title("Figure 9: Age vs total sleep hours, coloured by sleep debt")
ax.legend(title="Sleep debt", markerscale=1.5)
plt.tight_layout()
plt.show()

# Figure 10
chrono_order = ["Early Bird", "Intermediate", "Night Owl"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, c in zip(axes, ["bedtime_shifted", "total_sleep_hours"]):
    sns.boxplot(data=df, x="chronotype", y=c, hue="chronotype", order=chrono_order,
                hue_order=chrono_order, palette="viridis", legend=False,
                fliersize=1.5, ax=ax)
    ax.set_title(c)
    ax.set_xlabel("")
fig.suptitle("Figure 10: Bedtime and sleep duration by chronotype")
plt.tight_layout()
plt.show()

# Figure 11
cols = feature_sets["Pre-sleep only"]
best = make_pipe(get_models()["HistGradientBoosting"], cols)
oof = cross_val_predict(best, df[cols], y3,
                        cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=-1)
cm = confusion_matrix(y3, oof, normalize="true")
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            xticklabels=ORDER3, yticklabels=ORDER3, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Figure 11: Pre-sleep HistGradientBoosting\n(out-of-fold, row-normalised)")
plt.tight_layout()
plt.show()
print(classification_report(y3, oof, target_names=ORDER3))
print("Accuracy:", round(accuracy_score(y3, oof), 3),
      "| Macro-F1:", round(f1_score(y3, oof, average="macro"), 3),
      "| QWK:", round(cohen_kappa_score(y3, oof, weights="quadratic"), 3))
```

Two things to check in the new output:
- **Age hypothesis:** if "`total_sleep_hours` + age" scores clearly above "`total_sleep_hours` only", and Figure 9 shows tilted class boundaries, age sets the sleep need. In that case the all-features score is mostly a rule on sleep hours and age.
- **Pre-sleep scores:** if they stay near the dummy baseline, the honest conclusion is that behaviours explain only a little of the label. Bedtime and chronotype carry most of that.