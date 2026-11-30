I haven't run any of this, because `df` isn't available in my workspace. Everything below comes from your schema and `describe()` output, and the code is written to run on your `df` as-is. Three things in the summary statistics shaped the whole analysis:

- **`bedtime_hour` wraps around midnight.** Its mean (13.9) and median (22.2) are far apart, and the 25th percentile is 1.09. Evening bedtimes (about 22–24) and after-midnight bedtimes (about 0–3) sit at opposite ends of the number line.
- **The target is imbalanced and ordered.** "Mild" has 4,393 of 8,500 rows (51.7%), and the four classes run No Debt < Mild < Moderate < Severe.
- **Seven columns describe the night's outcome.** These are `total_sleep_hours`, `sleep_efficiency_pct`, `next_day_fatigue_score`, `sleep_onset_latency_min`, `rem_sleep_pct`, `deep_sleep_pct` and `awakenings_count`. A category called "sleep debt" is very likely computed from some of them, so they may leak the label.

## Analysis decisions

**D1. Drop `user_id`.**
- *Question:* Does it carry signal?
- *Why:* It is a unique int64 identifier (8,500 unique values). A tree model could memorise it, and a linear model gains nothing from it.
- *Alternative:* Keep it as a numeric feature in case rows are ordered by time. I rejected this because the description gives no ordering semantics, and an accidental order effect would not generalise.

**D2. Transform `bedtime_hour` into hours since 18:00.**
- *Question:* How do I make bedtime usable as a number?
- *Why:* The formula `(bedtime − 18) mod 24` turns 22:00 into 4, 00:30 into 6.5 and 02:00 into 8. This gives one continuous, ordered "lateness" scale. Figure 2 checks that it removes the split.
- *Alternative:* sin/cos circular encoding. It is correct but harder to read in box plots, and the real clock cut point sits in the afternoon, where nobody goes to bed. A linear shift therefore loses nothing.

**D3. Treat the seven sleep-outcome columns as a leakage risk.**
- *Question:* Which columns would a model not have when it needs to make a prediction?
- *Why:* `total_sleep_hours` and the other outcome columns are measured after the night, which is the same thing the debt label summarises. Figure 4 will show whether `total_sleep_hours` separates the classes almost perfectly. Figure 8 compares models with and without these columns.
- *Alternative:* Use every column and report the high score. That gives a misleadingly good model that cannot predict ahead of time.

**D4. Keep outliers; don't clip.**
- *Question:* Are the extreme values errors?
- *Why:* They are all plausible. `caffeine_intake_mg` goes up to 500 mg, `screen_time_before_bed_min` up to 240 and `awakenings_count` up to 11. The recommended models are tree-based, so they are insensitive to magnitude. Logistic regression gets a scaler.
- *Alternative:* Winsorise at the 1st/99th percentile. I rejected it because the extremes are probably real heavy users, which is the signal we want.

**D5. Encoding.**
- *Question:* How do I feed the 5 string columns and the bool column to the models?
- *Why:* `gender`, `chronotype`, `occupation` and `primary_app_category` are nominal with 3–7 levels, so one-hot encoding is cheap and leaves no false ordering. `blue_light_filter_on` becomes 0/1. The target is ordinal-encoded 0–3 so quadratic-weighted kappa can use the order.
- *Alternative:* Ordinal-encode the nominal columns. I rejected it because it imposes a false order on linear models.

**D6. Class imbalance.**
- *Question:* How do I stop the models from just predicting "Mild"?
- *Why:* Mild is about 52% of the rows, so accuracy would look decent even for a lazy model. I use `class_weight="balanced"` and stratified CV. This needs no data duplication and works with all three candidate models.
- *Alternative:* Oversample (SMOTE-style). It isn't in the allowed libraries, and it can create unrealistic synthetic rows when features include categories.

## Visualizations

**Figure 1 – Target distribution**
- *Question:* How imbalanced is `sleep_debt_category`?
- *Why:* The target has four ordered categories, so a count bar chart with percentage labels shows both size and balance. I colour it with a single-hue light-to-dark sequence, since the order is meaningful. The same colours are used for the target in every figure.
- *Alternative:* A pie chart. I rejected it because it makes similar-sized slices hard to compare, and it implies parts of a whole when I care about ordered levels.

**Figure 2 – `bedtime_hour` before and after the transform**
- *Question:* Is the raw bedtime really split, and does the shift fix it?
- *Why:* This is one continuous float column, so histograms are the right tool. Two panels side by side let you see the two clusters (late evening and after midnight) become one.
- *Alternative:* A box plot. It would hide the bimodality, which is exactly what I need to show.

**Figure 3 – Behavioural/environment numeric features vs the target**
- *Question:* Which pre-sleep numeric features differ across debt levels?
- *Why:* The features are numeric and the target is categorical, so a box plot per class shows medians, spread and outliers in one small panel. A 3×3 grid covers `age`, `bedtime_shift`, `screen_time_before_bed_min`, `screen_brightness_pct`, `caffeine_intake_mg`, `caffeine_last_hour`, `physical_activity_min`, `room_temperature_f` and `ambient_noise_db`. The grid also gives each feature its own y-axis, since the units are different.
- *Alternative:* Violin plots. With 4 classes × 9 features they add visual weight without more information, and they hide the outlier points I want to see for D4.

**Figure 4 – Sleep-outcome numeric features vs the target (leakage check)**
- *Question:* Do the outcome columns, especially `total_sleep_hours`, separate the classes almost perfectly?
- *Why:* This is the same box-plot design as Figure 3, applied to the 7 outcome columns so the two figures compare directly. If the boxes of `total_sleep_hours` barely overlap across classes, D3 is confirmed.
- *Alternative:* Overlaid KDE curves per class. They show overlap well, but 7 panels × 4 curves get cluttered, and boxes also show the medians.

**Figure 5 – Categorical features vs the target**
- *Question:* Does the debt mix change by `gender`, `chronotype`, `occupation`, `primary_app_category` or `blue_light_filter_on`?
- *Why:* These are low-cardinality categories against a categorical target. 100%-stacked horizontal bars show the class mix inside each level, so groups of different sizes can be compared fairly. Horizontal bars also keep the long `primary_app_category` labels readable.
- *Alternative:* Raw-count grouped bars. I rejected them because group size would hide the differences in proportion.

**Figure 6 – Correlation heatmap**
- *Question:* Which features are related to each other and to the ordered target?
- *Why:* All the numeric features (with the shifted bedtime) plus the target's 0–3 code go into one Spearman matrix. Spearman fits because the target is ordinal and several features are skewed (`caffeine_intake_mg`, `screen_time_before_bed_min`). A diverging colour scale centred at 0 separates positive from negative. I mask the upper triangle to avoid repetition.
- *Alternative:* Pearson. It assumes linearity and is sensitive to the skewed tails. A seaborn pairplot would also work but would be unreadable with 17 columns and 8,500 rows.

**Figure 7 – Screen time vs total sleep, coloured by class**
- *Question:* Does a behavioural variable (`screen_time_before_bed_min`) relate to sleep obtained, and where do the debt classes sit?
- *Why:* These are two continuous variables with a categorical colour layer. A scatter on a 2,000-row random sample, with transparency, avoids overplotting while still showing class bands.
- *Alternative:* A hexbin plot. It handles density well but cannot show four classes at once.

**Figure 8 – Model comparison with and without leakage columns**
- *Question:* Which model fits best, and how much of the score comes from the leakage columns?
- *Why:* A grouped bar chart of 5-fold stratified-CV macro-F1 for three models (logistic regression, random forest, histogram gradient boosting) shows two feature sets side by side. "Pre-sleep" excludes the outcome columns and "All" includes them. Error bars show the fold standard deviation. This puts the model recommendation on evidence.
- *Alternative:* A single train/test split. It gives one noisy number, and with 8,500 rows cross-validation is cheap.

## Model and metric recommendation

**Model: histogram gradient boosting (`HistGradientBoostingClassifier`), with `class_weight="balanced"`.**
- *Question:* Which model should predict `sleep_debt_category`?
- *Why:* The data mixes numeric and one-hot categorical columns and probably has nonlinear effects and interactions (for example caffeine timing × chronotype × bedtime). Boosted trees capture these without scaling and are robust to the outliers kept in D4. Random forest is a close second.
- *Alternative:* Logistic regression. It stays in as a baseline, and I'd choose it if interpretability mattered most. kNN and SVM were rejected because they need scaling and are slow or sensitive on mixed one-hot data. Neural nets were rejected as overkill for 8,500 rows of tabular data.

**Metric: macro-averaged F1 as the headline, with quadratic-weighted kappa as a secondary metric.**
- *Question:* How should we score the model?
- *Why:* Macro-F1 gives each class equal weight, so the minority "Severe" and "No Debt" classes count as much as "Mild". Quadratic-weighted kappa uses the order, so confusing Severe with No Debt costs more than confusing Mild with Moderate.
- *Alternative:* Accuracy. It rewards always predicting "Mild" (about 52%). ROC-AUC (one-vs-rest) is also threshold-free but ignores the ordering and the cost of mistakes.

**Final model choice.** Use the "pre-sleep" feature set for any real prediction, since the outcome columns aren't known in advance. If Figure 8 shows a big gap between the two sets, the gap measures the leakage. Then treat the "All" score as an upper bound, not a result to report.

## Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score

sns.set_theme(style="whitegrid", font_scale=0.9)

# ---------- Preparation (decisions D1-D6) ----------
TARGET = "sleep_debt_category"
order = ["No Debt", "Mild", "Moderate", "Severe"]
# one hue, light -> dark, because the target is ordered
palette = dict(zip(order, ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]))

d = df.drop(columns=["user_id"]).copy()                       # D1
d[TARGET] = pd.Categorical(d[TARGET], categories=order, ordered=True)
d["debt_code"] = d[TARGET].cat.codes                          # 0..3 for ordinal metrics
d["bedtime_shift"] = (d["bedtime_hour"] - 18) % 24            # D2: hours since 18:00
d["blue_light_filter_on"] = d["blue_light_filter_on"].astype(int)  # D5

behav_num = ["age", "bedtime_shift", "screen_time_before_bed_min", "screen_brightness_pct",
             "caffeine_intake_mg", "caffeine_last_hour", "physical_activity_min",
             "room_temperature_f", "ambient_noise_db"]
outcome_num = ["sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
               "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
               "next_day_fatigue_score"]                      # D3: leakage risk
cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
cat_plot = cat_cols + ["blue_light_filter_on"]

print(d[TARGET].value_counts(normalize=True).reindex(order).round(3))
print("rows with 0 mg caffeine:", (d["caffeine_intake_mg"] == 0).sum(),
      "| their caffeine_last_hour describe:\n",
      d.loc[d["caffeine_intake_mg"] == 0, "caffeine_last_hour"].describe())

# Figure 1
counts = d[TARGET].value_counts().reindex(order)
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(x=counts.index, y=counts.values, palette=palette, order=order, ax=ax)
for i, v in enumerate(counts.values):
    ax.text(i, v + 40, f"{v}\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, counts.max() * 1.18)
ax.set_xlabel("")
ax.set_ylabel("Participants")
ax.set_title("Figure 1: Target distribution (sleep_debt_category)")
plt.tight_layout()
plt.show()

# Figure 2
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(d["bedtime_hour"], bins=48, color="#4292c6", ax=axes[0])
axes[0].set_title("Raw bedtime_hour (split at midnight)")
axes[0].set_xlabel("bedtime_hour (0-24)")
sns.histplot(d["bedtime_shift"], bins=48, color="#2171b5", ax=axes[1])
axes[1].set_title("bedtime_shift = (bedtime_hour - 18) mod 24")
axes[1].set_xlabel("Hours since 18:00")
fig.suptitle("Figure 2: Bedtime before and after the circular shift")
plt.tight_layout()
plt.show()

# Figure 3
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, col in zip(axes.ravel(), behav_num):
    sns.boxplot(data=d, x=TARGET, y=col, order=order, palette=palette,
                fliersize=1.5, linewidth=0.8, ax=ax)
    ax.set_xlabel("")
    ax.set_title(col, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Figure 3: Behavioural / environment numeric features by sleep debt category", y=1.0)
plt.tight_layout()
plt.show()

# Figure 4
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, col in zip(axes.ravel(), outcome_num):
    sns.boxplot(data=d, x=TARGET, y=col, order=order, palette=palette,
                fliersize=1.5, linewidth=0.8, ax=ax)
    ax.set_xlabel("")
    ax.set_title(col, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
axes.ravel()[-1].axis("off")
fig.suptitle("Figure 4: Sleep-outcome features by category (leakage check)", y=1.0)
plt.tight_layout()
plt.show()

# Figure 5
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, col in zip(axes.ravel(), cat_plot):
    ct = pd.crosstab(d[col], d[TARGET], normalize="index")[order] * 100
    ct = ct.sort_values("No Debt")
    ct.plot(kind="barh", stacked=True, color=[palette[o] for o in order],
            edgecolor="white", linewidth=1.0, width=0.75, legend=False, ax=ax)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of group")
    ax.set_ylabel("")
    ax.set_title(col, fontsize=10)
axes.ravel()[-1].axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=palette[o]) for o in order]
axes.ravel()[-1].legend(handles, order, title="Sleep debt", loc="center", frameon=False)
fig.suptitle("Figure 5: Sleep debt mix within each categorical feature", y=1.0)
plt.tight_layout()
plt.show()

# Figure 6
corr_cols = behav_num + outcome_num + ["blue_light_filter_on", "debt_code"]
corr = d[corr_cols].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 6.5},
            linewidths=0.5, linecolor="white", cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Figure 6: Spearman correlations (debt_code = 0 No Debt ... 3 Severe)")
plt.tight_layout()
plt.show()

# Figure 7
samp = d.sample(2000, random_state=0)
fig, ax = plt.subplots(figsize=(8, 5.5))
for o in order:
    s = samp[samp[TARGET] == o]
    ax.scatter(s["screen_time_before_bed_min"], s["total_sleep_hours"],
               s=14, alpha=0.55, color=palette[o], edgecolor="white", linewidth=0.3, label=o)
ax.set_xlabel("screen_time_before_bed_min")
ax.set_ylabel("total_sleep_hours")
ax.legend(title="Sleep debt", frameon=False)
ax.set_title("Figure 7: Screen time before bed vs total sleep (2,000-row sample)")
plt.tight_layout()
plt.show()

# Figure 8
y = d["debt_code"].values
pre_sleep = behav_num + ["blue_light_filter_on"] + cat_cols
all_feats = pre_sleep + outcome_num

def make_pre(feats, scale):
    nums = [c for c in feats if c not in cat_cols]
    tf = [("num", StandardScaler() if scale else "passthrough", nums),
          ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in feats if c in cat_cols])]
    return ColumnTransformer(tf)

models = {
    "Logistic regression": (lambda f: Pipeline([("p", make_pre(f, True)),
                              ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))])),
    "Random forest": (lambda f: Pipeline([("p", make_pre(f, False)),
                        ("m", RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                      class_weight="balanced_subsample",
                                                      n_jobs=-1, random_state=0))])),
    "Hist. gradient boosting": (lambda f: Pipeline([("p", make_pre(f, False)),
                                 ("m", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06,
                                                                       class_weight="balanced",
                                                                       random_state=0))])),
}
scoring = {"macro_f1": make_scorer(f1_score, average="macro"),
           "qwk": make_scorer(cohen_kappa_score, weights="quadratic")}
cv = StratifiedKFold(5, shuffle=True, random_state=0)

rows = []
for fs_name, feats in [("Pre-sleep features", pre_sleep), ("All incl. outcomes", all_feats)]:
    for m_name, builder in models.items():
        res = cross_validate(builder(feats), d[feats], y, cv=cv, scoring=scoring)
        rows.append(dict(model=m_name, features=fs_name,
                         f1_mean=res["test_macro_f1"].mean(), f1_std=res["test_macro_f1"].std(),
                         qwk_mean=res["test_qwk"].mean()))
res_df = pd.DataFrame(rows)
print(res_df.round(3))

fig, ax = plt.subplots(figsize=(9, 5))
sets = ["Pre-sleep features", "All incl. outcomes"]
set_colors = {"Pre-sleep features": "#4292c6", "All incl. outcomes": "#08306b"}
xpos = np.arange(len(models))
w = 0.36
for i, fs in enumerate(sets):
    sub = res_df[res_df["features"] == fs].set_index("model").loc[list(models)]
    ax.bar(xpos + (i - 0.5) * w, sub["f1_mean"], w, yerr=sub["f1_std"], capsize=3,
           color=set_colors[fs], edgecolor="white", linewidth=1.0, label=fs)
    for x, v in zip(xpos + (i - 0.5) * w, sub["f1_mean"]):
        ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(xpos)
ax.set_xticklabels(list(models))
ax.set_ylabel("Macro-F1 (5-fold stratified CV)")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)
ax.set_title("Figure 8: Model comparison with and without sleep-outcome columns")
plt.tight_layout()
plt.show()
```

Figure 8 is the one to read first. A large gap between the two feature sets would confirm D3 and make the outcome columns off-limits for a real prediction model. A small gap would mean the label is driven by behaviour and environment, which would change my recommendation.