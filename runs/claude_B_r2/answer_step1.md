I wrote this from the schema and summary statistics you pasted. I haven't run the code against the real `df`, and the conclusions about the target's class balance, the leakage risk and the model are hypotheses for you to check in the figures.

## Data observations that drive the decisions

- **No missing values:** every column has a count of 8500.
- **`bedtime_hour` is circular:** its mean is 13.9 and its std is 10.8, but the median is 22.2 and the 25th percentile is 1.09. Bedtimes cluster around 22–24 and 0–2, so a raw numeric treatment is wrong.
- **`user_id` is an identifier:** it carries no signal.
- **Several columns are measured after or during sleep:** `total_sleep_hours`, `sleep_onset_latency_min`, `awakenings_count`, `sleep_efficiency_pct`, `rem_sleep_pct`, `deep_sleep_pct` and `next_day_fatigue_score`. A "sleep debt" label is very likely defined from `total_sleep_hours`, so these are leakage risks.
- **"Mild" is the majority class:** it has 4393 of 8500 rows (51.7%). The target is also ordinal: No Debt < Mild < Moderate < Severe.

## Analysis decisions (made before any plot)

**D1. Drop `user_id`**
1. *Question:* does this column help predict the target?
2. *Why:* it is a unique int64 identifier with 8500 distinct values, so it has no generalisable pattern and invites overfitting.
3. *Alternative:* keep it as a numeric feature. I rejected this because row order could encode data-collection artefacts rather than behaviour.

**D2. Transform `bedtime_hour` into hours since noon** (`(bedtime_hour - 12) % 24`)
1. *Question:* how do we represent a clock time so that 23.9 and 0.06 count as close?
2. *Why:* raw values put 23:58 and 00:03 about 24 units apart, which breaks both linear models and distance-based reasoning. Shifting the wrap point to noon, when almost nobody goes to bed, makes the variable continuous and keeps it interpretable.
3. *Alternative:* sin/cos encoding. It is also valid, but it doubles the columns and is harder to read in boxplots. I use it only if the shifted version underperforms.

**D3. Treat sleep-outcome columns as a separate "post-sleep" feature group**
1. *Question:* which features would be available when we want to use the prediction, and which leak the label?
2. *Why:* `total_sleep_hours`, `sleep_efficiency_pct` and the others describe the night itself. If the category is a function of sleep duration, a model using it scores near-perfectly without learning anything useful. I will quantify this in Figures 4 and 7, then evaluate both feature sets.
3. *Alternative:* silently drop them all. I rejected this because the right choice depends on the use case, and the leakage should be shown with evidence rather than assumed.

**D4. Keep outliers, no clipping**
1. *Question:* are the extreme values in `screen_time_before_bed_min` (max 240), `caffeine_intake_mg` (max 500) and `awakenings_count` (max 11) errors?
2. *Why:* they sit within plausible human ranges and are probably real heavy users. Tree ensembles are insensitive to them, and removing them would delete the high-risk people.
3. *Alternative:* winsorising or a log transform. I rejected both for the tree models. A log transform is only worth testing for logistic regression.

**D5. Encoding**
1. *Question:* how do we feed `gender`, `chronotype`, `occupation`, `primary_app_category` (strings) and `blue_light_filter_on` (bool) to the models?
2. *Why:* the categories are nominal with 2–7 levels, so one-hot encoding is cheap and adds no false order. The target is encoded 0–3 in its natural order, which lets me use an ordinal-aware metric.
3. *Alternative:* ordinal or label encoding for the features. I rejected it because it imposes a fake order on `primary_app_category`.

**D6. Class imbalance: use class weights, not resampling**
1. *Question:* how do we stop the model from just predicting "Mild"?
2. *Why:* 8500 rows is moderate in size, and I expect the imbalance to be moderate rather than extreme. Class weights cost nothing and keep the real data distribution.
3. *Alternative:* SMOTE or oversampling. I rejected it because the interpolated points mix one-hot and continuous columns, and the added complexity is not justified. It is also not in the allowed libraries.

## Visualizations

**Figure 1: target distribution (countplot, ordered)**
1. *Question:* how balanced are the four classes?
2. *Why:* `sleep_debt_category` is categorical with four levels, so a bar chart of counts with percentages is the direct choice. I order the bars by severity because the target is ordinal.
3. *Alternative:* a pie chart. I rejected it because angles are hard to compare for similar-sized slices.

**Figure 2: `bedtime_hour` before and after the transform (two histograms)**
1. *Question:* does the raw variable really wrap around midnight, and does the shift fix it?
2. *Why:* `bedtime_hour` is continuous, and a histogram shows the shape of the distribution. Side by side, the bimodal pile-up at both ends becomes one smooth hump.
3. *Alternative:* a boxplot. I rejected it because it hides bimodality, which is the very thing I need to show.

**Figure 3: pre-sleep numeric features vs the target (grid of boxplots)**
1. *Question:* which behavioural and environmental features (`age`, `bedtime_shifted`, `screen_time_before_bed_min`, `screen_brightness_pct`, `caffeine_intake_mg`, `caffeine_last_hour`, `physical_activity_min`, `room_temperature_f`, `ambient_noise_db`) separate the debt classes?
2. *Why:* a boxplot per class shows median, spread and outliers on a common scale. The features are continuous or integer, and the right-skewed ones (caffeine, activity) are visible without transformation.
3. *Alternative:* a violin plot. I rejected it because with 9 panels × 4 classes the boxes are clearer, and the KDE smoothing adds nothing for features like `age`.

**Figure 4: class-wise mean of standardised numeric features (heatmap)**
1. *Question:* across all numeric features, including the post-sleep ones, which move most with debt severity?
2. *Why:* there are about 16 numeric columns and 4 classes. A z-scored means heatmap ranks effect sizes in one view and exposes which features behave like outcomes of the label.
3. *Alternative:* 16 more boxplots. I rejected them because that is too much to scan and the effect sizes would not be comparable.

**Figure 5: categorical features vs the target (100% stacked bars)**
1. *Question:* does the class mix change by `gender`, `chronotype`, `occupation`, `primary_app_category` or `blue_light_filter_on`?
2. *Why:* the categories have very different sizes, so proportions within each category are more honest than raw counts. A bar that departs from the overall class mix signals real association.
3. *Alternative:* grouped count bars. I rejected them because large groups dominate visually and hide rate differences.

**Figure 6: Spearman correlation heatmap of the numeric features**
1. *Question:* which features are redundant or tightly linked?
2. *Why:* many features are skewed or integer-valued (`awakenings_count`, `caffeine_intake_mg`), so rank correlation is safer than Pearson. It also catches monotonic, non-linear links.
3. *Alternative:* Pearson correlation. I rejected it because outliers and skew distort it.

**Figure 7: `screen_time_before_bed_min` vs `total_sleep_hours`, coloured by target (scatter, 2000-row sample)**
1. *Question:* how does a plausible driver relate to sleep duration, and does `total_sleep_hours` almost fully determine the class?
2. *Why:* two continuous variables plus a class colour show an interaction and any sharp class boundaries, which is the leakage signature. I sample 2000 points with transparency to avoid overplotting.
3. *Alternative:* a pairplot of all variables. I rejected it because it is slow at 8500 rows × many columns and unreadable.

**Figure 8: cross-validated model comparison, with and without post-sleep features (grouped bars)**
1. *Question:* how much of the apparent predictability comes from the leaking features, and which model is best on honest features?
2. *Why:* I compare three models of increasing flexibility on both feature sets with stratified 5-fold CV. The bars show macro-F1 for each pair.
3. *Alternative:* a single train/test split. I rejected it because with minority classes a single split gives noisy estimates.

## Model and metric recommendation

**Model: gradient boosting (`HistGradientBoostingClassifier`) with class weights.**
- The target has 4 classes, and the features are a mix of continuous, integer and one-hot columns. Boosting captures non-linear effects and interactions, such as caffeine timing combined with screen time.
- It copes with skew and outliers without preprocessing.
- It is fast on 8500 rows.
- Logistic regression stays as the interpretable baseline. Random forest is a robust alternative, but it is usually a little less accurate than boosting on tabular data like this.
- Rejected: a neural network (not enough data to justify it) and k-NN (distance-based, sensitive to scaling and the one-hot columns).

**Metric: macro-F1 as the primary metric, with quadratic weighted kappa as the secondary.**
- Accuracy would reward predicting "Mild" for everyone, around 52%.
- Macro-F1 weights all four classes equally, so Moderate and Severe matter as much as Mild.
- Because the classes are ordered, confusing Severe with No Debt should cost more than confusing Mild with Moderate. Quadratic weighted kappa captures that.
- Rejected: ROC-AUC (OvR), which is less intuitive for a multiclass decision and says nothing about the thresholded labels.

**Evaluation protocol:** stratified 5-fold CV, with the preprocessing inside the pipeline so there is no leakage across folds. Report the pre-sleep feature set as the deployable result, and the full feature set only as a leakage diagnostic.

## Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, cohen_kappa_score

sns.set_theme(style="whitegrid")
ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
PALETTE = dict(zip(ORDER, sns.color_palette("viridis_r", 4)))

# ---- Preparation (decisions D1, D2, D5) ----
data = df.copy()
data = data.drop(columns=["user_id"])                                   # D1
data["bedtime_shifted"] = (data["bedtime_hour"] - 12) % 24              # D2
data["sleep_debt_category"] = pd.Categorical(
    data["sleep_debt_category"], categories=ORDER, ordered=True)
data["blue_light_filter_on"] = data["blue_light_filter_on"].astype(int)

cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
pre_sleep_num = ["age", "bedtime_shifted", "screen_time_before_bed_min",
                 "screen_brightness_pct", "blue_light_filter_on",
                 "caffeine_intake_mg", "caffeine_last_hour",
                 "physical_activity_min", "room_temperature_f",
                 "ambient_noise_db"]
post_sleep_num = ["sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
                  "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
                  "next_day_fatigue_score"]
all_num = pre_sleep_num + post_sleep_num

# Figure 1
plt.figure(figsize=(7, 4.5))
ax = sns.countplot(data=data, x="sleep_debt_category", order=ORDER, palette=PALETTE)
n = len(data)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}\n({p.get_height()/n:.1%})",
                (p.get_x() + p.get_width()/2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.set_title("Figure 1: Target distribution")
ax.set_xlabel("Sleep debt category"); ax.set_ylabel("Participants")
ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
plt.tight_layout(); plt.show()

# Figure 2
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(data["bedtime_hour"], bins=48, ax=axes[0], color="steelblue")
axes[0].set_title("Raw bedtime_hour (wraps around midnight)")
sns.histplot(data["bedtime_shifted"], bins=48, ax=axes[1], color="darkorange")
axes[1].set_title("bedtime_shifted = (hour - 12) % 24")
axes[1].set_xlabel("Hours since noon")
fig.suptitle("Figure 2: Bedtime before and after the circular fix")
plt.tight_layout(); plt.show()

# Figure 3
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, col in zip(axes.ravel(), [c for c in pre_sleep_num if c != "blue_light_filter_on"]):
    sns.boxplot(data=data, x="sleep_debt_category", y=col, order=ORDER,
                palette=PALETTE, fliersize=1.5, ax=ax)
    ax.set_title(col); ax.set_xlabel("")
fig.suptitle("Figure 3: Pre-sleep numeric features by sleep debt category", y=1.0)
plt.tight_layout(); plt.show()

# Figure 4
num_for_heat = [c for c in all_num if c != "blue_light_filter_on"]
z = (data[num_for_heat] - data[num_for_heat].mean()) / data[num_for_heat].std()
class_means = z.groupby(data["sleep_debt_category"], observed=True).mean().loc[ORDER].T
class_means = class_means.reindex(class_means.abs().max(axis=1).sort_values(ascending=False).index)
plt.figure(figsize=(7, 8))
sns.heatmap(class_means, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Figure 4: Class-wise mean of standardised features\n(sorted by strongest effect)")
plt.ylabel(""); plt.xlabel("Sleep debt category")
plt.tight_layout(); plt.show()

# Figure 5
cat_panels = cat_cols + ["blue_light_filter_on"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.ravel(), cat_panels):
    ct = pd.crosstab(data[col], data["sleep_debt_category"], normalize="index")[ORDER]
    ct.plot(kind="bar", stacked=True, ax=ax,
            color=[PALETTE[c] for c in ORDER], width=0.8, legend=False)
    ax.set_title(col); ax.set_xlabel(""); ax.set_ylabel("Share within group")
    ax.tick_params(axis="x", rotation=30)
axes.ravel()[-1].axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[c]) for c in ORDER]
axes.ravel()[-1].legend(handles, ORDER, title="Sleep debt", loc="center")
fig.suptitle("Figure 5: Class mix within each categorical feature", y=1.0)
plt.tight_layout(); plt.show()

# Figure 6
corr = data[all_num].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool))
plt.figure(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.4)
plt.title("Figure 6: Spearman correlation between numeric features")
plt.tight_layout(); plt.show()

# Figure 7
sample = data.sample(2000, random_state=42)
plt.figure(figsize=(9, 6))
sns.scatterplot(data=sample, x="screen_time_before_bed_min", y="total_sleep_hours",
                hue="sleep_debt_category", hue_order=ORDER, palette=PALETTE,
                alpha=0.55, s=22, edgecolor=None)
plt.title("Figure 7: Screen time vs total sleep, coloured by sleep debt (2000-row sample)")
plt.tight_layout(); plt.show()

# ---- Modelling setup (decisions D5, D6) ----
y = data["sleep_debt_category"].cat.codes
qwk = make_scorer(cohen_kappa_score, weights="quadratic")

def make_pipe(model, num_cols):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("pre", pre), ("model", model)])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            n_jobs=-1, random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced",
                                                             random_state=42),
}
feature_sets = {"Pre-sleep only (deployable)": pre_sleep_num,
                "Pre-sleep + sleep outcomes (leaky)": all_num}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows = []
for fs_name, num_cols in feature_sets.items():
    X = data[num_cols + cat_cols]
    for m_name, model in models.items():
        res = cross_validate(make_pipe(model, num_cols), X, y, cv=cv,
                             scoring={"f1": "f1_macro", "qwk": qwk}, n_jobs=1)
        rows.append({"features": fs_name, "model": m_name,
                     "macro_F1": res["test_f1"].mean(),
                     "QWK": res["test_qwk"].mean()})
results = pd.DataFrame(rows)
print(results.round(3))

# Figure 8
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
for ax, metric in zip(axes, ["macro_F1", "QWK"]):
    sns.barplot(data=results, x="model", y=metric, hue="features", ax=ax)
    ax.set_title(metric); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15)
    ax.set_ylim(0, 1)
axes[0].legend(title="Feature set", fontsize=8)
axes[1].get_legend().remove()
fig.suptitle("Figure 8: 5-fold CV performance by model and feature set")
plt.tight_layout(); plt.show()
```

**How to read the results:** if the "leaky" feature set is far above the pre-sleep set in Figure 8, `total_sleep_hours` and its relatives are defining the label. In that case report the pre-sleep numbers as the real model performance. Use the leaky set only if you want to predict the category after a night has been measured.