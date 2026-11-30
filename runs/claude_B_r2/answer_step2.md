I've read all eight figures and the printed table. The headline is that my earlier hypotheses were partly wrong. Severe is far rarer than I assumed, the label does not follow total sleep hours alone, and gradient boosting is not clearly the best model on the deployable features. I haven't re-run anything, and I've marked the values I read off the plots as approximate.

## 1. What each figure shows

**Figure 1: target distribution**
- The classes are 1721 No Debt (20.2%), 4393 Mild (51.7%), 2361 Moderate (27.8%) and **25 Severe (0.3%)**.
- This is not the moderate imbalance I expected. Severe is essentially absent.
- In 5-fold CV, each test fold holds about 5 Severe rows, so any metric that gives Severe a full quarter of its weight is mostly noise.

**Figure 2: bedtime before and after the transform**
- Raw `bedtime_hour` is two blocks, 21–24 and 0–3, with nothing in between.
- That confirms the wrap-around problem and shows that noon is a safe cut point.
- After the shift, the variable is a single smooth, mildly right-skewed hump from about 8.8 to 15.5 hours after noon, peaking near 11 (23:00).
- The transform worked.

**Figure 3: pre-sleep numeric features vs the target**
- **`bedtime_shifted` is the clear winner.** The medians rise monotonically across classes, roughly 11.0, 11.6, 12.5 and 13.4, with little overlap between No Debt and Moderate/Severe.
- **`caffeine_intake_mg` shows a monotonic shift.** The median goes from roughly 45 to 55 to 65 to 100 mg, though the boxes overlap heavily.
- **Four features show weak or slight shifts.** `caffeine_last_hour`, `screen_time_before_bed_min`, `ambient_noise_db` and `age` shift slightly. The Severe box for `age` and `ambient_noise_db` rests on 25 points, so treat it cautiously.
- **Three features show no visible separation.** `screen_brightness_pct`, `room_temperature_f` and `physical_activity_min` overlap almost completely across classes.
- **The outliers look natural.** The high outliers in screen time, caffeine and activity appear in every class at similar rates.

**Figure 4: class-wise mean of standardised features**
- The strongest signals are `total_sleep_hours` (z-score from +1.12 for No Debt to −2.26 for Severe) and `next_day_fatigue_score` (−0.85 to +1.72). Both are measured after the night.
- The strongest pre-sleep feature is `bedtime_shifted` (−0.52 to +1.36), then `caffeine_intake_mg`.
- The ordering is monotonic from No Debt to Severe on nearly every row, so the target really is ordinal.
- Mild sits near zero everywhere because it is the majority class.
- `age` is 0.00 for the three large classes, which matters for Figure 7.

**Figure 5: categorical features vs the target**
- **`chronotype` is the strongest categorical feature.** Early Birds are about 33% No Debt and 13% Moderate. Night Owls are about 9% No Debt and 43% Moderate.
- `primary_app_category` has small effects: E-Reading is somewhat better and Gaming somewhat worse.
- `gender`, `occupation` and `blue_light_filter_on` are essentially at the base rate. The filter is about 20% vs 21% No Debt.
- Severe is invisible as a stacked segment, so this chart was a poor fit for a 0.3% class.

**Figure 6: Spearman correlations**
- The pre-sleep features are essentially independent of each other (|ρ| ≤ 0.03), so there is no multicollinearity to manage.
- The structure is among the post-sleep columns:
  - `next_day_fatigue_score` vs `total_sleep_hours`: −0.68.
  - `sleep_efficiency_pct` vs `awakenings_count`: −0.60.
  - `age` vs `total_sleep_hours`: **−0.53**.
  - `bedtime_shifted` vs `total_sleep_hours`: −0.32.
  - `sleep_onset_latency_min` vs screen time or caffeine: about 0.32–0.36.
- So screen time and caffeine appear to act through sleep latency, not directly on the label.
- The diagonal is empty because the mask was too aggressive (cosmetic).

**Figure 7: screen time vs total sleep**
- Classes stack vertically in the order No Debt (about 7–9.5 h), Mild (about 6–8 h), Moderate (about 5–7 h) and Severe (below about 5.5 h).
- **The bands overlap substantially.** At about 6.5–7 h, all of No Debt, Mild and Moderate appear. That contradicts my expectation of a sharp boundary on sleep hours.
- Screen time has no visible relationship with sleep hours or class on this plot.

**Figure 8: model comparison**
- **Pre-sleep only:** macro-F1 is 0.30–0.36 and QWK is 0.32–0.36. A majority-class predictor would score about 0.17 macro-F1 and 0 QWK, so there is real but weak signal.
- Random Forest is nominally best (0.356 and 0.359). Gradient boosting has the highest macro-F1 of the other two but the lowest QWK (0.322).
- **Gaps of 0.01–0.06 from one CV run with a 25-row class are not reliable.** I can't claim a winner.
- **With post-sleep features:** QWK jumps to 0.80 for logistic regression, 0.968 for Random Forest and 0.995 for gradient boosting. Leakage is confirmed.
- **The gap between logistic regression and the tree models** suggests a non-linear rule or an interaction.
- **Macro-F1 trails QWK** (0.839 vs 0.995 for gradient boosting). That is consistent with the 25 Severe rows dragging macro-F1 down, which is an inference I can test.

## 2. What changes and what stays

**Changed**

| Decision | Change | Why |
|---|---|---|
| Target definition and class imbalance (D6) | Merge Severe into Moderate, giving 3 classes: No Debt / Mild / Moderate+. Also report the 4-class result as a secondary check. | Figure 1: 25 rows can't be learned or evaluated. Figures 3 and 4 show Severe as the tail of Moderate on every feature. Class weights remain for the 20/52/28 imbalance. Alternative: keep four classes and report per-class scores. I kept that only as a diagnostic. |
| Metric | Macro-F1 on 3 classes, QWK as the secondary metric, and per-class recall. Use repeated stratified CV (5×2) and report the std. | Macro-F1 over 4 classes is dominated by a 5-row class per fold. Figure 8 shows differences too small to trust without error bars. QWK stays because Figure 4 confirms the ordering. |
| Model recommendation | Drop "gradient boosting" as the firm pick for deployable features. Compare logistic regression, Random Forest and a regularised gradient boosting on repeated CV, and choose by those results. Add a majority baseline. | Figure 8 shows boosting no better than logistic regression or Random Forest when only pre-sleep features are used. Weak signal favours regularised or simple models. Boosting stays the best option only with post-sleep features. |
| Feature-set experiments | Test four sets: (A) all pre-sleep, (B) a reduced pre-sleep set, (C) pre-sleep plus post-sleep without `total_sleep_hours`, and (D) everything. | Figures 3–5 show several pre-sleep columns with no visible effect. Set C tests whether the leakage lives in `total_sleep_hours` alone or also in its proxies, such as fatigue and efficiency. |
| Figure 7 | Overlay all 25 Severe points. Add a new Figure 8: `total_sleep_hours` vs `age`, coloured by class. | The overlap in Figure 7 means something else sets the boundary. `age` has no marginal effect on class (Figure 4) but correlates −0.53 with sleep hours (Figure 6). My hypothesis, not established, is that the label compares sleep hours against an age-dependent need. If it is right, you'll see age-dependent bands in the new plot. |
| Cosmetics | Show n in class labels in Figures 3 and 4. Use the 3-class target in Figure 5. Show the diagonal in Figure 6. Add error bars in the model comparison. Add a confusion matrix. | These address the problems noted in the figure notes above. |

**Unchanged**

- **`bedtime_shifted`:** Figure 2 shows a clean unimodal shape. Sin/cos encoding isn't needed, and Figure 3 shows the feature is the strongest pre-sleep signal.
- **Dropping `user_id`:** no evidence suggests otherwise.
- **Keeping outliers:** they appear in all classes at similar rates, so they look natural.
- **One-hot encoding:** `chronotype` (strong) and `primary_app_category` (mild) matter, and an ordinal code would impose a false order. I keep `gender`, `occupation` and `blue_light_filter_on` in set A and test whether dropping them helps in set B.
- **Boxplots, the correlation heatmap and the stacked bars:** they were the right chart types. The failures were n-labelling and the invisible Severe segment.
- **Leakage handling:** the post-sleep columns stay out of the deployable model. Figure 8 shows a QWK of 0.32–0.36 vs 0.80–0.995 with them.

## 3. Corrected code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, cohen_kappa_score, ConfusionMatrixDisplay

sns.set_theme(style="whitegrid")
ORDER4 = ["No Debt", "Mild", "Moderate", "Severe"]
ORDER3 = ["No Debt", "Mild", "Moderate+"]
P4 = sns.color_palette("viridis_r", 4)
PALETTE4 = dict(zip(ORDER4, P4))
PALETTE3 = dict(zip(ORDER3, [P4[0], P4[1], P4[2]]))

# ---- Preparation ----
data = df.copy().drop(columns=["user_id"])                       # D1
data["bedtime_shifted"] = (data["bedtime_hour"] - 12) % 24       # D2
data["blue_light_filter_on"] = data["blue_light_filter_on"].astype(int)
data["sleep_debt_category"] = pd.Categorical(
    data["sleep_debt_category"], categories=ORDER4, ordered=True)
# Severe has only 25 rows -> merged with Moderate for modelling
data["target3"] = pd.Categorical(
    data["sleep_debt_category"].astype(str).replace({"Moderate": "Moderate+", "Severe": "Moderate+"}),
    categories=ORDER3, ordered=True)

counts = data["sleep_debt_category"].value_counts()
LAB4 = [f"{c}\n(n={counts[c]})" for c in ORDER4]
PAL_LAB = dict(zip(LAB4, P4))
data["cls_lab"] = data["sleep_debt_category"].astype(str).map(dict(zip(ORDER4, LAB4)))

cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
pre_sleep_num = ["age", "bedtime_shifted", "screen_time_before_bed_min",
                 "screen_brightness_pct", "blue_light_filter_on",
                 "caffeine_intake_mg", "caffeine_last_hour",
                 "physical_activity_min", "room_temperature_f", "ambient_noise_db"]
post_sleep_num = ["sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
                  "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
                  "next_day_fatigue_score"]
all_num = pre_sleep_num + post_sleep_num

# Figure 1
plt.figure(figsize=(7, 4.5))
ax = sns.countplot(data=data, x="sleep_debt_category", order=ORDER4, palette=PALETTE4)
n = len(data)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}\n({p.get_height()/n:.1%})",
                (p.get_x() + p.get_width()/2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.set_title("Figure 1: Target distribution (Severe has only 25 rows)")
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
    sns.boxplot(data=data, x="cls_lab", y=col, order=LAB4, palette=PAL_LAB,
                fliersize=1.5, ax=ax)
    ax.set_title(col); ax.set_xlabel("")
fig.suptitle("Figure 3: Pre-sleep numeric features by sleep debt category", y=1.0)
plt.tight_layout(); plt.show()

# Figure 4
num_for_heat = [c for c in all_num if c != "blue_light_filter_on"]
z = (data[num_for_heat] - data[num_for_heat].mean()) / data[num_for_heat].std()
class_means = z.groupby(data["cls_lab"]).mean().loc[LAB4].T
class_means = class_means.reindex(class_means.abs().max(axis=1).sort_values(ascending=False).index)
plt.figure(figsize=(8, 8))
sns.heatmap(class_means, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Figure 4: Class-wise mean of standardised features\n(sorted by strongest effect)")
plt.ylabel(""); plt.xlabel("")
plt.tight_layout(); plt.show()

# Figure 5
cat_panels = cat_cols + ["blue_light_filter_on"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.ravel(), cat_panels):
    x = data[col] if col != "blue_light_filter_on" else data[col].map({0: "Filter off", 1: "Filter on"})
    ct = pd.crosstab(x, data["target3"], normalize="index")[ORDER3]
    ct.plot(kind="bar", stacked=True, ax=ax, color=[PALETTE3[c] for c in ORDER3],
            width=0.8, legend=False)
    ax.set_title(col); ax.set_xlabel(""); ax.set_ylabel("Share within group")
    ax.tick_params(axis="x", rotation=30)
axes.ravel()[-1].axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE3[c]) for c in ORDER3]
axes.ravel()[-1].legend(handles, ORDER3, title="Sleep debt (Severe merged into Moderate+)", loc="center")
fig.suptitle("Figure 5: Class mix within each categorical feature", y=1.0)
plt.tight_layout(); plt.show()

# Figure 6
corr = data[all_num].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
plt.figure(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.4)
plt.title("Figure 6: Spearman correlation between numeric features")
plt.tight_layout(); plt.show()

# Sample for scatter plots: 2000 random rows plus ALL Severe rows (only 25)
sample = pd.concat([data.sample(2000, random_state=42),
                    data[data["sleep_debt_category"] == "Severe"]])
sample = sample[~sample.index.duplicated()]

# Figure 7
plt.figure(figsize=(9, 6))
sns.scatterplot(data=sample, x="screen_time_before_bed_min", y="total_sleep_hours",
                hue="sleep_debt_category", hue_order=ORDER4, palette=PALETTE4,
                alpha=0.55, s=22, edgecolor=None)
plt.title("Figure 7: Screen time vs total sleep, coloured by sleep debt\n(2000-row sample + all Severe rows)")
plt.tight_layout(); plt.show()

# Figure 8
plt.figure(figsize=(9, 6))
sns.scatterplot(data=sample, x="age", y="total_sleep_hours",
                hue="sleep_debt_category", hue_order=ORDER4, palette=PALETTE4,
                alpha=0.55, s=22, edgecolor=None)
plt.title("Figure 8: Age vs total sleep, coloured by sleep debt\n(do the class bands shift with age?)")
plt.tight_layout(); plt.show()

# ---- Modelling ----
reduced_num = ["age", "bedtime_shifted", "screen_time_before_bed_min",
               "caffeine_intake_mg", "caffeine_last_hour", "ambient_noise_db"]
reduced_cat = ["chronotype", "primary_app_category"]
feature_sets = {
    "A. Pre-sleep (all)": (pre_sleep_num, cat_cols),
    "B. Pre-sleep (reduced)": (reduced_num, reduced_cat),
    "C. + post-sleep, no total_sleep_hours": (
        pre_sleep_num + [c for c in post_sleep_num if c != "total_sleep_hours"], cat_cols),
    "D. + all post-sleep": (all_num, cat_cols),
}

def make_pipe(model, num_cols, cat_cols_):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols_),
    ])
    return Pipeline([("pre", pre), ("model", model)])

models = {
    "Majority baseline": DummyClassifier(strategy="prior"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                            class_weight="balanced", n_jobs=1, random_state=42),
    "HistGB (regularised)": HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=50,
        l2_regularization=1.0, class_weight="balanced", random_state=42),
}
qwk = make_scorer(cohen_kappa_score, weights="quadratic")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)

def evaluate(y, sets, label):
    rows = []
    for fs_name, (nc, cc) in sets.items():
        X = data[nc + cc]
        for m_name, model in models.items():
            res = cross_validate(make_pipe(model, nc, cc), X, y, cv=cv, n_jobs=-1,
                                 scoring={"macro_F1": "f1_macro", "QWK": qwk})
            for f, k in zip(res["test_macro_F1"], res["test_QWK"]):
                rows.append({"target": label, "features": fs_name, "model": m_name,
                             "macro_F1": f, "QWK": k})
    return pd.DataFrame(rows)

y3 = data["target3"].cat.codes
y4 = data["sleep_debt_category"].cat.codes

res3 = evaluate(y3, feature_sets, "3-class")
res4 = evaluate(y4, {k: feature_sets[k] for k in ["A. Pre-sleep (all)", "D. + all post-sleep"]},
                "4-class")
results = pd.concat([res3, res4])
summary = (results.groupby(["target", "features", "model"])[["macro_F1", "QWK"]]
           .agg(["mean", "std"]).round(3))
print(summary)

# Figure 9
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
for ax, metric in zip(axes, ["macro_F1", "QWK"]):
    sns.barplot(data=res3, x="model", y=metric, hue="features", errorbar="sd",
                capsize=0.1, ax=ax)
    ax.set_title(f"{metric} (3-class, mean ± sd over 10 folds)")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15); ax.set_ylim(0, 1.05)
axes[0].legend(title="Feature set", fontsize=7, loc="upper left")
axes[1].get_legend().remove()
fig.suptitle("Figure 9: Repeated-CV performance by model and feature set")
plt.tight_layout(); plt.show()

# Figure 10
nc, cc = feature_sets["A. Pre-sleep (all)"]
pred = cross_val_predict(make_pipe(models["Random Forest"], nc, cc), data[nc + cc], y3,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1)
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay.from_predictions(y3, pred, display_labels=ORDER3, normalize="true",
                                        cmap="Blues", values_format=".2f", ax=ax)
ax.set_title("Figure 10: Random Forest, pre-sleep features\n(row-normalised = per-class recall)")
plt.tight_layout(); plt.show()
```

**How to read the next run**
- **Figure 8.** If the class bands shift with age, the label is age-adjusted sleep need, and the leakage is exactly that rule.
- **Set C vs set D.** If set C stays far above set A, the leakage also lives in fatigue, efficiency and latency, not just in `total_sleep_hours`.
- **Figure 9.** Only prefer a model if its mean beats the others by more than the fold-to-fold std. Otherwise take the simplest one.