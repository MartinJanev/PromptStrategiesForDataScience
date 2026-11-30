I only received Figures 1–6 and the results table. The model-comparison and importance figures from my earlier code weren't attached, so I draw no conclusions from them.

## 1. What each figure shows

**Figure 1 (target).** Severe has only 25 rows (0.3%), far rarer than I assumed. The rest are No Debt 1,721 (20.2%), Mild 4,393 (51.7%) and Moderate 2,361 (27.8%). A 5-fold split leaves about 5 Severe rows per test fold. The pie adds nothing, its 0.3% label collides with the others, and the title overprints the Mild count.

**Figure 2 (numeric vs target).**
- **`total_sleep_hours`:** the strongest separator, with medians of about 7.6, 6.8, 5.9 and 4.7 h from No Debt to Severe. The whiskers have hard edges: Severe tops out near 5.5 h, Moderate near 7.0 h and Mild near 8.0 h. The label looks like a threshold on sleep hours.
- **`bedtime_adj`:** steps up cleanly, with medians of about 23.0, 23.6, 24.5 and 25.5. My midnight recoding worked, and this is the clearest behavioural signal.
- **Other shifts:** `next_day_fatigue_score` rises steadily, and `caffeine_intake_mg` (median about 45 to 100 mg) and `sleep_onset_latency_min` (about 28 to 38 min) rise modestly. `sleep_efficiency_pct`, `rem_sleep_pct`, `screen_time_before_bed_min`, `caffeine_last_hour` and `ambient_noise_db` shift only slightly.
- **No visible effect:** `awakenings_count`, `deep_sleep_pct`, `room_temperature_f`, `screen_brightness_pct` and `physical_activity_min`.
- **Age:** Severe looks younger (median about 21 against 27–28), but that rests on 25 rows.

**Figure 3 (densities).**
- **Multimodal sleep hours:** every class has two peaks about 1 h apart (No Debt about 7.2 and 8.2 h, Mild about 6.3 and 7.4 h, Moderate about 5.8 and 6.8 h). That suggests two sub-populations with different sleep needs, which I can't identify from this figure. Severe's two peaks (about 4.4 and 5.4 h) come from 25 points and could be noise.
- **Overlap:** `sleep_efficiency_pct` overlaps heavily, and only Severe shifts left (peak about 78.5 against 82–84). Fatigue and bedtime shift in order but overlap.

**Figure 4 (categoricals).**
- **Chronotype:** the only strong categorical effect. No Debt falls from about 33% (Early Bird) to 22% (Intermediate) to 10% (Night Owl), and Moderate rises from about 13% to 24% to 43%.
- **Weak effects:** gender (Non-Binary slightly more Moderate), occupation (Retired and Unemployed slightly more Moderate) and app category (E-Reading lowest, Gaming highest in Moderate).
- **Blue-light filter:** no effect (No Debt 20% vs 21%). I expected an effect, and there isn't one.
- **Readability:** Severe is invisible in the stacked bars, and the legends cover the bars.

**Figure 5 (correlations).**
- **Total sleep hours:** the strongest correlate of the ordinal target at -0.72, then fatigue (0.54), `bedtime_adj` (0.37) and latency (0.21). Caffeine (0.13) and screen time (0.11) are weak.
- **Efficiency:** only -0.12 against the target, so my expectation that it would separate classes was wrong.
- **Age:** correlates -0.51 with sleep hours but -0.01 with the target. Older people sleep less without having more debt, so the label probably depends on sleep hours relative to age-related need.
- **Habit-to-sleep links:** latency correlates with caffeine (0.42) and screen time (0.32), and fatigue sits downstream of nearly everything.

**Figure 6 (scatter).**
- **Sleep hours vs efficiency:** classes grade along the sleep-hours axis, but Mild, Moderate and No Debt interleave between about 6 and 7.5 h. Efficiency adds no separation, so no single cutoff on hours works.
- **Screen time vs bedtime:** the gradient runs along bedtime only. Screen time is right-skewed with a visible pile-up at 240 min, so it is clipped. Caffeine is probably clipped at 500 mg.
- **Colours:** viridis makes Mild and Moderate hard to tell apart.

**Model results.**
- **All features:** HistGB reaches accuracy 0.995 and QWK 0.995, but macro-F1 only 0.842. That is consistent with Severe scoring around 0.4 while the others sit near 0.99 (inferred, since I don't have per-class scores). Logistic regression gets only 0.788 accuracy, so the label is a non-linear function of the features.
- **Behavioural only:** accuracy of 0.365 and 0.461 is below the 0.517 you get by always predicting Mild. Macro-F1 (0.30, 0.34) and QWK (0.35, 0.32) are above that baseline, which scores about 0.17 macro-F1 and 0 QWK, but only modestly.

## 2. Decisions

**Changed:**
1. **Primary metric is now QWK, not macro-F1.** One 25-row class swings macro-F1 by about 0.15–0.25, while QWK is barely affected by it and respects the ordering. I keep macro-F1 as secondary (4-class, and with Severe merged into Moderate). Accuracy is only read against the 0.517 majority baseline.
2. **Drop `class_weight="balanced"` as the default.** It is the likely reason accuracy fell below the majority baseline, since it up-weights the 25 Severe rows about 85 times. The new code tests this directly.
3. **Regularise HistGB** (depth 3, lr 0.05, `min_samples_leaf=40`, early stopping) and add an **ordinal regression with quantile cut-points** that matches the training class proportions. The behavioural signal is weak, and logistic regression's QWK (0.345) beat the default HistGB's (0.316).
4. **Use three feature tiers instead of two.** Tier 1 is habits only. Tier 2 adds sleep architecture (latency, efficiency, awakenings, REM, deep). Tier 3 adds sleep duration and fatigue, and is leaky. Tier 3 is a ceiling for reconstructing the label, not a deployable estimate.
5. **Log-transform screen time and caffeine,** and add a "no caffeine" flag. This helps logistic regression and does nothing for trees.
6. **Chart fixes:**
   - Replace the pie with a log-scale bar.
   - Put n in the box-plot labels.
   - Replace stacked bars with annotated heatmaps that show n, and add chronotype vs bedtime to check whether bedtime explains the chronotype effect.
   - Use Spearman instead of Pearson, because screen time and caffeine are clipped and skewed.
   - Use an ordered palette that separates the classes.
   - Put screen time on a log axis.
   - Add Figure 7, which tests the age-and-sleep-need hypothesis.

**Kept:**
- **Midnight recoding of bedtime:** confirmed by Figure 2.
- **Dropping `user_id`.**
- **Gradient-boosted trees as the main model,** because the label is non-linear in the features.
- **Weak columns** (`blue_light_filter_on`, temperature, brightness, activity, deep sleep, awakenings): I keep them. Marginal plots can't rule out interactions, so the tiers and cross-validation decide, not the plots.

## 3. Corrected code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, cohen_kappa_score, accuracy_score

sns.set_theme(style="whitegrid")
target = "sleep_debt_category"
order = ["No Debt", "Mild", "Moderate", "Severe"]
code_map = {c: i for i, c in enumerate(order)}
sev_pal = dict(zip(order, ["#2c7bb6", "#fdae61", "#d7191c", "#4d004b"]))

d = df.drop(columns=["user_id"]).copy()
d[target] = d[target].astype(str)
d["y"] = d[target].map(code_map)
d["bedtime_adj"] = np.where(d["bedtime_hour"] < 12, d["bedtime_hour"] + 24, d["bedtime_hour"])
d["blue_light_filter_on"] = d["blue_light_filter_on"].astype(int)
d["caffeine_none"] = (d["caffeine_intake_mg"] == 0).astype(int)
d["log_screen"] = np.log1p(d["screen_time_before_bed_min"])
d["log_caffeine"] = np.log1p(d["caffeine_intake_mg"])

num_eda = ["age", "bedtime_adj", "screen_time_before_bed_min", "screen_brightness_pct",
           "caffeine_intake_mg", "caffeine_last_hour", "physical_activity_min",
           "room_temperature_f", "ambient_noise_db", "sleep_onset_latency_min",
           "total_sleep_hours", "rem_sleep_pct", "deep_sleep_pct", "awakenings_count",
           "sleep_efficiency_pct", "next_day_fatigue_score"]
counts = d[target].value_counts().reindex(order)

# Figure 1
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, log in zip(ax, [False, True]):
    a.bar(order, counts.values, color=[sev_pal[o] for o in order])
    if log:
        a.set_yscale("log")
        a.set_ylim(top=counts.max() * 4)
    else:
        a.set_ylim(top=counts.max() * 1.2)
    for i, v in enumerate(counts.values):
        y_txt = v * 1.1 if log else v + counts.max() * 0.01
        a.text(i, y_txt, f"{v}\n({v/len(d):.1%})", ha="center", va="bottom")
    a.set_title("Target distribution" + (" (log scale)" if log else ""), pad=10)
    a.set_ylabel("Count")
plt.tight_layout(); plt.show()

# Figure 2
n_lab = [f"{o}\n(n={counts[o]})" for o in order]
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for ax, c in zip(axes.ravel(), num_eda):
    sns.boxplot(data=d, x=target, y=c, order=order, palette=sev_pal, ax=ax, fliersize=1)
    ax.set_title(c); ax.set_xlabel("")
    ax.set_xticks(range(4)); ax.set_xticklabels(n_lab, fontsize=7)
plt.suptitle("Numeric features by sleep debt category (Severe n=25: interpret with care)", y=1.0)
plt.tight_layout(); plt.show()

# Figure 3
key = ["total_sleep_hours", "sleep_efficiency_pct", "next_day_fatigue_score", "bedtime_adj"]
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, c in zip(axes.ravel(), key):
    for lvl in order:
        sns.kdeplot(d.loc[d[target] == lvl, c], ax=ax, label=f"{lvl} (n={counts[lvl]})",
                    color=sev_pal[lvl], lw=2, ls="--" if lvl == "Severe" else "-")
    ax.set_title(f"Density of {c} by class"); ax.legend(title="Debt", fontsize=8)
plt.tight_layout(); plt.show()

# Figure 4
cats = ["chronotype", "occupation", "gender", "primary_app_category", "blue_light_filter_on"]
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for ax, c in zip(axes.ravel(), cats):
    ct = pd.crosstab(d[c], d[target]).reindex(columns=order)
    prop = ct.div(ct.sum(axis=1), axis=0)
    prop.index = [f"{i} (n={n})" for i, n in zip(prop.index, ct.sum(axis=1))]
    sns.heatmap(prop, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=0.6, cbar=False, ax=ax)
    ax.set_title(f"{c}: row-normalised class mix"); ax.set_xlabel(""); ax.set_ylabel("")
sns.boxplot(data=d, x="chronotype", y="bedtime_adj", palette="Set2", ax=axes[1, 2])
axes[1, 2].set_title("chronotype vs adjusted bedtime")
plt.tight_layout(); plt.show()

# Figure 5
sp = d[num_eda + ["y"]].rename(columns={"y": "debt_code"}).corr(method="spearman")
idx = sp["debt_code"].abs().sort_values(ascending=False).index
sp = sp.loc[idx, idx]
mask = np.triu(np.ones_like(sp, dtype=bool), 1)
plt.figure(figsize=(12, 10))
sns.heatmap(sp, mask=mask, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
plt.title("Spearman correlation (sorted by |corr| with debt_code)")
plt.tight_layout(); plt.show()

# Figure 6
s = d.sample(3000, random_state=0)
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
sns.scatterplot(data=s, x="total_sleep_hours", y="sleep_efficiency_pct", hue=target,
                hue_order=order, palette=sev_pal, s=16, alpha=0.65, ax=ax[0])
ax[0].set_title("Sleep hours vs efficiency")
sns.scatterplot(data=s, x="screen_time_before_bed_min", y="bedtime_adj", hue=target,
                hue_order=order, palette=sev_pal, s=16, alpha=0.65, ax=ax[1])
ax[1].set_xscale("log"); ax[1].set_title("Screen time (log axis) vs adjusted bedtime")
plt.tight_layout(); plt.show()

# Figure 7
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
sns.scatterplot(data=s, x="age", y="total_sleep_hours", hue=target, hue_order=order,
                palette=sev_pal, s=16, alpha=0.65, ax=ax[0])
ax[0].set_title("Age vs total sleep hours: are class boundaries diagonal?")
mild = d[d[target] == "Mild"].copy()
mild["age_band"] = pd.qcut(mild["age"], 3, duplicates="drop")
for b, g in mild.groupby("age_band", observed=True):
    sns.kdeplot(g["total_sleep_hours"], ax=ax[1], lw=2, label=f"age {b}")
ax[1].set_title("Mild class only: sleep hours by age tercile"); ax[1].legend()
plt.tight_layout(); plt.show()

# Modelling: three feature tiers
habit = ["age", "bedtime_adj", "log_screen", "screen_brightness_pct", "log_caffeine",
         "caffeine_last_hour", "physical_activity_min", "room_temperature_f",
         "ambient_noise_db", "caffeine_none", "blue_light_filter_on"]
arch = ["sleep_onset_latency_min", "sleep_efficiency_pct", "awakenings_count",
        "rem_sleep_pct", "deep_sleep_pct"]
late = ["total_sleep_hours", "next_day_fatigue_score"]
dummies = pd.get_dummies(d[["gender", "chronotype", "occupation", "primary_app_category"]],
                         drop_first=True).astype(int)
tiers = {"1 habits only": habit,
         "2 + sleep architecture": habit + arch,
         "3 + duration & fatigue (leaky)": habit + arch + late}
X_t = {k: pd.concat([d[v], dummies], axis=1).values for k, v in tiers.items()}
y = d["y"].values

def hgb_kw():
    return dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=True, random_state=0)

def fit_predict(name, Xtr, ytr, Xte):
    if name == "Majority":
        return DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict(Xte)
    if name == "LogReg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr).predict(Xte)
    if name == "HGB clf":
        return HistGradientBoostingClassifier(**hgb_kw()).fit(Xtr, ytr).predict(Xte)
    if name == "HGB clf balanced":
        return HistGradientBoostingClassifier(class_weight="balanced", **hgb_kw()).fit(Xtr, ytr).predict(Xte)
    if name == "HGB ordinal":
        p = HistGradientBoostingRegressor(**hgb_kw()).fit(Xtr, ytr).predict(Xte)
        props = np.bincount(ytr, minlength=4) / len(ytr)
        cuts = np.quantile(p, np.cumsum(props)[:-1])
        return np.digitize(p, cuts)

models = ["Majority", "LogReg", "HGB clf", "HGB clf balanced", "HGB ordinal"]
n_splits, n_rep = 5, 3
rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_rep, random_state=42)
rows = []
for tier, X in X_t.items():
    for name in models:
        oof = np.zeros((n_rep, len(y)), dtype=int)
        for i, (tr, te) in enumerate(rskf.split(X, y)):
            oof[i // n_splits, te] = fit_predict(name, X[tr], y[tr], X[te])
        m = []
        for r in range(n_rep):
            p = oof[r]
            m.append([accuracy_score(y, p), f1_score(y, p, average="macro"),
                      f1_score(np.minimum(y, 2), np.minimum(p, 2), average="macro"),
                      cohen_kappa_score(y, p, weights="quadratic")])
        m = np.mean(m, axis=0)
        rows.append(dict(tier=tier, model=name, accuracy=m[0], macro_F1_4class=m[1],
                         macro_F1_severe_merged=m[2], QWK=m[3]))
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))

# Figure 8
fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
for a, metric in zip(ax, ["QWK", "macro_F1_severe_merged"]):
    sns.barplot(data=res, x="tier", y=metric, hue="model", ax=a)
    a.set_title(metric + " (repeated 5-fold CV, pooled out-of-fold)")
    a.set_xlabel(""); a.tick_params(axis="x", rotation=12)
plt.tight_layout(); plt.show()
```

The `Majority` rows give the baseline to beat: accuracy 0.517 and QWK 0. Run Tier 3 only to measure the label-reconstruction ceiling, and report Tier 1 (or Tier 2, if sleep-tracker measurements are available at prediction time) as the honest result. To shorten the run, reduce `n_rep`.