# Follow-up: what the figures show and what changes

## 1. Conclusions per figure

**Figure 1.** Mild is 51.7%, Moderate 27.8%, No Debt 20.2% and Severe only 25 rows (0.3%). Severe is too small to learn, since a 5-fold CV leaves about 5 Severe rows per fold. Figure 8 confirms this: Severe recall is 0.00 and the model never predicts Severe. A class that is always missed also caps macro-F1.

**Figure 2.** Three features separate the classes clearly:
- `total_sleep_hours` falls steadily from a median of about 7.6 h (No Debt) to about 4.7 h (Severe).
- `next_day_fatigue_score` rises with each class.
- `bedtime_shift` is the clearest pre-sleep signal, with a median of about 11 for No Debt, about 13.4 for Severe, and monotone steps in between.

`caffeine_intake_mg` rises modestly, and latency, noise and screen time show weak trends. Age, brightness, temperature, activity, deep sleep and awakenings are essentially flat. The Severe boxes rest on 25 rows, so I'd treat them as indicative only. My plot also hid fliers, which is why the age whiskers stop near 53 even though the maximum is 65.

**Figure 3.** The ordering matches Figure 2:
- `total_sleep_hours` has ρ ≈ −0.72 and `next_day_fatigue_score` about +0.54. Both are post-sleep variables.
- `bedtime_shift` is the strongest pre-sleep feature at about +0.37.
- Caffeine and screen time sit near +0.1, and everything else is near zero.
- Age has ρ ≈ 0 with the target.

**Figure 4.** Chronotype is the only categorical feature with a large effect:
- Early Birds are about 33% No Debt and about 14% Moderate or worse.
- Night Owls are about 9% No Debt and about 43% Moderate.

E-Reading looks somewhat better than Gaming or Short-Form Video, and Non-Binary is slightly worse, but those gaps are small. Occupation and the blue-light filter show essentially no difference (about 20% vs 21% No Debt). Severe is invisible in these bars because of its size.

**Figure 5.** Pre-sleep features are essentially uncorrelated with one another (all ≈ 0.0), so multicollinearity isn't a concern for them. The post-sleep variables are consequences of sleep: fatigue is related to sleep hours (−0.7), latency (+0.5), efficiency (−0.5) and awakenings (+0.4). The surprise is age vs `total_sleep_hours` at about −0.5, while age vs target is about 0.

**Figure 6.** My earlier reading was too simple. Sleep hours alone does not give sharp cutoffs: the classes overlap heavily between 6 and 8 h, and the No Debt density has two peaks, around 7.2 and 8.2 h. Together with Figure 5 (age lowers sleep hours but is unrelated to the target), this suggests debt is measured against an age-dependent sleep need, not a fixed number of hours. The all-features HGB reaching QWK 0.995, while logistic reaches only 0.80, fits this because the age-dependent need is likely non-linear. This is an inference, and the new Figure 6 below tests it directly.

**Figure 7.** Using only pre-sleep features, scores are weak:
- Macro-F1 is 0.30 (logistic) and 0.34 (HGB).
- QWK is 0.35 (logistic) and 0.31 (HGB).
- The two models rank differently on the two metrics, so the gap between them is within noise.
- With all features, macro-F1 is 0.67 (logistic) and 0.86 (HGB), and QWK is 0.80 and 0.995.

The all-features number is label reconstruction, not predictive skill. Four-class macro-F1 is also dragged down by the Severe class at zero.

**Figure 8.** On the pre-sleep model, only Mild (0.50) and Moderate (0.49) are recovered reasonably. No Debt recall is 0.39, mostly confused with Mild, and Severe is sent to Moderate 68% of the time. That is an adjacent-class error, so ordinal metrics are the right lens. Permutation importance is dominated by `bedtime_shift` (about 0.068 drop in macro-F1). Caffeine is about 0.013, and everything else is below 0.004, close to noise. Chronotype dummies don't appear, which suggests `bedtime_shift` already carries that information. The importance is also split across one-hot columns, which understates categorical features.

## 2. Decisions

**Changed:**
1. **Merge Severe into Moderate** for modelling (`Moderate/Severe`, 3 classes). Twenty-five rows can't support a class, and it forces macro-F1 down. Figure 1 still shows all four classes, and the rows are kept.
2. **Replace Figure 6.** The old two-panel plot answered the wrong question. The new one plots sleep hours against age and shows mean debt by age and sleep-hour bin, to test the age-dependent-need idea.
3. **Add a diagnostic feature set** (`age + total_sleep_hours`) to the model comparison. If it scores close to 0.995, the target is nearly a function of those two columns. That is a leakage check, not a model to deploy.
4. **Add a baseline and repeated CV.** A dummy classifier gives a floor, and 3×5 repeated stratified CV gives standard deviations, because the pre-sleep differences between models are small.
5. **Regularize the HGB.** With weak signal, 300 iterations at 0.05 on small leaves likely overfits. I use shallower trees, larger leaves, L2 and early stopping.
6. **Group the permutation importance** by original feature, with error bars. This fixes the one-hot dilution and the single-split noise.
7. **Add a plot of `bedtime_shift` by chronotype**, to check whether chronotype is redundant with bedtime.
8. **Cosmetic fixes:** show n in the Figure 2 tick labels, and use 1st–99th percentile whiskers so age isn't truncated.

**Kept:**
- **Bedtime transform.** Figure 2 shows `bedtime_shift` as a clean, monotone feature.
- **One-hot encoding and keeping all pre-sleep columns.** The pre-sleep features are mutually independent (Figure 5), so weak ones cost little.
- **Excluding `next_day_fatigue_score` and the other post-sleep features** from the deployable model. They're consequences of sleep, not inputs.
- **HGB as the main model, with a logistic baseline.** The pre-sleep results don't separate the two, and HGB can capture non-linearities and interactions without hand-built features.
- **Macro-F1 and QWK as the metrics.** They are now computed on 3 classes, with a dummy baseline for scale.

**Expectation:** the realistic ceiling for a pre-sleep model looks modest, around QWK 0.3–0.4. Bedtime does most of the work, with caffeine and chronotype adding little.

## 3. Corrected code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, cohen_kappa_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

sns.set_theme(style="whitegrid")
ORDER4 = ["No Debt", "Mild", "Moderate", "Severe"]
ORDER3 = ["No Debt", "Mild", "Moderate/Severe"]
PAL4 = dict(zip(ORDER4, sns.color_palette("viridis", 4)))
PAL3 = dict(zip(ORDER3, [PAL4["No Debt"], PAL4["Mild"], PAL4["Moderate"]]))

# ---------- Preparation ----------
d = df.drop(columns=["user_id"]).copy()
d["cat4"] = pd.Categorical(d["sleep_debt_category"], categories=ORDER4, ordered=True)
d["y4"] = d["cat4"].cat.codes
d["cat3"] = pd.Categorical(d["sleep_debt_category"].replace({"Moderate": "Moderate/Severe", "Severe": "Moderate/Severe"}),
                           categories=ORDER3, ordered=True)
d["y"] = d["cat3"].cat.codes                                     # modelling target (3 classes)
d["blue_light_filter_on"] = d["blue_light_filter_on"].astype(int)
d["bedtime_shift"] = (d["bedtime_hour"] - 12) % 24               # hours after noon, continuous across midnight
d.loc[d["caffeine_intake_mg"] == 0, "caffeine_last_hour"] = np.nan
d = d.drop(columns=["bedtime_hour"])

cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
post_sleep = ["sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct", "deep_sleep_pct",
              "awakenings_count", "sleep_efficiency_pct", "next_day_fatigue_score"]
pre_sleep_num = ["age", "bedtime_shift", "screen_time_before_bed_min", "screen_brightness_pct",
                 "blue_light_filter_on", "caffeine_intake_mg", "caffeine_last_hour",
                 "physical_activity_min", "room_temperature_f", "ambient_noise_db"]
num_cols = pre_sleep_num + post_sleep

# ---------- Figure 1 ----------
plt.figure(figsize=(6.5, 4))
counts = d["cat4"].value_counts().reindex(ORDER4)
ax = sns.barplot(x=counts.index, y=counts.values, palette=PAL4)
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v}\n({v/len(d):.1%})", ha="center", va="bottom")
ax.set_ylim(0, counts.max() * 1.15)
ax.set_title("Figure 1: Target distribution\n(Severe, n=25, is merged into Moderate for modelling)")
ax.set_xlabel(""); ax.set_ylabel("Participants")
plt.tight_layout(); plt.show()

# ---------- Figure 2 ----------
box_cols = [c for c in num_cols if c != "blue_light_filter_on"]
n4 = d["cat4"].value_counts()
ncols = 4
nrows = int(np.ceil(len(box_cols) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.3 * nrows))
for ax, c in zip(axes.ravel(), box_cols):
    sns.boxplot(data=d, x="cat4", y=c, order=ORDER4, palette=PAL4, showfliers=False, whis=(1, 99), ax=ax)
    ax.set_xticklabels([f"{o}\n(n={n4[o]})" for o in ORDER4], fontsize=7)
    ax.set_xlabel(""); ax.set_title(c, fontsize=10)
for ax in axes.ravel()[len(box_cols):]:
    ax.axis("off")
fig.suptitle("Figure 2: Numeric features by sleep debt category (whiskers = 1st-99th percentile; bedtime_shift = hours after noon)", y=1.01)
plt.tight_layout(); plt.show()

# ---------- Figure 3 ----------
sp = d[num_cols].corrwith(d["y4"], method="spearman").sort_values()
colors = ["tab:red" if c in post_sleep else "tab:blue" for c in sp.index]
plt.figure(figsize=(7, 6))
plt.barh(sp.index, sp.values, color=colors)
plt.axvline(0, color="k", lw=0.8)
plt.title("Figure 3: Spearman correlation with ordinal target\n(red = measured during/after sleep; blue = pre-sleep)")
plt.xlabel("Spearman rho")
plt.tight_layout(); plt.show()

# ---------- Figure 4 ----------
cat_plot = cat_cols + ["blue_light_filter_on"]
fig, axes = plt.subplots(1, len(cat_plot), figsize=(4.2 * len(cat_plot), 5), sharey=True)
for ax, c in zip(axes, cat_plot):
    ct = pd.crosstab(d[c], d["cat3"], normalize="index")[ORDER3]
    n = d[c].value_counts()
    ct.plot(kind="bar", stacked=True, ax=ax, color=[PAL3[o] for o in ORDER3], legend=False, width=0.85)
    ax.set_xticklabels([f"{i}\n(n={n[i]})" for i in ct.index], rotation=45, ha="right", fontsize=8)
    ax.set_title(c, fontsize=10); ax.set_xlabel("")
axes[0].set_ylabel("Share within group")
axes[-1].legend(ORDER3, bbox_to_anchor=(1.02, 1), loc="upper left", title="Category")
fig.suptitle("Figure 4: Class mix by categorical feature (3-class target)", y=1.02)
plt.tight_layout(); plt.show()

# ---------- Figure 5 ----------
corr = d[num_cols].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool))
plt.figure(figsize=(10, 8))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1, annot=True, fmt=".1f",
            annot_kws={"size": 7}, cbar_kws={"label": "Spearman rho"})
plt.title("Figure 5: Feature-feature Spearman correlations")
plt.tight_layout(); plt.show()

# ---------- Figure 6 ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
s = d.sample(3000, random_state=0)
sns.scatterplot(data=s, x="age", y="total_sleep_hours", hue="cat4", hue_order=ORDER4,
                palette=PAL4, alpha=0.55, s=16, ax=axes[0])
axes[0].set_title("Sleep hours vs age (3,000-row sample)")
age_bins = pd.cut(d["age"], [15, 17, 24, 34, 44, 54, 65])
sleep_bins = pd.cut(d["total_sleep_hours"], np.arange(3.5, 10.5, 0.5))
piv = d.groupby([age_bins, sleep_bins], observed=False)["y4"].mean().unstack()
sns.heatmap(piv, cmap="viridis_r", ax=axes[1], cbar_kws={"label": "Mean debt code (0=No Debt ... 3=Severe)"})
axes[1].set_title("Mean debt by age group (rows) and sleep-hour bin (columns)")
axes[1].set_xlabel("total_sleep_hours bin"); axes[1].set_ylabel("age group")
axes[1].tick_params(axis="x", labelsize=7)
fig.suptitle("Figure 6: Does the debt threshold on sleep hours depend on age?")
plt.tight_layout(); plt.show()

# ---------- Figure 7 ----------
plt.figure(figsize=(6, 4.5))
sns.boxplot(data=d, x="chronotype", y="bedtime_shift", order=["Early Bird", "Intermediate", "Night Owl"],
            palette="Set2", showfliers=False, whis=(1, 99))
plt.title("Figure 7: Bedtime by chronotype\n(is chronotype redundant with bedtime?)")
plt.ylabel("bedtime_shift (hours after noon)")
plt.tight_layout(); plt.show()

# ---------- Modelling ----------
X_all = pd.get_dummies(d[num_cols + cat_cols], columns=cat_cols).astype(float)
dummy_cols = [c for c in X_all.columns if any(c.startswith(k + "_") for k in cat_cols)]
X_pre = X_all[pre_sleep_num + dummy_cols]
X_diag = X_all[pre_sleep_num + dummy_cols + ["total_sleep_hours"]]   # diagnostic: pre-sleep + sleep hours (age already included)
y = d["y"].values

def make_models():
    return {
        "Dummy (prior)": DummyClassifier(strategy="prior"),
        "Logistic (balanced)": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced")),
        "HistGB (regularised)": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.03, max_depth=3, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
            class_weight="balanced", random_state=0),
    }

def evaluate(model, X, y, n_repeats=3):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=42)
    f1s, qwks = [], []
    oof = np.zeros(len(y), dtype=int)
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        m = clone(model).fit(X.iloc[tr], y[tr])
        p = m.predict(X.iloc[te])
        f1s.append(f1_score(y[te], p, average="macro"))
        qwks.append(cohen_kappa_score(y[te], p, weights="quadratic"))
        if i < 5:                                # first repeat -> out-of-fold predictions
            oof[te] = p
    return np.mean(f1s), np.std(f1s), np.mean(qwks), np.std(qwks), oof

feature_sets = {"Pre-sleep only": X_pre,
                "Pre-sleep + sleep hours (diagnostic)": X_diag,
                "All features (leakage ceiling)": X_all}
rows, oofs = [], {}
for fs_name, X in feature_sets.items():
    for m_name, m in make_models().items():
        f1m, f1s_, qm, qs, oof = evaluate(m, X, y)
        oofs[(fs_name, m_name)] = oof
        rows.append({"features": fs_name, "model": m_name, "macro_F1": f1m, "F1_std": f1s_, "QWK": qm, "QWK_std": qs})
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))

# ---------- Figure 8 ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, (metric, sd) in zip(axes, [("macro_F1", "F1_std"), ("QWK", "QWK_std")]):
    pv = res.pivot(index="features", columns="model", values=metric)
    ps = res.pivot(index="features", columns="model", values=sd)
    pv.plot(kind="bar", yerr=ps, ax=ax, capsize=3, colormap="Set2", legend=(metric == "QWK"))
    ax.set_title(f"{metric} (mean ± sd over 3x5 stratified CV)")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15, labelsize=8)
fig.suptitle("Figure 8: Model and feature-set comparison (3-class target)")
plt.tight_layout(); plt.show()

# ---------- Figure 9 ----------
best_pred = oofs[("Pre-sleep only", "HistGB (regularised)")]
print(classification_report(y, best_pred, target_names=ORDER3, digits=3))

def grouped_permutation_importance(model, X, y, groups, n_repeats=10, seed=0):
    rng = np.random.default_rng(seed)
    base = f1_score(y, model.predict(X), average="macro")
    out = {}
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[cols] = X[cols].values[rng.permutation(len(X))]
            drops.append(base - f1_score(y, model.predict(Xp), average="macro"))
        out[g] = (np.mean(drops), np.std(drops))
    return pd.DataFrame(out, index=["mean", "std"]).T.sort_values("mean")

groups = {c: [c] for c in pre_sleep_num}
groups.update({c: [x for x in dummy_cols if x.startswith(c + "_")] for c in cat_cols})
Xtr, Xte, ytr, yte = train_test_split(X_pre, y, test_size=0.3, stratify=y, random_state=1)
hgb = make_models()["HistGB (regularised)"].fit(Xtr, ytr)
imp = grouped_permutation_importance(hgb, Xte, yte, groups)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
ConfusionMatrixDisplay(confusion_matrix(y, best_pred, normalize="true"), display_labels=ORDER3).plot(
    ax=axes[0], cmap="Blues", values_format=".2f", colorbar=False)
axes[0].set_title("Row-normalised confusion matrix (pre-sleep HistGB, out-of-fold)")
axes[1].barh(imp.index, imp["mean"], xerr=imp["std"], color="tab:blue", capsize=2)
axes[1].axvline(0, color="k", lw=0.8)
axes[1].set_title("Grouped permutation importance (drop in macro-F1, held-out 30%, 10 repeats)")
fig.suptitle("Figure 9: Recommended deployable model diagnostics")
plt.tight_layout(); plt.show()
```