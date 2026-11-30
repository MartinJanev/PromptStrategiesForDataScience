import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score

sns.set_theme(style="whitegrid", font_scale=0.9)

# ---------- Preparation ----------
TARGET = "sleep_debt_category"
order = ["No Debt", "Mild", "Moderate", "Severe"]
palette = dict(zip(order, ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]))
order3 = ["No Debt", "Mild", "Moderate/Severe"]
palette3 = {"No Debt": "#9ecae1", "Mild": "#4292c6", "Moderate/Severe": "#08306b"}

d = df.drop(columns=["user_id"]).copy()                                   # D1
d[TARGET] = pd.Categorical(d[TARGET], categories=order, ordered=True)
d["debt_code"] = d[TARGET].cat.codes
# D6 (changed): merge the 25-row Severe class into Moderate for modelling
d["target3"] = pd.Categorical(
    d[TARGET].astype(str).replace({"Moderate": "Moderate/Severe", "Severe": "Moderate/Severe"}),
    categories=order3, ordered=True)
d["y3"] = d["target3"].cat.codes
d["bedtime_shift"] = (d["bedtime_hour"] - 18) % 24                        # D2
d["blue_light_filter_on"] = d["blue_light_filter_on"].astype(int)         # D5
# New: caffeine_last_hour is meaningless when no caffeine was taken
d.loc[d["caffeine_intake_mg"] == 0, "caffeine_last_hour"] = np.nan

behav_num = ["age", "bedtime_shift", "screen_time_before_bed_min", "screen_brightness_pct",
             "caffeine_intake_mg", "caffeine_last_hour", "physical_activity_min",
             "room_temperature_f", "ambient_noise_db"]
outcome_num = ["sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
               "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
               "next_day_fatigue_score"]
cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
cat_plot = cat_cols + ["blue_light_filter_on"]
tick_labels = [f"{o}\n(n={(d[TARGET] == o).sum()})" for o in order]

print(d[TARGET].value_counts(normalize=True).reindex(order).round(3))
print(d["target3"].value_counts(normalize=True).reindex(order3).round(3))

# Figure 1
counts = d[TARGET].value_counts().reindex(order)
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(x=counts.index, y=counts.values, palette=palette, order=order, ax=ax)
for i, v in enumerate(counts.values):
    ax.text(i, v + 40, f"{v}\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, counts.max() * 1.18)
ax.set_xlabel("")
ax.set_ylabel("Participants")
ax.set_title("Figure 1: Target distribution (Severe has only 25 rows)")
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
    ax.set_xticks(range(4))
    ax.set_xticklabels(tick_labels, fontsize=7)
    ax.set_xlabel("")
    ax.set_title(col, fontsize=10)
fig.suptitle("Figure 3: Pre-sleep numeric features by sleep debt category", y=1.0)
plt.tight_layout()
plt.show()

# Figure 4
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, col in zip(axes.ravel(), outcome_num):
    sns.boxplot(data=d, x=TARGET, y=col, order=order, palette=palette,
                fliersize=1.5, linewidth=0.8, ax=ax)
    ax.set_xticks(range(4))
    ax.set_xticklabels(tick_labels, fontsize=7)
    ax.set_xlabel("")
    ax.set_title(col, fontsize=10)
axes.ravel()[-1].axis("off")
fig.suptitle("Figure 4: Sleep-outcome features by category (leakage check)", y=1.0)
plt.tight_layout()
plt.show()

# Figure 5
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, col in zip(axes.ravel(), cat_plot):
    ct = pd.crosstab(d[col], d["target3"], normalize="index")[order3] * 100
    ct = ct.sort_values("No Debt")
    ct.plot(kind="barh", stacked=True, color=[palette3[o] for o in order3],
            edgecolor="white", linewidth=1.0, width=0.75, legend=False, ax=ax)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of group")
    ax.set_ylabel("")
    ax.set_title(col, fontsize=10)
axes.ravel()[-1].axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=palette3[o]) for o in order3]
axes.ravel()[-1].legend(handles, order3, title="Sleep debt", loc="center", frameon=False)
fig.suptitle("Figure 5: Sleep debt mix within each categorical feature (3-class target)", y=1.0)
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
samp = d.sample(3000, random_state=0)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
for ax, o in zip(axes, order3):
    s = samp[samp["target3"] == o]
    ax.scatter(s["bedtime_shift"], s["total_sleep_hours"], s=10, alpha=0.5,
               color=palette3[o], edgecolor="none")
    ax.set_title(f"{o} (n={len(s)} in sample)", fontsize=10)
    ax.set_xlabel("bedtime_shift (hours since 18:00)")
axes[0].set_ylabel("total_sleep_hours")
fig.suptitle("Figure 7: Bedtime vs total sleep, one panel per class (3,000-row sample)")
plt.tight_layout()
plt.show()

# Figure 8
fig, ax = plt.subplots(figsize=(9, 5.5))
for o in order3:
    s = samp[samp["target3"] == o]
    ax.scatter(s["age"], s["total_sleep_hours"], s=8, alpha=0.2, color=palette3[o], edgecolor="none")
age_bins = pd.cut(d["age"], [15, 20, 25, 30, 35, 40, 50, 66])
med = d.groupby([age_bins, "target3"], observed=True)["total_sleep_hours"].median().unstack()
centers = d.groupby(age_bins, observed=True)["age"].median()
for o in order3:
    ax.plot(centers.values, med[o].values, marker="o", ms=5, lw=2, color=palette3[o], label=o)
ax.set_xlabel("age")
ax.set_ylabel("total_sleep_hours")
ax.legend(title="Median per age bin", frameon=False)
ax.set_title("Figure 8: Does the same sleep length mean a different class at different ages?")
plt.tight_layout()
plt.show()

# Figure 9
y = d["y3"].values
pre_sleep = behav_num + ["blue_light_filter_on"] + cat_cols
all_feats = pre_sleep + outcome_num

def make_pre(feats, scale):
    nums = [c for c in feats if c not in cat_cols]
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in feats if c in cat_cols]),
    ])

models = {
    "Dummy (stratified)": lambda f: Pipeline([("p", make_pre(f, False)),
        ("m", DummyClassifier(strategy="stratified", random_state=0))]),
    "Logistic regression": lambda f: Pipeline([("p", make_pre(f, True)),
        ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
    "Random forest": lambda f: Pipeline([("p", make_pre(f, False)),
        ("m", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                      class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=0))]),
    "Hist. GB (shallow)": lambda f: Pipeline([("p", make_pre(f, False)),
        ("m", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                              min_samples_leaf=40, l2_regularization=1.0,
                                              class_weight="balanced", random_state=0))]),
}
scoring = {"macro_f1": make_scorer(f1_score, average="macro"),
           "qwk": make_scorer(cohen_kappa_score, weights="quadratic")}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)

rows = []
for fs_name, feats in [("Pre-sleep features", pre_sleep), ("All incl. outcomes", all_feats)]:
    for m_name, builder in models.items():
        res = cross_validate(builder(feats), d[feats], y, cv=cv, scoring=scoring)
        rows.append(dict(model=m_name, features=fs_name,
                         f1_mean=res["test_macro_f1"].mean(), f1_std=res["test_macro_f1"].std(),
                         qwk_mean=res["test_qwk"].mean(), qwk_std=res["test_qwk"].std()))
res_df = pd.DataFrame(rows)
print(res_df.round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
set_colors = {"Pre-sleep features": "#4292c6", "All incl. outcomes": "#08306b"}
xpos = np.arange(len(models))
w = 0.36
for ax, (mean_col, std_col, ylab) in zip(
        axes, [("f1_mean", "f1_std", "Macro-F1 (3 classes)"),
               ("qwk_mean", "qwk_std", "Quadratic-weighted kappa")]):
    for i, fs in enumerate(["Pre-sleep features", "All incl. outcomes"]):
        sub = res_df[res_df["features"] == fs].set_index("model").loc[list(models)]
        ax.bar(xpos + (i - 0.5) * w, sub[mean_col], w, yerr=sub[std_col], capsize=3,
               color=set_colors[fs], edgecolor="white", linewidth=1.0, label=fs)
        for x, v in zip(xpos + (i - 0.5) * w, sub[mean_col]):
            ax.text(x, max(v, 0) + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(list(models), rotation=15, fontsize=8)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, 1.1)
axes[0].legend(frameon=False)
fig.suptitle("Figure 9: Models vs dummy baseline (5x3 repeated stratified CV)")
plt.tight_layout()
plt.show()