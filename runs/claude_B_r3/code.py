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