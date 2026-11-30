import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, cohen_kappa_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance

sns.set_theme(style="whitegrid")
ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
PALETTE = dict(zip(ORDER, sns.color_palette("viridis", 4)))

# ---------- Preparation ----------
d = df.drop(columns=["user_id"]).copy()
d["sleep_debt_category"] = pd.Categorical(d["sleep_debt_category"], categories=ORDER, ordered=True)
d["y"] = d["sleep_debt_category"].cat.codes
d["blue_light_filter_on"] = d["blue_light_filter_on"].astype(int)
d["bedtime_shift"] = (d["bedtime_hour"] - 12) % 24            # hours after noon -> continuous across midnight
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
plt.figure(figsize=(6, 4))
counts = d["sleep_debt_category"].value_counts().reindex(ORDER)
ax = sns.barplot(x=counts.index, y=counts.values, palette=PALETTE)
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v}\n({v/len(d):.1%})", ha="center", va="bottom")
ax.set_ylim(0, counts.max() * 1.15)
ax.set_title("Figure 1: Target distribution (sleep_debt_category)")
ax.set_xlabel(""); ax.set_ylabel("Participants")
plt.tight_layout(); plt.show()

# ---------- Figure 2 ----------
box_cols = [c for c in num_cols if c != "blue_light_filter_on"]
ncols = 4
nrows = int(np.ceil(len(box_cols) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows))
for ax, c in zip(axes.ravel(), box_cols):
    sns.boxplot(data=d, x="sleep_debt_category", y=c, order=ORDER, palette=PALETTE,
                showfliers=False, ax=ax)
    ax.set_xlabel(""); ax.set_title(c, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
for ax in axes.ravel()[len(box_cols):]:
    ax.axis("off")
fig.suptitle("Figure 2: Numeric features by sleep debt category (bedtime_shift = hours after noon)", y=1.01)
plt.tight_layout(); plt.show()

# ---------- Figure 3 ----------
sp = d[num_cols].corrwith(d["y"], method="spearman").sort_values()
colors = ["tab:red" if c in post_sleep else "tab:blue" for c in sp.index]
plt.figure(figsize=(7, 6))
plt.barh(sp.index, sp.values, color=colors)
plt.axvline(0, color="k", lw=0.8)
plt.title("Figure 3: Spearman correlation with ordinal target\n(red = measured during/after sleep, leakage risk; blue = pre-sleep)")
plt.xlabel("Spearman rho")
plt.tight_layout(); plt.show()

# ---------- Figure 4 ----------
cat_plot = cat_cols + ["blue_light_filter_on"]
fig, axes = plt.subplots(1, len(cat_plot), figsize=(4.2 * len(cat_plot), 5), sharey=True)
for ax, c in zip(axes, cat_plot):
    ct = pd.crosstab(d[c], d["sleep_debt_category"], normalize="index")[ORDER]
    n = d[c].value_counts()
    ct.plot(kind="bar", stacked=True, ax=ax, color=[PALETTE[o] for o in ORDER], legend=False, width=0.85)
    ax.set_xticklabels([f"{i}\n(n={n[i]})" for i in ct.index], rotation=45, ha="right", fontsize=8)
    ax.set_title(c, fontsize=10); ax.set_xlabel("")
axes[0].set_ylabel("Share within group")
axes[-1].legend(ORDER, bbox_to_anchor=(1.02, 1), loc="upper left", title="Category")
fig.suptitle("Figure 4: Class mix by categorical feature", y=1.02)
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
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
s = d.sample(2000, random_state=0)
sns.scatterplot(data=s, x="total_sleep_hours", y="sleep_efficiency_pct", hue="sleep_debt_category",
                hue_order=ORDER, palette=PALETTE, alpha=0.5, s=18, ax=axes[0])
axes[0].set_title("Sleep hours vs efficiency (2,000-row sample)")
for cat in ORDER:
    sns.kdeplot(d.loc[d["sleep_debt_category"] == cat, "total_sleep_hours"], ax=axes[1],
                label=cat, color=PALETTE[cat], fill=True, alpha=0.2, common_norm=False)
axes[1].set_title("Density of total_sleep_hours per class (sharp separation = leakage)")
axes[1].legend()
fig.suptitle("Figure 6: Is the target a threshold on sleep hours?")
plt.tight_layout(); plt.show()

# ---------- Modelling ----------
X_all = pd.get_dummies(d[num_cols + cat_cols], columns=cat_cols, drop_first=False).astype(float)
dummy_cols = [c for c in X_all.columns if any(c.startswith(k + "_") for k in cat_cols)]
X_pre = X_all[pre_sleep_num + dummy_cols]
y = d["y"].values
cv = StratifiedKFold(5, shuffle=True, random_state=42)

models = {
    "Logistic (balanced)": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         LogisticRegression(max_iter=2000, class_weight="balanced")),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                           class_weight="balanced", random_state=0),
}
rows = []
oof = {}
for fs_name, X in [("Pre-sleep only", X_pre), ("All features", X_all)]:
    for m_name, m in models.items():
        pred = cross_val_predict(m, X, y, cv=cv)
        oof[(fs_name, m_name)] = pred
        rows.append({"features": fs_name, "model": m_name,
                     "macro_F1": f1_score(y, pred, average="macro"),
                     "QWK": cohen_kappa_score(y, pred, weights="quadratic")})
res = pd.DataFrame(rows)
print(res.round(3))

# ---------- Figure 7 ----------
res_m = res.melt(id_vars=["features", "model"], value_vars=["macro_F1", "QWK"], var_name="metric")
g = sns.catplot(data=res_m, x="features", y="value", hue="model", col="metric", kind="bar",
                height=4, aspect=1.1, palette="Set2")
for ax in g.axes.ravel():
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=8)
g.set_titles("{col_name}")
g.fig.suptitle("Figure 7: 5-fold stratified CV, model and feature-set comparison", y=1.03)
plt.show()

# ---------- Figure 8 ----------
best_pred = oof[("Pre-sleep only", "HistGradientBoosting")]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
ConfusionMatrixDisplay(confusion_matrix(y, best_pred, normalize="true"), display_labels=ORDER).plot(
    ax=axes[0], cmap="Blues", values_format=".2f", colorbar=False)
axes[0].set_title("Row-normalised confusion matrix (pre-sleep HGB, out-of-fold)")

Xtr, Xte, ytr, yte = train_test_split(X_pre, y, test_size=0.25, stratify=y, random_state=1)
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                     random_state=0).fit(Xtr, ytr)
pi = permutation_importance(hgb, Xte, yte, scoring="f1_macro", n_repeats=5, random_state=0)
imp = pd.Series(pi.importances_mean, index=X_pre.columns).sort_values().tail(12)
axes[1].barh(imp.index, imp.values, color="tab:blue")
axes[1].set_title("Permutation importance (drop in macro-F1, held-out 25%)")
fig.suptitle("Figure 8: Recommended deployable model diagnostics")
plt.tight_layout(); plt.show()