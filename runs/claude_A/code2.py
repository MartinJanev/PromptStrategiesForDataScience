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