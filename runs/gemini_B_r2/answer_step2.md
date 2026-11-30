### 1. Conclusions from Each Figure

* **Figure 1 (`sleep_debt_category` distribution):** The dataset is heavily imbalanced in the upper severity tail, not just skewed toward `Mild`. While `Mild` comprises **4,393 rows (51.7%)**, `Moderate` **2,361 rows (27.8%)**, and `No Debt` **1,721 rows (20.2%)**, the `Severe` class contains only **25 rows (0.3%)**—a 175:1 ratio against `Mild`.


* **Figure 2 (Numeric features vs. target):**
* **Near-deterministic separation by `total_sleep_hours`:** Medians drop sharply across classes (`~7.6h` for `No Debt`, `~6.8h` for `Mild`, `~5.85h` for `Moderate`, and `~4.7h` for `Severe`), with tight non-overlapping IQRs.


* **Strong monotonic shifts:** `next_day_fatigue_score` rises steadily (medians `~3.75` $\rightarrow$ `~4.5` $\rightarrow$ `~5.2` $\rightarrow$ `~6.0`), `bedtime_shifted` shifts later (`~11.05` [11:03 PM] $\rightarrow$ `~11.6` $\rightarrow$ `~12.5` [12:30 AM] $\rightarrow$ `~13.45` [1:27 AM]), and `sleep_onset_latency_min` increases (`~28` $\rightarrow$ `~30.5` $\rightarrow$ `~33.5` $\rightarrow$ `~38.5` min).


* **Weak or zero separation:** `caffeine_intake_mg` and `sleep_efficiency_pct` show modest median shifts with heavy overlap, `screen_time_before_bed_min` barely shifts (`~40` to `~50` min), and `awakenings_count` is completely invariant across all four categories (median = `2`, IQR = `1–3` in every class).




* **Figure 3 (Categorical & boolean features vs. target):**
* **`chronotype` is the dominant categorical driver:** `Early Bird` participants have ~33% `No Debt` and ~13% `Moderate`, whereas `Night Owl` participants drop to ~9.5% `No Debt` and jump to ~43% `Moderate` (plus almost all visible `Severe` cases).


* **Minimal differences elsewhere:** `primary_app_category` shows a mild gradient (`E-Reading` at ~26% `No Debt` / ~20% `Moderate` vs. `Gaming` and `Short-Form Video` at ~18% `No Debt` / ~30% `Moderate`), while `occupation`, `gender`, and `blue_light_filter_on` (`False` vs. `True` differing by ~1.5 percentage points) are virtually flat. Because `Severe` is 0.3% of the data, it is visually invisible on a 0–100% stacked axis.




* **Figure 4 (Pearson correlation matrix):**
* **Independent upstream predictors:** All demographic, behavioral, and bedroom environment features (`age` through `ambient_noise_db`) are mutually uncorrelated ($\vert{}r\vert{} \le 0.03$).


* **Distinct physiological pathways:** `age` correlates negatively with `total_sleep_hours` ($r = -0.51$) and `bedtime_shifted` ($r = -0.33$), explaining why `total_sleep_hours` bins overlap slightly across age-adjusted sleep debt thresholds. `caffeine_intake_mg` ($r = +0.42$) and `screen_time_before_bed_min` ($r = +0.32$) prolong `sleep_onset_latency_min`; `physical_activity_min` boosts `deep_sleep_pct` ($r = +0.40$); and `next_day_fatigue_score` is driven primarily by `total_sleep_hours` ($r = -0.69$), `sleep_efficiency_pct` ($r = -0.54$), `sleep_onset_latency_min` ($r = +0.48$), and `awakenings_count` ($r = +0.44$).




* **Figure 5 (Caffeine $\times$ Screen Time $\times$ Blue-Light Filter interaction):**
* Daily caffeine and pre-bed screen time compound monotonically: elevated sleep debt (`Moderate + Severe`) rises from **17.4%** in the lowest quartile of both (`Filter = False`) to **42.9%** in the highest quartile (`caffeine > 113 mg`, `screen > 68 min`).


* Enabling `blue_light_filter_on` shows **no consistent protective effect**: while the top-right cell drops from `42.9%` to `36.5%`, several middle quartiles actually *increase* when the filter is on (e.g., `34.6%` $\rightarrow$ `39.1%` and `30.6%` $\rightarrow$ `35.3%`), indicating sampling noise rather than a meaningful interaction.




* **Model CV results:** `HistGradientBoosting` achieves **0.9951 accuracy** and **0.9949 QWK**, vastly outperforming `LogisticRegression` (`0.7867` accuracy, `0.7999` QWK), confirming non-linear threshold interactions (`age` $\times$ `total_sleep_hours`). However, `Macro F1` is **0.8552 $\pm$ 0.0445**, proving that virtually all classification errors occur in the 25-sample `Severe` class.



---

### 2. Revisions to Earlier Decisions

#### What Changes and Why

1. **Model Hyperparameters & Cross-Validation (`min_samples_leaf` & `RepeatedStratifiedKFold`):**
* *Change:* Reduce `min_samples_leaf` from `25` to `4` (with `l2_regularization=1.0`) and switch from 5-fold `StratifiedKFold` to `RepeatedStratifiedKFold(n_splits=5, n_repeats=5)`.
* *Why:* Figure 1 showed `Severe` has only **25 total samples** (20 per training fold, 5 per validation fold). Setting `min_samples_leaf=25` mathematically prevented any tree leaf from isolating `Severe` without mixing in at least 5 non-`Severe` rows, directly depressing `Macro F1` (`0.8552`) despite `0.9951` accuracy.




2. **Feature Set Split (Diagnostic vs. Pre-Sleep Behavioral Screening):**
* *Change:* Evaluate two explicit feature sets instead of a single pooled set: (a) **Full/Diagnostic** (all features except `user_id` and redundant `bedtime_sin`/`bedtime_cos`), and (b) **Behavioral Screening** (dropping post-sleep outcomes `total_sleep_hours`, `sleep_efficiency_pct`, `sleep_onset_latency_min`, `rem_sleep_pct`, `deep_sleep_pct`, `awakenings_count`, and `next_day_fatigue_score`).
* *Why:* Figures 2 and 4 plus the `0.9951` GBDT accuracy indicate `sleep_debt_category` is almost deterministically defined from `total_sleep_hours` and `age`. Evaluating a pre-sleep behavioral model measures true predictive power from modifiable lifestyle factors (`chronotype`, `bedtime_shifted`, `caffeine_intake_mg`, `screen_time_before_bed_min`, `age`) before sleep occurs.




3. **Visualization Revisions (Figures 2, 3, and 5):**
* *Change in Figure 2:* Replace `awakenings_count` (flat across all classes) with `age` (which correlates at $r = -0.51$ with `total_sleep_hours` and explains threshold shifts across sleep debt tiers).


* *Change in Figure 3:* Replace the 5-panel 100% stacked bar chart (where `Severe` at 0.3% is invisible and `gender`, `occupation`, and `blue_light_filter_on` are flat) with a 2-panel focus on `chronotype` and `primary_app_category` showing explicit `Moderate` and `Severe` rates side-by-side.


* *Change in Figure 5:* Replace the `blue_light_filter_on` facet split (which added quartile noise without signal) with a single higher-sample-size `caffeine_intake_mg` $\times$ `screen_time_before_bed_min` heatmap paired with a `chronotype` $\times$ `bedtime_shifted` heatmap (capturing the two strongest behavioral drivers from Figures 2 and 3).





#### What Still Holds and Why

* **Dropping `user_id` and retaining right-skewed outliers:** Confirmed—`caffeine_intake_mg` and `screen_time_before_bed_min` exhibit smooth, monotonic risk gradients up to their upper tails in Figure 5 without corrupted points.


* **`bedtime_shifted` transformation:** Confirmed—it produced a clean monotonic progression across all four classes in Figure 2 and $r = -0.33$ with `total_sleep_hours` in Figure 4.


* **Encoding (`OrdinalEncoder` for `chronotype` + `OneHotEncoder` for nominal):** Confirmed—Figure 3 verified that `chronotype` follows a strict ordinal severity progression (`Early Bird` $\rightarrow$ `Intermediate` $\rightarrow$ `Night Owl`).


* **Model choice (`HistGradientBoostingClassifier`) & Metrics (`f1_macro` + `QWK`):** Confirmed—GBDT outperformed the linear baseline by `+0.188` Macro F1 and `+0.195` QWK, and `f1_macro` successfully exposed the `Severe` minority-class bottleneck that `Accuracy` (`0.9951`) and `QWK` (`0.9949`) hid.



---

### 3. Updated Python Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

# 1. Data hygiene & feature engineering
data = df.drop(columns=["user_id"]).copy()
data["bedtime_shifted"] = (data["bedtime_hour"] - 12.0) % 24.0

debt_order = ["No Debt", "Mild", "Moderate", "Severe"]
data["sleep_debt_category"] = pd.Categorical(
    data["sleep_debt_category"], categories=debt_order, ordered=True
)
palette_debt = ["#2b8cbe", "#7bccc4", "#fdbb84", "#e34a33"]

# Figure 1
fig, ax = plt.subplots(figsize=(8, 4.8))
counts = data["sleep_debt_category"].value_counts().reindex(debt_order)
pcts = counts / len(data) * 100

bars = ax.bar(counts.index, counts.values, color=palette_debt, edgecolor="black", linewidth=0.8)
for bar, count, pct in zip(bars, counts.values, pcts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 90,
        f"{count:,}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

ax.set_title("Figure 1: Target Class Distribution (sleep_debt_category)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Sleep Debt Category (Ordered Severity)", fontsize=11)
ax.set_ylabel("Participant Count", fontsize=11)
ax.set_ylim(0, counts.max() * 1.18)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

# Figure 2
key_numeric = [
    "total_sleep_hours",
    "age",
    "next_day_fatigue_score",
    "sleep_efficiency_pct",
    "sleep_onset_latency_min",
    "bedtime_shifted",
    "caffeine_intake_mg",
    "screen_time_before_bed_min",
]

fig, axes = plt.subplots(2, 4, figsize=(17, 8.2))
axes = axes.flatten()

for idx, col in enumerate(key_numeric):
    sns.boxplot(
        data=data,
        x="sleep_debt_category",
        y=col,
        order=debt_order,
        palette=palette_debt,
        ax=axes[idx],
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35},
    )
    axes[idx].set_title(col, fontsize=10.5, fontweight="bold")
    axes[idx].set_xlabel("")
    axes[idx].set_ylabel("")
    axes[idx].tick_params(axis="x", rotation=20, labelsize=9)

fig.suptitle(
    "Figure 2: Key Sleep Architecture, Age & Behavioral Features vs. Sleep Debt Category",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.show()

# Figure 3
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
focus_cats = [
    ("chronotype", ["Early Bird", "Intermediate", "Night Owl"]),
    ("primary_app_category", data["primary_app_category"].value_counts().index.tolist()),
]

for idx, (col, order) in enumerate(focus_cats):
    ct = pd.crosstab(data[col], data["sleep_debt_category"], normalize="index") * 100
    ct = ct.reindex(index=order, columns=["Moderate", "Severe"])
    ct.plot(
        kind="barh",
        color=["#fdbb84", "#e34a33"],
        edgecolor="black",
        linewidth=0.6,
        ax=axes[idx],
    )
    for container in axes[idx].containers:
        axes[idx].bar_label(container, fmt="%.1f%%", padding=3, fontsize=8.5)
    axes[idx].set_title(f"{col}: Moderate & Severe Debt Rates (%)", fontsize=11.5, fontweight="bold")
    axes[idx].set_xlabel("Percentage of Group (%)")
    axes[idx].set_ylabel("")
    axes[idx].set_xlim(0, ct.max().max() * 1.22)
    axes[idx].invert_yaxis()
    axes[idx].legend(title="Severity", loc="lower right")

fig.suptitle(
    "Figure 3: Elevated Sleep Debt Rates Across High-Signal Categorical Features",
    fontsize=13.5,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.show()

# Figure 4
corr_cols = [
    "age",
    "bedtime_shifted",
    "screen_time_before_bed_min",
    "screen_brightness_pct",
    "blue_light_filter_on",
    "caffeine_intake_mg",
    "caffeine_last_hour",
    "physical_activity_min",
    "room_temperature_f",
    "ambient_noise_db",
    "sleep_onset_latency_min",
    "total_sleep_hours",
    "rem_sleep_pct",
    "deep_sleep_pct",
    "awakenings_count",
    "sleep_efficiency_pct",
    "next_day_fatigue_score",
]

corr_df = data[corr_cols].copy()
corr_df["blue_light_filter_on"] = corr_df["blue_light_filter_on"].astype(int)
corr_matrix = corr_df.corr(method="pearson")

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
fig, ax = plt.subplots(figsize=(13, 10))
sns.heatmap(
    corr_matrix,
    mask=mask,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 8},
    linewidths=0.5,
    cbar_kws={"shrink": 0.8, "label": "Pearson r"},
    ax=ax,
)
ax.set_title(
    "Figure 4: Pearson Correlation Matrix of Numeric & Binary Predictors",
    fontsize=13,
    fontweight="bold",
    pad=14,
)
plt.xticks(rotation=40, ha="right", fontsize=9)
plt.yticks(fontsize=9)
plt.tight_layout()
plt.show()

# Figure 5
data["caffeine_q"] = pd.qcut(data["caffeine_intake_mg"], q=4, duplicates="drop")
data["screen_q"] = pd.qcut(data["screen_time_before_bed_min"], q=4, duplicates="drop")
data["bedtime_q"] = pd.qcut(data["bedtime_shifted"], q=4, duplicates="drop")
data["elevated_debt"] = data["sleep_debt_category"].isin(["Moderate", "Severe"]).astype(float) * 100

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))

pivot_stim = data.pivot_table(
    index="caffeine_q", columns="screen_q", values="elevated_debt", aggfunc="mean", observed=False
)
sns.heatmap(pivot_stim, annot=True, fmt=".1f", cmap="YlOrRd", vmin=5, vmax=55, ax=axes[0])
axes[0].set_title("Caffeine Intake vs. Pre-Bed Screen Time", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Screen Time Before Bed Quartile (min)")
axes[0].set_ylabel("Daily Caffeine Intake Quartile (mg)")
axes[0].invert_yaxis()
axes[0].tick_params(axis="x", rotation=20)

pivot_circ = data.pivot_table(
    index="chronotype", columns="bedtime_q", values="elevated_debt", aggfunc="mean", observed=False
).reindex(["Early Bird", "Intermediate", "Night Owl"])
sns.heatmap(
    pivot_circ,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    vmin=5,
    vmax=55,
    cbar_kws={"label": "Moderate + Severe Sleep Debt (%)"},
    ax=axes[1],
)
axes[1].set_title("Chronotype vs. Shifted Bedtime Quartile", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Shifted Bedtime Quartile (Hours Past Noon)")
axes[1].set_ylabel("Chronotype")
axes[1].tick_params(axis="x", rotation=20)

fig.suptitle(
    "Figure 5: Joint Behavioral & Circadian Drivers of Elevated Sleep Debt (%)",
    fontsize=13.5,
    fontweight="bold",
    y=1.03,
)
plt.tight_layout()
plt.show()

# 6. Revised Cross-Validation: Diagnostic (All Features) vs. Pre-Sleep Behavioral Screening
post_sleep_cols = [
    "sleep_onset_latency_min",
    "total_sleep_hours",
    "rem_sleep_pct",
    "deep_sleep_pct",
    "awakenings_count",
    "sleep_efficiency_pct",
    "next_day_fatigue_score",
]

all_features = [
    "age", "gender", "chronotype", "occupation", "bedtime_shifted",
    "screen_time_before_bed_min", "primary_app_category", "screen_brightness_pct",
    "blue_light_filter_on", "caffeine_intake_mg", "caffeine_last_hour",
    "physical_activity_min", "room_temperature_f", "ambient_noise_db",
] + post_sleep_cols

behavioral_features = [c for c in all_features if c not in post_sleep_cols]
y = data["sleep_debt_category"].cat.codes

def build_pipeline(feature_list, model_type="gbdt"):
    X_sub = data[feature_list].copy()
    X_sub["blue_light_filter_on"] = X_sub["blue_light_filter_on"].astype(int)
    num_cols = [c for c in feature_list if c not in ["gender", "chronotype", "occupation", "primary_app_category", "blue_light_filter_on"]]
    ord_cols = ["chronotype"]
    nom_cols = ["gender", "occupation", "primary_app_category"]

    num_tf = "passthrough" if model_type == "gbdt" else StandardScaler()
    prep = ColumnTransformer([
        ("num", num_tf, num_cols + ["blue_light_filter_on"]),
        ("ord", OrdinalEncoder(categories=[["Early Bird", "Intermediate", "Night Owl"]]), ord_cols),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nom_cols),
    ])

    if model_type == "gbdt":
        clf = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=4,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42,
        )
    else:
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

    return X_sub, Pipeline([("prep", prep), ("clf", clf)])

scorers = {
    "f1_macro": make_scorer(f1_score, average="macro"),
    "qwk": make_scorer(cohen_kappa_score, weights="quadratic"),
    "accuracy": "accuracy",
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

configs = [
    ("Full Features | HGBDT (min_leaf=4)", all_features, "gbdt"),
    ("Full Features | LogisticRegression", all_features, "lr"),
    ("Pre-Sleep Only | HGBDT (min_leaf=4)", behavioral_features, "gbdt"),
    ("Pre-Sleep Only | LogisticRegression", behavioral_features, "lr"),
]

for label, feats, mtype in configs:
    X_sub, pipe = build_pipeline(feats, mtype)
    res = cross_validate(pipe, X_sub, y, cv=cv, scoring=scorers, n_jobs=-1)
    print(
        f"{label:36s} | Macro F1: {res['test_f1_macro'].mean():.4f} ± {res['test_f1_macro'].std():.4f} "
        f"| QWK: {res['test_qwk'].mean():.4f} | Acc: {res['test_accuracy'].mean():.4f}"
    )

```