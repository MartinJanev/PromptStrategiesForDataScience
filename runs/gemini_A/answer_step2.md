### 1. Conclusions from Each Figure

* **Figure 1 (`fig_01.png` — Target Distribution):**
* The exact class breakdown across the 8,500 participants is **No Debt: 1,721 (20.2%)**, **Mild: 4,393 (51.7%)**, **Moderate: 2,361 (27.8%)**, and **Severe: 25 (0.3%)**.


* The extreme scarcity of `Severe` (only 25 total rows, or ~5 test cases per fold in 5-fold CV) directly explains why **5-Fold CV Macro F1 is `0.8555 +/- 0.0523**` despite a near-perfect **Quadratic Weighted Kappa of `0.9949 +/- 0.0042**`: misclassifying just 1 or 2 `Severe` samples in a fold heavily penalizes that fold's unweighted 4-class Macro F1.




* **Figure 2 (`fig_02.png` — Numeric Features vs. Target):**
* **Strict Tier Cutoffs on `Total Sleep Hours`:** Each category has crisp, stepped upper/lower whisker boundaries—`No Debt` (`6.5h` to `~9.7h`), `Mild` (`5.5h` to `8.0h`), `Moderate` (`~4.1h` to `7.0h`), and `Severe` (`~3.9h` to `5.5h`). The ~1.5-hour overlap between adjacent tiers indicates that `sleep_debt_category` is defined by a threshold on `total_sleep_hours` relative to an individual's age-adjusted sleep need.


* **Monotonic Behavioral & Fatigue Gradients:** `Next-Day Fatigue Score` separates cleanly across medians (`~3.7` $\rightarrow$ `~4.5` $\rightarrow$ `~5.2` $\rightarrow$ `~6.0`), while `Sleep Onset Latency` (`~28` $\rightarrow$ `~31` $\rightarrow$ `~33` $\rightarrow$ `~39` min) and `Daily Caffeine Intake` (`~48` $\rightarrow$ `~56` $\rightarrow$ `~67` $\rightarrow$ `~102` mg) rise steadily with debt severity.


* **Weak Separation & Plotting Bug:** `Sleep Efficiency (%)` (`~83%` down to `~79%`) and `Screen Time Before Bed` (`~41` to `~50` min) overlap heavily across classes. Additionally, omitting `hue_order=debt_order` in `sns.boxplot` scrambled the color mapping (`Moderate` was colored light yellow-orange and `Mild` dark orange) instead of following the intended light-to-dark severity gradient.




* **Figure 3 (`fig_03.png` — Categorical & Boolean Predictors vs. Target):**
* **`Chronotype` is the only strong categorical predictor:** `Early Bird` users have ~33% `No Debt`, ~53% `Mild`, ~13% `Moderate`, and 0% `Severe`; `Intermediate` shifts to ~22% `No Debt` and ~23% `Moderate`; `Night Owl` drops to ~10% `No Debt` and jumps to ~43% `Moderate` plus a visible red `Severe` sliver at the top.


* **Negligible Marginal Effects Elsewhere:** Contrary to initial expectations, `Occupation` (all 5 groups sit near ~18–22% `No Debt` and ~26–31% `Moderate`), `Blue-Light Filter Active` (`False` and `True` bars are virtually identical at ~20% `No Debt`, ~51% `Mild`, ~28% `Moderate`), and `Primary Pre-Bed App Category` (except `E-Reading`, which shows slightly higher `No Debt` at ~26% and lower `Moderate` at ~20%) show almost flat target proportions.


* Because `Severe` is only 0.3% of the data, its red segment is invisible in 0–100% stacked bars for almost every category.




* **Figure 4 (`fig_04.png` — Pearson Correlation Matrix):**
* **Strongest Physiological & Age Links:** The strongest correlations are `total_sleep_hours` vs. `next_day_fatigue_score` ($r = -0.69$), `awakenings_count` vs. `sleep_efficiency_pct` ($r = -0.63$), `next_day_fatigue_score` vs. `sleep_efficiency_pct` ($r = -0.54$), `age` vs. `total_sleep_hours` ($r = -0.51$), and `sleep_onset_latency_min` vs. `sleep_efficiency_pct` ($r = -0.51$).


* **Specific Pre-Sleep Pathways:** `caffeine_intake_mg` correlates with `sleep_onset_latency_min` ($r = +0.42$), `physical_activity_min` correlates positively with `deep_sleep_pct` ($r = +0.40$), and `bedtime_shifted` correlates negatively with `total_sleep_hours` ($r = -0.33$).


* **Independent Inputs & Null Environmental Effects:** All 9 pre-sleep demographic, behavioral, and bedroom features (`age` through `ambient_noise_db`) have correlations between `-0.02` and `+0.03` with one another, showing they were generated independently. Furthermore, `room_temperature_f` and `ambient_noise_db` show near-zero correlation with `deep_sleep_pct` ($r = -0.01, -0.01$) and `rem_sleep_pct` ($r = 0.00, -0.02$), disproving the earlier assumption that temperature or noise suppressed sleep stages.




* **Figure 5 (`fig_05.png` — Multivariate Relationships):**
* **Left Panel (`Bedtime Alignment by Chronotype & Sleep Debt`):** Two additive effects appear clearly—baseline bedtime shifts later across chronotypes (`Early Bird` median ~22:25–22:40, `Intermediate` ~23:15–00:25, `Night Owl` ~00:40–01:40), and **within every chronotype**, later bedtimes monotonically increase sleep debt (`No Debt` < `Mild` < `Moderate` < `Severe`), with zero `Severe` cases among `Early Bird` participants. However, the x-axis was left in alphabetical/appearance order (`Intermediate`, `Night Owl`, `Early Bird`) rather than chronological order.


* **Right Panel (`Deep vs. REM Sleep %`):** Produces a featureless circular cloud centered around `(17.5%, 17.0%)` with severe overplotting that obscures any class separation.





---

### 2. Changes to Earlier Decisions

1. **Visualization Fixes & Panel Replacement (Figures 2, 3, and 5):**
* **Figure 2:** Add `hue_order=debt_order` to `sns.boxplot` so the color palette maps monotonically from `No Debt` (light yellow) to `Severe` (dark red), matching Figures 1, 3, and 5.


* **Figure 3:** Enforce chronological order `["Early Bird", "Intermediate", "Night Owl"]` on `chronotype` and annotate bar segments/totals so the 0.3% `Severe` counts are readable instead of invisible.


* **Figure 5:** Order `chronotype` chronologically in the left panel, and **replace the uninformative `Deep vs. REM Sleep %` scatter cloud** in the right panel with **`Age` vs. `Total Sleep Hours` colored by `Sleep Debt Category**`. Because Figure 4 showed $r = -0.51$ between `age` and `total_sleep_hours` and Figure 2 showed overlapping sleep-hour thresholds, plotting them together directly exposes the age-adjusted sleep-debt decision boundary.




2. **Feature Selection & Two-Regime Modeling (Dropping Post-Sleep Leakage):**
* **Why:** Achieving `QWK = 0.9949` confirms that `sleep_debt_category` is nearly a deterministic function of post-sleep variables (`total_sleep_hours` and `age`). Including post-sleep metrics makes the model a trivial rule reconstructor rather than a predictive model.


* **What changes:** Separate modeling into **(A) Pre-Sleep Behavioral Risk Model** (dropping all 6 post-sleep columns: `total_sleep_hours`, `rem_sleep_pct`, `deep_sleep_pct`, `awakenings_count`, `sleep_efficiency_pct`, `next_day_fatigue_score`) and **(B) Full Post-Sleep Diagnostic Model**. Also drop the near-zero-signal features (`occupation`, `blue_light_filter_on`, `gender`) in the streamlined pre-sleep feature set, or keep only informative predictors (`age`, `chronotype`, `bedtime_shifted`, `caffeine_intake_mg`, `caffeine_last_hour`, `screen_time_before_bed_min`, `screen_brightness_pct`, `physical_activity_min`, `room_temperature_f`, `ambient_noise_db`, `primary_app_category`).




3. **Time Encoding (`bedtime_shifted` instead of `sin`/`cos`):**
* **Why:** Figure 5 confirms that 100% of bedtimes fall in a single contiguous evening-to-morning window (`~20:45` to `~03:30`) with zero daytime bedtimes. Using `bedtime_shifted` (`bedtime_hour + 24` if `< 12`) preserves exact monotonic ordering for decision-tree splits without splitting a single clock variable across two correlated trigonometric features.




4. **Validation Strategy & Metrics (`RepeatedStratifiedKFold` + Per-Class F1):**
* **Why:** With only 25 `Severe` instances (`0.3%`), a single 5-fold split puts just 5 `Severe` cases in each test fold, creating high Macro F1 standard deviation (`+/- 0.0523`).


* **What changes:** Keep `HistGradientBoostingClassifier(class_weight="balanced")` and `Macro F1` + `Quadratic Weighted Kappa`, but upgrade cross-validation to **`RepeatedStratifiedKFold(n_splits=5, n_repeats=5)`** and print **per-class F1 scores** so performance on the 25-row `Severe` tail is transparent alongside the 99.7% majority classes.





---

### 3. Corrected EDA & Modeling Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, cross_val_predict, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score, classification_report

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

# Canonical ordinal categories and chronotype order
debt_order = ["No Debt", "Mild", "Moderate", "Severe"]
chrono_order = ["Early Bird", "Intermediate", "Night Owl"]
palette = sns.color_palette("YlOrRd", n_colors=len(debt_order))

# Prepare shifted bedtime (post-midnight hours < 12 shifted by +24h)
df_eda = df.copy()
df_eda["bedtime_shifted"] = np.where(
    df_eda["bedtime_hour"] < 12.0,
    df_eda["bedtime_hour"] + 24.0,
    df_eda["bedtime_hour"]
)

# Figure 1
fig, ax = plt.subplots(figsize=(8, 4.8))
counts = df_eda["sleep_debt_category"].value_counts().reindex(debt_order)
bars = ax.bar(counts.index, counts.values, color=palette, edgecolor="black", alpha=0.9)
total = len(df_eda)
for bar, count in zip(bars, counts.values):
    pct = 100.0 * count / total
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + total * 0.01,
        f"{count:,}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )
ax.set_title("Figure 1: Distribution of Sleep Debt Categories (Target Variable)", fontsize=13, fontweight="bold")
ax.set_xlabel("Sleep Debt Category")
ax.set_ylabel("Participant Count")
ax.set_ylim(0, counts.max() * 1.18)
sns.despine()
plt.tight_layout()
plt.show()

# Figure 2
key_num_features = [
    ("total_sleep_hours", "Total Sleep Hours"),
    ("sleep_efficiency_pct", "Sleep Efficiency (%)"),
    ("next_day_fatigue_score", "Next-Day Fatigue Score (1-10)"),
    ("sleep_onset_latency_min", "Sleep Onset Latency (min)"),
    ("screen_time_before_bed_min", "Screen Time Before Bed (min)"),
    ("caffeine_intake_mg", "Daily Caffeine Intake (mg)")
]
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for ax, (col, label) in zip(axes.flat, key_num_features):
    sns.boxplot(
        data=df_eda,
        x="sleep_debt_category",
        y=col,
        order=debt_order,
        hue="sleep_debt_category",
        hue_order=debt_order,
        palette=palette,
        legend=False,
        flierprops={"marker": "o", "markersize": 2, "alpha": 0.35},
        ax=ax
    )
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
fig.suptitle("Figure 2: Key Numeric Features Across Sleep Debt Categories (Consistent Ordinal Palette)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Figure 3
cat_features = [
    ("chronotype", "Chronotype", chrono_order),
    ("occupation", "Occupation", None),
    ("primary_app_category", "Primary Pre-Bed App Category", None),
    ("blue_light_filter_on", "Blue-Light Filter Active", [False, True])
]
fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
for ax, (col, title, idx_order) in zip(axes.flat, cat_features):
    ct_counts = pd.crosstab(df_eda[col], df_eda["sleep_debt_category"]).reindex(columns=debt_order, fill_value=0)
    if idx_order is not None:
        ct_counts = ct_counts.reindex(idx_order)
    ct_pct = ct_counts.div(ct_counts.sum(axis=1), axis=0) * 100.0

    ct_pct.plot(
        kind="bar",
        stacked=True,
        color=palette,
        edgecolor="white",
        width=0.72,
        ax=ax,
        legend=False
    )
    # Annotate Severe counts above bars so the 0.3% tail is visible
    for i, (_, row_cnt) in enumerate(ct_counts.iterrows()):
        sev_n = row_cnt["Severe"]
        if sev_n > 0:
            ax.text(i, 101.2, f"Sev: {sev_n}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#99000d")

    ax.set_title(f"Sleep Debt Share by {title}", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Percentage of Group (%)")
    ax.set_ylim(0, 109)
    ax.tick_params(axis="x", rotation=22)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, title="Sleep Debt Category", loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=len(debt_order))
fig.suptitle("Figure 3: Categorical & Boolean Predictors vs. Sleep Debt Category", fontsize=14, fontweight="bold", y=1.07)
plt.tight_layout()
plt.show()

# Figure 4
corr_cols = [
    "age", "bedtime_shifted", "screen_time_before_bed_min", "screen_brightness_pct",
    "caffeine_intake_mg", "caffeine_last_hour", "physical_activity_min",
    "room_temperature_f", "ambient_noise_db", "sleep_onset_latency_min",
    "total_sleep_hours", "rem_sleep_pct", "deep_sleep_pct",
    "awakenings_count", "sleep_efficiency_pct", "next_day_fatigue_score"
]
corr_matrix = df_eda[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

fig, ax = plt.subplots(figsize=(12, 9.5))
sns.heatmap(
    corr_matrix,
    mask=mask,
    cmap="coolwarm",
    vmin=-0.8,
    vmax=0.8,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 8},
    linewidths=0.5,
    cbar_kws={"shrink": 0.8},
    ax=ax
)
ax.set_title("Figure 4: Pearson Correlation Matrix of Numeric Features (Midnight-Adjusted Bedtime)", fontsize=13, fontweight="bold")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.show()

# Figure 5
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

# Left panel: Chronologically ordered Chronotype vs. Bedtime by Sleep Debt
sns.boxplot(
    data=df_eda,
    x="chronotype",
    y="bedtime_shifted",
    order=chrono_order,
    hue="sleep_debt_category",
    hue_order=debt_order,
    palette=palette,
    flierprops={"marker": "o", "markersize": 2, "alpha": 0.3},
    ax=axes[0]
)
yticks = [21, 22, 23, 24, 25, 26, 27]
ytick_labels = ["21:00", "22:00", "23:00", "00:00", "01:00", "02:00", "03:00"]
axes[0].set_yticks(yticks)
axes[0].set_yticklabels(ytick_labels)
axes[0].set_ylim(20.5, 27.8)
axes[0].set_title("Bedtime Alignment by Chronotype & Sleep Debt", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Chronotype (Ordered)")
axes[0].set_ylabel("Bedtime (24h Clock)")
axes[0].legend(title="Sleep Debt", fontsize=8, title_fontsize=9)

# Right panel: Age vs. Total Sleep Hours revealing age-adjusted sleep debt boundaries
sample_df = df_eda.sample(n=min(3000, len(df_eda)), random_state=42)
# Ensure all Severe cases appear on the plot
severe_df = df_eda[df_eda["sleep_debt_category"] == "Severe"]
plot_df = pd.concat([sample_df, severe_df]).drop_duplicates(subset="user_id")

sns.scatterplot(
    data=plot_df,
    x="age",
    y="total_sleep_hours",
    hue="sleep_debt_category",
    hue_order=debt_order,
    palette=palette,
    alpha=0.65,
    s=24,
    edgecolor="none",
    ax=axes[1]
)
axes[1].set_title("Age-Adjusted Sleep Need Boundary: Age vs. Total Sleep Hours", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Age (Years)")
axes[1].set_ylabel("Total Sleep Hours")
axes[1].legend(title="Sleep Debt", fontsize=8, title_fontsize=9)

fig.suptitle("Figure 5: Chronotype Alignment & Age-Adjusted Sleep Debt Thresholds", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Modeling: Compare Leakage-Free Pre-Sleep Prediction vs. Full Post-Sleep Diagnostic
y_map = {label: idx for idx, label in enumerate(debt_order)}
y = df_eda["sleep_debt_category"].map(y_map)

post_sleep_cols = [
    "total_sleep_hours", "rem_sleep_pct", "deep_sleep_pct",
    "awakenings_count", "sleep_efficiency_pct", "next_day_fatigue_score"
]
low_signal_cols = ["gender", "occupation", "blue_light_filter_on"]

X_full = df_eda.drop(columns=["user_id", "sleep_debt_category", "bedtime_hour"]).copy()
X_presleep = X_full.drop(columns=post_sleep_cols + low_signal_cols).copy()

scoring = {
    "macro_f1": make_scorer(f1_score, average="macro"),
    "qwk": make_scorer(cohen_kappa_score, weights="quadratic"),
}
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

def evaluate_feature_set(X_df, name):
    cat_cols = X_df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X_df.columns if c not in cat_cols]
    prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    pipe = Pipeline([
        ("prep", prep),
        ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=42))
    ])
    res = cross_validate(pipe, X_df, y, cv=rskf, scoring=scoring, n_jobs=-1)
    print(f"=== {name} (5x5 Repeated Stratified CV) ===")
    print(f"Macro F1: {res['test_macro_f1'].mean():.4f} +/- {res['test_macro_f1'].std():.4f}")
    print(f"Quadratic Weighted Kappa: {res['test_qwk'].mean():.4f} +/- {res['test_qwk'].std():.4f}")

    oof_preds = cross_val_predict(pipe, X_df, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), n_jobs=-1)
    print(classification_report(y, oof_preds, target_names=debt_order, digits=4))

evaluate_feature_set(X_presleep, "Regime A: Leakage-Free Pre-Sleep Risk Model")
evaluate_feature_set(X_full, "Regime B: Full Post-Sleep Diagnostic Model")

```