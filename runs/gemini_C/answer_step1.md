### 1. Analytical Questions

To understand the drivers of `sleep_debt_category` across the 8,500 participant records and build a reliable predictive pipeline, our exploratory analysis focuses on four core questions:

1. **Target Class Balance & Ordinal Structure:** How are the 8,500 observations distributed across `No Debt`, `Mild`, `Moderate`, and `Severe`? Given that `Mild` alone accounts for 4,393 records (~51.7%), how severe is the minority-class underrepresentation (especially for `Severe`)?


2. **Sleep Architecture & Leakage Detection (Numeric Features vs. Target):** How sharply do objective sleep outcomes (`total_sleep_hours`, `sleep_efficiency_pct`, `deep_sleep_pct`, `rem_sleep_pct`) and `next_day_fatigue_score` separate the four sleep debt categories? Specifically, is `sleep_debt_category` deterministically derived from `total_sleep_hours` (creating target leakage if the goal is behavioral prediction)?


3. **Behavioral, Environmental & Demographic Drivers (Categorical & Pre-Bed Features vs. Target):** How do non-negotiable demographics (`chronotype`, `occupation`) and modifiable pre-sleep habits (`primary_app_category`, `blue_light_filter_on`, `screen_time_before_bed_min`, `caffeine_intake_mg`, `bedtime_hour`) shift the probability of `Moderate` or `Severe` sleep debt?


4. **Feature Interdependencies & Non-Linear Artifacts:** Which numeric predictors exhibit strong collinearity or non-linear/circular structure (such as `bedtime_hour` wrapping across midnight, or right-skewed `caffeine_intake_mg` and `physical_activity_min`), and how do pre-bed behaviors mediate physiological sleep disruption (`sleep_onset_latency_min`, `awakenings_count`)?



---

### 2. Planned Visualizations

* **Figure 1 (Target Distribution):** A horizontal bar chart of `sleep_debt_category` ordered along its natural clinical progression (`No Debt` $\rightarrow$ `Mild` $\rightarrow$ `Moderate` $\rightarrow$ `Severe`), annotated with both absolute counts and exact dataset percentages.
* **Figure 2 (Numeric Features vs. Target):** A multi-panel distribution comparison across the four ordered `sleep_debt_category` levels covering key physiological sleep metrics (`total_sleep_hours`, `sleep_efficiency_pct`, `next_day_fatigue_score`) alongside key behavioral/temporal inputs (`screen_time_before_bed_min`, `caffeine_intake_mg`, and midnight-centered `bedtime_hour`).
* **Figure 3 (Categorical Features vs. Target):** A 2$\times$2 grid of 100% normalized stacked horizontal bar charts for `chronotype`, `occupation`, `primary_app_category`, and `blue_light_filter_on`, showing the exact proportional breakdown of sleep debt severity within each subgroup.


* **Figure 4 (Feature Relationships & Behavioral Mediation):** A lower-triangle correlation heatmap of numeric features paired with binned dose-response trend plots examining how `screen_time_before_bed_min` and `caffeine_intake_mg` affect `sleep_onset_latency_min` and `total_sleep_hours`.



---

### 3. Machine Learning Model & Evaluation Metric Recommendation

* **Recommended Model: Histogram-Based Gradient Boosting (`HistGradientBoostingClassifier`)**
* **Why it fits this dataset:** The dataset combines 17 numeric features with 4 categorical predictors (`gender`, `chronotype`, `occupation`, `primary_app_category`) and 1 boolean (`blue_light_filter_on`) across 8,500 rows. Tree-based gradient boosting natively captures non-linear thresholds (e.g., high caffeine intake late in the day, or elevated room temperature above ~72°F), handles heavily right-skewed features (`caffeine_intake_mg` max 500 mg vs. median 55.5 mg; `physical_activity_min` max 180 min vs. median 20 min) without monotonic scaling distortions, and supports native categorical splits.


* **Baseline & Feature-Scope Note:** Pair it with a class-weighted `LogisticRegression` (with `StandardScaler` + `OneHotEncoder`) as an interpretable linear baseline. Crucially, inspect feature importances with and without post-sleep outcome columns (`total_sleep_hours`, `sleep_efficiency_pct`, `next_day_fatigue_score`), because if `sleep_debt_category` is computed directly from `total_sleep_hours`, including it trivializes the task rather than modeling behavioral risk.


* **Recommended Evaluation Metric: Macro-Averaged F1 Score (Primary) & Quadratic Weighted Cohen's Kappa (Secondary)**
* **Why standard accuracy fails:** Because `Mild` comprises 51.7% of all rows, a naive classifier can achieve >50% accuracy while completely failing on `Severe` cases.


* **Why Macro F1 + Weighted Kappa work together:** **Macro F1** weights all four classes equally, penalizing any collapse on minority severity tiers. **Quadratic Weighted Cohen's Kappa** (`cohen_kappa_score(..., weights='quadratic')`) respects the ordinal structure (`No Debt` < `Mild` < `Moderate` < `Severe`), penalizing a 3-tier error (`Severe` misclassified as `No Debt`) far more heavily than an adjacent 1-tier boundary error (`Mild` vs. `Moderate`).



---

### 4. Self-Critique & Refinements Applied to Final Code

1. **Figure 1 (Target Distribution):**
* *Critique:* Plotting `df['sleep_debt_category'].value_counts()` directly sorts bars by frequency (`Mild` first), breaking the natural ordinal severity order and making cumulative debt trends harder to read.


* *Change:* Explicitly enforce the ordinal category list `['No Debt', 'Mild', 'Moderate', 'Severe']`, use a sequential risk palette, and display both `n` and `%` labels on every bar.


2. **Figure 2 (Numeric Features vs. Target):**
* *Critique:* Raw `bedtime_hour` wraps around midnight (`23.94` is 11:56 PM while `0.06` is 12:04 AM, producing a misleading raw mean of `13.88` in `df.describe()`). Furthermore, plain boxplots obscure multimodality and sharp deterministic cutoffs (e.g., if `total_sleep_hours` has hard thresholds separating categories).


* *Change:* Transform `bedtime_hour` into continuous hours past noon (`bedtime_shifted = (df['bedtime_hour'] - 12) % 24`, where `12.0` = midnight and `13.5` = 1:30 AM) so late-night distributions are continuous. Use violin plots overlaid with inner quartiles/medians so sharp threshold boundaries in `total_sleep_hours` are immediately visible.


3. **Figure 3 (Categorical Features vs. Target):**
* *Critique:* Grouped count bars are dominated by unequal subgroup sizes (e.g., `Professional` has 2,980 rows while `Retired` or `Unemployed` have far fewer), making it hard to compare risk rates across categories.


* *Change:* Use 100% normalized stacked horizontal bars sorted by combined `Moderate + Severe` proportion, and append `(n=...)` directly to each category's y-axis tick label so sample-size reliability remains transparent.


4. **Figure 4 (Feature Relationships):**
* *Critique:* Standard Pearson correlation assumes linearity and is distorted by heavy right-skew (`caffeine_intake_mg`, `physical_activity_min`, `screen_time_before_bed_min`) as well as raw circular `bedtime_hour`. Additionally, a 17$\times$17 heatmap alone is too dense to reveal dose-response shapes.


* *Change:* Compute **Spearman rank correlation** using `bedtime_shifted` (dropping `user_id` and raw `bedtime_hour`), mask the upper triangle, and pair the heatmap with two quantile-binned dose-response plots showing how `screen_time_before_bed_min` and `caffeine_intake_mg` drive `sleep_onset_latency_min` and `total_sleep_hours`.




5. **Modeling Pipeline & Feature Engineering:**
* *Critique:* Feeding `user_id` into any model introduces pure noise/leakage, and raw `bedtime_hour` creates an artificial discontinuity at `0.0`/`24.0`.


* *Change:* Drop `user_id`, engineer cyclical encodings (`bedtime_sin`, `bedtime_cos`) plus `bedtime_shifted` and `hours_caffeine_before_bed`, and run stratified 5-fold cross-validation reporting both **Macro F1** and **Quadratic Weighted Kappa** across two feature regimes: (A) all physiological + behavioral predictors, and (B) pre-sleep behavioral/environmental predictors only (excluding post-sleep outcomes to check for target derivation leakage).



```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score

# Global visual styling
sns.set_theme(style="whitegrid", context="notebook")
TARGET = "sleep_debt_category"
DEBT_ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
DEBT_PALETTE = ["#2b8cbe", "#7bccc4", "#fdbb84", "#e34a33"]

# Preprocess circular bedtime & basic data hygiene for EDA
eda_df = df.copy()
eda_df[TARGET] = pd.Categorical(eda_df[TARGET], categories=DEBT_ORDER, ordered=True)
# Shift bedtime so 12:00 PM = 0 and 12:00 AM (midnight) = 12, avoiding midnight wrap-around artifacts
eda_df["bedtime_shifted"] = (eda_df["bedtime_hour"] - 12.0) % 24.0
eda_df["blue_light_filter_str"] = eda_df["blue_light_filter_on"].map({True: "Filter On", False: "Filter Off"})

# Figure 1
fig, ax = plt.subplots(figsize=(8.5, 4.5))
counts = eda_df[TARGET].value_counts().reindex(DEBT_ORDER)
pcts = counts / len(eda_df) * 100

bars = ax.barh(DEBT_ORDER, counts.values, color=DEBT_PALETTE, edgecolor="black", height=0.6)
ax.invert_yaxis()
ax.set_xlim(0, counts.max() * 1.18)
ax.set_title("Figure 1: Distribution of Sleep Debt Categories (n = 8,500)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Number of Participants", fontsize=11)
ax.set_ylabel("Sleep Debt Category (Ordinal Severity)", fontsize=11)

for bar, count, pct in zip(bars, counts.values, pcts.values):
    ax.text(
        bar.get_width() + counts.max() * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{count:,} ({pct:.1f}%)",
        va="center",
        fontsize=10.5,
        fontweight="bold"
    )

sns.despine(top=True, right=True)
plt.tight_layout()
plt.show()

# Figure 2
numeric_panels = [
    ("total_sleep_hours", "Total Sleep Hours (hrs)"),
    ("sleep_efficiency_pct", "Sleep Efficiency (%)"),
    ("next_day_fatigue_score", "Next-Day Fatigue Score (1-10)"),
    ("screen_time_before_bed_min", "Pre-Bed Screen Time (min)"),
    ("caffeine_intake_mg", "Daily Caffeine Intake (mg)"),
    ("bedtime_shifted", "Bedtime (Hours Past 12:00 PM; 12 = Midnight)")
]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

for ax, (col, label) in zip(axes, numeric_panels):
    sns.violinplot(
        data=eda_df,
        x=TARGET,
        y=col,
        order=DEBT_ORDER,
        palette=DEBT_PALETTE,
        inner="quartile",
        cut=0,
        linewidth=1.1,
        ax=ax
    )
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=9.5)

fig.suptitle(
    "Figure 2: Sleep Architecture, Fatigue & Pre-Bed Habits Across Sleep Debt Categories",
    fontsize=14,
    fontweight="bold",
    y=1.01
)
sns.despine(top=True, right=True)
plt.tight_layout()
plt.show()

# Figure 3
cat_panels = [
    ("chronotype", "Chronotype"),
    ("occupation", "Occupation"),
    ("primary_app_category", "Primary Pre-Bed App Category"),
    ("blue_light_filter_str", "Blue-Light Filter Status")
]

fig, axes = plt.subplots(2, 2, figsize=(16, 9.5))
axes = axes.flatten()

for ax, (col, title) in zip(axes, cat_panels):
    ct = pd.crosstab(eda_df[col], eda_df[TARGET], normalize="index").reindex(columns=DEBT_ORDER) * 100
    group_counts = eda_df[col].value_counts()
    # Sort categories by combined Moderate + Severe sleep debt percentage
    ct["high_debt"] = ct["Moderate"] + ct["Severe"]
    ct = ct.sort_values("high_debt", ascending=True).drop(columns=["high_debt"])

    left = np.zeros(len(ct))
    y_labels = [f"{idx}\n(n={group_counts[idx]:,})" for idx in ct.index]

    for cat_name, color in zip(DEBT_ORDER, DEBT_PALETTE):
        vals = ct[cat_name].values
        bars = ax.barh(y_labels, vals, left=left, color=color, edgecolor="white", height=0.65, label=cat_name)
        for j, v in enumerate(vals):
            if v >= 7.5:
                ax.text(
                    left[j] + v / 2,
                    j,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="black",
                    fontweight="bold"
                )
        left += vals

    ax.set_xlim(0, 100)
    ax.set_title(f"{title} vs. Sleep Debt Share", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Share of Subgroup (%)", fontsize=10)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, title="Sleep Debt Category", loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=True)
fig.suptitle(
    "Figure 3: Proportional Sleep Debt Composition Across Categorical Subgroups",
    fontsize=14,
    fontweight="bold",
    y=1.02
)
sns.despine(top=True, right=True)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# Figure 4
corr_cols = [
    "age", "bedtime_shifted", "screen_time_before_bed_min", "screen_brightness_pct",
    "caffeine_intake_mg", "caffeine_last_hour", "physical_activity_min",
    "room_temperature_f", "ambient_noise_db", "sleep_onset_latency_min",
    "total_sleep_hours", "rem_sleep_pct", "deep_sleep_pct",
    "awakenings_count", "sleep_efficiency_pct", "next_day_fatigue_score"
]
spearman_corr = eda_df[corr_cols].corr(method="spearman")
mask = np.triu(np.ones_like(spearman_corr, dtype=bool))

fig = plt.figure(figsize=(16, 7.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], wspace=0.25, hspace=0.35)

# Left panel: Spearman rank correlation heatmap
ax_heat = fig.add_subplot(gs[:, 0])
sns.heatmap(
    spearman_corr,
    mask=mask,
    cmap="RdBu_r",
    vmin=-0.8,
    vmax=0.8,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7.5},
    cbar_kws={"shrink": 0.75, "label": "Spearman Rank Correlation"},
    ax=ax_heat
)
ax_heat.set_title("Spearman Correlation Matrix (Numeric Features)", fontsize=11.5, fontweight="bold")
ax_heat.tick_params(axis="x", rotation=45, labelsize=8.5)
ax_heat.tick_params(axis="y", rotation=0, labelsize=8.5)

# Top-right panel: Decile-binned Screen Time vs Sleep Onset Latency & Total Sleep
ax_top = fig.add_subplot(gs[0, 1])
eda_df["screen_decile"] = pd.qcut(eda_df["screen_time_before_bed_min"], q=10, duplicates="drop")
screen_summary = eda_df.groupby("screen_decile", observed=False).agg(
    screen_mean=("screen_time_before_bed_min", "mean"),
    latency_mean=("sleep_onset_latency_min", "mean"),
    latency_se=("sleep_onset_latency_min", lambda s: s.std() / np.sqrt(len(s)))
).reset_index()

ax_top.errorbar(
    screen_summary["screen_mean"],
    screen_summary["latency_mean"],
    yerr=1.96 * screen_summary["latency_se"],
    fmt="-o",
    color="#d95f02",
    capsize=3,
    linewidth=2
)
ax_top.set_title("Pre-Bed Screen Time vs. Sleep Onset Latency (Decile Means ±95% CI)", fontsize=10.5, fontweight="bold")
ax_top.set_xlabel("Screen Time Before Bed (min)", fontsize=9.5)
ax_top.set_ylabel("Sleep Onset Latency (min)", fontsize=9.5)

# Bottom-right panel: Decile-binned Caffeine Intake vs Total Sleep Hours
ax_bot = fig.add_subplot(gs[1, 1])
eda_df["caff_decile"] = pd.qcut(eda_df["caffeine_intake_mg"], q=10, duplicates="drop")
caff_summary = eda_df.groupby("caff_decile", observed=False).agg(
    caff_mean=("caffeine_intake_mg", "mean"),
    sleep_mean=("total_sleep_hours", "mean"),
    sleep_se=("total_sleep_hours", lambda s: s.std() / np.sqrt(len(s)))
).reset_index()

ax_bot.errorbar(
    caff_summary["caff_mean"],
    caff_summary["sleep_mean"],
    yerr=1.96 * caff_summary["sleep_se"],
    fmt="-s",
    color="#1b9e77",
    capsize=3,
    linewidth=2
)
ax_bot.set_title("Daily Caffeine Intake vs. Total Sleep Hours (Decile Means ±95% CI)", fontsize=10.5, fontweight="bold")
ax_bot.set_xlabel("Caffeine Intake (mg)", fontsize=9.5)
ax_bot.set_ylabel("Total Sleep Hours (hrs)", fontsize=9.5)

fig.suptitle(
    "Figure 4: Feature Interdependencies & Behavioral Dose-Response Relationships",
    fontsize=14,
    fontweight="bold",
    y=0.99
)
sns.despine(top=True, right=True)
plt.show()

# ==============================================================================
# Modeling & Validation (Post-Critique Feature Engineering & Leakage Audit)
# ==============================================================================
model_df = df.drop(columns=["user_id"]).copy()
y = model_df[TARGET].map({"No Debt": 0, "Mild": 1, "Moderate": 2, "Severe": 3}).values

# Circular bedtime encoding + caffeine-to-bedtime gap
model_df["bedtime_shifted"] = (model_df["bedtime_hour"] - 12.0) % 24.0
model_df["bedtime_sin"] = np.sin(2 * np.pi * model_df["bedtime_hour"] / 24.0)
model_df["bedtime_cos"] = np.cos(2 * np.pi * model_df["bedtime_hour"] / 24.0)
model_df["hours_caffeine_before_bed"] = (model_df["bedtime_hour"] - model_df["caffeine_last_hour"]) % 24.0
model_df["blue_light_filter_on"] = model_df["blue_light_filter_on"].astype(int)

cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
post_sleep_cols = [
    "sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
    "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct", "next_day_fatigue_score"
]

all_feature_cols = [c for c in model_df.columns if c not in [TARGET, "bedtime_hour"]]
pre_sleep_feature_cols = [c for c in all_feature_cols if c not in post_sleep_cols]

scorers = {
    "macro_f1": make_scorer(f1_score, average="macro"),
    "weighted_kappa": make_scorer(cohen_kappa_score, weights="quadratic")
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for regime_name, feat_cols in [
    ("Full Feature Set (Physiological + Behavioral)", all_feature_cols),
    ("Pre-Sleep Risk Set Only (No Post-Sleep Leakage)", pre_sleep_feature_cols)
]:
    X = model_df[feat_cols]
    num_cols = [c for c in feat_cols if c not in cat_cols]

    # 1. Baseline: Class-Weighted Logistic Regression
    lr_prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])
    lr_pipe = Pipeline([
        ("prep", lr_prep),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])

    # 2. Recommended: HistGradientBoostingClassifier with native categorical handling
    hgb_prep = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols)
    ])
    cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
    hgb_pipe = Pipeline([
        ("prep", hgb_prep),
        ("clf", HistGradientBoostingClassifier(
            categorical_features=cat_indices,
            class_weight="balanced",
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=42
        ))
    ])

    print(f"\n=== {regime_name} ===")
    for name, pipe in [("LogisticRegression (Baseline)", lr_pipe), ("HistGradientBoosting (Recommended)", hgb_pipe)]:
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scorers, n_jobs=-1)
        print(
            f"{name:36s} | "
            f"Macro F1: {scores['test_macro_f1'].mean():.4f} ± {scores['test_macro_f1'].std():.4f} | "
            f"Weighted Kappa: {scores['test_weighted_kappa'].mean():.4f} ± {scores['test_weighted_kappa'].std():.4f}"
        )

```