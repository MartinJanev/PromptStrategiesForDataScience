### 1. Conclusions from Each Figure & Model Output

* **Figure 1 (`sleep_debt_category` distribution):** The dataset is heavily concentrated in `Mild` (4,393; 51.7%), followed by `Moderate` (2,361; 27.8%) and `No Debt` (1,721; 20.2%), while `Severe` is an extreme minority class with only **25 rows (0.3%)**. In 5-fold cross-validation, each validation fold contains only 5 `Severe` instances, making per-fold precision/recall on `Severe` highly sensitive to single-sample boundary errors.


* **Figure 2 (Sleep architecture & fatigue vs. target):**
* `total_sleep_hours` is the primary driver separating the target tiers, stepping down sharply from `No Debt` (median ~7.6h, range ~6.5–9.7h) to `Mild` (~6.8h, ~5.5–8.0h), `Moderate` (~5.9h, ~4.1–7.0h), and `Severe` (~4.7h, ~3.9–5.5h). The ~1.0–1.5h overlap windows between adjacent tiers indicate that sleep debt thresholds are shifted by a covariate (specifically `age`, as confirmed in Figure 5).


* `next_day_fatigue_score` rises monotonically across severity tiers (medians ~3.7 $\rightarrow$ ~4.5 $\rightarrow$ ~5.2 $\rightarrow$ ~6.0).


* `sleep_onset_latency_min` increases modestly (medians ~28 $\rightarrow$ ~30.5 $\rightarrow$ ~33.5 $\rightarrow$ ~38.5 min), whereas `sleep_efficiency_pct` (medians ~83% $\rightarrow$ ~79%), `rem_sleep_pct` (~17.3% $\rightarrow$ ~16.3%), and `deep_sleep_pct` (~17.7% $\rightarrow$ ~17.4%) show almost complete distributional overlap across classes.




* **Figure 3 (Pre-sleep behaviors & environment vs. target):**
* `bedtime_shifted` shifts steadily later as sleep debt worsens (medians ~11.0h after noon [11:00 PM] for `No Debt` $\rightarrow$ ~11.6h [11:36 PM] for `Mild` $\rightarrow$ ~12.5h [12:30 AM] for `Moderate` $\rightarrow$ ~13.4h [1:24 AM] for `Severe`). Notably, all 8,500 bedtimes fall strictly between ~8.7h (8:42 PM) and ~15.6h (3:36 AM) after noon, meaning there are no daytime bedtimes.


* `caffeine_intake_mg` shows a gradual upward median shift (~46 $\rightarrow$ ~55 $\rightarrow$ ~65 $\rightarrow$ ~100 mg) and `screen_time_before_bed_min` ticks up slightly (~40 $\rightarrow$ ~45 $\rightarrow$ ~50 $\rightarrow$ ~48 min), but both exhibit wide overlap.


* `physical_activity_min` (medians ~19–22 min), `ambient_noise_db` (medians ~34–35 dB across the first three tiers), and `awakenings_count` (median identically 2 in every tier) show virtually no univariate separation across sleep debt categories.




* **Figure 4 (Categorical & boolean features vs. target):**
* **Plotting bug uncovered:** In the `Blue-Light Filter Active` subplot, only the `False` bar rendered and `True` disappeared. Because `blue_light_filter_on` is boolean, passing its boolean index into `ct.loc[...]` caused pandas to treat the index as a boolean row mask (keeping `False` and filtering out `True`).


* **True categorical patterns:** `chronotype` exhibits a strong gradient—`Night Owl` has 43% `Moderate` and 9% `No Debt`, whereas `Early Bird` has 13% `Moderate` and 33% `No Debt`. `primary_app_category` shows a mild gradient from `Gaming` and `Short-Form Video` (30% `Moderate`, 18–19% `No Debt`) to `E-Reading` (20% `Moderate`, 26% `No Debt`). `occupation` is nearly uniform across all five categories (26–31% `Moderate`, 18–22% `No Debt`).




* **Figure 5 (Pairwise Spearman correlations):**
* Pre-bedtime behavioral and environmental inputs (`age`, `screen_time_before_bed_min`, `screen_brightness_pct`, `blue_light_filter_on`, `caffeine_intake_mg`, `caffeine_last_hour`, `physical_activity_min`, `room_temperature_f`, `ambient_noise_db`) are mutually uncorrelated ($\vert{}r\vert{} \le 0.03$), showing no collinearity among behavioral predictors.


* Key mechanistic links appear between inputs and downstream sleep metrics: `age` vs. `total_sleep_hours` ($r = -0.53$), `caffeine_intake_mg` vs. `sleep_onset_latency_min` ($r = +0.36$), `physical_activity_min` vs. `deep_sleep_pct` ($r = +0.34$), `screen_time_before_bed_min` vs. `sleep_onset_latency_min` ($r = +0.32$), and `bedtime_sin` vs. `total_sleep_hours` ($r = -0.32$). Downstream sleep metrics correlate strongly with one another (`total_sleep_hours` vs. `next_day_fatigue_score` $r = -0.68$; `awakenings_count` vs. `sleep_efficiency_pct` $r = -0.60$).




* **Figure 6 (Screen time $\times$ blue-light filter $\times$ sleep debt tier):**
* Within `No Debt` (~7.75h), `Mild` (~6.85h), and `Moderate` (~5.95h), mean `total_sleep_hours` is flat across all six pre-bed screen time sextiles, and the `Blue-Light Filter On` (`True` vs. `False`) trajectories lie directly on top of each other—demonstrating no meaningful interaction effect on total sleep duration. In the `Severe` facet ($n = 25$), slicing into 12 bins leaves empty cells and wide 95% confidence bars.




* **Cross-Validation Output:**
* **Full Feature Set (`QWK = 0.9948`, `Macro F1 = 0.8552 +/- 0.0446`):** Near-perfect QWK confirms that `sleep_debt_category` is largely determined by `total_sleep_hours` combined with `age` (age-specific sleep duration requirements). However, `Macro F1` is pulled down with high fold variance (`+/- 0.0446`) because `Severe` has only 20 training examples per fold while our model set `min_samples_leaf=25`, preventing any single leaf from isolating pure `Severe` cases.


* **Pre-Bedtime Feature Set (`QWK = 0.3007`, `Macro F1 = 0.3373`):** Removing post-sleep metrics drops performance sharply because pre-bedtime behaviors explain only a modest share of variance in `total_sleep_hours` (strongest correlations are `age` at $-0.53$ and `bedtime_sin` at $-0.32$).





---

### 2. Changes to Earlier Decisions (What & Why)

1. **Fix Figure 4 Boolean Indexing Bug:** Convert categorical/boolean column values to strings (`df_clean[col].astype(str)`) before calling `pd.crosstab` so `ct.loc[...]` sorts by index labels rather than boolean-masking out `blue_light_filter_on == True`.


2. **Replace Figure 6 with Age-Adjusted Sleep Duration (`total_sleep_hours` vs. `age` by `sleep_debt_category`):** Figure 6 revealed flat lines and sparse `Severe` bins because `total_sleep_hours` was already conditioned on its own target tier. Plotting `total_sleep_hours` against `age` colored by `sleep_debt_category` (alongside `bedtime_shifted` vs. `chronotype`) directly visualizes the age-dependent sleep requirement boundaries discovered in Figures 2 and 5 ($r = -0.53$).


3. **Add `bedtime_shifted` (`(bedtime_hour - 12) % 24`) to the Feature Pipeline:** Figure 3 proved that 100% of bedtimes occur between 8:42 PM and 3:36 AM. Adding the continuous unwrapped `bedtime_shifted` feature alongside `bedtime_sin`/`bedtime_cos` lets tree splits partition bedtime with a single threshold rather than requiring paired sine/cosine splits.


4. **Lower `min_samples_leaf` from `25` to `5` in `HistGradientBoostingClassifier`:** Figure 1 showed `Severe` has only 25 total rows (20 per training fold). Setting `min_samples_leaf=25` forced every terminal leaf to mix `Severe` examples with `Moderate` examples, depressing `Severe` F1 and dragging down `Macro F1` (`0.8552 +/- 0.0446`). Lowering `min_samples_leaf=5` allows trees to isolate the `Severe` boundary cleanly.


5. **Retain `HistGradientBoostingClassifier`, `StratifiedKFold`, `Macro F1`, and `QWK` (with Per-Class Report):** The tree-based model and dual metrics remain well-suited—in fact, the gap between `QWK` (`0.9948`) and `Macro F1` (`0.8552`) proved why pairing an ordinal agreement metric with an unweighted macro metric was essential for catching minority-class boundary underfitting.



---

### 3. Full Corrected Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score, classification_report

# Global plotting style
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

# Decision 1: Drop non-predictive ID and enforce ordinal target order
target_order = ["No Debt", "Mild", "Moderate", "Severe"]
df_clean = df.drop(columns=["user_id"]).copy()
df_clean["sleep_debt_category"] = pd.Categorical(
    df_clean["sleep_debt_category"], categories=target_order, ordered=True
)

# Decision 2: Unwrapped noon-centered bedtime (since all bedtimes fall between 8:42 PM and 3:36 AM) + cyclical terms
df_clean["bedtime_shifted"] = (df_clean["bedtime_hour"] - 12.0) % 24.0
df_clean["bedtime_sin"] = np.sin(2 * np.pi * df_clean["bedtime_hour"] / 24.0)
df_clean["bedtime_cos"] = np.cos(2 * np.pi * df_clean["bedtime_hour"] / 24.0)

palette_target = sns.color_palette("YlOrRd", n_colors=4)

# Figure 1
fig, ax = plt.subplots(figsize=(8, 4.5))
counts = df_clean["sleep_debt_category"].value_counts().reindex(target_order)
pcts = counts / len(df_clean) * 100

bars = ax.bar(counts.index, counts.values, color=palette_target, edgecolor="black", linewidth=0.8)
for bar, count, pct in zip(bars, counts.values, pcts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + len(df_clean) * 0.012,
        f"{count:,}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

ax.set_title("Figure 1: Distribution of Target Variable (sleep_debt_category)", fontsize=12, fontweight="bold", pad=12)
ax.set_xlabel("Sleep Debt Category (Ordered Severity)", fontsize=10)
ax.set_ylabel("Participant Count", fontsize=10)
ax.set_ylim(0, counts.max() * 1.18)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

# Figure 2
sleep_outcome_cols = [
    ("total_sleep_hours", "Total Sleep Hours"),
    ("sleep_efficiency_pct", "Sleep Efficiency (%)"),
    ("sleep_onset_latency_min", "Sleep Onset Latency (min)"),
    ("rem_sleep_pct", "REM Sleep (%)"),
    ("deep_sleep_pct", "Deep Sleep (%)"),
    ("next_day_fatigue_score", "Next-Day Fatigue Score (1-10)"),
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for ax, (col, label) in zip(axes.flat, sleep_outcome_cols):
    sns.boxplot(
        data=df_clean,
        x="sleep_debt_category",
        y=col,
        order=target_order,
        palette=palette_target,
        hue="sleep_debt_category",
        legend=False,
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35},
        ax=ax,
    )
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(label, fontsize=9)
    sns.despine(ax=ax)

fig.suptitle("Figure 2: Core Sleep Architecture & Next-Day Fatigue Across Sleep Debt Categories", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# Figure 3
behavior_env_cols = [
    ("bedtime_shifted", "Bedtime (Hours After 12:00 PM)"),
    ("screen_time_before_bed_min", "Screen Time Before Bed (min)"),
    ("caffeine_intake_mg", "Daily Caffeine Intake (mg)"),
    ("physical_activity_min", "Daily Physical Activity (min)"),
    ("ambient_noise_db", "Bedroom Ambient Noise (dB)"),
    ("awakenings_count", "Mid-Sleep Awakenings Count"),
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for ax, (col, label) in zip(axes.flat, behavior_env_cols):
    sns.boxplot(
        data=df_clean,
        x="sleep_debt_category",
        y=col,
        order=target_order,
        palette=palette_target,
        hue="sleep_debt_category",
        legend=False,
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35},
        ax=ax,
    )
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(label, fontsize=9)
    sns.despine(ax=ax)

fig.suptitle("Figure 3: Pre-Sleep Behaviors, Circadian Timing & Bedroom Environment by Sleep Debt", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# Figure 4 (Fixed: cast column to string so boolean index is not treated as a boolean row mask)
cat_cols = [
    ("chronotype", "Chronotype"),
    ("occupation", "Occupation"),
    ("primary_app_category", "Primary Pre-Bed App Category"),
    ("blue_light_filter_on", "Blue-Light Filter Active"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
for ax, (col, title) in zip(axes.flat, cat_cols):
    ct = pd.crosstab(df_clean[col].astype(str), df_clean["sleep_debt_category"], normalize="index") * 100
    ct = ct.reindex(columns=target_order)
    ct = ct.loc[(ct["Moderate"] + ct["Severe"]).sort_values(ascending=True).index]

    ct.plot(
        kind="barh",
        stacked=True,
        color=palette_target,
        edgecolor="white",
        linewidth=0.7,
        ax=ax,
        legend=False,
    )
    for container in ax.containers:
        labels = [f"{w:.0f}%" if w >= 7 else "" for w in container.datavalues]
        ax.bar_label(container, labels=labels, label_type="center", fontsize=8.5, color="black")

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Percentage of Group (%)", fontsize=9)
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    sns.despine(ax=ax)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, title="Sleep Debt Category", loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=True)
fig.suptitle("Figure 4: Conditional Sleep Debt Proportions Across Categorical & Boolean Features", fontsize=13, fontweight="bold", y=1.07)
plt.tight_layout()
plt.show()

# Figure 5
numeric_corr_cols = [
    "age",
    "bedtime_shifted",
    "bedtime_sin",
    "bedtime_cos",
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

corr_df = df_clean[numeric_corr_cols].copy()
corr_df["blue_light_filter_on"] = corr_df["blue_light_filter_on"].astype(int)
spearman_corr = corr_df.corr(method="spearman")
mask = np.triu(np.ones_like(spearman_corr, dtype=bool))

fig, ax = plt.subplots(figsize=(13.5, 11))
sns.heatmap(
    spearman_corr,
    mask=mask,
    cmap="coolwarm",
    vmin=-0.8,
    vmax=0.8,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7.2},
    linewidths=0.5,
    cbar_kws={"shrink": 0.8, "label": "Spearman Rank Correlation"},
    ax=ax,
)
ax.set_title("Figure 5: Pairwise Spearman Correlation Matrix of Numeric & Boolean Features", fontsize=13, fontweight="bold", pad=12)
plt.xticks(rotation=40, ha="right", fontsize=9)
plt.yticks(fontsize=9)
plt.tight_layout()
plt.show()

# Figure 6 (Updated: Age-dependent sleep duration boundaries & Chronotype x Bedtime separation)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

for tier, color in zip(target_order, palette_target):
    sub = df_clean[df_clean["sleep_debt_category"] == tier]
    axes[0].scatter(
        sub["age"],
        sub["total_sleep_hours"],
        label=tier,
        color=color,
        alpha=0.55 if tier != "Severe" else 0.95,
        s=18 if tier != "Severe" else 55,
        edgecolors="black" if tier == "Severe" else "none",
        linewidth=0.6,
    )

axes[0].set_title("Total Sleep Hours vs. Age by Sleep Debt Category", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Age (years)", fontsize=10)
axes[0].set_ylabel("Total Sleep Hours", fontsize=10)
axes[0].legend(title="Sleep Debt Category", frameon=True)
sns.despine(ax=axes[0])

sns.boxplot(
    data=df_clean,
    x="chronotype",
    y="bedtime_shifted",
    hue="sleep_debt_category",
    order=["Early Bird", "Intermediate", "Night Owl"],
    hue_order=target_order,
    palette=palette_target,
    flierprops={"marker": "o", "markersize": 2, "alpha": 0.3},
    ax=axes[1],
)
axes[1].set_title("Bedtime (Hours After 12:00 PM) by Chronotype & Sleep Debt", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Chronotype", fontsize=10)
axes[1].set_ylabel("Bedtime (Hours After 12:00 PM)", fontsize=10)
axes[1].legend(title="Sleep Debt Category", frameon=True)
sns.despine(ax=axes[1])

fig.suptitle("Figure 6: Age-Graded Sleep Debt Boundaries & Chronotype Bedtime Shifts", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Decisions 3-6: Updated Modeling & Evaluation Pipeline (with bedtime_shifted & min_samples_leaf=5)
y = df["sleep_debt_category"]
categorical_features = ["gender", "chronotype", "occupation", "primary_app_category"]
boolean_features = ["blue_light_filter_on"]

post_sleep_cols = [
    "sleep_onset_latency_min",
    "total_sleep_hours",
    "rem_sleep_pct",
    "deep_sleep_pct",
    "awakenings_count",
    "sleep_efficiency_pct",
    "next_day_fatigue_score",
]

all_raw_numeric = [
    c for c in df.columns
    if c not in ["user_id", "sleep_debt_category", "bedtime_hour"] + categorical_features + boolean_features
]
pre_bed_numeric = [c for c in all_raw_numeric if c not in post_sleep_cols]


def add_bedtime_features(X_df):
    out = X_df.copy()
    out["bedtime_shifted"] = (out["bedtime_hour"] - 12.0) % 24.0
    out["bedtime_sin"] = np.sin(2 * np.pi * out["bedtime_hour"] / 24.0)
    out["bedtime_cos"] = np.cos(2 * np.pi * out["bedtime_hour"] / 24.0)
    out["blue_light_filter_on"] = out["blue_light_filter_on"].astype(int)
    return out.drop(columns=["bedtime_hour"])


def build_pipeline(numeric_cols):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols + ["bedtime_shifted", "bedtime_sin", "bedtime_cos", "blue_light_filter_on"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("bedtime_eng", FunctionTransformer(add_bedtime_features)),
            ("prep", preprocessor),
            ("clf", model),
        ]
    )


def qwk_scorer(y_true, y_pred):
    mapping = {"No Debt": 0, "Mild": 1, "Moderate": 2, "Severe": 3}
    y_t = pd.Series(y_true).map(mapping).values
    y_p = pd.Series(y_pred).map(mapping).values
    return cohen_kappa_score(y_t, y_p, weights="quadratic")


scoring = {
    "macro_f1": make_scorer(f1_score, average="macro"),
    "qwk": make_scorer(qwk_scorer),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for label, num_cols in [
    ("Full Feature Set (Wearable + Behavioral)", all_raw_numeric),
    ("Pre-Bedtime Feature Set (Behavioral/Env Only)", pre_bed_numeric),
]:
    feature_subset = num_cols + ["bedtime_hour"] + boolean_features + categorical_features
    pipe = build_pipeline(num_cols)
    scores = cross_validate(pipe, df[feature_subset], y, cv=cv, scoring=scoring, n_jobs=-1)
    oof_preds = cross_val_predict(pipe, df[feature_subset], y, cv=cv, n_jobs=-1)
    print(f"{label}:")
    print(f"  5-Fold Macro F1 : {scores['test_macro_f1'].mean():.4f} +/- {scores['test_macro_f1'].std():.4f}")
    print(f"  5-Fold QWK      : {scores['test_qwk'].mean():.4f} +/- {scores['test_qwk'].std():.4f}")
    print(classification_report(y, oof_preds, labels=target_order, digits=4))

```