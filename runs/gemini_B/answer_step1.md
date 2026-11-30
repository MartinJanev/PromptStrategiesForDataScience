### 1. Data Hygiene, Feature Engineering, and Analytical Decisions

Before visualizing and modeling the 8,500 rows and 23 columns in `df`, six structural decisions govern how the features and target are prepared:

* **Decision 1 — Dropping `user_id`:**
1. **Question answered:** Does `user_id` provide generalizable signal for predicting `sleep_debt_category`, or is it purely an arbitrary index?
2. **Why this decision fits the data:** `user_id` is an `int64` sequence from `1` to `8500` (`mean = 4250.5`, `std = 2453.88`) representing unique participant IDs. Dropping it prevents tree splits or linear weights from memorizing row order.
3. **Alternative considered and rejected:** Retaining `user_id` as a numeric predictor was rejected because arbitrary participant identifiers introduce spurious variance without physiological or behavioral meaning.


* **Decision 2 — Cyclical Encoding and Midnight-Shifting of `bedtime_hour`:**
1. **Question answered:** How should bedtimes spanning midnight (`23.94` vs. `0.06`) be represented so temporal proximity is preserved?
2. **Why this decision fits the data:** `bedtime_hour` (`float64`, `0.0` to `24.0`) wraps around 24:00, which distorts linear statistics (`mean = 13.88` sits in the early afternoon despite the median being `22.2`). For EDA, shifting hours around midnight (`((bedtime_hour + 12) % 24) - 12`, mapping 12:00 PM to `-12` and 12:00 AM to `0`) restores continuity; for modeling, transforming `bedtime_hour` into $\sin(2\pi \cdot \text{bedtime\_hour}/24)$ and $\cos(2\pi \cdot \text{bedtime\_hour}/24)$ preserves circular distance.
3. **Alternative considered and rejected:** Using raw `bedtime_hour` with standard scaling was rejected because `23.9` (11:54 PM) and `0.1` (12:06 AM) would appear 23.8 units apart rather than 12 minutes apart.


* **Decision 3 — Retaining Right-Skewed Physiological & Behavioral Extremes:**
1. **Question answered:** Should extreme upper values in skewed predictors (`caffeine_intake_mg` up to `500`, `screen_time_before_bed_min` up to `240`, `physical_activity_min` up to `180`, `sleep_onset_latency_min` up to `75.2`, `awakenings_count` up to `11`) be removed as outliers?
2. **Why this decision fits the data:** All 23 columns have 8,500 non-null observations within plausible real-world bounds (e.g., 500 mg caffeine equals ~4–5 cups of coffee; 240 minutes equals 4 hours of evening screen use). Retaining these observations preserves high-risk behavioral tails that directly drive `Moderate` and `Severe` sleep debt.
3. **Alternative considered and rejected:** Z-score outlier removal ($\vert{}z\vert{} > 3$) was rejected because right-skewed behavioral extremes are genuine signal rather than sensor corruption, and tree-based models partition skewed distributions naturally without outlier distortion.


* **Decision 4 — Ordinal Target Encoding & One-Hot Feature Encoding:**
1. **Question answered:** How should `sleep_debt_category` (`str`), `blue_light_filter_on` (`bool`), and the four nominal `str` predictors (`gender`, `chronotype`, `occupation`, `primary_app_category`) be encoded?
2. **Why this decision fits the data:** `sleep_debt_category` follows a strict severity progression (`No Debt` $\rightarrow$ `Mild` $\rightarrow$ `Moderate` $\rightarrow$ `Severe`), so mapping it to `{0, 1, 2, 3}` preserves ordinal rank. Casting `blue_light_filter_on` to `{0, 1}` and applying `OneHotEncoder` to `gender` (3 levels), `chronotype` (3), `occupation` (5), and `primary_app_category` (7) yields 18 clean binary indicators without imposing artificial order.
3. **Alternative considered and rejected:** Integer `OrdinalEncoder` on nominal predictors (`occupation`, `primary_app_category`) was rejected because categories like `Student` vs. `Retired` or `Messaging` vs. `Streaming` have no inherent numerical rank.


* **Decision 5 — Addressing Class Imbalance via Stratification and Sample Weights:**
1. **Question answered:** How should the dominance of the `Mild` class (`4,393 / 8,500 = 51.7%`) be handled during validation and training?
2. **Why this decision fits the data:** Because `Mild` accounts for over half of `sleep_debt_category`, unstratified splits risk under-representing minority extremes (`No Debt`, `Severe`). Using `StratifiedKFold` / stratified train-test splitting alongside inverse-frequency balanced sample weights (`compute_sample_weight('balanced', y_train)`) forces the classifier to penalize errors on `Severe` and `No Debt` proportionally.
3. **Alternative considered and rejected:** Synthetic Minority Over-sampling (SMOTE) was rejected because interpolating between mixed binary indicators (`blue_light_filter_on`), one-hot columns, and bounded sleep percentages (`rem_sleep_pct`, `deep_sleep_pct`) generates non-physical synthetic profiles.


* **Decision 6 — Leakage Audit on `next_day_fatigue_score`:**
1. **Question answered:** Should `next_day_fatigue_score` (`float64`, `1.07`–`8.85`) be treated as a standard predictor or flagged for temporal leakage?
2. **Why this decision fits the data:** If `sleep_debt_category` is predicted immediately upon waking to guide daily intervention, `next_day_fatigue_score` occurs *after* the day unfolds and would constitute target leakage. Conversely, in retrospective sleep-diary classification, it is observed. The modeling pipeline evaluates performance both **with** and **without** `next_day_fatigue_score` so deployment viability is transparent.
3. **Alternative considered and rejected:** Silently including `next_day_fatigue_score` without ablation was rejected because post-sleep subjective fatigue can mask whether pre-sleep habits and objective sleep metrics alone predict sleep debt.



---

### 2. Exploratory Data Analysis & Visualizations

#### Figure 1: Target Variable Distribution (`sleep_debt_category`)

1. **Which question it answers:** What is the class balance and ordinal structure across the four categories of `sleep_debt_category` (`No Debt`, `Mild`, `Moderate`, `Severe`)?
2. **Why this chart type fits this specific data:** `sleep_debt_category` is an ordered categorical target with 4 discrete levels across 8,500 rows. An ordered count bar chart with exact counts and percentage annotations clearly displays both the ordinal progression and the 51.7% concentration in `Mild`.
3. **Alternative considered and rejected:** A pie chart was rejected because human visual perception compares bar lengths far more accurately than wedge angles, especially when contrasting smaller tail categories (`Severe` vs. `No Debt`).

#### Figure 2: Core Sleep Architecture & Recovery Metrics vs. Target

1. **Which question it answers:** How do objective sleep duration (`total_sleep_hours`), efficiency (`sleep_efficiency_pct`), latency (`sleep_onset_latency_min`), and recovery (`next_day_fatigue_score`) shift across `sleep_debt_category`?
2. **Why this chart type fits this specific data:** These four `float64` features represent continuous physiological outcomes (`total_sleep_hours` mean `6.78`, `sleep_efficiency_pct` mean `81.99%`, `sleep_onset_latency_min` mean `31.40` min, `next_day_fatigue_score` mean `4.55`). Side-by-side boxplots ordered by `sleep_debt_category` reveal median shifts, interquartile spread, and high-latency/high-fatigue outliers simultaneously.
3. **Alternative considered and rejected:** Bar plots of group means with standard error bars were rejected because they hide distributional skewness and extreme tail behavior (`sleep_onset_latency_min` reaching `75.2` min).

#### Figure 3: Pre-Sleep Behavioral & Environmental Drivers vs. Target

1. **Which question it answers:** How strongly do modifiable pre-sleep habits (`caffeine_intake_mg`, `screen_time_before_bed_min`, `physical_activity_min`) and sleep disruption (`awakenings_count`) differ across `sleep_debt_category`?
2. **Why this chart type fits this specific data:** `caffeine_intake_mg` (`0`–`500`), `screen_time_before_bed_min` (`5`–`240`), `physical_activity_min` (`0`–`180`), and `awakenings_count` (`0`–`11`) are right-skewed `int64` predictors. Boxplots paired with median markers capture non-normal quartile shifts across the four ordered target classes without distortion from upper-tail spikes.
3. **Alternative considered and rejected:** Raw scatter plots of each numeric variable against `sleep_debt_category` were rejected because plotting 8,500 points onto 4 discrete categorical coordinates creates heavy overplotting that obscures where the bulk of each class lies.

#### Figure 4: Circular Bedtime Distribution Across Sleep Debt Categories

1. **Which question it answers:** Does going to bed later past midnight increase the likelihood of `Moderate` or `Severe` sleep debt?
2. **Why this chart type fits this specific data:** `bedtime_hour` (`float64`, `0.0`–`24.0`) wraps around midnight (`23.94` to `0.06`). Shifting the axis to hours relative to midnight (`-12` = 12:00 PM, `0` = 12:00 AM, `+6` = 6:00 AM) and plotting kernel density curves per `sleep_debt_category` shows smooth temporal shifts into early-morning bedtimes without splitting midnight across two edges.
3. **Alternative considered and rejected:** An unshifted histogram on `[0, 24]` was rejected because late-evening bedtimes (`22:00–23:59`) and post-midnight bedtimes (`00:00–02:00`) appear at opposite ends of the axis, creating an artificial gap.

#### Figure 5: Categorical & Boolean Features vs. Target Composition

1. **Which question it answers:** Which user demographics and evening screen habits (`chronotype`, `occupation`, `primary_app_category`, `blue_light_filter_on`) carry the highest conditional risk of `Moderate` and `Severe` sleep debt?
2. **Why this chart type fits this specific data:** `chronotype` (3 levels), `occupation` (5 levels), `primary_app_category` (7 levels), and `blue_light_filter_on` (`True`/`False`) have unequal subgroup sizes (e.g., `Short-Form Video` has `2,468` users vs. smaller app categories; `False` has `5,563` vs. `2,937` `True`). A 2x2 grid of 100% stacked horizontal bar charts normalizes each subgroup to 100%, enabling direct comparison of `sleep_debt_category` proportions.
3. **Alternative considered and rejected:** Grouped count bar charts were rejected because dominant subgroups (`Professional` n=2,980, `Intermediate` n=3,466) visually dwarf smaller subgroups (`Retired`, `Non-Binary`), confounding subgroup size with sleep-debt risk.

#### Figure 6: Multivariate Feature Correlations & Sleep Duration–Efficiency Tradeoff

1. **Which question it answers:** Which numeric features exhibit strong linear correlations or collinearity, and how do `total_sleep_hours` and `sleep_efficiency_pct` jointly separate `sleep_debt_category`?
2. **Why this chart type fits this specific data:** With 16 numeric columns (`age` through `next_day_fatigue_score`), a lower-triangle Pearson correlation heatmap cleanly exposes driver-to-sleep pathways (e.g., caffeine/screen time $\rightarrow$ latency/awakenings $\rightarrow$ sleep efficiency/duration/fatigue), while an adjacent joint scatter plot of `total_sleep_hours` vs. `sleep_efficiency_pct` colored by `sleep_debt_category` reveals bivariate decision boundaries across all 8,500 records.
3. **Alternative considered and rejected:** A full $16 \times 16$ Seaborn `pairplot` was rejected because 256 subplots render legibility impossible and incur unnecessary rendering overhead on 8,500 rows.

---

### 3. Machine Learning Model & Evaluation Metric Recommendation

#### Model Recommendation: `HistGradientBoostingClassifier` (with `LogisticRegression` Baseline)

1. **Which question it answers:** Which supervised classification algorithm best predicts `sleep_debt_category` from mixed behavioral, environmental, demographic, and sleep-architecture features?
2. **Why this decision fits the data:** The dataset (`8,500` rows, `22` predictive features after dropping `user_id`) combines skewed continuous inputs (`caffeine_intake_mg`, `screen_time_before_bed_min`), cyclical time (`bedtime_sin`, `bedtime_cos`), bounded sleep percentages (`rem_sleep_pct`, `deep_sleep_pct`, `sleep_efficiency_pct`), and nominal categories (`occupation`, `primary_app_category`). Histogram-based gradient boosted trees (`HistGradientBoostingClassifier`) capture nonlinear threshold interactions (such as late `caffeine_last_hour` combined with high `caffeine_intake_mg`, or low `total_sleep_hours` paired with high `awakenings_count`), require no feature scaling, natively support balanced sample weights, and train in sub-second time on 8,500 rows. A standardized `LogisticRegression` model serves as a linear benchmark to quantify the gain from nonlinear interactions.
3. **Alternative considered and rejected:** A standalone `LogisticRegression` classifier was rejected as the primary model because sleep debt emerges from nonlinear thresholds and interaction effects across behavioral and physiological features rather than purely additive linear combinations; `KNeighborsClassifier` was also rejected due to sensitivity to irrelevant/one-hot dimensions and arbitrary distance scaling across mixed units (`mg`, `minutes`, `°F`, `dB`, `%`).

#### Evaluation Metric Recommendation: **Macro F1-Score** (Primary) & **Quadratic Weighted Kappa (QWK)** (Secondary)

1. **Which question it answers:** How should model predictions be scored given both the 51.7% majority concentration in `Mild` and the ordered severity of `No Debt < Mild < Moderate < Severe`?
2. **Why this decision fits the data:**
* **Macro F1-Score** computes the unweighted mean of F1 across all four `sleep_debt_category` classes, giving equal importance to clinically critical minority classes (`Severe` and `No Debt`) alongside the dominant `Mild` class (`51.7%`).
* **Quadratic Weighted Kappa (`cohen_kappa_score(..., weights='quadratic')`)** accounts for ordinal distance—penalizing a severe misclassification (`Severe` predicted as `No Debt`, distance $= 3$, penalty $= 9$) far more heavily than an adjacent boundary error (`Moderate` predicted as `Severe`, distance $= 1$, penalty $= 1$).


3. **Alternative considered and rejected:** Overall **Accuracy** was rejected because predicting `Mild` for every participant achieves `51.68%` accuracy while achieving `0.00` recall on `Severe`, `Moderate`, and `No Debt`.

---

### 4. Complete Python Implementation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score

# Global visual styling
sns.set_theme(style="whitegrid", context="notebook")
TARGET_ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
PALETTE = sns.color_palette("viridis", n_colors=4)

# Prepare EDA copy with ordered target and midnight-centered bedtime
eda_df = df.copy()
eda_df["sleep_debt_category"] = pd.Categorical(
    eda_df["sleep_debt_category"], categories=TARGET_ORDER, ordered=True
)
eda_df["bedtime_shifted"] = ((eda_df["bedtime_hour"] + 12.0) % 24.0) - 12.0

# Figure 1
fig, ax = plt.subplots(figsize=(8, 4.8))
counts = eda_df["sleep_debt_category"].value_counts().reindex(TARGET_ORDER)
pcts = counts / len(eda_df) * 100

bars = ax.bar(counts.index, counts.values, color=PALETTE, edgecolor="black", alpha=0.9)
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

ax.set_title("Figure 1: Distribution of Sleep Debt Category (n = 8,500)", fontsize=13, fontweight="bold")
ax.set_xlabel("Sleep Debt Category (Ordered Severity)")
ax.set_ylabel("Participant Count")
ax.set_ylim(0, counts.max() * 1.18)
sns.despine()
plt.tight_layout()
plt.show()

# Figure 2
sleep_metrics = [
    ("total_sleep_hours", "Total Sleep Hours"),
    ("sleep_efficiency_pct", "Sleep Efficiency (%)"),
    ("sleep_onset_latency_min", "Sleep Onset Latency (min)"),
    ("next_day_fatigue_score", "Next-Day Fatigue Score (1–10)"),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
for ax, (col, label) in zip(axes.flat, sleep_metrics):
    sns.boxplot(
        data=eda_df,
        x="sleep_debt_category",
        y=col,
        order=TARGET_ORDER,
        palette=PALETTE,
        width=0.55,
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.4},
        ax=ax,
    )
    ax.set_title(f"{label} by Sleep Debt Category", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(label)

fig.suptitle("Figure 2: Core Sleep Architecture & Next-Day Fatigue vs. Sleep Debt", fontsize=14, fontweight="bold", y=1.01)
sns.despine()
plt.tight_layout()
plt.show()

# Figure 3
behavior_metrics = [
    ("caffeine_intake_mg", "Daily Caffeine Intake (mg)"),
    ("screen_time_before_bed_min", "Pre-Bed Screen Time (min)"),
    ("physical_activity_min", "Daily Physical Activity (min)"),
    ("awakenings_count", "Mid-Sleep Awakenings Count"),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
for ax, (col, label) in zip(axes.flat, behavior_metrics):
    sns.boxplot(
        data=eda_df,
        x="sleep_debt_category",
        y=col,
        order=TARGET_ORDER,
        palette=PALETTE,
        width=0.55,
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.4},
        ax=ax,
    )
    ax.set_title(f"{label} by Sleep Debt Category", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(label)

fig.suptitle("Figure 3: Pre-Sleep Behaviors & Sleep Fragmentation vs. Sleep Debt", fontsize=14, fontweight="bold", y=1.01)
sns.despine()
plt.tight_layout()
plt.show()

# Figure 4
fig, ax = plt.subplots(figsize=(10, 5))
for idx, cat in enumerate(TARGET_ORDER):
    subset = eda_df.loc[eda_df["sleep_debt_category"] == cat, "bedtime_shifted"]
    sns.kdeplot(
        subset,
        label=f"{cat} (median: {subset.median():.2f}h rel. midnight)",
        color=PALETTE[idx],
        linewidth=2.3,
        fill=True,
        alpha=0.18,
        ax=ax,
    )

ax.axvline(0, color="crimson", linestyle="--", linewidth=1.3, label="Midnight (00:00)")
tick_positions = [-4, -2, 0, 2, 4, 6]
tick_labels = ["20:00", "22:00", "00:00", "02:00", "04:00", "06:00"]
ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels)
ax.set_xlim(-6, 7)
ax.set_title("Figure 4: Midnight-Centered Bedtime Density by Sleep Debt Category", fontsize=13, fontweight="bold")
ax.set_xlabel("Bedtime (24h Clock Centered on Midnight)")
ax.set_ylabel("Density")
ax.legend(frameon=True)
sns.despine()
plt.tight_layout()
plt.show()

# Figure 5
cat_cols = [
    ("chronotype", "Chronotype"),
    ("occupation", "Occupation"),
    ("primary_app_category", "Primary Pre-Bed App Category"),
    ("blue_light_filter_on", "Blue-Light Filter Active"),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, (col, title) in zip(axes.flat, cat_cols):
    ct = pd.crosstab(eda_df[col], eda_df["sleep_debt_category"], normalize="index") * 100
    ct = ct.reindex(columns=TARGET_ORDER)
    ct.plot(
        kind="barh",
        stacked=True,
        color=PALETTE,
        edgecolor="white",
        width=0.72,
        ax=ax,
        legend=False,
    )
    ax.set_title(f"{title} vs. Sleep Debt (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Percentage of Category (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, title="Sleep Debt Category", loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
fig.suptitle("Figure 5: Conditional Sleep Debt Proportions Across Categorical & Boolean Features", fontsize=14, fontweight="bold", y=1.07)
sns.despine()
plt.tight_layout()
plt.show()

# Figure 6
numeric_cols = [
    "age", "bedtime_shifted", "screen_time_before_bed_min", "screen_brightness_pct",
    "caffeine_intake_mg", "caffeine_last_hour", "physical_activity_min",
    "room_temperature_f", "ambient_noise_db", "sleep_onset_latency_min",
    "total_sleep_hours", "rem_sleep_pct", "deep_sleep_pct",
    "awakenings_count", "sleep_efficiency_pct", "next_day_fatigue_score",
]

corr = eda_df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [1.25, 1]})

sns.heatmap(
    corr,
    mask=mask,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7.5},
    cbar_kws={"shrink": 0.8},
    ax=axes[0],
)
axes[0].set_title("A. Lower-Triangle Numeric Correlation Matrix", fontsize=11.5, fontweight="bold")

for idx, cat in enumerate(TARGET_ORDER):
    sub = eda_df[eda_df["sleep_debt_category"] == cat]
    axes[1].scatter(
        sub["total_sleep_hours"],
        sub["sleep_efficiency_pct"],
        label=cat,
        color=PALETTE[idx],
        alpha=0.35,
        s=14,
        edgecolors="none",
    )
axes[1].set_title("B. Total Sleep Hours vs. Sleep Efficiency by Target", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Total Sleep Hours")
axes[1].set_ylabel("Sleep Efficiency (%)")
axes[1].legend(title="Sleep Debt Category", markerscale=2.0, frameon=True)

fig.suptitle("Figure 6: Multivariate Numeric Correlations & Primary Sleep Tradeoff", fontsize=14, fontweight="bold", y=1.02)
sns.despine(ax=axes[1])
plt.tight_layout()
plt.show()

# --- Preprocessing & Model Validation Pipeline ---
model_df = df.drop(columns=["user_id"]).copy()
model_df["bedtime_sin"] = np.sin(2 * np.pi * model_df["bedtime_hour"] / 24.0)
model_df["bedtime_cos"] = np.cos(2 * np.pi * model_df["bedtime_hour"] / 24.0)
model_df["blue_light_filter_on"] = model_df["blue_light_filter_on"].astype(int)
model_df = model_df.drop(columns=["bedtime_hour"])

target_map = {label: idx for idx, label in enumerate(TARGET_ORDER)}
y = model_df["sleep_debt_category"].map(target_map).values
X_full = model_df.drop(columns=["sleep_debt_category"])
X_no_fatigue = X_full.drop(columns=["next_day_fatigue_score"])

categorical_features = ["gender", "chronotype", "occupation", "primary_app_category"]

def build_preprocessor(X_frame):
    num_cols = [c for c in X_frame.columns if c not in categorical_features]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

scorers = {
    "macro_f1": make_scorer(f1_score, average="macro"),
    "qwk": make_scorer(cohen_kappa_score, weights="quadratic"),
    "accuracy": "accuracy",
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
sample_weights = compute_sample_weight(class_weight="balanced", y=y)

results = []
for feature_set_name, X_curr in [
    ("Full Features (incl. next_day_fatigue_score)", X_full),
    ("Pre-Wake Features (excl. next_day_fatigue_score)", X_no_fatigue),
]:
    for model_name, estimator in [
        ("LogisticRegression (Balanced Baseline)", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ("HistGradientBoosting (Balanced Recommended)", HistGradientBoostingClassifier(random_state=42)),
    ]:
        pipe = Pipeline([
            ("prep", build_preprocessor(X_curr)),
            ("clf", estimator),
        ])
        fit_params = {"clf__sample_weight": sample_weights} if "HistGradientBoosting" in model_name else {}
        scores = cross_validate(pipe, X_curr, y, cv=cv, scoring=scorers, params=fit_params)
        results.append({
            "Feature Set": feature_set_name,
            "Model": model_name,
            "Macro F1 (Mean ± SD)": f"{scores['test_macro_f1'].mean():.4f} ± {scores['test_macro_f1'].std():.4f}",
            "QWK (Mean ± SD)": f"{scores['test_qwk'].mean():.4f} ± {scores['test_qwk'].std():.4f}",
            "Accuracy (Mean)": f"{scores['test_accuracy'].mean():.4f}",
        })

summary_df = pd.DataFrame(results)
print(summary_df.to_string(index=False))

```