### Exploratory Data Analysis & Modeling Strategy

---

### 1. Data Hygiene & Feature Engineering Decisions

#### Decision 1: Dropping `user_id` and Retaining Right-Skewed Behavioral Outliers

1. **Question answered:** Which columns represent non-informative identifiers, and do extreme values in `caffeine_intake_mg` (max `500.0`), `screen_time_before_bed_min` (max `240.0`), `physical_activity_min` (max `180.0`), `sleep_onset_latency_min` (max `75.2`), and `awakenings_count` (max `11`) represent data corruption or valid high-risk observations?


2. **Why this decision fits this data:** Every column has `8,500` non-null entries, confirming zero missing values. `user_id` (`int64`, sequential `1` to `8500`) is a primary key with zero causal link to sleep physiology. Meanwhile, the upper tails of `caffeine_intake_mg` (`500 mg` $\approx$ 5 cups of coffee) and `screen_time_before_bed_min` (`240 min` = 4 hours) are biologically plausible extreme behaviors that likely drive the `Severe` class of `sleep_debt_category`. Dropping `user_id` prevents memorization, while retaining all `8,500` rows preserves critical signal in the minority `Severe` debt tail.


3. **Alternative considered and rejected:** **IQR-based row filtering or Winsorization (clipping at the 99th percentile).** Rejected because clipping `caffeine_intake_mg` or `sleep_onset_latency_min` would compress genuine clinical severity into moderate ranges, weakening separation between `Moderate` and `Severe` sleep debt.

#### Decision 2: Cyclical and Midnight-Shifted Encoding of `bedtime_hour` (While Keeping `caffeine_last_hour` Linear)

1. **Question answered:** How should 24-hour clock timestamps (`bedtime_hour` and `caffeine_last_hour`) be represented so nocturnal wrap-around does not distort distributions or split boundaries?
2. **Why this decision fits this data:** `bedtime_hour` (`float64`) spans `0.0` to `24.0` with a 25th percentile of `1.09` (1:05 AM) and a median of `22.2` (10:12 PM), producing a misleading arithmetic mean of `13.88` (1:53 PM) because `23.94` and `0.06` sit at opposite ends of `[0, 24]` despite being 7 minutes apart. Creating a midnight-shifted continuous feature `bedtime_shifted = (bedtime_hour - 12) % 24` (measuring hours elapsed since 12:00 PM noon, so 10:00 PM = `10.0` and 1:00 AM = `13.0`) alongside cyclical components (`bedtime_sin`, `bedtime_cos`) preserves both monotonic lateness for tree splits and circular continuity. Conversely, `caffeine_last_hour` (`float64`, `min = 6.0`, `max = 23.0`) never crosses midnight, so it remains unshifted.


3. **Alternative considered and rejected:** **Raw `bedtime_hour` without transformation.** Rejected because any threshold split (e.g., `bedtime_hour > 22.0`) wrongly groups early-morning sleepers (`0.06`–`2.00`) with early-evening sleepers (`20.0`–`21.9`), severing the true physiological progression of late bedtimes.

---

### 2. Target Variable Analysis (`sleep_debt_category`)

#### Figure 1: Class Distribution of `sleep_debt_category`

1. **Question answered:** What is the exact class balance across the four ordinal levels of `sleep_debt_category` (`No Debt`, `Mild`, `Moderate`, `Severe`), and how severe is the class imbalance?
2. **Why this chart type fits this data:** `sleep_debt_category` is a 4-level ordinal categorical target (`str`) across `8,500` rows where `Mild` alone accounts for `4,393` rows (`51.68%`). An ordered vertical bar chart with both raw counts and exact percentage annotations makes the dominance of `Mild` and the exact sample sizes of the minority tails (`No Debt`, `Moderate`, `Severe`) immediately legible in natural severity order.


3. **Alternative considered and rejected:** **Pie chart or unordered frequency table.** Rejected because human perception judges subtle differences between minority slices poorly via angles, and alphabetical ordering (`Mild`, `Moderate`, `No Debt`, `Severe`) breaks the clinical progression from zero to severe sleep debt.

---

### 3. Numeric Features vs. Target (`sleep_debt_category`)

#### Figure 2: Distributions of Key Sleep Architecture and Lifestyle Numeric Predictors across `sleep_debt_category`

1. **Question answered:** Which continuous/discrete numeric features separate `No Debt`, `Mild`, `Moderate`, and `Severe` sleep debt most strongly, and which variables are direct downstream manifestations of sleep debt versus upstream behavioral drivers?
2. **Why this chart type fits this data:** Comparing `float64` and `int64` predictors (`total_sleep_hours`, `next_day_fatigue_score`, `sleep_efficiency_pct`, `sleep_onset_latency_min`, `caffeine_intake_mg`, `screen_time_before_bed_min`, `awakenings_count`, and `bedtime_shifted`) across the 4 ordered target classes requires showing central tendency, interquartile spread, and tail skewness simultaneously. Multi-panel horizontal boxplots ordered from `No Debt` to `Severe` expose both median shifts (e.g., `total_sleep_hours` dropping and `next_day_fatigue_score` rising monotonically) and right-skewed behavioral thresholds (`caffeine_intake_mg`, `screen_time_before_bed_min`).
3. **Alternative considered and rejected:** **Grouped bar charts of feature means.** Rejected because means are heavily distorted by right-skewed predictors like `caffeine_intake_mg` (`mean = 79.65` vs. `median = 55.5`) and `physical_activity_min` (`mean = 29.76` vs. `median = 20.0`), hiding distributional overlap between adjacent debt categories.



---

### 4. Categorical Features vs. Target (`sleep_debt_category`)

#### Figure 3: Conditional `sleep_debt_category` Proportions across Categorical Predictors

1. **Question answered:** How does the composition of `sleep_debt_category` vary across `chronotype` (3 levels), `occupation` (5 levels), `primary_app_category` (7 levels), `blue_light_filter_on` (`bool`, 2 levels), and `gender` (3 levels)?
2. **Why this chart type fits this data:** All five predictors are low-cardinality categorical/boolean columns (`2` to `7` unique values) paired with a 4-class ordinal target (`sleep_debt_category`). 100% normalized stacked horizontal bar charts eliminate unequal group-size distortion (e.g., `Short-Form Video` at `2,468` rows vs. smaller app categories, or `blue_light_filter_on == False` at `5,563` rows vs. `True` at `2,937` rows) so risk shifts in `Moderate` and `Severe` debt are directly comparable across categories.


3. **Alternative considered and rejected:** **Dodged (side-by-side) raw count bar charts.** Rejected because large baseline groups (`Professional` = `2,980`, `Intermediate` chronotype = `3,466`, `Female` = `4,106`) visually overwhelm smaller groups (`Non-Binary`, `Retired`, niche app categories), masking conditional probability shifts.



---

### 5. Relationships & Multivariate Interactions Between Features

#### Figure 4: Clustered Correlation Matrix of Numeric and Binary Features

1. **Question answered:** Which numeric predictors exhibit strong collinearity, redundant measurement, or tightly coupled physiological pathways (e.g., between `sleep_onset_latency_min`, `awakenings_count`, `sleep_efficiency_pct`, `total_sleep_hours`, and `next_day_fatigue_score`)?
2. **Why this chart type fits this data:** With 16 numeric/boolean features (`age`, `bedtime_shifted`, `screen_time_before_bed_min`, `screen_brightness_pct`, `blue_light_filter_on`, `caffeine_intake_mg`, `caffeine_last_hour`, `physical_activity_min`, `room_temperature_f`, `ambient_noise_db`, `sleep_onset_latency_min`, `total_sleep_hours`, `rem_sleep_pct`, `deep_sleep_pct`, `awakenings_count`, `sleep_efficiency_pct`, `next_day_fatigue_score`), a diverging annotated correlation heatmap reveals block structure—specifically separating upstream environmental/behavioral inputs from downstream sleep-quality metrics (`sleep_efficiency_pct` mathematically depends on `sleep_onset_latency_min`, `awakenings_count`, and `total_sleep_hours`).
3. **Alternative considered and rejected:** **Full 17 $\times$ 17 pairwise scatter plot matrix (`sns.pairplot`).** Rejected because 289 subplots with `8,500` points each suffer from severe overplotting and unreadable axes.

#### Figure 5: Joint Behavioral Interaction of `caffeine_intake_mg`, `screen_time_before_bed_min`, and `blue_light_filter_on` on Elevated Sleep Debt (`Moderate` + `Severe` Rate)

1. **Question answered:** Do late-evening screen exposure (`screen_time_before_bed_min`) and daily stimulant load (`caffeine_intake_mg`) compound non-linearly to drive `Moderate`/`Severe` sleep debt, and does enabling `blue_light_filter_on` mitigate that risk?
2. **Why this chart type fits this data:** `caffeine_intake_mg` (`int64`) and `screen_time_before_bed_min` (`int64`) are two primary modifiable lifestyle drivers, while `blue_light_filter_on` (`bool`) is a binary intervention. Quantile-binning both continuous variables into quartiles and plotting side-by-side 2D heatmaps of the percentage of users experiencing `Moderate` or `Severe` sleep debt (split by `blue_light_filter_on = False` vs. `True`) exposes multiplicative interaction effects that univariate plots miss.


3. **Alternative considered and rejected:** **3D surface plot or raw scatter plot colored by target.** Rejected because 3D perspective distorts cell values and raw scatter plots of `8,500` overlapping points obscure local probability gradients.

---

### 6. Preprocessing, Model & Evaluation Metric Recommendations

#### Decision 3: Categorical Encoding Strategy

1. **Question answered:** How should `chronotype`, `blue_light_filter_on`, `gender`, `occupation`, and `primary_app_category` be numerically encoded for modeling?
2. **Why this decision fits this data:** `chronotype` has a natural circadian ordering (`Early Bird` $\rightarrow$ `0`, `Intermediate` $\rightarrow$ `1`, `Night Owl` $\rightarrow$ `2`), making ordinal mapping informative. `blue_light_filter_on` is already boolean (`0`/`1`). In contrast, `gender` (3 levels), `occupation` (5 levels), and `primary_app_category` (7 levels) are strictly nominal with low cardinality (`15` total levels), so `OneHotEncoder(handle_unknown='ignore')` avoids imposing false numeric distance while adding minimal dimensionality.
3. **Alternative considered and rejected:** **Target encoding or label-encoding all nominal columns.** Rejected because label-encoding nominal variables (`occupation`, `primary_app_category`) induces arbitrary integer orderings, while target encoding on only 15 total categories introduces unnecessary out-of-fold variance without saving meaningful dimensionality.

#### Decision 4: Handling Class Imbalance (`Mild` = 51.7%)

1. **Question answered:** How should the training pipeline prevent majority-class bias toward `Mild` without distorting the underlying feature-target joint distribution?
2. **Why this decision fits this data:** With `8,500` rows, even the smallest tail class (`Severe`) contains hundreds of observations, meaning the issue is class weighting (`Mild` = `51.68%`) rather than extreme data scarcity. Using `StratifiedKFold` cross-validation paired with inverse-frequency sample/class weights (`class_weight='balanced'` or `compute_sample_weight('balanced', y_train)`) forces the loss function to penalize misclassifying `No Debt` and `Severe` proportionally to their rarity while preserving exact empirical feature distributions.


3. **Alternative considered and rejected:** **SMOTE synthetic oversampling.** Rejected because interpolating synthetic neighbors across mixed one-hot-encoded categorical features (`primary_app_category`, `occupation`) and bounded integer counts (`awakenings_count`) creates unrealistic fractional records and risks overfitting noise in the boundary regions.

#### Decision 5: Model Recommendation — Gradient Boosted Decision Trees (`HistGradientBoostingClassifier`)

1. **Question answered:** Which supervised classification algorithm best predicts `sleep_debt_category` from these 22 features?
2. **Why this decision fits this data:** `HistGradientBoostingClassifier` (from `scikit-learn`) natively handles non-linear threshold interactions (such as `bedtime_shifted` $\times$ `chronotype` social jetlag and `caffeine_intake_mg` $\times$ `caffeine_last_hour`), is invariant to skewed feature scales (`caffeine_intake_mg`, `physical_activity_min`), runs rapidly on `8,500` tabular rows, and accepts `class_weight='balanced'` directly. Furthermore, inspecting feature importances both *with* and *without* downstream sleep-outcome columns (`total_sleep_hours`, `sleep_efficiency_pct`, `next_day_fatigue_score`) distinguishes diagnostic classification from behavioral risk screening.
3. **Alternative considered and rejected:** **Multinomial Logistic Regression and Single Decision Tree.** Rejected because Logistic Regression assumes linear log-odds boundaries and fails on non-monotonic circadian/temperature effects (e.g., optimal `room_temperature_f` around `65–68°F` vs. too cold or too warm), while a single Decision Tree suffers from high variance and staircase boundary artifacts.

#### Decision 6: Evaluation Metric Recommendation — Macro-Averaged F1-Score (`f1_macro`) & Quadratic Weighted Kappa ($\kappa_w$)

1. **Question answered:** Which evaluation metrics accurately measure model performance across imbalanced, ordered clinical severity categories?
2. **Why this decision fits this data:** Because `Mild` represents `51.68%` of all rows, a trivial majority-class baseline achieves `51.7%` accuracy while missing 100% of `Severe` cases. **Macro-Averaged F1 (`f1_macro`)** weights all four classes equally (`25%` each), ensuring strong precision and recall on the minority `No Debt` and `Severe` tiers. Pairing `f1_macro` with **Quadratic Weighted Cohen's Kappa (`cohen_kappa_score(..., weights='quadratic')`)** directly penalizes ordinal severity errors quadratically—treating a `Severe` $\rightarrow$ `No Debt` misclassification (`distance = 3`, penalty `9x`) far more severely than a `Severe` $\rightarrow$ `Moderate` boundary error (`distance = 1`, penalty `1x`).


3. **Alternative considered and rejected:** **Overall Accuracy and Micro-Averaged F1.** Rejected because both metrics are dominated by the `51.68%` `Mild` majority class and treat adjacent-tier boundary errors identically to catastrophic three-tier clinical misses.



---

### Complete EDA & Baseline Validation Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score, classification_report

# Global plotting style
sns.set_theme(style="whitegrid", context="notebook", palette="viridis")
plt.rcParams["figure.dpi"] = 120

# 1. Data hygiene & feature engineering (non-destructive copy)
data = df.copy()
assert data.isna().sum().sum() == 0, "Unexpected missing values detected."
data = data.drop(columns=["user_id"])

# Cyclical & midnight-shifted bedtime features (noon = 0h, midnight = 12h, 2 AM = 14h)
data["bedtime_shifted"] = (data["bedtime_hour"] - 12.0) % 24.0
data["bedtime_sin"] = np.sin(2 * np.pi * data["bedtime_hour"] / 24.0)
data["bedtime_cos"] = np.cos(2 * np.pi * data["bedtime_hour"] / 24.0)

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
    "next_day_fatigue_score",
    "sleep_efficiency_pct",
    "sleep_onset_latency_min",
    "caffeine_intake_mg",
    "screen_time_before_bed_min",
    "awakenings_count",
    "bedtime_shifted",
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
    "Figure 2: Key Sleep Architecture & Behavioral Numeric Features vs. Sleep Debt Category",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.show()

# Figure 3
cat_cols = ["chronotype", "occupation", "primary_app_category", "blue_light_filter_on", "gender"]
cat_orders = {
    "chronotype": ["Early Bird", "Intermediate", "Night Owl"],
    "occupation": data["occupation"].value_counts().index.tolist(),
    "primary_app_category": data["primary_app_category"].value_counts().index.tolist(),
    "blue_light_filter_on": [False, True],
    "gender": data["gender"].value_counts().index.tolist(),
}

fig, axes = plt.subplots(3, 2, figsize=(15, 12))
axes = axes.flatten()

for idx, col in enumerate(cat_cols):
    ct = pd.crosstab(data[col], data["sleep_debt_category"], normalize="index") * 100
    ct = ct.reindex(index=cat_orders[col], columns=debt_order)
    ct.plot(
        kind="barh",
        stacked=True,
        color=palette_debt,
        edgecolor="white",
        linewidth=0.7,
        ax=axes[idx],
        legend=(idx == 0),
    )
    axes[idx].set_title(f"{col} vs. Sleep Debt (%)", fontsize=11, fontweight="bold")
    axes[idx].set_xlabel("Percentage of Group (%)")
    axes[idx].set_ylabel("")
    axes[idx].set_xlim(0, 100)
    axes[idx].invert_yaxis()
    if idx == 0:
        axes[idx].legend(title="Sleep Debt", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

axes[-1].axis("off")
fig.suptitle(
    "Figure 3: Conditional Sleep Debt Composition Across Categorical & Boolean Features",
    fontsize=14,
    fontweight="bold",
    y=1.01,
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
data["elevated_debt"] = data["sleep_debt_category"].isin(["Moderate", "Severe"]).astype(float) * 100

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
for idx, filter_state in enumerate([False, True]):
    subset = data[data["blue_light_filter_on"] == filter_state]
    pivot = subset.pivot_table(
        index="caffeine_q",
        columns="screen_q",
        values="elevated_debt",
        aggfunc="mean",
        observed=False,
    )
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=max(60, data["elevated_debt"].mean() * 2.2),
        cbar=(idx == 1),
        cbar_kws={"label": "Moderate + Severe Sleep Debt (%)"},
        ax=axes[idx],
    )
    axes[idx].set_title(f"Blue-Light Filter ON = {filter_state}", fontsize=11.5, fontweight="bold")
    axes[idx].set_xlabel("Screen Time Before Bed Quartile (min)", fontsize=10.5)
    axes[idx].set_ylabel("Daily Caffeine Intake Quartile (mg)" if idx == 0 else "", fontsize=10.5)
    axes[idx].invert_yaxis()
    axes[idx].tick_params(axis="x", rotation=20)

fig.suptitle(
    "Figure 5: Joint Effect of Caffeine, Pre-Bed Screen Time & Blue-Light Filter on Elevated Sleep Debt (%)",
    fontsize=13,
    fontweight="bold",
    y=1.03,
)
plt.tight_layout()
plt.show()

# 7. Baseline Cross-Validation Comparison (Recommended Model vs. Linear Baseline)
feature_cols = [
    "age",
    "gender",
    "chronotype",
    "occupation",
    "bedtime_shifted",
    "bedtime_sin",
    "bedtime_cos",
    "screen_time_before_bed_min",
    "primary_app_category",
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

X = data[feature_cols].copy()
X["blue_light_filter_on"] = X["blue_light_filter_on"].astype(int)
y = data["sleep_debt_category"].cat.codes  # 0: No Debt, 1: Mild, 2: Moderate, 3: Severe

num_features = [c for c in feature_cols if c not in ["gender", "chronotype", "occupation", "primary_app_category", "blue_light_filter_on"]]
ordinal_features = ["chronotype"]
nominal_features = ["gender", "occupation", "primary_app_category"]

preprocessor_gbdt = ColumnTransformer(
    transformers=[
        ("num", "passthrough", num_features + ["blue_light_filter_on"]),
        ("ord", OrdinalEncoder(categories=[["Early Bird", "Intermediate", "Night Owl"]]), ordinal_features),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal_features),
    ]
)

preprocessor_lr = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features + ["blue_light_filter_on"]),
        ("ord", OrdinalEncoder(categories=[["Early Bird", "Intermediate", "Night Owl"]]), ordinal_features),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal_features),
    ]
)

models = {
    "HistGradientBoosting (Recommended)": Pipeline([
        ("prep", preprocessor_gbdt),
        ("clf", HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            class_weight="balanced",
            random_state=42,
        )),
    ]),
    "LogisticRegression (Baseline)": Pipeline([
        ("prep", preprocessor_lr),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
}

scorers = {
    "f1_macro": make_scorer(f1_score, average="macro"),
    "qwk": make_scorer(cohen_kappa_score, weights="quadratic"),
    "accuracy": "accuracy",
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, pipe in models.items():
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scorers, n_jobs=-1)
    print(
        f"{name:36s} | Macro F1: {scores['test_f1_macro'].mean():.4f} ± {scores['test_f1_macro'].std():.4f} "
        f"| QWK: {scores['test_qwk'].mean():.4f} | Acc: {scores['test_accuracy'].mean():.4f}"
    )

```