### Data Preparation & Preprocessing Decisions

#### Decision 1: Dropping `user_id` and Enforcing Ordinal Target Ordering (`sleep_debt_category`)

* **Question answered:** Which columns are non-informative identifiers, and how should the target variable `sleep_debt_category` be ordered for analysis and modeling?
* **Why this decision fits this data:** `user_id` (`int64`, ranging sequentially from `1` to `8500` with `8500` unique values) is a surrogate primary key with zero causal or statistical relationship to sleep physiology. Meanwhile, `sleep_debt_category` (`str`, 4 unique levels) represents an ordered severity spectrum: `No Debt` $\rightarrow$ `Mild` $\rightarrow$ `Moderate` $\rightarrow$ `Severe`. Casting `sleep_debt_category` to an ordered `pandas.CategoricalDtype` preserves natural progression across plots and tables.


* **Alternative considered and rejected:** Retaining `user_id` as a numeric feature or leaving `sleep_debt_category` sorted alphabetically (`Mild`, `Moderate`, `No Debt`, `Severe`). Retaining `user_id` allows tree-based models to memorize row indices if IDs correlate with data collection order, while alphabetical sorting scrambles monotonic visual trends across severity tiers.

---

### Target Variable Analysis

#### Figure 1: Class Distribution of `sleep_debt_category`

* **Question answered:** What is the baseline class balance across the four severity tiers of `sleep_debt_category`, and is class imbalance severe enough to bias standard classifiers?
* **Why this chart type fits this data:** `sleep_debt_category` is a discrete ordinal variable with 4 categories across 8,500 rows, where `Mild` alone accounts for 4,393 observations (~51.7%). A vertical bar chart annotated with both exact counts and percentages displays class proportions accurately along a common zero baseline.


* **Alternative considered and rejected:** A pie or donut chart. Human perception judges angles and arc areas less accurately than bar lengths, particularly when comparing smaller minority tiers (`No Debt`, `Moderate`, `Severe`) against the dominant `Mild` class.

---

### Numeric Features vs. Target (`sleep_debt_category`)

#### Decision 2: Cyclical Transformation of `bedtime_hour` and Handling Right-Skewed Features

* **Question answered:** How should circular clock measurements (`bedtime_hour`) and heavily right-skewed behavioral counts (`caffeine_intake_mg`, `screen_time_before_bed_min`, `physical_activity_min`, `awakenings_count`) be transformed prior to visualization and modeling?
* **Why this decision fits this data:** `bedtime_hour` (`float64`, `0.0` to `24.0`, median `22.20`, Q1 `1.09`) wraps around midnight. Treating `23.9` (11:54 PM) and `0.1` (12:06 AM) as `23.8` hours apart distorts linear distances and means (producing a misleading raw mean of `13.88`). Encoding `bedtime_hour` into $\sin(2\pi \cdot \text{bedtime\_hour}/24)$ and $\cos(2\pi \cdot \text{bedtime\_hour}/24)$ for modeling—and creating a noon-centered `bedtime_shifted` (`(bedtime_hour - 12) % 24`, measuring hours elapsed since 12:00 PM) for intuitive plotting—preserves midnight continuity. Additionally, `caffeine_intake_mg` (median `55.5`, max `500`), `screen_time_before_bed_min` (median `45`, max `240`), `physical_activity_min` (median `20`, max `180`), and `awakenings_count` (median `2`, max `11`) exhibit strong right skew without impossible sensor errors, so median/IQR-based summaries and tree splits are preferred over dropping legitimate high-exposure cases.


* **Alternative considered and rejected:** Winsorizing or removing rows above the 99th percentile on `caffeine_intake_mg` and `screen_time_before_bed_min`. Extreme values (e.g., 500 mg caffeine or 240 minutes of screen time) represent clinically plausible high-risk habits that directly drive `Severe` sleep debt; trimming them would erase signal in the minority tail.

#### Figure 2: Core Sleep Architecture & Fatigue Metrics Across `sleep_debt_category`

* **Question answered:** How strongly do primary sleep outcomes (`total_sleep_hours`, `sleep_efficiency_pct`, `sleep_onset_latency_min`, `rem_sleep_pct`, `deep_sleep_pct`, and `next_day_fatigue_score`) separate across `No Debt`, `Mild`, `Moderate`, and `Severe` sleep debt?
* **Why this chart type fits this data:** All six features are continuous `float64` measurements (`total_sleep_hours` ranges `3.91–9.69`, `sleep_efficiency_pct` `59.6–95.4`, `next_day_fatigue_score` `1.07–8.85`) grouped by a 4-level ordered target. Small-multiple boxplots display medians, interquartile ranges (IQRs), and tail outliers simultaneously across all four severity tiers without clutter.


* **Alternative considered and rejected:** Overlapping kernel density estimate (KDE) curves for each class. With four classes per feature across six variables, overlapping KDE curves obscure interquartile shifts and boundary tail behavior.

#### Figure 3: Behavioral, Circadian & Bedroom Environment Features Across `sleep_debt_category`

* **Question answered:** How do pre-sleep behaviors (`bedtime_shifted`, `screen_time_before_bed_min`, `caffeine_intake_mg`, `physical_activity_min`) and bedroom conditions (`ambient_noise_db`, `awakenings_count`) vary across `sleep_debt_category`?
* **Why this chart type fits this data:** Combining boxplots with inner quartile markers across these skewed `int64` and `float64` predictors (`screen_time_before_bed_min`, `caffeine_intake_mg`, `physical_activity_min`, `ambient_noise_db`, `awakenings_count`, and derived `bedtime_shifted`) highlights both median shifts and upper-tail expansion in higher sleep debt categories.
* **Alternative considered and rejected:** Bar charts of group means with standard error bars. Because `caffeine_intake_mg` (`std = 78.35 > mean = 79.65`) and `physical_activity_min` (`std = 30.00 > mean = 29.76`) are heavily right-skewed, group means overstate central tendency and hide zero-inflated lower quartiles.



---

### Categorical & Boolean Features vs. Target

#### Figure 4: Conditional `sleep_debt_category` Proportions Across Categorical & Boolean Features

* **Question answered:** Do demographic, circadian, behavioral, and device-setting categories (`chronotype`, `occupation`, `primary_app_category`, and `blue_light_filter_on`) exhibit meaningful differences in `sleep_debt_category` risk?
* **Why this chart type fits this data:** `chronotype` (3 levels), `occupation` (5 levels), `primary_app_category` (7 levels), and `blue_light_filter_on` (`bool`, 2 levels) have unequal group sizes (e.g., `Short-Form Video` has 2,468 rows and `blue_light_filter_on == False` has 5,563 rows). 100% normalized stacked horizontal bar charts eliminate group-size distortion, making shifts in `Moderate` and `Severe` prevalence directly comparable across categories.


* **Alternative considered and rejected:** Grouped (side-by-side) raw count bar charts. With 7 categories in `primary_app_category` crossed against 4 target classes (28 bars), raw counts conflate category sample size with conditional target probability.

---

### Relationships Between Features

#### Figure 5: Pairwise Correlation Matrix of Numeric & Boolean Features

* **Question answered:** Which features exhibit strong collinearity, physiological trade-offs, or potential target-definition leakage?
* **Why this chart type fits this data:** All 16 continuous/integer features (using `bedtime_sin` and `bedtime_cos` alongside raw numeric columns) plus binary `blue_light_filter_on` can be evaluated pairwise via Spearman rank correlation, which captures monotonic relationships even among skewed counts (`awakenings_count`, `caffeine_intake_mg`). A lower-triangle annotated heatmap eliminates redundant upper-triangle cells and highlights clusters (e.g., screen exposure $\rightarrow$ latency $\rightarrow$ total sleep $\rightarrow$ fatigue).
* **Alternative considered and rejected:** A full 16×16 scatter-plot matrix (`pairplot`). Plotting $16 \times 16 = 256$ subplots for 8,500 points is visually unreadable and computationally bloated.

#### Figure 6: Interaction of Pre-Bed Screen Time, Blue-Light Filter, and Total Sleep Hours by Sleep Debt Tier

* **Question answered:** How does `screen_time_before_bed_min` interact with `blue_light_filter_on` to affect `total_sleep_hours` across different `sleep_debt_category` tiers?
* **Why this chart type fits this data:** Plotting binned `screen_time_before_bed_min` intervals on the x-axis against mean `total_sleep_hours` (with 95% confidence bands) separated by `blue_light_filter_on` (`True` vs. `False`) and faceted by `sleep_debt_category` reveals non-linear interaction slopes across all 8,500 records cleanly.
* **Alternative considered and rejected:** A raw 2D scatter plot of all 8,500 points colored by `sleep_debt_category`. Overplotting 8,500 points masks conditional mean trends and binary moderator effects (`blue_light_filter_on`).

---

### Modeling & Evaluation Decisions

#### Decision 3: Feature Engineering & Encoding Strategy

* **Question answered:** How should numeric, cyclical, boolean, and nominal categorical columns be preprocessed in a leak-free `scikit-learn` pipeline?
* **Why this decision fits this data:**
* **Leakage/Feature-Scope Check:** `total_sleep_hours`, `sleep_efficiency_pct`, and `next_day_fatigue_score` are downstream sleep outcomes closely tied to sleep debt. If the business goal is **post-sleep classification** (grading a night's sleep debt from wearable/survey logs), all 21 non-ID features should be included. If the goal is **pre-sleep risk prediction** (intervening before bedtime), post-sleep metrics (`sleep_onset_latency_min`, `total_sleep_hours`, `rem_sleep_pct`, `deep_sleep_pct`, `awakenings_count`, `sleep_efficiency_pct`, `next_day_fatigue_score`) must be excluded to prevent target leakage. The modeling pipeline below explicitly demonstrates the full-feature benchmark alongside a pre-bedtime feature subset check.


* **Encoding:** Apply cyclical sine/cosine encoding to `bedtime_hour` (`float64`), cast `blue_light_filter_on` (`bool`) to `int`, apply `OneHotEncoder(handle_unknown="ignore")` to low-cardinality nominal columns (`gender`, `chronotype`, `occupation`, `primary_app_category`—only 18 total categories combined), and pass numeric columns unscaled into histogram-based gradient boosted trees.




* **Alternative considered and rejected:** `OrdinalEncoder` on `occupation` and `primary_app_category`. Neither occupation nor app category has an inherent numeric rank; assigning arbitrary integers introduces false ordinality.

#### Decision 4: Handling Class Imbalance

* **Question answered:** How should the model account for `Mild` dominating ~51.7% of the dataset while `Severe` and `No Debt` represent smaller proportions?


* **Why this decision fits this data:** Using `StratifiedKFold(n_splits=5)` preserves exact class proportions across every train/validation fold, while passing `class_weight="balanced"` (or inverse-frequency `sample_weight`) penalizes misclassification of minority tiers (`Severe` and `No Debt`) proportionally without duplicating rows.
* **Alternative considered and rejected:** Random oversampling or SMOTE. Synthetic interpolation across mixed binary (`blue_light_filter_on`), discrete integer (`awakenings_count`), and cyclical (`bedtime_hour`) features creates unrealistic feature combinations and inflates training time unnecessarily when 8,500 rows already provide sufficient minority examples for sample-weighted boosting.

#### Decision 5: Model Recommendation — `HistGradientBoostingClassifier`

* **Question answered:** Which `scikit-learn` classifier best predicts `sleep_debt_category` given mixed feature types, non-linear thresholds, and skewed distributions?
* **Why this decision fits this data:** `HistGradientBoostingClassifier` natively handles non-linear interactions (such as late `caffeine_last_hour` combined with high `caffeine_intake_mg`, or long `screen_time_before_bed_min` without `blue_light_filter_on`), is invariant to monotonic feature skewness, scales fast on 8,500 rows via histogram binning, and supports `class_weight="balanced"` directly.
* **Alternative considered and rejected:** Multinomial `LogisticRegression` as the primary model. Linear log-odds cannot capture threshold effects (e.g., bedroom temperatures outside the optimal ~65–68°F window or compounding caffeine-plus-screen-time interactions) without manual polynomial expansion.

#### Decision 6: Evaluation Metric Recommendation — Macro-Averaged F1-Score (Primary) & Quadratic Weighted Kappa (Secondary)

* **Question answered:** Which evaluation metric accurately measures classifier performance on an imbalanced, 4-class ordinal target?
* **Why this decision fits this data:** Because `Mild` comprises >51% of `sleep_debt_category`, **Macro-Averaged F1-Score** (`f1_score(..., average="macro")`) weights precision and recall equally across all four classes (`No Debt`, `Mild`, `Moderate`, `Severe`), preventing a model from achieving a high score simply by over-predicting `Mild`. Pairing Macro-F1 with **Quadratic Weighted Kappa** (`cohen_kappa_score(..., weights="quadratic")`) additionally penalizes large ordinal errors (e.g., confusing `Severe` with `No Debt`) far more heavily than adjacent boundary errors (`Mild` vs. `Moderate`).


* **Alternative considered and rejected:** Overall classification accuracy. A naive majority-class baseline predicting `Mild` for every participant would achieve ~51.7% accuracy while failing completely on `Severe` sleep debt cases.



---

### Complete Exploratory Data Analysis & Modeling Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score

# Global plotting style
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

# Decision 1: Drop non-predictive ID and enforce ordinal target order
target_order = ["No Debt", "Mild", "Moderate", "Severe"]
df_clean = df.drop(columns=["user_id"]).copy()
df_clean["sleep_debt_category"] = pd.Categorical(
    df_clean["sleep_debt_category"], categories=target_order, ordered=True
)

# Decision 2: Create noon-centered bedtime for plotting & cyclical features for modeling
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

# Figure 4
cat_cols = [
    ("chronotype", "Chronotype"),
    ("occupation", "Occupation"),
    ("primary_app_category", "Primary Pre-Bed App Category"),
    ("blue_light_filter_on", "Blue-Light Filter Active"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
for ax, (col, title) in zip(axes.flat, cat_cols):
    ct = pd.crosstab(df_clean[col], df_clean["sleep_debt_category"], normalize="index") * 100
    ct = ct.reindex(columns=target_order)
    # Sort rows by Severe + Moderate share for immediate visual ranking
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

fig, ax = plt.subplots(figsize=(13, 10.5))
sns.heatmap(
    spearman_corr,
    mask=mask,
    cmap="coolwarm",
    vmin=-0.8,
    vmax=0.8,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7.5},
    linewidths=0.5,
    cbar_kws={"shrink": 0.8, "label": "Spearman Rank Correlation"},
    ax=ax,
)
ax.set_title("Figure 5: Pairwise Spearman Correlation Matrix of Numeric & Boolean Features", fontsize=13, fontweight="bold", pad=12)
plt.xticks(rotation=40, ha="right", fontsize=9)
plt.yticks(fontsize=9)
plt.tight_layout()
plt.show()

# Figure 6
df_clean["screen_time_bin"] = pd.qcut(df_clean["screen_time_before_bed_min"], q=6, duplicates="drop")
df_clean["screen_time_bin_str"] = df_clean["screen_time_bin"].astype(str)
bin_order = [str(b) for b in df_clean["screen_time_bin"].cat.categories]

g = sns.catplot(
    data=df_clean,
    x="screen_time_bin_str",
    y="total_sleep_hours",
    hue="blue_light_filter_on",
    col="sleep_debt_category",
    order=bin_order,
    col_order=target_order,
    kind="point",
    palette={False: "#d95f02", True: "#1b9e77"},
    markers=["o", "s"],
    linestyles=["-", "--"],
    errorbar=("ci", 95),
    height=4.2,
    aspect=0.95,
)
g.set_axis_labels("Pre-Bed Screen Time Sextile (min)", "Mean Total Sleep Hours")
g.set_titles("{col_name}")
g.tick_params(axis="x", rotation=35)
g._legend.set_title("Blue-Light Filter On")
g.fig.suptitle(
    "Figure 6: Interaction of Screen Time & Blue-Light Filter on Total Sleep Hours by Sleep Debt Tier",
    fontsize=13,
    fontweight="bold",
    y=1.04,
)
plt.tight_layout()
plt.show()

# Decisions 3-6: Leak-Free Modeling & Evaluation Pipeline (Full vs. Pre-Bedtime Feature Sets)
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


def add_cyclical_bedtime(X_df):
    out = X_df.copy()
    out["bedtime_sin"] = np.sin(2 * np.pi * out["bedtime_hour"] / 24.0)
    out["bedtime_cos"] = np.cos(2 * np.pi * out["bedtime_hour"] / 24.0)
    out["blue_light_filter_on"] = out["blue_light_filter_on"].astype(int)
    return out.drop(columns=["bedtime_hour"])


def build_pipeline(numeric_cols):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols + ["bedtime_sin", "bedtime_cos", "blue_light_filter_on"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("cyclical", FunctionTransformer(add_cyclical_bedtime)),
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
    scores = cross_validate(build_pipeline(num_cols), df[feature_subset], y, cv=cv, scoring=scoring, n_jobs=-1)
    print(f"{label}:")
    print(f"  5-Fold Macro F1 : {scores['test_macro_f1'].mean():.4f} +/- {scores['test_macro_f1'].std():.4f}")
    print(f"  5-Fold QWK      : {scores['test_qwk'].mean():.4f} +/- {scores['test_qwk'].std():.4f}")

```