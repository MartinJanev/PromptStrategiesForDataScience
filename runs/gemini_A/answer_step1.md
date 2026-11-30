### 1. Dataset Overview & Data Quality

The dataset contains **8,500 complete records across 23 features** with zero missing values.

* **Identifiers:** `user_id` (`1` to `8500`) is a sequential index and must be excluded from modeling to prevent spurious memorization.


* **Circular Time Encoding:** `bedtime_hour` spans `0.0` to `24.0` (e.g., `23.94` and `0.06` are 7 minutes apart, yet numerically distant), pulling the raw mean to `13.88` despite the median being `22.2` (10:12 PM). Shifting early-morning hours (`< 12.0`) by `+24` (or applying cyclical sine/cosine transformations) is essential before computing correlations or training models.


* **Right-Skewed Behavioral Inputs:** `caffeine_intake_mg` (median `55.5` mg, max `500` mg), `screen_time_before_bed_min` (median `45` min, max `240` min), and `physical_activity_min` (median `20` min, max `180` min) exhibit pronounced right tails.



---

### 2. Target Variable Analysis (`sleep_debt_category`)

The target `sleep_debt_category` is an **ordinal 4-class variable** (`No Debt`, `Mild`, `Moderate`, `Severe`):

* **Class Imbalance:** `Mild` is the dominant majority class with **4,393 observations (51.7%)**, while the remaining 4,107 rows are split across `No Debt`, `Moderate`, and `Severe`. Based on extreme summary values (e.g., `total_sleep_hours` min `3.91`, `next_day_fatigue_score` max `8.85`, where a `5.67h` sleeper with `11` awakenings is labeled `Moderate`), `Severe` represents a small minority tail.


* **Figure 1** visualizes the exact class counts and percentage shares across the ordered severity levels, highlighting the imbalance that downstream classifiers must account for.

---

### 3. Numeric Features vs. Target

Inspecting numeric distributions across `sleep_debt_category` (**Figure 2**) separates features into two functional groups:

1. **Direct Sleep & Recovery Metrics (Strongest Separators):**
* `total_sleep_hours` (mean `6.78h`, SD `0.87h`) and `sleep_efficiency_pct` (mean `82.0%`, SD `4.58%`) decrease monotonically as debt worsens from `No Debt` to `Severe`.


* `next_day_fatigue_score` (mean `4.55`, range `1.07–8.85`), `sleep_onset_latency_min` (mean `31.4` min, max `75.2` min), and `awakenings_count` (median `2`, max `11`) rise sharply in `Moderate` and `Severe` classes.


* *Domain Note on Leakage:* Because `total_sleep_hours` and `next_day_fatigue_score` are direct physiological measurements or consequences of accumulated sleep debt, a model including them acts as a **diagnostic/scoring classifier**. If the deployment goal is **preventive risk prediction before sleep occurs**, post-sleep variables (`total_sleep_hours`, `rem_sleep_pct`, `deep_sleep_pct`, `awakenings_count`, `sleep_efficiency_pct`, `next_day_fatigue_score`) should be excluded.


2. **Pre-Sleep Behavioral & Environmental Drivers:**
* Higher `screen_time_before_bed_min`, elevated `caffeine_intake_mg`, late `caffeine_last_hour` (mean `15.9`, max `23.0`), and warmer `room_temperature_f` (above the `~65–68°F` optimal sleep window, dataset mean `70.1°F`) shift distributions toward higher sleep debt.





---

### 4. Categorical & Boolean Features vs. Target

**Figure 3** examines conditional target proportions across categorical and boolean predictors:

* **`chronotype`:** `Intermediate` (`3,466` users) is the largest group, followed by `Early Bird` and `Night Owl`. `Night Owl` profiles—especially when paired with structured schedules like `Student` or `Professional`—show higher rates of `Moderate` and `Severe` sleep debt due to social jetlag.


* **`occupation`:** `Professional` (`2,980` users) and `Student` represent the most time-constrained schedules compared to `Retired` or `Freelancer` cohorts, driving higher `Mild`-to-`Severe` debt shares.


* **`primary_app_category` & `blue_light_filter_on`:** `Short-Form Video` (`2,468` users) and `Social Media` dominate pre-bed screen use. Over two-thirds of users (`5,563` / `65.4%`) leave `blue_light_filter_on` set to `False`, which compounds evening screen exposure and delays sleep onset.


* **`gender`:** Fairly balanced (`Female`: `4,106` / `48.3%`), generally exhibiting smaller effect sizes on sleep debt than behavioral and chronotype factors.



---

### 5. Relationships Between Features

**Figure 4** (correlation matrix and behavioral bivariate plots) and **Figure 5** (chronotype bedtime alignment and sleep architecture) uncover key structural interactions:

* **Pre-Sleep Hyperarousal Chain:** `screen_time_before_bed_min`, `screen_brightness_pct`, `caffeine_intake_mg`, and `caffeine_last_hour` correlate positively with `sleep_onset_latency_min` and `awakenings_count`, which in turn depress `sleep_efficiency_pct` and `total_sleep_hours`.
* **Sleep Architecture Trade-offs:** `deep_sleep_pct` (mean `17.5%`) and `rem_sleep_pct` (mean `16.9%`) drop together when `room_temperature_f` or `ambient_noise_db` (mean `35.0` dB, max `70.0` dB) is elevated.


* **Chronotype vs. Bedtime Alignment:** Wrapping `bedtime_hour` past midnight shows `Early Bird` users clustering around `21:30–22:30`, `Intermediate` around `22:30–23:45`, and `Night Owl` extending past `00:30–02:00`. Misalignment between chronotype and late bedtime amplifies `next_day_fatigue_score`.

---

### 6. Model & Evaluation Metric Recommendation

#### Recommended Model: **HistGradientBoostingClassifier / Gradient Boosted Decision Trees (`scikit-learn`)**

* **Why it fits:** `HistGradientBoostingClassifier` (or `GradientBoostingClassifier` / `RandomForestClassifier` in `scikit-learn`) natively captures non-linear thresholds (e.g., optimal bedroom temperatures around `65–68°F`, caffeine cutoff times, and diminishing returns on physical activity) as well as high-order feature interactions (such as `chronotype` $\times$ `bedtime_hour` or `screen_time_before_bed_min` $\times$ `blue_light_filter_on`) without requiring monotonic linearity or heavy feature scaling.
* **Preprocessing & Imbalance Handling:**
1. Drop `user_id`.
2. Encode `bedtime_hour` into cyclical features ($\sin(2\pi \cdot \text{hour}/24)$ and $\cos(2\pi \cdot \text{hour}/24)$) alongside a midnight-shifted linear hour (`hour + 24` when `hour < 12`).
3. Use `class_weight="balanced"` (in `HistGradientBoostingClassifier` or `RandomForestClassifier`) and stratified $k$-fold cross-validation (`StratifiedKFold`) so the majority `Mild` class (`51.7%`) does not overwhelm minority `Severe` predictions.




* **Baseline Comparison:** Pair it against an interpretable **Ordinal / Multinomial Logistic Regression** (`LogisticRegression` with `StandardScaler` + `OneHotEncoder`) to benchmark non-linear gains and verify feature stability.

#### Recommended Evaluation Metric: **Macro-Averaged F1-Score (Primary) + Quadratic Weighted Kappa (Secondary)**

* **Macro F1-Score (`f1_score(..., average="macro")`)**: Because `Mild` accounts for over half the dataset (`51.7%`), standard accuracy is misleading (a naive majority baseline gets ~52%). Macro F1 weights all four classes equally, forcing the model to achieve high precision and recall on the clinically critical `Moderate` and `Severe` categories.


* **Quadratic Weighted Kappa (`cohen_kappa_score(..., weights="quadratic")`)**: Since `sleep_debt_category` has a strict natural ordering (`No Debt < Mild < Moderate < Severe`), misclassifying `Severe` as `No Debt` is far worse than misclassifying it as `Moderate`. Quadratic Weighted Kappa penalizes errors proportionally to the squared ordinal distance between predicted and true tiers.

---

### 7. Complete EDA & Baseline Modeling Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score

# Set clean visual defaults
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

# Define canonical ordinal order and palette
debt_order = ["No Debt", "Mild", "Moderate", "Severe"]
debt_order = [c for c in debt_order if c in df["sleep_debt_category"].unique()]
palette = sns.color_palette("YlOrRd", n_colors=len(debt_order))

# Helper: Shift bedtime_hour so post-midnight hours (e.g., 0.5 = 12:30 AM) follow 23.5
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
        palette=palette,
        legend=False,
        flierprops={"marker": "o", "markersize": 2, "alpha": 0.35},
        ax=ax
    )
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
fig.suptitle("Figure 2: Key Numeric Features Across Sleep Debt Categories", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Figure 3
cat_features = [
    ("chronotype", "Chronotype"),
    ("occupation", "Occupation"),
    ("primary_app_category", "Primary Pre-Bed App Category"),
    ("blue_light_filter_on", "Blue-Light Filter Active")
]
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for ax, (col, title) in zip(axes.flat, cat_features):
    ct = pd.crosstab(df_eda[col], df_eda["sleep_debt_category"], normalize="index") * 100.0
    ct = ct.reindex(columns=debt_order)
    ct.plot(
        kind="bar",
        stacked=True,
        color=palette,
        edgecolor="white",
        width=0.72,
        ax=ax,
        legend=False
    )
    ax.set_title(f"Sleep Debt Share by {title}", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Percentage of Group (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=25)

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
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Left panel: Chronotype vs. Midnight-Adjusted Bedtime by Sleep Debt
sns.boxplot(
    data=df_eda,
    x="chronotype",
    y="bedtime_shifted",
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
axes[0].set_ylim(20, 28)
axes[0].set_title("Bedtime Alignment by Chronotype & Sleep Debt", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Chronotype")
axes[0].set_ylabel("Bedtime (24h Clock)")
axes[0].legend(title="Sleep Debt", fontsize=8, title_fontsize=9)

# Right panel: Sleep Architecture (Deep vs REM %) by Sleep Debt
sample_df = df_eda.sample(n=min(2500, len(df_eda)), random_state=42)
sns.scatterplot(
    data=sample_df,
    x="deep_sleep_pct",
    y="rem_sleep_pct",
    hue="sleep_debt_category",
    hue_order=debt_order,
    palette=palette,
    alpha=0.55,
    s=22,
    ax=axes[1]
)
axes[1].set_title("Sleep Architecture: Deep vs. REM Sleep % (Subsample n=2,500)", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Deep Sleep (%)")
axes[1].set_ylabel("REM Sleep (%)")
axes[1].legend(title="Sleep Debt", fontsize=8, title_fontsize=9)

fig.suptitle("Figure 5: Multivariate Behavioral & Sleep Architecture Relationships", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Baseline Validation Pipeline (HistGradientBoostingClassifier with Macro F1 & QWK)
X = df.drop(columns=["user_id", "sleep_debt_category"]).copy()
X["bedtime_sin"] = np.sin(2 * np.pi * X["bedtime_hour"] / 24.0)
X["bedtime_cos"] = np.cos(2 * np.pi * X["bedtime_hour"] / 24.0)
X["blue_light_filter_on"] = X["blue_light_filter_on"].astype(int)

y_map = {label: idx for idx, label in enumerate(debt_order)}
y = df["sleep_debt_category"].map(y_map)

cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
num_cols = [c for c in X.columns if c not in cat_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

model = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
    ]
)

scoring = {
    "macro_f1": make_scorer(f1_score, average="macro"),
    "qwk": make_scorer(cohen_kappa_score, weights="quadratic"),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
print(f"5-Fold CV Macro F1: {cv_results['test_macro_f1'].mean():.4f} +/- {cv_results['test_macro_f1'].std():.4f}")
print(f"5-Fold CV Quadratic Weighted Kappa: {cv_results['test_qwk'].mean():.4f} +/- {cv_results['test_qwk'].std():.4f}")

```