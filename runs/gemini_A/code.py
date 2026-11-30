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