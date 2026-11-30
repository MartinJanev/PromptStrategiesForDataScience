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