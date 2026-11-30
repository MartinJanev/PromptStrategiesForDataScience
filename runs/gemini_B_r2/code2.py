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