import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    make_scorer,
    f1_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
)

sns.set_theme(style="whitegrid", context="notebook")
TARGET_ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
PALETTE = sns.color_palette("viridis", n_colors=4)

eda_df = df.copy()
eda_df["sleep_debt_category"] = pd.Categorical(
    eda_df["sleep_debt_category"], categories=TARGET_ORDER, ordered=True
)
eda_df["bedtime_shifted"] = ((eda_df["bedtime_hour"] + 12.0) % 24.0) - 12.0

# Figure 1
counts = eda_df["sleep_debt_category"].value_counts().reindex(TARGET_ORDER)
pcts = counts / len(eda_df) * 100

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, use_log, subtitle in zip(
    axes, [False, True], ["A. Linear Scale (Overall Share)", "B. Log Scale (Minority Tail Visibility)"]
):
    bars = ax.bar(counts.index, counts.values, color=PALETTE, edgecolor="black", alpha=0.9)
    for bar, count, pct in zip(bars, counts.values, pcts.values):
        y_pos = bar.get_height() * 1.18 if use_log else bar.get_height() + 90
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    if use_log:
        ax.set_yscale("log")
        ax.set_ylim(1, counts.max() * 4.5)
    else:
        ax.set_ylim(0, counts.max() * 1.22)
    ax.set_title(subtitle, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Sleep Debt Category (Ordered Severity)")
    ax.set_ylabel("Participant Count")

fig.suptitle("Figure 1: Distribution of Sleep Debt Category (n = 8,500)", fontsize=13.5, fontweight="bold", y=1.02)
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
    if col == "total_sleep_hours":
        for thresh in [5.5, 6.0, 6.5, 7.0, 8.0]:
            ax.axhline(thresh, color="crimson", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.set_title(f"{label} by Sleep Debt Category", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(label)

fig.suptitle("Figure 2: Core Sleep Architecture & Fatigue vs. Sleep Debt (with Step Thresholds)", fontsize=13.5, fontweight="bold", y=1.01)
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

fig.suptitle("Figure 3: Pre-Sleep Behaviors & Sleep Fragmentation vs. Sleep Debt", fontsize=13.5, fontweight="bold", y=1.01)
sns.despine()
plt.tight_layout()
plt.show()

# Figure 4
fig, ax = plt.subplots(figsize=(10, 5))
for idx, cat in enumerate(TARGET_ORDER):
    subset = eda_df.loc[eda_df["sleep_debt_category"] == cat, "bedtime_shifted"]
    sns.kdeplot(
        subset,
        label=f"{cat} (n={len(subset):,}, median: {subset.median():.2f}h)",
        color=PALETTE[idx],
        linewidth=2.3,
        fill=True,
        alpha=0.18,
        ax=ax,
    )

ax.axvline(0, color="crimson", linestyle="--", linewidth=1.3, label="Midnight (00:00)")
ax.set_xticks([-4, -2, 0, 2, 4, 6])
ax.set_xticklabels(["20:00", "22:00", "00:00", "02:00", "04:00", "06:00"])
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

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
for ax, (col, title) in zip(axes.flat, cat_cols):
    raw_ct = pd.crosstab(eda_df[col], eda_df["sleep_debt_category"]).reindex(columns=TARGET_ORDER)
    row_totals = raw_ct.sum(axis=1)
    pct_ct = raw_ct.div(row_totals, axis=0) * 100
    pct_ct.index = [f"{idx} (n={n:,})" for idx, n in zip(pct_ct.index, row_totals)]
    pct_ct.plot(
        kind="barh",
        stacked=True,
        color=PALETTE,
        edgecolor="white",
        width=0.72,
        ax=ax,
        legend=False,
    )
    ax.set_title(f"{title} vs. Sleep Debt (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Percentage of Subgroup (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, title="Sleep Debt Category", loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
fig.suptitle("Figure 5: Conditional Sleep Debt Proportions with Subgroup Sample Sizes", fontsize=13.5, fontweight="bold", y=1.07)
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
        sub["age"],
        label=f"{cat} (n={len(sub):,})",
        color=PALETTE[idx],
        alpha=0.35,
        s=14,
        edgecolors="none",
    )
for thresh in [5.5, 6.0, 6.5, 7.0, 8.0]:
    axes[1].axvline(thresh, color="crimson", linestyle="--", linewidth=1.0, alpha=0.75)

axes[1].set_title("B. Total Sleep Hours vs. Age Step Thresholds by Target", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Total Sleep Hours")
axes[1].set_ylabel("Age (years)")
axes[1].legend(title="Sleep Debt Category", markerscale=2.0, frameon=True)

fig.suptitle("Figure 6: Multivariate Correlations & Age-Conditioned Sleep Duration Boundaries", fontsize=13.5, fontweight="bold", y=1.02)
sns.despine(ax=axes[1])
plt.tight_layout()
plt.show()

# --- Updated Modeling & Diagnostic Pipeline ---
model_df = df.drop(columns=["user_id"]).copy()
model_df["bedtime_sin"] = np.sin(2 * np.pi * model_df["bedtime_hour"] / 24.0)
model_df["bedtime_cos"] = np.cos(2 * np.pi * model_df["bedtime_hour"] / 24.0)
model_df["blue_light_filter_on"] = model_df["blue_light_filter_on"].astype(int)
model_df = model_df.drop(columns=["bedtime_hour"])

target_map = {label: idx for idx, label in enumerate(TARGET_ORDER)}
y = model_df["sleep_debt_category"].map(target_map).values

X_full = model_df.drop(columns=["sleep_debt_category"])
X_pre_wake = X_full.drop(columns=["next_day_fatigue_score"])
post_sleep_cols = [
    "sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
    "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct", "next_day_fatigue_score",
]
X_pre_sleep = X_full.drop(columns=post_sleep_cols)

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

results = []
for feat_name, X_curr in [
    ("1. Full Features (incl. fatigue)", X_full),
    ("2. Pre-Wake Objective Sleep", X_pre_wake),
    ("3. Pre-Sleep Behavioral Only", X_pre_sleep),
]:
    for mod_name, est in [
        ("LogisticRegression (Balanced)", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ("HistGradientBoosting (Balanced)", HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
    ]:
        pipe = Pipeline([("prep", build_preprocessor(X_curr)), ("clf", est)])
        scores = cross_validate(pipe, X_curr, y, cv=cv, scoring=scorers)
        results.append({
            "Feature Tier": feat_name,
            "Model": mod_name,
            "Macro F1 (Mean ± SD)": f"{scores['test_macro_f1'].mean():.4f} ± {scores['test_macro_f1'].std():.4f}",
            "QWK (Mean ± SD)": f"{scores['test_qwk'].mean():.4f} ± {scores['test_qwk'].std():.4f}",
            "Accuracy (Mean)": f"{scores['test_accuracy'].mean():.4f}",
        })

print("=== 5-Fold Stratified CV Comparison Across Feature Tiers ===")
print(pd.DataFrame(results).to_string(index=False))

# Out-of-fold diagnostics for Pre-Wake HistGradientBoosting
best_pipe = Pipeline([
    ("prep", build_preprocessor(X_pre_wake)),
    ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
])
oof_preds = cross_val_predict(best_pipe, X_pre_wake, y, cv=cv)

print("\n=== Per-Class Classification Report (Pre-Wake HistGradientBoosting) ===")
print(classification_report(y, oof_preds, target_names=TARGET_ORDER, digits=4))

# Figure 7
best_pipe.fit(X_pre_wake, y)
perm = permutation_importance(
    best_pipe, X_pre_wake, y, n_repeats=5, random_state=42, scoring=scorers["macro_f1"]
)
imp_series = pd.Series(perm.importances_mean, index=X_pre_wake.columns).sort_values(ascending=True).tail(10)

cm = confusion_matrix(y, oof_preds)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=TARGET_ORDER,
    yticklabels=TARGET_ORDER,
    cbar=False,
    ax=axes[0],
)
axes[0].set_title("A. Out-of-Fold Confusion Matrix (Counts)", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Predicted Class")
axes[0].set_ylabel("True Class")

imp_series.plot(kind="barh", color=PALETTE[1], edgecolor="black", ax=axes[1])
axes[1].set_title("B. Top 10 Features by Macro-F1 Permutation Importance", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Mean Macro-F1 Drop When Permuted")
axes[1].set_ylabel("")

fig.suptitle("Figure 7: Error Structure & Feature Attribution (Pre-Wake HistGradientBoosting)", fontsize=13.5, fontweight="bold", y=1.02)
sns.despine(ax=axes[1])
plt.tight_layout()
plt.show()