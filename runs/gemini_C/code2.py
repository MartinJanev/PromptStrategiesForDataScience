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
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score

# Global visual styling
sns.set_theme(style="whitegrid", context="notebook")
TARGET = "sleep_debt_category"
DEBT_ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
DEBT_PALETTE = ["#2b8cbe", "#7bccc4", "#fdbb84", "#e34a33"]

# Preprocess circular bedtime & readable labels for EDA
eda_df = df.copy()
eda_df[TARGET] = pd.Categorical(eda_df[TARGET], categories=DEBT_ORDER, ordered=True)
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
    # Mark empirical upper tier ceilings observed on total_sleep_hours
    if col == "total_sleep_hours":
        for cutoff in [8.0, 7.0, 5.5]:
            ax.axhline(cutoff, color="#333333", linestyle="--", linewidth=0.9, alpha=0.7)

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

fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.5))
axes = axes.flatten()

for ax, (col, title) in zip(axes, cat_panels):
    ct = pd.crosstab(eda_df[col], eda_df[TARGET], normalize="index").reindex(columns=DEBT_ORDER) * 100
    group_counts = eda_df[col].value_counts()
    ct["high_debt"] = ct["Moderate"] + ct["Severe"]
    ct = ct.sort_values("high_debt", ascending=True).drop(columns=["high_debt"])

    left = np.zeros(len(ct))
    # Include exact Severe % in y-tick labels since 0.3% is too narrow for an in-bar label
    y_labels = [
        f"{idx} (n={group_counts[idx]:,})\n[Severe: {ct.loc[idx, 'Severe']:.2f}%]"
        for idx in ct.index
    ]

    for cat_name, color in zip(DEBT_ORDER, DEBT_PALETTE):
        vals = ct[cat_name].values
        ax.barh(y_labels, vals, left=left, color=color, edgecolor="white", height=0.65, label=cat_name)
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
    ax.tick_params(axis="y", labelsize=9)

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

ax_top = fig.add_subplot(gs[0, 1])
screen_decile = pd.qcut(eda_df["screen_time_before_bed_min"], q=10, duplicates="drop")
screen_summary = eda_df.groupby(screen_decile, observed=False).agg(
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

ax_bot = fig.add_subplot(gs[1, 1])
caff_decile = pd.qcut(eda_df["caffeine_intake_mg"], q=10, duplicates="drop")
caff_summary = eda_df.groupby(caff_decile, observed=False).agg(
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
# Corrected Modeling Pipeline: Unweighted Calibrated Trees + Expected Ordinal Rank
# ==============================================================================
class ExpectedOrdinalClassifier(BaseEstimator, ClassifierMixin):
    """Predicts rounded expected ordinal class index E[y|x] from calibrated
    class probabilities to minimize quadratic ordinal misclassification error."""
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        probs = self.predict_proba(X)
        expected_rank = np.dot(probs, self.classes_)
        return np.clip(np.rint(expected_rank), self.classes_.min(), self.classes_.max()).astype(int)


model_df = df.drop(columns=["user_id"]).copy()
y = model_df[TARGET].map({"No Debt": 0, "Mild": 1, "Moderate": 2, "Severe": 3}).values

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
    ("Full Feature Set (Empirical Cutoff / Leakage Audit)", all_feature_cols),
    ("Pre-Sleep Risk Set Only (True Preventive Prediction)", pre_sleep_feature_cols)
]:
    X = model_df[feat_cols]
    num_cols = [c for c in feat_cols if c not in cat_cols]

    lr_prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])
    lr_pipe = Pipeline([
        ("prep", lr_prep),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])

    hgb_prep = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols)
    ])
    cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))

    base_hgb = HistGradientBoostingClassifier(
        categorical_features=cat_indices,
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42
    )

    hgb_argmax_pipe = Pipeline([
        ("prep", hgb_prep),
        ("clf", base_hgb)
    ])

    hgb_ordinal_pipe = Pipeline([
        ("prep", hgb_prep),
        ("clf", ExpectedOrdinalClassifier(base_hgb))
    ])

    print(f"\n=== {regime_name} ===")
    for name, pipe in [
        ("LogisticRegression (Balanced Baseline)", lr_pipe),
        ("HistGradientBoosting (Unweighted Argmax)", hgb_argmax_pipe),
        ("HistGradientBoosting (Expected Ordinal)", hgb_ordinal_pipe)
    ]:
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scorers, n_jobs=-1)
        print(
            f"{name:40s} | "
            f"Macro F1: {scores['test_macro_f1'].mean():.4f} ± {scores['test_macro_f1'].std():.4f} | "
            f"Weighted Kappa: {scores['test_weighted_kappa'].mean():.4f} ± {scores['test_weighted_kappa'].std():.4f}"
        )

    # Top 8 permutation feature importances on validation split
    train_idx, val_idx = next(cv.split(X, y))
    hgb_ordinal_pipe.fit(X.iloc[train_idx], y[train_idx])
    perm = permutation_importance(
        hgb_ordinal_pipe,
        X.iloc[val_idx],
        y[val_idx],
        scoring=scorers["weighted_kappa"],
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )
    top_idx = np.argsort(perm.importances_mean)[::-1][:8]
    print("Top 8 Features (by Weighted Kappa Permutation Importance):")
    for idx in top_idx:
        print(f"  - {feat_cols[idx]:28s}: {perm.importances_mean[idx]:.4f} ± {perm.importances_std[idx]:.4f}")