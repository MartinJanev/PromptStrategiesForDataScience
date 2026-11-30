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