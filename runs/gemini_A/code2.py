import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, cross_val_predict, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, cohen_kappa_score, classification_report

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

# Canonical ordinal categories and chronotype order
debt_order = ["No Debt", "Mild", "Moderate", "Severe"]
chrono_order = ["Early Bird", "Intermediate", "Night Owl"]
palette = sns.color_palette("YlOrRd", n_colors=len(debt_order))

# Prepare shifted bedtime (post-midnight hours < 12 shifted by +24h)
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
        hue_order=debt_order,
        palette=palette,
        legend=False,
        flierprops={"marker": "o", "markersize": 2, "alpha": 0.35},
        ax=ax
    )
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
fig.suptitle("Figure 2: Key Numeric Features Across Sleep Debt Categories (Consistent Ordinal Palette)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Figure 3
cat_features = [
    ("chronotype", "Chronotype", chrono_order),
    ("occupation", "Occupation", None),
    ("primary_app_category", "Primary Pre-Bed App Category", None),
    ("blue_light_filter_on", "Blue-Light Filter Active", [False, True])
]
fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
for ax, (col, title, idx_order) in zip(axes.flat, cat_features):
    ct_counts = pd.crosstab(df_eda[col], df_eda["sleep_debt_category"]).reindex(columns=debt_order, fill_value=0)
    if idx_order is not None:
        ct_counts = ct_counts.reindex(idx_order)
    ct_pct = ct_counts.div(ct_counts.sum(axis=1), axis=0) * 100.0

    ct_pct.plot(
        kind="bar",
        stacked=True,
        color=palette,
        edgecolor="white",
        width=0.72,
        ax=ax,
        legend=False
    )
    # Annotate Severe counts above bars so the 0.3% tail is visible
    for i, (_, row_cnt) in enumerate(ct_counts.iterrows()):
        sev_n = row_cnt["Severe"]
        if sev_n > 0:
            ax.text(i, 101.2, f"Sev: {sev_n}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#99000d")

    ax.set_title(f"Sleep Debt Share by {title}", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Percentage of Group (%)")
    ax.set_ylim(0, 109)
    ax.tick_params(axis="x", rotation=22)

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
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

# Left panel: Chronologically ordered Chronotype vs. Bedtime by Sleep Debt
sns.boxplot(
    data=df_eda,
    x="chronotype",
    y="bedtime_shifted",
    order=chrono_order,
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
axes[0].set_ylim(20.5, 27.8)
axes[0].set_title("Bedtime Alignment by Chronotype & Sleep Debt", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Chronotype (Ordered)")
axes[0].set_ylabel("Bedtime (24h Clock)")
axes[0].legend(title="Sleep Debt", fontsize=8, title_fontsize=9)

# Right panel: Age vs. Total Sleep Hours revealing age-adjusted sleep debt boundaries
sample_df = df_eda.sample(n=min(3000, len(df_eda)), random_state=42)
# Ensure all Severe cases appear on the plot
severe_df = df_eda[df_eda["sleep_debt_category"] == "Severe"]
plot_df = pd.concat([sample_df, severe_df]).drop_duplicates(subset="user_id")

sns.scatterplot(
    data=plot_df,
    x="age",
    y="total_sleep_hours",
    hue="sleep_debt_category",
    hue_order=debt_order,
    palette=palette,
    alpha=0.65,
    s=24,
    edgecolor="none",
    ax=axes[1]
)
axes[1].set_title("Age-Adjusted Sleep Need Boundary: Age vs. Total Sleep Hours", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Age (Years)")
axes[1].set_ylabel("Total Sleep Hours")
axes[1].legend(title="Sleep Debt", fontsize=8, title_fontsize=9)

fig.suptitle("Figure 5: Chronotype Alignment & Age-Adjusted Sleep Debt Thresholds", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Modeling: Compare Leakage-Free Pre-Sleep Prediction vs. Full Post-Sleep Diagnostic
y_map = {label: idx for idx, label in enumerate(debt_order)}
y = df_eda["sleep_debt_category"].map(y_map)

post_sleep_cols = [
    "total_sleep_hours", "rem_sleep_pct", "deep_sleep_pct",
    "awakenings_count", "sleep_efficiency_pct", "next_day_fatigue_score"
]
low_signal_cols = ["gender", "occupation", "blue_light_filter_on"]

X_full = df_eda.drop(columns=["user_id", "sleep_debt_category", "bedtime_hour"]).copy()
X_presleep = X_full.drop(columns=post_sleep_cols + low_signal_cols).copy()

scoring = {
    "macro_f1": make_scorer(f1_score, average="macro"),
    "qwk": make_scorer(cohen_kappa_score, weights="quadratic"),
}
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

def evaluate_feature_set(X_df, name):
    cat_cols = X_df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X_df.columns if c not in cat_cols]
    prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    pipe = Pipeline([
        ("prep", prep),
        ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=42))
    ])
    res = cross_validate(pipe, X_df, y, cv=rskf, scoring=scoring, n_jobs=-1)
    print(f"=== {name} (5x5 Repeated Stratified CV) ===")
    print(f"Macro F1: {res['test_macro_f1'].mean():.4f} +/- {res['test_macro_f1'].std():.4f}")
    print(f"Quadratic Weighted Kappa: {res['test_qwk'].mean():.4f} +/- {res['test_qwk'].std():.4f}")

    oof_preds = cross_val_predict(pipe, X_df, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), n_jobs=-1)
    print(classification_report(y, oof_preds, target_names=debt_order, digits=4))

evaluate_feature_set(X_presleep, "Regime A: Leakage-Free Pre-Sleep Risk Model")
evaluate_feature_set(X_full, "Regime B: Full Post-Sleep Diagnostic Model")