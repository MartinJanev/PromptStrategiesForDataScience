# Corrected final EDA + modelling code after inspecting the actual figures
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, make_scorer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ------------------------------------------------------------------
# 0. Critical cleaning from Figure 1
# ------------------------------------------------------------------
print("Original distribution:")
print(df["sleep_debt_category"].value_counts(normalize=True).round(3))

df = df.copy()
df["sleep_debt_3"] = df["sleep_debt_category"].replace({"Severe": "Moderate"})
debt_order = ["No Debt", "Mild", "Moderate"]
df["sleep_debt_3"] = pd.Categorical(df["sleep_debt_3"], categories=debt_order, ordered=True)

print("\nAfter merging Severe → Moderate:")
print(df["sleep_debt_3"].value_counts(normalize=True).round(3))

# Cyclic bedtime (kept because bedtime itself is poorly correlated linearly)
df["bedtime_sin"] = np.sin(2 * np.pi * df["bedtime_hour"] / 24)
df["bedtime_cos"] = np.cos(2 * np.pi * df["bedtime_hour"] / 24)

# Informative feature sets guided by Figures 2–4
num_strong = [
    "total_sleep_hours", "sleep_efficiency_pct", "next_day_fatigue_score",
    "sleep_onset_latency_min", "awakenings_count",
    "screen_time_before_bed_min", "caffeine_intake_mg",
    "bedtime_sin", "bedtime_cos"
]
cat_strong = ["chronotype"]          # only categorical with clear signal (Fig 3)

# ------------------------------------------------------------------
# Figure 1 – cleaned target
# ------------------------------------------------------------------
# Figure 1
fig, ax = plt.subplots(figsize=(7, 4.5))
counts = df["sleep_debt_3"].value_counts().reindex(debt_order)
perc = counts / len(df) * 100
sns.countplot(data=df, x="sleep_debt_3", order=debt_order, ax=ax,
              hue="sleep_debt_3", legend=False, palette="Set2")
for i, (c, p) in enumerate(zip(counts, perc)):
    ax.text(i, c + 40, f"{c}\n({p:.1f}%)", ha="center", va="bottom")
ax.set_title("Figure 1 – Sleep debt after merging Severe into Moderate")
ax.set_xlabel("")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# Figure 2 – strongest numeric features (from visual inspection)
# ------------------------------------------------------------------
# Figure 2
fig, axes = plt.subplots(2, 4, figsize=(15, 8))
axes = axes.flatten()
plot_cols = [
    "total_sleep_hours", "sleep_efficiency_pct", "next_day_fatigue_score",
    "sleep_onset_latency_min", "awakenings_count",
    "screen_time_before_bed_min", "caffeine_intake_mg", "physical_activity_min"
]
for i, col in enumerate(plot_cols):
    sns.violinplot(data=df, x="sleep_debt_3", y=col, order=debt_order,
                   inner="quartile", cut=0, ax=axes[i],
                   hue="sleep_debt_3", legend=False, palette="Set2")
    axes[i].set_title(col.replace("_", " ").title(), fontsize=10)
    axes[i].set_xlabel("")
    axes[i].tick_params(axis="x", rotation=15)
fig.suptitle("Figure 2 – Key numerics by 3-class target", y=1.02)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# Figure 3 – only the categorical that mattered
# ------------------------------------------------------------------
# Figure 3
fig, ax = plt.subplots(figsize=(7, 4.5))
ct = pd.crosstab(df["chronotype"], df["sleep_debt_3"], normalize="index") * 100
ct = ct.reindex(columns=debt_order)
ct.plot(kind="bar", stacked=True, ax=ax, colormap="Set2", width=0.7)
ax.set_title("Figure 3 – Chronotype vs 3-class sleep debt (row %)")
ax.set_ylabel("% within chronotype")
ax.legend(title="Debt")
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# Figure 4 – correlation of the strong numeric block
# ------------------------------------------------------------------
# Figure 4
corr = df[num_strong].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, linewidths=0.4, ax=ax, annot_kws={"size": 8})
ax.set_title("Figure 4 – Correlations among retained numeric features")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# Figure 5 – same relationships, now coloured by 3-class target
# ------------------------------------------------------------------
# Figure 5
sample = df.sample(min(2000, len(df)), random_state=42)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
sns.scatterplot(data=sample, x="bedtime_sin", y="total_sleep_hours",
                hue="sleep_debt_3", hue_order=debt_order, alpha=0.55, s=22,
                ax=axes[0], palette="Set2")
axes[0].set_title("Bedtime (sin) vs Total Sleep")
sns.scatterplot(data=sample, x="screen_time_before_bed_min", y="next_day_fatigue_score",
                hue="sleep_debt_3", hue_order=debt_order, alpha=0.55, s=22,
                ax=axes[1], legend=False, palette="Set2")
axes[1].set_title("Screen time vs Fatigue")
sns.scatterplot(data=sample, x="caffeine_intake_mg", y="sleep_efficiency_pct",
                hue="sleep_debt_3", hue_order=debt_order, alpha=0.55, s=22,
                ax=axes[2], legend=False, palette="Set2")
axes[2].set_title("Caffeine vs Sleep Efficiency")
fig.suptitle("Figure 5 – Key bivariate views (3-class)", y=1.03)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# Model on the cleaned problem
# ------------------------------------------------------------------
y = df["sleep_debt_3"]
X = df[num_strong + cat_strong]

pre = ColumnTransformer([
    ("num", "passthrough", num_strong),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_strong)
])

clf = HistGradientBoostingClassifier(
    max_depth=6, learning_rate=0.08, max_iter=300,
    random_state=42, class_weight="balanced"
)
pipe = Pipeline([("prep", pre), ("model", clf)])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
macro_f1 = make_scorer(f1_score, average="macro")
scores = cross_val_score(pipe, X, y, cv=cv, scoring=macro_f1, n_jobs=-1)

print(f"\n5-fold stratified macro-F1 (3-class, strong features only): "
      f"{scores.mean():.3f} ± {scores.std():.3f}")

print("\n--- Final recommendation (updated from the figures) ---")
print("Target : 3-class (Severe merged into Moderate)")
print("Features: total_sleep_hours, sleep_efficiency_pct, next_day_fatigue_score,")
print("          sleep_onset_latency_min, awakenings_count, screen_time, caffeine,")
print("          cyclic bedtime, chronotype")
print("Model  : HistGradientBoostingClassifier (class_weight='balanced')")
print("Metric : macro-averaged F1")
print("Rationale: Figures show Severe is unusable, only chronotype among categoricals")
print("           has signal, and a small block of sleep/fatigue variables already")
print("           separate the classes cleanly.")