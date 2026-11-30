import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import classification_report, cohen_kappa_score, f1_score

sns.set_theme(style="whitegrid")
ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
TARGET = "sleep_debt_category"

# ---------- Preparation (Decisions A, B, E) ----------
df = df.copy()
df = df.drop(columns=["user_id"])                                   # Decision A
df[TARGET] = pd.Categorical(df[TARGET], categories=ORDER, ordered=True)
df["target_code"] = df[TARGET].cat.codes
# Decision B: unwrap bedtime across midnight
df["bedtime_shifted"] = np.where(df["bedtime_hour"] < 12,
                                 df["bedtime_hour"] + 24, df["bedtime_hour"])

num_cols = ["age", "bedtime_shifted", "screen_time_before_bed_min",
            "screen_brightness_pct", "caffeine_intake_mg", "caffeine_last_hour",
            "physical_activity_min", "room_temperature_f", "ambient_noise_db",
            "sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
            "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
            "next_day_fatigue_score"]
cat_cols = ["gender", "chronotype", "occupation", "primary_app_category",
            "blue_light_filter_on"]

# Figure 1
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x=TARGET, order=ORDER, color="#4C78A8", ax=ax)
total = len(df)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.0f}\n({p.get_height() / total:.1%})",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.set_title("Figure 1: Distribution of sleep_debt_category")
ax.set_ylabel("Count")
ax.set_ylim(0, df[TARGET].value_counts().max() * 1.15)
plt.tight_layout()
plt.show()

# Figure 2
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df["bedtime_hour"], bins=48, kde=True, ax=axes[0], color="#F58518")
axes[0].set_title("Raw bedtime_hour (wraps at midnight)")
sns.histplot(df["bedtime_shifted"], bins=48, kde=True, ax=axes[1], color="#54A24B")
axes[1].set_title("Shifted bedtime (22 -> 28 = 10pm -> 4am)")
fig.suptitle("Figure 2: Bedtime before and after unwrapping midnight")
plt.tight_layout()
plt.show()

# Figure 3
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for ax, c in zip(axes.ravel(), num_cols):
    sns.boxplot(data=df, x=TARGET, y=c, order=ORDER, ax=ax,
                fliersize=1.5, palette="viridis")
    ax.set_xlabel("")
    ax.set_title(c, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Figure 3: Numeric features by sleep debt category", y=1.0)
plt.tight_layout()
plt.show()

# Figure 4
mi = mutual_info_classif(df[num_cols], df["target_code"], random_state=0)
mi = pd.Series(mi, index=num_cols).sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
mi.plot(kind="barh", color="#4C78A8", ax=ax)
ax.set_title("Figure 4: Mutual information with sleep_debt_category")
ax.set_xlabel("Mutual information (nats)")
plt.tight_layout()
plt.show()

# Figure 5
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for ax, c in zip(axes.ravel(), cat_cols):
    ct = pd.crosstab(df[c], df[TARGET], normalize="index")[ORDER]
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", legend=False)
    ax.set_title(c)
    ax.set_xlabel("")
    ax.set_ylabel("Share of rows")
    ax.tick_params(axis="x", rotation=30)
for ax in axes.ravel()[len(cat_cols):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.95, 0.15), title="Sleep debt")
fig.suptitle("Figure 5: Sleep debt mix within each categorical feature")
plt.tight_layout()
plt.show()

# Figure 6
corr = df[num_cols + ["target_code"]].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
            cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Figure 6: Spearman correlations (target_code: 0 = No Debt ... 3 = Severe)")
plt.tight_layout()
plt.show()

# Figure 7
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=df, x="total_sleep_hours", y="sleep_efficiency_pct",
                hue=TARGET, hue_order=ORDER, palette="viridis",
                s=10, alpha=0.4, ax=ax)
ax.set_title("Figure 7: Sleep duration vs efficiency, coloured by sleep debt")
ax.legend(title="Sleep debt", markerscale=2)
plt.tight_layout()
plt.show()

# Figure 8
y = df["target_code"]
outcome_cols = ["total_sleep_hours", "sleep_efficiency_pct", "awakenings_count",
                "sleep_onset_latency_min", "rem_sleep_pct", "deep_sleep_pct",
                "next_day_fatigue_score"]
feature_sets = {
    "All features": num_cols + cat_cols,
    "Pre-sleep only": [c for c in num_cols if c not in outcome_cols] + cat_cols,
}

def make_pipe(model, cols):
    nums = [c for c in cols if c in num_cols]
    cats = [c for c in cols if c in cat_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
    ])
    return Pipeline([("pre", pre), ("model", model)])

models = {
    "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced",
                                                           random_state=0),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for fs_name, cols in feature_sets.items():
    X = df[cols].copy()
    X["blue_light_filter_on"] = X["blue_light_filter_on"].astype(str) if "blue_light_filter_on" in X else None
    for m_name, m in models.items():
        s = cross_val_score(make_pipe(m, cols), X, y, cv=cv,
                            scoring="f1_macro", n_jobs=-1)
        rows.append({"Feature set": fs_name, "Model": m_name, "Macro-F1": s.mean()})
res = pd.DataFrame(rows)
print(res)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=res, x="Feature set", y="Macro-F1", hue="Model", palette="viridis", ax=ax)
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_title("Figure 8: 5-fold CV macro-F1 by model and feature set")
plt.tight_layout()
plt.show()

# ---------- Final hold-out check of the recommended model (pre-sleep features) ----------
cols = feature_sets["Pre-sleep only"]
X = df[cols].copy()
X["blue_light_filter_on"] = X["blue_light_filter_on"].astype(str)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
best = make_pipe(HistGradientBoostingClassifier(class_weight="balanced", random_state=0), cols)
best.fit(Xtr, ytr)
pred = best.predict(Xte)
print(classification_report(yte, pred, target_names=ORDER))
print("Macro-F1:", f1_score(yte, pred, average="macro"))
print("QWK:", cohen_kappa_score(yte, pred, weights="quadratic"))