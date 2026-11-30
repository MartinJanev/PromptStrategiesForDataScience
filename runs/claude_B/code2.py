import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, cross_val_predict)
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (make_scorer, cohen_kappa_score, confusion_matrix,
                             classification_report, f1_score, accuracy_score)

sns.set_theme(style="whitegrid")
ORDER4 = ["No Debt", "Mild", "Moderate", "Severe"]
ORDER3 = ["No Debt", "Mild", "Moderate/Severe"]
TARGET = "sleep_debt_category"

# ---------- Preparation (Decisions A, B, E, G) ----------
df = df.copy().drop(columns=["user_id"])                       # Decision A
df[TARGET] = pd.Categorical(df[TARGET], categories=ORDER4, ordered=True)
df["target4"] = df[TARGET].cat.codes
df["target3"] = df["target4"].clip(upper=2)                    # Decision G: merge Moderate+Severe
df["target3_label"] = pd.Categorical(df["target3"].map(dict(enumerate(ORDER3))),
                                     categories=ORDER3, ordered=True)
df["bedtime_shifted"] = np.where(df["bedtime_hour"] < 12,      # Decision B
                                 df["bedtime_hour"] + 24, df["bedtime_hour"])
df["blue_light_filter_on"] = df["blue_light_filter_on"].astype(str)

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
sns.countplot(data=df, x=TARGET, order=ORDER4, color="#4C78A8", ax=ax)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.0f}\n({p.get_height() / len(df):.1%})",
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
n_per = df[TARGET].value_counts()
xlabels = [f"{c}\n(n={n_per[c]})" for c in ORDER4]
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for ax, c in zip(axes.ravel(), num_cols):
    sns.boxplot(data=df, x=TARGET, y=c, hue=TARGET, order=ORDER4, hue_order=ORDER4,
                palette="viridis", legend=False, fliersize=1.5, ax=ax)
    ax.set_xticks(range(4))
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_xlabel("")
    ax.set_title(c, fontsize=10)
fig.suptitle("Figure 3: Numeric features by sleep debt category (Severe n=25: read with care)", y=1.0)
plt.tight_layout()
plt.show()

# Figure 4
mi = mutual_info_classif(df[num_cols], df["target3"], random_state=0)
mi = pd.Series(mi, index=num_cols).sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
mi.plot(kind="barh", color="#4C78A8", ax=ax)
ax.set_title("Figure 4: Mutual information with 3-class sleep debt\n(values < ~0.01 are noise)")
ax.set_xlabel("Mutual information (nats)")
plt.tight_layout()
plt.show()

# Figure 5
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for ax, c in zip(axes.ravel(), cat_cols):
    ct = pd.crosstab(df[c], df["target3_label"], normalize="index")[ORDER3]
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", legend=False)
    ax.set_title(c)
    ax.set_xlabel("")
    ax.set_ylabel("Share of rows")
    ax.tick_params(axis="x", rotation=30)
for ax in axes.ravel()[len(cat_cols):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.95, 0.15), title="Sleep debt")
fig.suptitle("Figure 5: Sleep debt mix within each categorical feature (Moderate+Severe merged)")
plt.tight_layout()
plt.show()

# Figure 6
corr = df[num_cols + ["target4"]].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
            cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Figure 6: Spearman correlations (target4: 0 = No Debt ... 3 = Severe)")
plt.tight_layout()
plt.show()

# Figure 7
fig, ax = plt.subplots(figsize=(8, 6))
main = df[df[TARGET] != "Severe"]
sns.scatterplot(data=main, x="total_sleep_hours", y="sleep_efficiency_pct",
                hue=TARGET, hue_order=ORDER4[:3], palette="viridis",
                s=10, alpha=0.4, ax=ax)
sev = df[df[TARGET] == "Severe"]
ax.scatter(sev["total_sleep_hours"], sev["sleep_efficiency_pct"], s=40,
           color="#FDE725", edgecolor="black", linewidth=0.8, label="Severe (n=25)", zorder=5)
ax.set_title("Figure 7: Sleep duration vs efficiency, coloured by sleep debt")
ax.legend(title="Sleep debt", markerscale=1.5)
plt.tight_layout()
plt.show()

# ---------- Modelling setup (Decisions C, G, H, I) ----------
y3 = df["target3"]
outcome_cols = ["total_sleep_hours", "sleep_efficiency_pct", "awakenings_count",
                "sleep_onset_latency_min", "rem_sleep_pct", "deep_sleep_pct",
                "next_day_fatigue_score"]
pre_sleep = [c for c in num_cols if c not in outcome_cols] + cat_cols
feature_sets = {
    "total_sleep_hours only": ["total_sleep_hours"],
    "total_sleep_hours + age": ["total_sleep_hours", "age"],
    "All features": num_cols + cat_cols,
    "All except total_sleep_hours": [c for c in num_cols + cat_cols if c != "total_sleep_hours"],
    "Pre-sleep only": pre_sleep,
}

def make_pipe(model, cols):
    nums = [c for c in cols if c in num_cols]
    cats = [c for c in cols if c in cat_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
    ])
    return Pipeline([("pre", pre), ("model", model)])

def get_models():
    return {
        "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            l2_regularization=1.0, early_stopping=True,
            class_weight="balanced", random_state=0),
    }

scoring = {"f1": "f1_macro",
           "qwk": make_scorer(cohen_kappa_score, weights="quadratic")}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0)

# Dummy baseline
dummy = cross_validate(make_pipe(DummyClassifier(strategy="stratified", random_state=0),
                                 feature_sets["All features"]),
                       df[feature_sets["All features"]], y3, cv=cv, scoring=scoring, n_jobs=-1)
dummy_f1 = dummy["test_f1"].mean()
print(f"Dummy (stratified) macro-F1: {dummy_f1:.3f}, QWK: {dummy['test_qwk'].mean():.3f}")
print(f"Majority-class accuracy: {y3.value_counts(normalize=True).max():.3f}")

rows = []
for fs_name, cols in feature_sets.items():
    for m_name, m in get_models().items():
        r = cross_validate(make_pipe(m, cols), df[cols], y3, cv=cv,
                           scoring=scoring, n_jobs=-1)
        rows.append({"Feature set": fs_name, "Model": m_name,
                     "F1": r["test_f1"].mean(), "F1_std": r["test_f1"].std(),
                     "QWK": r["test_qwk"].mean()})
res = pd.DataFrame(rows)
print(res.round(3))

# Figure 8
piv = res.pivot(index="Feature set", columns="Model", values="F1").loc[list(feature_sets)]
err = res.pivot(index="Feature set", columns="Model", values="F1_std").loc[list(feature_sets)]
fig, ax = plt.subplots(figsize=(11, 5))
piv.plot(kind="bar", yerr=err, capsize=3, ax=ax, colormap="viridis", rot=15)
ax.axhline(dummy_f1, color="red", linestyle="--", label=f"Dummy baseline ({dummy_f1:.2f})")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Macro-F1 (3-class)")
ax.set_title("Figure 8: Repeated 5x2 CV macro-F1 by feature set and model")
ax.legend()
plt.tight_layout()
plt.show()

# Figure 9
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=main, x="age", y="total_sleep_hours", hue=TARGET,
                hue_order=ORDER4[:3], palette="viridis", s=10, alpha=0.4, ax=ax)
ax.scatter(sev["age"], sev["total_sleep_hours"], s=40, color="#FDE725",
           edgecolor="black", linewidth=0.8, label="Severe (n=25)", zorder=5)
ax.set_title("Figure 9: Age vs total sleep hours, coloured by sleep debt")
ax.legend(title="Sleep debt", markerscale=1.5)
plt.tight_layout()
plt.show()

# Figure 10
chrono_order = ["Early Bird", "Intermediate", "Night Owl"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, c in zip(axes, ["bedtime_shifted", "total_sleep_hours"]):
    sns.boxplot(data=df, x="chronotype", y=c, hue="chronotype", order=chrono_order,
                hue_order=chrono_order, palette="viridis", legend=False,
                fliersize=1.5, ax=ax)
    ax.set_title(c)
    ax.set_xlabel("")
fig.suptitle("Figure 10: Bedtime and sleep duration by chronotype")
plt.tight_layout()
plt.show()

# Figure 11
cols = feature_sets["Pre-sleep only"]
best = make_pipe(get_models()["HistGradientBoosting"], cols)
oof = cross_val_predict(best, df[cols], y3,
                        cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=-1)
cm = confusion_matrix(y3, oof, normalize="true")
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            xticklabels=ORDER3, yticklabels=ORDER3, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Figure 11: Pre-sleep HistGradientBoosting\n(out-of-fold, row-normalised)")
plt.tight_layout()
plt.show()
print(classification_report(y3, oof, target_names=ORDER3))
print("Accuracy:", round(accuracy_score(y3, oof), 3),
      "| Macro-F1:", round(f1_score(y3, oof, average="macro"), 3),
      "| QWK:", round(cohen_kappa_score(y3, oof, weights="quadratic"), 3))