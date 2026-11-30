import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, cohen_kappa_score

sns.set_theme(style="whitegrid")
ORDER = ["No Debt", "Mild", "Moderate", "Severe"]
PALETTE = dict(zip(ORDER, sns.color_palette("viridis_r", 4)))

# ---- Preparation (decisions D1, D2, D5) ----
data = df.copy()
data = data.drop(columns=["user_id"])                                   # D1
data["bedtime_shifted"] = (data["bedtime_hour"] - 12) % 24              # D2
data["sleep_debt_category"] = pd.Categorical(
    data["sleep_debt_category"], categories=ORDER, ordered=True)
data["blue_light_filter_on"] = data["blue_light_filter_on"].astype(int)

cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
pre_sleep_num = ["age", "bedtime_shifted", "screen_time_before_bed_min",
                 "screen_brightness_pct", "blue_light_filter_on",
                 "caffeine_intake_mg", "caffeine_last_hour",
                 "physical_activity_min", "room_temperature_f",
                 "ambient_noise_db"]
post_sleep_num = ["sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
                  "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
                  "next_day_fatigue_score"]
all_num = pre_sleep_num + post_sleep_num

# Figure 1
plt.figure(figsize=(7, 4.5))
ax = sns.countplot(data=data, x="sleep_debt_category", order=ORDER, palette=PALETTE)
n = len(data)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}\n({p.get_height()/n:.1%})",
                (p.get_x() + p.get_width()/2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.set_title("Figure 1: Target distribution")
ax.set_xlabel("Sleep debt category"); ax.set_ylabel("Participants")
ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
plt.tight_layout(); plt.show()

# Figure 2
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(data["bedtime_hour"], bins=48, ax=axes[0], color="steelblue")
axes[0].set_title("Raw bedtime_hour (wraps around midnight)")
sns.histplot(data["bedtime_shifted"], bins=48, ax=axes[1], color="darkorange")
axes[1].set_title("bedtime_shifted = (hour - 12) % 24")
axes[1].set_xlabel("Hours since noon")
fig.suptitle("Figure 2: Bedtime before and after the circular fix")
plt.tight_layout(); plt.show()

# Figure 3
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, col in zip(axes.ravel(), [c for c in pre_sleep_num if c != "blue_light_filter_on"]):
    sns.boxplot(data=data, x="sleep_debt_category", y=col, order=ORDER,
                palette=PALETTE, fliersize=1.5, ax=ax)
    ax.set_title(col); ax.set_xlabel("")
fig.suptitle("Figure 3: Pre-sleep numeric features by sleep debt category", y=1.0)
plt.tight_layout(); plt.show()

# Figure 4
num_for_heat = [c for c in all_num if c != "blue_light_filter_on"]
z = (data[num_for_heat] - data[num_for_heat].mean()) / data[num_for_heat].std()
class_means = z.groupby(data["sleep_debt_category"], observed=True).mean().loc[ORDER].T
class_means = class_means.reindex(class_means.abs().max(axis=1).sort_values(ascending=False).index)
plt.figure(figsize=(7, 8))
sns.heatmap(class_means, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Figure 4: Class-wise mean of standardised features\n(sorted by strongest effect)")
plt.ylabel(""); plt.xlabel("Sleep debt category")
plt.tight_layout(); plt.show()

# Figure 5
cat_panels = cat_cols + ["blue_light_filter_on"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.ravel(), cat_panels):
    ct = pd.crosstab(data[col], data["sleep_debt_category"], normalize="index")[ORDER]
    ct.plot(kind="bar", stacked=True, ax=ax,
            color=[PALETTE[c] for c in ORDER], width=0.8, legend=False)
    ax.set_title(col); ax.set_xlabel(""); ax.set_ylabel("Share within group")
    ax.tick_params(axis="x", rotation=30)
axes.ravel()[-1].axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[c]) for c in ORDER]
axes.ravel()[-1].legend(handles, ORDER, title="Sleep debt", loc="center")
fig.suptitle("Figure 5: Class mix within each categorical feature", y=1.0)
plt.tight_layout(); plt.show()

# Figure 6
corr = data[all_num].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool))
plt.figure(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.4)
plt.title("Figure 6: Spearman correlation between numeric features")
plt.tight_layout(); plt.show()

# Figure 7
sample = data.sample(2000, random_state=42)
plt.figure(figsize=(9, 6))
sns.scatterplot(data=sample, x="screen_time_before_bed_min", y="total_sleep_hours",
                hue="sleep_debt_category", hue_order=ORDER, palette=PALETTE,
                alpha=0.55, s=22, edgecolor=None)
plt.title("Figure 7: Screen time vs total sleep, coloured by sleep debt (2000-row sample)")
plt.tight_layout(); plt.show()

# ---- Modelling setup (decisions D5, D6) ----
y = data["sleep_debt_category"].cat.codes
qwk = make_scorer(cohen_kappa_score, weights="quadratic")

def make_pipe(model, num_cols):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("pre", pre), ("model", model)])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            n_jobs=-1, random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced",
                                                             random_state=42),
}
feature_sets = {"Pre-sleep only (deployable)": pre_sleep_num,
                "Pre-sleep + sleep outcomes (leaky)": all_num}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows = []
for fs_name, num_cols in feature_sets.items():
    X = data[num_cols + cat_cols]
    for m_name, model in models.items():
        res = cross_validate(make_pipe(model, num_cols), X, y, cv=cv,
                             scoring={"f1": "f1_macro", "qwk": qwk}, n_jobs=1)
        rows.append({"features": fs_name, "model": m_name,
                     "macro_F1": res["test_f1"].mean(),
                     "QWK": res["test_qwk"].mean()})
results = pd.DataFrame(rows)
print(results.round(3))

# Figure 8
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
for ax, metric in zip(axes, ["macro_F1", "QWK"]):
    sns.barplot(data=results, x="model", y=metric, hue="features", ax=ax)
    ax.set_title(metric); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15)
    ax.set_ylim(0, 1)
axes[0].legend(title="Feature set", fontsize=8)
axes[1].get_legend().remove()
fig.suptitle("Figure 8: 5-fold CV performance by model and feature set")
plt.tight_layout(); plt.show()