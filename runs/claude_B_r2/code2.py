import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, cohen_kappa_score, ConfusionMatrixDisplay

sns.set_theme(style="whitegrid")
ORDER4 = ["No Debt", "Mild", "Moderate", "Severe"]
ORDER3 = ["No Debt", "Mild", "Moderate+"]
P4 = sns.color_palette("viridis_r", 4)
PALETTE4 = dict(zip(ORDER4, P4))
PALETTE3 = dict(zip(ORDER3, [P4[0], P4[1], P4[2]]))

# ---- Preparation ----
data = df.copy().drop(columns=["user_id"])                       # D1
data["bedtime_shifted"] = (data["bedtime_hour"] - 12) % 24       # D2
data["blue_light_filter_on"] = data["blue_light_filter_on"].astype(int)
data["sleep_debt_category"] = pd.Categorical(
    data["sleep_debt_category"], categories=ORDER4, ordered=True)
# Severe has only 25 rows -> merged with Moderate for modelling
data["target3"] = pd.Categorical(
    data["sleep_debt_category"].astype(str).replace({"Moderate": "Moderate+", "Severe": "Moderate+"}),
    categories=ORDER3, ordered=True)

counts = data["sleep_debt_category"].value_counts()
LAB4 = [f"{c}\n(n={counts[c]})" for c in ORDER4]
PAL_LAB = dict(zip(LAB4, P4))
data["cls_lab"] = data["sleep_debt_category"].astype(str).map(dict(zip(ORDER4, LAB4)))

cat_cols = ["gender", "chronotype", "occupation", "primary_app_category"]
pre_sleep_num = ["age", "bedtime_shifted", "screen_time_before_bed_min",
                 "screen_brightness_pct", "blue_light_filter_on",
                 "caffeine_intake_mg", "caffeine_last_hour",
                 "physical_activity_min", "room_temperature_f", "ambient_noise_db"]
post_sleep_num = ["sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
                  "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
                  "next_day_fatigue_score"]
all_num = pre_sleep_num + post_sleep_num

# Figure 1
plt.figure(figsize=(7, 4.5))
ax = sns.countplot(data=data, x="sleep_debt_category", order=ORDER4, palette=PALETTE4)
n = len(data)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}\n({p.get_height()/n:.1%})",
                (p.get_x() + p.get_width()/2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.set_title("Figure 1: Target distribution (Severe has only 25 rows)")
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
    sns.boxplot(data=data, x="cls_lab", y=col, order=LAB4, palette=PAL_LAB,
                fliersize=1.5, ax=ax)
    ax.set_title(col); ax.set_xlabel("")
fig.suptitle("Figure 3: Pre-sleep numeric features by sleep debt category", y=1.0)
plt.tight_layout(); plt.show()

# Figure 4
num_for_heat = [c for c in all_num if c != "blue_light_filter_on"]
z = (data[num_for_heat] - data[num_for_heat].mean()) / data[num_for_heat].std()
class_means = z.groupby(data["cls_lab"]).mean().loc[LAB4].T
class_means = class_means.reindex(class_means.abs().max(axis=1).sort_values(ascending=False).index)
plt.figure(figsize=(8, 8))
sns.heatmap(class_means, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Figure 4: Class-wise mean of standardised features\n(sorted by strongest effect)")
plt.ylabel(""); plt.xlabel("")
plt.tight_layout(); plt.show()

# Figure 5
cat_panels = cat_cols + ["blue_light_filter_on"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.ravel(), cat_panels):
    x = data[col] if col != "blue_light_filter_on" else data[col].map({0: "Filter off", 1: "Filter on"})
    ct = pd.crosstab(x, data["target3"], normalize="index")[ORDER3]
    ct.plot(kind="bar", stacked=True, ax=ax, color=[PALETTE3[c] for c in ORDER3],
            width=0.8, legend=False)
    ax.set_title(col); ax.set_xlabel(""); ax.set_ylabel("Share within group")
    ax.tick_params(axis="x", rotation=30)
axes.ravel()[-1].axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE3[c]) for c in ORDER3]
axes.ravel()[-1].legend(handles, ORDER3, title="Sleep debt (Severe merged into Moderate+)", loc="center")
fig.suptitle("Figure 5: Class mix within each categorical feature", y=1.0)
plt.tight_layout(); plt.show()

# Figure 6
corr = data[all_num].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
plt.figure(figsize=(11, 9))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.4)
plt.title("Figure 6: Spearman correlation between numeric features")
plt.tight_layout(); plt.show()

# Sample for scatter plots: 2000 random rows plus ALL Severe rows (only 25)
sample = pd.concat([data.sample(2000, random_state=42),
                    data[data["sleep_debt_category"] == "Severe"]])
sample = sample[~sample.index.duplicated()]

# Figure 7
plt.figure(figsize=(9, 6))
sns.scatterplot(data=sample, x="screen_time_before_bed_min", y="total_sleep_hours",
                hue="sleep_debt_category", hue_order=ORDER4, palette=PALETTE4,
                alpha=0.55, s=22, edgecolor=None)
plt.title("Figure 7: Screen time vs total sleep, coloured by sleep debt\n(2000-row sample + all Severe rows)")
plt.tight_layout(); plt.show()

# Figure 8
plt.figure(figsize=(9, 6))
sns.scatterplot(data=sample, x="age", y="total_sleep_hours",
                hue="sleep_debt_category", hue_order=ORDER4, palette=PALETTE4,
                alpha=0.55, s=22, edgecolor=None)
plt.title("Figure 8: Age vs total sleep, coloured by sleep debt\n(do the class bands shift with age?)")
plt.tight_layout(); plt.show()

# ---- Modelling ----
reduced_num = ["age", "bedtime_shifted", "screen_time_before_bed_min",
               "caffeine_intake_mg", "caffeine_last_hour", "ambient_noise_db"]
reduced_cat = ["chronotype", "primary_app_category"]
feature_sets = {
    "A. Pre-sleep (all)": (pre_sleep_num, cat_cols),
    "B. Pre-sleep (reduced)": (reduced_num, reduced_cat),
    "C. + post-sleep, no total_sleep_hours": (
        pre_sleep_num + [c for c in post_sleep_num if c != "total_sleep_hours"], cat_cols),
    "D. + all post-sleep": (all_num, cat_cols),
}

def make_pipe(model, num_cols, cat_cols_):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols_),
    ])
    return Pipeline([("pre", pre), ("model", model)])

models = {
    "Majority baseline": DummyClassifier(strategy="prior"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                            class_weight="balanced", n_jobs=1, random_state=42),
    "HistGB (regularised)": HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=50,
        l2_regularization=1.0, class_weight="balanced", random_state=42),
}
qwk = make_scorer(cohen_kappa_score, weights="quadratic")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)

def evaluate(y, sets, label):
    rows = []
    for fs_name, (nc, cc) in sets.items():
        X = data[nc + cc]
        for m_name, model in models.items():
            res = cross_validate(make_pipe(model, nc, cc), X, y, cv=cv, n_jobs=-1,
                                 scoring={"macro_F1": "f1_macro", "QWK": qwk})
            for f, k in zip(res["test_macro_F1"], res["test_QWK"]):
                rows.append({"target": label, "features": fs_name, "model": m_name,
                             "macro_F1": f, "QWK": k})
    return pd.DataFrame(rows)

y3 = data["target3"].cat.codes
y4 = data["sleep_debt_category"].cat.codes

res3 = evaluate(y3, feature_sets, "3-class")
res4 = evaluate(y4, {k: feature_sets[k] for k in ["A. Pre-sleep (all)", "D. + all post-sleep"]},
                "4-class")
results = pd.concat([res3, res4])
summary = (results.groupby(["target", "features", "model"])[["macro_F1", "QWK"]]
           .agg(["mean", "std"]).round(3))
print(summary)

# Figure 9
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
for ax, metric in zip(axes, ["macro_F1", "QWK"]):
    sns.barplot(data=res3, x="model", y=metric, hue="features", errorbar="sd",
                capsize=0.1, ax=ax)
    ax.set_title(f"{metric} (3-class, mean ± sd over 10 folds)")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15); ax.set_ylim(0, 1.05)
axes[0].legend(title="Feature set", fontsize=7, loc="upper left")
axes[1].get_legend().remove()
fig.suptitle("Figure 9: Repeated-CV performance by model and feature set")
plt.tight_layout(); plt.show()

# Figure 10
nc, cc = feature_sets["A. Pre-sleep (all)"]
pred = cross_val_predict(make_pipe(models["Random Forest"], nc, cc), data[nc + cc], y3,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1)
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay.from_predictions(y3, pred, display_labels=ORDER3, normalize="true",
                                        cmap="Blues", values_format=".2f", ax=ax)
ax.set_title("Figure 10: Random Forest, pre-sleep features\n(row-normalised = per-class recall)")
plt.tight_layout(); plt.show()