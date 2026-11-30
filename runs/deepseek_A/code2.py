import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, balanced_accuracy_score)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

target = "sleep_debt_category"
order = ["No Debt", "Mild", "Moderate", "Severe"]
df[target] = pd.Categorical(df[target], categories=order, ordered=True)

print(df[target].value_counts(normalize=True).reindex(order))

# ---------------------------------------------------------------
# Figure 1: Target distribution (bar + log-scale bar, no pie)
# ---------------------------------------------------------------
# Figure 1
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
counts = df[target].value_counts().reindex(order)

axes[0].bar(order, counts.values, color=sns.color_palette("viridis", 4))
axes[0].set_title("Sleep Debt Category Counts")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 40, str(v), ha="center")

axes[1].barh(order[::-1], counts.values[::-1],
             color=sns.color_palette("viridis", 4)[::-1])
axes[1].set_xscale("log")
axes[1].set_title("Same Counts, Log Scale (Severe = 25)")
axes[1].set_xlabel("Count (log scale)")
for i, v in enumerate(counts.values[::-1]):
    axes[1].text(v * 1.15, i, str(v), va="center")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 2: Numeric features vs target (unchanged)
# ---------------------------------------------------------------
# Figure 2
key_numeric = ["total_sleep_hours", "next_day_fatigue_score",
               "sleep_efficiency_pct", "sleep_onset_latency_min",
               "awakenings_count", "screen_time_before_bed_min",
               "caffeine_intake_mg", "ambient_noise_db"]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for ax, col in zip(axes.ravel(), key_numeric):
    sns.boxplot(data=df, x=target, y=col, order=order, ax=ax,
                palette="viridis")
    ax.set_title(col); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
plt.suptitle("Numeric Features by Sleep Debt Category", y=1.02)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 3: Correlation heatmap (unchanged)
# ---------------------------------------------------------------
# Figure 3
num_cols = df.select_dtypes(include=[np.number]).columns.drop("user_id").tolist()
plt.figure(figsize=(14, 11))
sns.heatmap(df[num_cols].corr(method="spearman"), cmap="coolwarm",
            center=0, square=True, cbar_kws={"shrink": .7})
plt.title("Spearman Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 4: Violin plots (unchanged)
# ---------------------------------------------------------------
# Figure 4
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.violinplot(data=df, x=target, y="total_sleep_hours", order=order,
               ax=axes[0], palette="viridis", cut=0)
axes[0].set_title("Total Sleep Hours by Category")
sns.violinplot(data=df, x=target, y="next_day_fatigue_score", order=order,
               ax=axes[1], palette="viridis", cut=0)
axes[1].set_title("Next-Day Fatigue by Category")
for ax in axes:
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 5: Categorical features vs target (unchanged)
# ---------------------------------------------------------------
# Figure 5
cat_to_plot = ["chronotype", "occupation", "primary_app_category", "gender"]
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for ax, col in zip(axes.ravel(), cat_to_plot):
    ct = pd.crosstab(df[col], df[target], normalize="index").reindex(columns=order)
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis",
            edgecolor="white")
    ax.set_title(f"{col} (normalized within category)")
    ax.set_ylabel("Proportion"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Sleep Debt", fontsize=8, loc="upper right")
plt.suptitle("Categorical Features vs Sleep Debt Category", y=1.01)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 6: REVISED - normalized blue-light-filter proportions only
# (gender subplot dropped: flat in Figure 5; raw counts misleading
#  under 0.3% Severe; normalized proportion is more informative)
# ---------------------------------------------------------------
# Figure 6
bl = pd.crosstab(df["blue_light_filter_on"], df[target], normalize="index")\
       .reindex(columns=order)
ax = bl.plot(kind="bar", stacked=True, figsize=(7, 5),
             colormap="viridis", edgecolor="white")
ax.set_title("Blue Light Filter ON/OFF (normalized proportions)")
ax.set_ylabel("Proportion within filter state")
ax.set_xlabel("blue_light_filter_on")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Sleep Debt", loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 7: Scatter relationships (unchanged)
# ---------------------------------------------------------------
# Figure 7
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.scatterplot(data=df.sample(2500, random_state=0),
                x="screen_time_before_bed_min", y="total_sleep_hours",
                hue=target, hue_order=order, palette="viridis",
                alpha=0.5, ax=axes[0])
axes[0].set_title("Screen Time vs Total Sleep")
sns.scatterplot(data=df.sample(2500, random_state=0),
                x="caffeine_intake_mg", y="sleep_onset_latency_min",
                hue=target, hue_order=order, palette="viridis",
                alpha=0.5, ax=axes[1])
axes[1].set_title("Caffeine vs Sleep Onset Latency")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Figure 8: Pairplot (unchanged)
# ---------------------------------------------------------------
# Figure 8
pair_cols = ["total_sleep_hours", "sleep_efficiency_pct",
             "next_day_fatigue_score", "sleep_onset_latency_min",
             "awakenings_count", target]
sns.pairplot(df[pair_cols].sample(2000, random_state=0),
             hue=target, hue_order=order, palette="viridis",
             corner=True, plot_kws={"alpha": 0.4, "s": 12})
plt.suptitle("Pairplot of Strongest Features by Category", y=1.02)
plt.show()

# ---------------------------------------------------------------
# Modeling: RF with training-only oversampling for Severe
# ---------------------------------------------------------------
X = df.drop(columns=[target, "user_id"])
y = df[target].astype(str)

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
bool_features = X.select_dtypes(include=["bool"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("bool", "passthrough", bool_features),
])

# ---- CV comparison (unchanged model set; no multi_class arg) ----
models = {
    "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=300, random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", model)])
    f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
    ba = cross_val_score(pipe, X, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
    print(f"{name:22s} | macro-F1 = {f1.mean():.4f} ± {f1.std():.4f} | "
          f"BalancedAcc = {ba.mean():.4f} ± {ba.std():.4f}")

# ---- Train/test, then random-oversample Severe in the TRAINING set only ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

rng = np.random.RandomState(42)
severe_idx = y_train.index[y_train == "Severe"]
# bring Severe up to ~500 in training (mild oversampling, not full balance)
target_n = 500
if len(severe_idx) > 0 and len(severe_idx) < target_n:
    extra = rng.choice(severe_idx, size=target_n - len(severe_idx), replace=True)
    X_train = pd.concat([X_train, X_train.loc[extra]])
    y_train = pd.concat([y_train, y_train.loc[extra]])
print("\nTraining class counts after Severe oversampling:")
print(y_train.value_counts())

best_pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                   n_jobs=-1, random_state=42))
])
best_pipe.fit(X_train, y_train)
y_pred = best_pipe.predict(X_test)

print("\nClassification report (RF + Severe oversampling, test set):")
print(classification_report(y_test, y_pred, zero_division=0))
print("Severe F1:", f1_score(y_test, y_pred, labels=["Severe"],
                             average="macro", zero_division=0))

# Figure 9: Confusion matrix (updated)
# Figure 9
cm = confusion_matrix(y_test, y_pred, labels=order)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=order, yticklabels=order)
plt.title("Random Forest (Severe-oversampled) – Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Figure 10: Feature importances (unchanged)
# Figure 10
rf = best_pipe.named_steps["clf"]
prep = best_pipe.named_steps["prep"]
importances = pd.Series(rf.feature_importances_,
                        index=prep.get_feature_names_out())\
                .sort_values(ascending=False).head(20)
plt.figure(figsize=(10, 7))
importances[::-1].plot(kind="barh", color="teal")
plt.title("Top 20 Feature Importances – Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()