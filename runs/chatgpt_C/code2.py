
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    RepeatedStratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    balanced_accuracy_score,
    accuracy_score
)

from sklearn.inspection import permutation_importance


# ==================================================
# 1. INITIAL DATA INSPECTION
# ==================================================

sns.set_theme(style="whitegrid", palette="Set2")

TARGET = "sleep_debt_category"

CLASS_ORDER = [
    "Mild",
    "Moderate",
    "No Debt",
    "Severe"
]

print("Dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df[TARGET].value_counts())

print("\nTarget percentages:")
print(df[TARGET].value_counts(normalize=True) * 100)

print("\nDuplicate rows:", df.duplicated().sum())


# ==================================================
# FIGURE 1: TARGET DISTRIBUTION
# ==================================================

# Figure 1

plt.figure(figsize=(9, 5))

ax = sns.countplot(
    data=df,
    x=TARGET,
    order=CLASS_ORDER
)

for bar in ax.patches:

    count = int(bar.get_height())
    percentage = count / len(df) * 100

    ax.annotate(
        f"{count}\n({percentage:.1f}%)",
        (
            bar.get_x() + bar.get_width() / 2,
            bar.get_height()
        ),
        ha="center",
        va="bottom"
    )

plt.title("Figure 1: Distribution of Sleep Debt Categories")
plt.xlabel("Sleep Debt Category")
plt.ylabel("Number of Participants")

plt.tight_layout()
plt.show()


# ==================================================
# FIGURE 2: NUMERICAL FEATURES VS TARGET
# ==================================================

# Figure 2

numeric_features = [
    "total_sleep_hours",
    "sleep_efficiency_pct",
    "sleep_onset_latency_min",
    "next_day_fatigue_score",
    "awakenings_count",
    "caffeine_intake_mg"
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 10)
)

for ax, feature in zip(axes.flatten(), numeric_features):

    sns.boxplot(
        data=df,
        x=TARGET,
        y=feature,
        order=CLASS_ORDER,
        ax=ax
    )

    ax.set_title(f"{feature} vs Sleep Debt")
    ax.set_xlabel("Sleep Debt Category")
    ax.tick_params(axis="x", rotation=20)

plt.suptitle(
    "Figure 2: Numerical Features Across Sleep Debt Categories",
    fontsize=15
)

plt.tight_layout()
plt.show()


# ==================================================
# FIGURE 3: CATEGORICAL FEATURES VS TARGET
# ==================================================

# Figure 3

categorical_features = [
    "chronotype",
    "occupation",
    "primary_app_category",
    "blue_light_filter_on"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 11)
)

for ax, feature in zip(
    axes.flatten(),
    categorical_features
):

    proportions = pd.crosstab(
        df[feature],
        df[TARGET],
        normalize="index"
    ).reindex(columns=CLASS_ORDER, fill_value=0)

    proportions.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        colormap="Set2"
    )

    ax.set_title(f"{feature} vs Sleep Debt")
    ax.set_xlabel(feature)
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=25
    )

    ax.legend(
        title=TARGET,
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

plt.suptitle(
    "Figure 3: Sleep Debt Distribution Across Categorical Features",
    fontsize=15
)

plt.tight_layout()
plt.show()


# ==================================================
# FIGURE 4: SPEARMAN CORRELATION HEATMAP
# ==================================================

# Figure 4

correlation_df = df.select_dtypes(
    include=np.number
).drop(
    columns=["user_id", "bedtime_hour"],
    errors="ignore"
).copy()

# Represent bedtime as a cyclical variable.
correlation_df["bedtime_sin"] = np.sin(
    2 * np.pi * df["bedtime_hour"] / 24
)

correlation_df["bedtime_cos"] = np.cos(
    2 * np.pi * df["bedtime_hour"] / 24
)

correlation_matrix = correlation_df.corr(
    method="spearman"
)

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    linewidths=0.4
)

plt.title(
    "Figure 4: Spearman Correlation Between Numerical Features"
)

plt.tight_layout()
plt.show()


# ==================================================
# FIGURE 5: FEATURE DISTRIBUTIONS
# ==================================================

# Figure 5

separation_features = [
    "total_sleep_hours",
    "sleep_efficiency_pct",
    "next_day_fatigue_score",
    "sleep_onset_latency_min"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, feature in zip(
    axes.flatten(),
    separation_features
):

    # Boxplots show the distributions and medians.
    sns.boxplot(
        data=df,
        x=TARGET,
        y=feature,
        order=CLASS_ORDER,
        showfliers=False,
        ax=ax
    )

    # Show the individual Severe observations.
    severe_data = df[df[TARGET] == "Severe"]

    sns.stripplot(
        data=severe_data,
        x=TARGET,
        y=feature,
        order=CLASS_ORDER,
        color="black",
        jitter=0.15,
        size=4,
        ax=ax
    )

    ax.set_title(f"Distribution of {feature}")
    ax.set_xlabel("Sleep Debt Category")
    ax.tick_params(axis="x", rotation=20)

plt.suptitle(
    "Figure 5: Feature Distributions Across Sleep Debt Categories",
    fontsize=15
)

plt.tight_layout()
plt.show()


# ==================================================
# 2. FEATURE ENGINEERING
# ==================================================

model_df = df.copy()

# Remove participant identifier.
model_df = model_df.drop(
    columns=["user_id"],
    errors="ignore"
)

# Cyclical encoding of bedtime.
model_df["bedtime_sin"] = np.sin(
    2 * np.pi * model_df["bedtime_hour"] / 24
)

model_df["bedtime_cos"] = np.cos(
    2 * np.pi * model_df["bedtime_hour"] / 24
)

model_df = model_df.drop(
    columns=["bedtime_hour"]
)

X = model_df.drop(columns=[TARGET])
y = model_df[TARGET]

# Identify feature types.
categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=np.number
).columns.tolist()


# ==================================================
# 3. TRAIN-TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())


# ==================================================
# 4. MODEL PIPELINE
# ==================================================

def create_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            ),
            (
                "numerical",
                "passthrough",
                numerical_columns
            )
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )


# ==================================================
# 5. TRAIN FULL RANDOM FOREST MODEL
# ==================================================

model = create_model()

model.fit(
    X_train,
    y_train
)

y_pred = model.predict(X_test)


# ==================================================
# 6. MODEL EVALUATION
# ==================================================

print("\nFULL MODEL EVALUATION")

print(
    "Accuracy:",
    round(accuracy_score(y_test, y_pred), 4)
)

print(
    "Macro F1:",
    round(
        f1_score(
            y_test,
            y_pred,
            average="macro"
        ),
        4
    )
)

print(
    "Balanced Accuracy:",
    round(
        balanced_accuracy_score(y_test, y_pred),
        4
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
        zero_division=0
    )
)


# ==================================================
# FIGURE 6: CONFUSION MATRIX
# ==================================================

# Figure 6

fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=CLASS_ORDER,
    cmap="Blues",
    values_format="d",
    ax=ax
)

ax.set_title(
    "Figure 6: Random Forest Confusion Matrix"
)

plt.tight_layout()
plt.show()


# ==================================================
# FIGURE 7: PERMUTATION FEATURE IMPORTANCE
# ==================================================

# Figure 7

permutation = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": permutation.importances_mean,
    "Std": permutation.importances_std
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).head(15)

plt.figure(figsize=(11, 7))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title(
    "Figure 7: Top 15 Permutation Feature Importances"
)

plt.xlabel("Mean Decrease in Macro F1")
plt.ylabel("Feature")

plt.tight_layout()
plt.show()


# ==================================================
# 7. STRATIFIED CROSS-VALIDATION
# ==================================================

print("\nREPEATED STRATIFIED CROSS-VALIDATION")

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=2,
    random_state=42
)

cv_scores = cross_val_score(
    create_model(),
    X,
    y,
    cv=cv,
    scoring="f1_macro",
    n_jobs=1
)

print(
    "Cross-validation Macro F1 scores:",
    np.round(cv_scores, 4)
)

print(
    "Mean Macro F1:",
    round(cv_scores.mean(), 4)
)

print(
    "Standard deviation:",
    round(cv_scores.std(), 4)
)


# ==================================================
# 8. TARGET LEAKAGE INVESTIGATION
# ==================================================

# These variables are candidates for investigation,
# not confirmed examples of target leakage.
#
# Their removal is a diagnostic experiment.
# The target-generation methodology must be checked.

potentially_derived_features = [
    "total_sleep_hours",
    "sleep_efficiency_pct",
    "next_day_fatigue_score"
]

X_reduced = X.drop(
    columns=potentially_derived_features,
    errors="ignore"
)

reduced_categorical = X_reduced.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

reduced_numerical = X_reduced.select_dtypes(
    include=np.number
).columns.tolist()


def create_reduced_model():

    reduced_preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                reduced_categorical
            ),
            (
                "numerical",
                "passthrough",
                reduced_numerical
            )
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", reduced_preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )


X_train_reduced = X_train.drop(
    columns=potentially_derived_features,
    errors="ignore"
)

X_test_reduced = X_test.drop(
    columns=potentially_derived_features,
    errors="ignore"
)

reduced_model = create_reduced_model()

reduced_model.fit(
    X_train_reduced,
    y_train
)

reduced_pred = reduced_model.predict(
    X_test_reduced
)

print("\nREDUCED MODEL: TARGET LEAKAGE DIAGNOSTIC")

print(
    "Accuracy:",
    round(
        accuracy_score(y_test, reduced_pred),
        4
    )
)

print(
    "Macro F1:",
    round(
        f1_score(
            y_test,
            reduced_pred,
            average="macro"
        ),
        4
    )
)

print(
    "Balanced Accuracy:",
    round(
        balanced_accuracy_score(y_test, reduced_pred),
        4
    )
)

print("\nReduced Model Classification Report:")

print(
    classification_report(
        y_test,
        reduced_pred,
        labels=CLASS_ORDER,
        zero_division=0
    )
)


# ==================================================
# 9. FINAL SUMMARY
# ==================================================

print("\nFINAL SUMMARY")

print("Baseline model: Random Forest Classifier")

print(
    "Baseline Macro F1:",
    round(
        f1_score(
            y_test,
            y_pred,
            average="macro"
        ),
        4
    )
)

print(
    "Baseline Balanced Accuracy:",
    round(
        balanced_accuracy_score(y_test, y_pred),
        4
    )
)

print(
    "Cross-validation Macro F1:",
    round(cv_scores.mean(), 4)
)

print(
    "Severe class test observations:",
    int((y_test == "Severe").sum())
)

print(
    "Severe class correctly identified:",
    int(
        (
            (y_test == "Severe") &
            (y_pred == "Severe")
        ).sum()
    )
)
