
# ============================================================
# EXPLORATORY DATA ANALYSIS AND MACHINE LEARNING
# Target: sleep_debt_category
# Dataset: df (already loaded)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# ============================================================
# 1. INITIAL DATASET INSPECTION
# ============================================================

print("Dataset shape:", df.shape)

print("\nDataset information:")
print(df.info())

print("\nFirst five observations:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nDescriptive statistics:")
print(df.describe(include="all").T)

print("\nTarget class distribution:")
print(df["sleep_debt_category"].value_counts())

print("\nTarget class percentages:")
print(
    df["sleep_debt_category"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ============================================================
# FIGURE 1
# Target variable distribution
# ============================================================

target_counts = df["sleep_debt_category"].value_counts()

plt.figure(figsize=(9, 5))

ax = sns.countplot(
    data=df,
    x="sleep_debt_category",
    order=target_counts.index
)

plt.title("Figure 1: Distribution of Sleep Debt Categories")
plt.xlabel("Sleep Debt Category")
plt.ylabel("Number of Participants")

for container in ax.containers:
    ax.bar_label(container)

plt.tight_layout()
plt.show()


# ============================================================
# FIGURE 2
# Distributions of numeric features
# ============================================================

numeric_features = [
    "age",
    "bedtime_hour",
    "screen_time_before_bed_min",
    "screen_brightness_pct",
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
    "next_day_fatigue_score"
]

fig, axes = plt.subplots(4, 4, figsize=(19, 16))

for i, feature in enumerate(numeric_features):
    ax = axes[i // 4, i % 4]

    sns.histplot(
        data=df,
        x=feature,
        bins=30,
        kde=True,
        ax=ax
    )

    ax.set_title(feature.replace("_", " ").title())
    ax.set_xlabel("")

fig.suptitle(
    "Figure 2: Distributions of Numeric Features",
    fontsize=17,
    y=1.01
)

plt.tight_layout()
plt.show()


# ============================================================
# FIGURE 3
# Numeric features versus target variable
# ============================================================

selected_numeric_features = [
    "total_sleep_hours",
    "sleep_efficiency_pct",
    "next_day_fatigue_score",
    "sleep_onset_latency_min",
    "awakenings_count",
    "screen_time_before_bed_min",
    "caffeine_intake_mg",
    "physical_activity_min"
]

fig, axes = plt.subplots(4, 2, figsize=(16, 19))

for i, feature in enumerate(selected_numeric_features):
    ax = axes[i // 2, i % 2]

    sns.boxplot(
        data=df,
        x="sleep_debt_category",
        y=feature,
        order=["No Debt", "Mild", "Moderate", "Severe"],
        ax=ax
    )

    ax.set_title(
        f"{feature.replace('_', ' ').title()} vs Sleep Debt"
    )

    ax.set_xlabel("Sleep Debt Category")
    ax.tick_params(axis="x", rotation=15)

fig.suptitle(
    "Figure 3: Numeric Features Across Sleep Debt Categories",
    fontsize=17,
    y=1.01
)

plt.tight_layout()
plt.show()


# ============================================================
# FIGURE 4
# Categorical features versus target variable
# ============================================================

categorical_features = [
    "gender",
    "chronotype",
    "occupation",
    "primary_app_category",
    "blue_light_filter_on"
]

fig, axes = plt.subplots(3, 2, figsize=(17, 17))

for i, feature in enumerate(categorical_features):
    ax = axes[i // 2, i % 2]

    proportions = pd.crosstab(
        df[feature],
        df["sleep_debt_category"],
        normalize="index"
    )

    proportions = proportions.reindex(
        columns=["No Debt", "Mild", "Moderate", "Severe"],
        fill_value=0
    )

    proportions.plot(
        kind="bar",
        stacked=True,
        ax=ax
    )

    ax.set_title(
        f"{feature.replace('_', ' ').title()} vs Sleep Debt"
    )

    ax.set_xlabel(feature.replace("_", " ").title())
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1)
    ax.legend(title="Sleep Debt", bbox_to_anchor=(1.02, 1))

axes[2, 1].axis("off")

fig.suptitle(
    "Figure 4: Sleep Debt Distribution Across Categorical Features",
    fontsize=17,
    y=1.01
)

plt.tight_layout()
plt.show()


# ============================================================
# FIGURE 5
# Correlation matrix of numeric features
# ============================================================

correlation_matrix = df[numeric_features].corr(method="pearson")

plt.figure(figsize=(15, 12))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5
)

plt.title("Figure 5: Correlation Matrix of Numeric Features")
plt.tight_layout()
plt.show()


# ============================================================
# FIGURE 6
# Relationship between sleep duration and fatigue
# ============================================================

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=df,
    x="total_sleep_hours",
    y="next_day_fatigue_score",
    hue="sleep_debt_category",
    alpha=0.6,
    s=40
)

plt.title(
    "Figure 6: Total Sleep Hours vs Next-Day Fatigue"
)

plt.xlabel("Total Sleep Hours")
plt.ylabel("Next-Day Fatigue Score")
plt.legend(title="Sleep Debt Category")

plt.tight_layout()
plt.show()


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

# Create a separate copy to preserve the original DataFrame.

model_df = df.copy()

# Remove the unique participant identifier.
model_df = model_df.drop(columns=["user_id"])

# Convert clock-time variables into cyclical representations.

for feature in ["bedtime_hour", "caffeine_last_hour"]:

    model_df[feature + "_sin"] = np.sin(
        2 * np.pi * model_df[feature] / 24
    )

    model_df[feature + "_cos"] = np.cos(
        2 * np.pi * model_df[feature] / 24
    )

# Remove the original clock-time columns.
model_df = model_df.drop(
    columns=["bedtime_hour", "caffeine_last_hour"]
)

# ============================================================
# 3. PREVENT TARGET LEAKAGE
# ============================================================

# Main model: prospective prediction using information
# available before the sleep outcome is observed.
#
# Sleep outcome measurements and next-day fatigue are excluded.
# This avoids potentially using variables that define the target.

leakage_features = [
    "sleep_onset_latency_min",
    "total_sleep_hours",
    "rem_sleep_pct",
    "deep_sleep_pct",
    "awakenings_count",
    "sleep_efficiency_pct",
    "next_day_fatigue_score"
]

model_df = model_df.drop(columns=leakage_features)

# Separate predictors and target.

X = model_df.drop(columns=["sleep_debt_category"])
y = model_df["sleep_debt_category"]

print("\nModel feature columns:")
print(X.columns.tolist())

print("\nNumber of model features:", X.shape[1])


# ============================================================
# 4. IDENTIFY NUMERIC AND CATEGORICAL FEATURES
# ============================================================

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "bool", "category"]
).columns.tolist()

print("\nNumeric features:")
print(numeric_columns)

print("\nCategorical features:")
print(categorical_columns)


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True).round(3))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True).round(3))


# ============================================================
# 6. PREPROCESSING PIPELINE
# ============================================================

# Numeric features:
# Median imputation.

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

# Categorical features:
# Most-frequent imputation and one-hot encoding.

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

# Combine transformations.

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            numeric_columns
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_columns
        )
    ]
)


# ============================================================
# 7. RANDOM FOREST CLASSIFIER
# ============================================================

random_forest = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# Create complete machine learning pipeline.

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", random_forest)
    ]
)

# Train model.

model.fit(X_train, y_train)

print("\nRandom Forest training completed.")


# ============================================================
# 8. MODEL PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:          {accuracy:.4f}")
print(f"Macro F1-score:    {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["No Debt", "Mild", "Moderate", "Severe"],
        zero_division=0
    )
)


# ============================================================
# FIGURE 7
# Confusion matrix
# ============================================================

class_order = ["No Debt", "Mild", "Moderate", "Severe"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_order
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_order
)

fig, ax = plt.subplots(figsize=(9, 7))

disp.plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)

plt.title("Figure 7: Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()


# ============================================================
# FIGURE 8
# Random Forest feature importance
# ============================================================

# Retrieve feature names after preprocessing.

transformed_feature_names = (
    model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_values = (
    model.named_steps["classifier"]
    .feature_importances_
)

feature_importance = pd.DataFrame({
    "Feature": transformed_feature_names,
    "Importance": importance_values
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

top_features = feature_importance.head(15)

plt.figure(figsize=(11, 8))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Figure 8: Top 15 Random Forest Feature Importances")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")

plt.tight_layout()
plt.show()


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Dataset observations:", len(df))
print("Original dataset features:", df.shape[1])
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

print("Target classes:", y.nunique())

print("\nRecommended model: Random Forest Classifier")
print("Primary evaluation metric: Macro F1-score")

print("\nFinal Macro F1-score:", round(macro_f1, 4))

print("\nTop 10 predictive features:")
print(feature_importance.head(10).to_string(index=False))
