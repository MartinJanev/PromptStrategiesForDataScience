
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. Initial inspection
# ==========================================

print("Dataset shape:", df.shape)
print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe(include="all"))

target = "sleep_debt_category"

print("\nTarget distribution:")
print(df[target].value_counts())

print("\nTarget percentages:")
print(df[target].value_counts(normalize=True) * 100)


# ==========================================
# Figure 1 - Target variable distribution
# ==========================================

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x=target,
    order=df[target].value_counts().index
)

plt.title("Figure 1: Distribution of Sleep Debt Categories")
plt.xlabel("Sleep Debt Category")
plt.ylabel("Number of Participants")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()


# ==========================================
# Figure 2 - Target variable proportions
# ==========================================

target_proportions = (
    df[target]
    .value_counts(normalize=True)
    .mul(100)
)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=target_proportions.index,
    y=target_proportions.values
)

plt.title("Figure 2: Proportion of Sleep Debt Categories")
plt.xlabel("Sleep Debt Category")
plt.ylabel("Percentage (%)")

for i, value in enumerate(target_proportions.values):
    plt.text(i, value + 0.5, f"{value:.1f}%", ha="center")

plt.tight_layout()
plt.show()


# ==========================================
# Figure 3 - Numerical features vs target
# ==========================================

numeric_features = [
    "age",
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

fig, axes = plt.subplots(
    5, 3,
    figsize=(18, 22)
)

axes = axes.flatten()

for i, feature in enumerate(numeric_features):

    sns.boxplot(
        data=df,
        x=target,
        y=feature,
        ax=axes[i],
        showfliers=False
    )

    axes[i].set_title(feature)
    axes[i].set_xlabel("Sleep Debt Category")
    axes[i].tick_params(axis="x", rotation=25)

plt.suptitle(
    "Figure 3: Numerical Features vs Sleep Debt Category",
    fontsize=16,
    y=1.002
)

plt.tight_layout()
plt.show()


# ==========================================
# Figure 4 - Categorical features vs target
# ==========================================

categorical_features = [
    "gender",
    "chronotype",
    "occupation",
    "primary_app_category",
    "blue_light_filter_on"
]

fig, axes = plt.subplots(
    3, 2,
    figsize=(16, 16)
)

axes = axes.flatten()

for i, feature in enumerate(categorical_features):

    proportions = pd.crosstab(
        df[feature],
        df[target],
        normalize="index"
    )

    proportions.plot(
        kind="bar",
        stacked=True,
        ax=axes[i],
        colormap="viridis"
    )

    axes[i].set_title(f"{feature} vs Sleep Debt Category")
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel("Proportion")
    axes[i].legend(
        title="Sleep Debt Category",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    axes[i].tick_params(axis="x", rotation=30)

axes[-1].axis("off")

plt.suptitle(
    "Figure 4: Categorical Features vs Sleep Debt Category",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ==========================================
# Figure 5 - Numerical correlation heatmap
# ==========================================

correlation_features = numeric_features

correlation_matrix = df[
    correlation_features
].corr(method="pearson")

plt.figure(figsize=(15, 11))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5
)

plt.title("Figure 5: Correlation Matrix of Numerical Features")
plt.tight_layout()
plt.show()


# ==========================================
# 2. Machine learning preparation
# ==========================================

# Exclude identifier and target from predictors
X = df.drop(
    columns=["user_id", target]
)

y = df[target]

# Identify categorical and numerical columns
categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=np.number
).columns.tolist()

print("\nCategorical features:", categorical_columns)
print("Numerical features:", numerical_columns)

# Preprocessing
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

# Random Forest classifier
rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Complete pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf_model)
    ]
)


# ==========================================
# 3. Train-test split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. Model training
# ==========================================

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)


# ==========================================
# 5. Model evaluation
# ==========================================

print("\nMODEL EVALUATION")

print(
    "Accuracy:",
    accuracy_score(y_test, y_pred)
)

print(
    "Macro F1-score:",
    f1_score(
        y_test,
        y_pred,
        average="macro"
    )
)

print(
    "Weighted F1-score:",
    f1_score(
        y_test,
        y_pred,
        average="weighted"
    )
)

print(
    "Balanced Accuracy:",
    balanced_accuracy_score(y_test, y_pred)
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# Figure 6 - Confusion matrix
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues",
    ax=ax,
    colorbar=False
)

ax.set_title("Figure 6: Random Forest Confusion Matrix")

plt.tight_layout()
plt.show()
