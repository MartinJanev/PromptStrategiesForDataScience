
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
# 1. INITIAL DATA INSPECTION
# ==========================================

target = "sleep_debt_category"

print("Dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df[target].value_counts())

print("\nTarget percentages:")
print(df[target].value_counts(normalize=True) * 100)

# ==========================================
# FIGURE 1 - TARGET DISTRIBUTION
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
# FIGURE 2 - TARGET PROPORTIONS
# ==========================================

target_proportions = (
    df[target].value_counts(normalize=True) * 100
)

plt.figure(figsize=(9, 5))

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
# FIGURE 3 - NUMERICAL FEATURES VS TARGET
# ==========================================

# Time variables are excluded here because
# they require circular representation.

numeric_features = [
    "age",
    "screen_time_before_bed_min",
    "screen_brightness_pct",
    "caffeine_intake_mg",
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

axes[-1].axis("off")

plt.suptitle(
    "Figure 3: Numerical Features vs Sleep Debt Category",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ==========================================
# FIGURE 4 - CATEGORICAL FEATURES VS TARGET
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
# 2. CYCLICAL FEATURE ENGINEERING
# ==========================================

# Create a separate dataset for correlation analysis.

df_eda = df.copy()

time_features = [
    "bedtime_hour",
    "caffeine_last_hour"
]

for feature in time_features:

    radians = 2 * np.pi * df_eda[feature] / 24

    df_eda[f"{feature}_sin"] = np.sin(radians)
    df_eda[f"{feature}_cos"] = np.cos(radians)

# Remove original time columns from correlation analysis.
df_eda.drop(
    columns=time_features,
    inplace=True
)

# ==========================================
# FIGURE 5 - CORRELATION HEATMAP
# ==========================================

correlation_features = [
    col for col in df_eda.select_dtypes(
        include=np.number
    ).columns
    if col != "user_id"
]

correlation_matrix = df_eda[
    correlation_features
].corr()

plt.figure(figsize=(17, 12))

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
# 3. MODEL PREPARATION
# ==========================================

# Create model dataset.
X = df.drop(
    columns=["user_id", target]
).copy()

y = df[target]

# Cyclical encoding of time features.
for feature in time_features:

    radians = 2 * np.pi * X[feature] / 24

    X[f"{feature}_sin"] = np.sin(radians)
    X[f"{feature}_cos"] = np.cos(radians)

# Remove original time columns.
X.drop(
    columns=time_features,
    inplace=True
)

# Identify categorical and numerical columns.
categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=np.number
).columns.tolist()

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)


# ==========================================
# 4. PREPROCESSING
# ==========================================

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


# ==========================================
# 5. RANDOM FOREST MODEL
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf_model)
    ]
)


# ==========================================
# 6. STRATIFIED TRAIN-TEST SPLIT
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

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# ==========================================
# 7. MODEL TRAINING
# ==========================================

model.fit(X_train, y_train)

y_pred = model.predict(X_test)


# ==========================================
# 8. MODEL EVALUATION
# ==========================================

print("\n========== MODEL EVALUATION ==========")

print(
    "Accuracy:",
    accuracy_score(y_test, y_pred)
)

print(
    "Macro F1-score:",
    f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )
)

print(
    "Weighted F1-score:",
    f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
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
# FIGURE 6 - CONFUSION MATRIX
# ==========================================

fig, ax = plt.subplots(figsize=(9, 7))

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


# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

# Extract feature names after preprocessing.

feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(importance_df.head(15).to_string(index=False))


# ==========================================
# FIGURE 7 - FEATURE IMPORTANCE
# ==========================================

top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(11, 7))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Figure 7: Top 15 Random Forest Feature Importances")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")

plt.tight_layout()
plt.show()
