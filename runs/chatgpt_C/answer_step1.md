The uploaded material specifies the EDA task and provides the dataset's schema, summary statistics, and sample observations. The actual `df` is assumed to be available in your notebook, as specified in the task.

Below is a complete EDA approach, including five analytical questions, visualizations, self-critique, improvements, and a final executable Python implementation.

## **1. Analytical questions**

I would investigate the following five questions:

1\. **How is&#x20;**`sleep_debt_category`**&#x20;distributed?** Are the classes balanced, or is there a class imbalance that could affect model performance?

2\. **Which numerical sleep-related and lifestyle features are most strongly associated with sleep debt?** In particular, how do total sleep hours, sleep efficiency, sleep latency, fatigue, caffeine intake, and awakenings differ across categories?

3\. **Do categorical lifestyle characteristics influence sleep debt?** Are certain chronotypes, occupations, app categories, or blue-light filter usage associated with different sleep debt distributions?

4\. **What relationships and potential multicollinearity exist between numerical features?** Are there groups of highly correlated variables that could introduce redundancy into the model?

5\. **Can we identify useful patterns that distinguish sleep debt categories?** Which numerical features provide the strongest separation between categories?

## **2. Visualizations and interpretation**

### **Figure 1 – Target distribution**

Question 1

A count plot of `sleep_debt_category` will show the number of observations belonging to each class.

Based on the provided summary statistics, Mild is the most frequent category, with 4,393 observations. This suggests that class imbalance should be investigated rather than assumed to be severe.

### **Figure 2 – Numerical features versus target**

Question 2

Boxplots will compare numerical feature distributions across sleep debt categories.

The most important variables to investigate are:

- `total_sleep_hours`
- `sleep_efficiency_pct`
- `sleep_onset_latency_min`
- `next_day_fatigue_score`
- `awakenings_count`
- `caffeine_intake_mg`

These features may reveal differences in sleep quality and lifestyle between categories.

### **Figure 3 – Categorical features versus target**

Question 3

Stacked percentage bar charts will compare the proportions of sleep debt categories across:

- Chronotype
- Occupation
- Primary app category
- Blue-light filter usage

Using proportions instead of raw counts makes comparisons more meaningful when categories have different sample sizes.

### **Figure 4 – Numerical feature relationships**

Question 4

A correlation heatmap will help identify relationships between numerical variables.

For example, `total_sleep_hours` and `sleep_efficiency_pct` may have a relationship with fatigue and awakenings. Highly correlated predictors could indicate redundant information.

### **Figure 5 – Feature separation**

Question 5

A set of violin plots will examine how selected numerical features distinguish the four target categories.

This complements boxplots by revealing distribution shapes, overlapping observations, and potentially nonlinear patterns.

## **3. Model recommendation**

Recommended model: Random Forest Classifier

I recommend a **Random Forest Classifier** as the initial model.

Reasons:

- It captures nonlinear relationships.
- It can model interactions between lifestyle and sleep-related features.
- It does not require numerical feature standardization.
- It supports feature importance analysis.
- It is relatively robust to outliers and different feature scales.

Categorical features should be encoded using one-hot encoding, while numerical features can pass through unchanged.

**Evaluation metric: Macro F1-score.**

The target contains four classes: No Debt, Mild, Moderate, and Severe.

Macro F1 calculates the F1-score independently for each class and takes their unweighted average. This prevents the most frequent class from dominating the evaluation.

I would additionally report:

- Confusion matrix.
- Classification report.
- Balanced accuracy.

An important consideration: `total_sleep_hours`, `sleep_efficiency_pct`, and `next_day_fatigue_score` might be closely related to how the target was constructed. If the target was derived directly from these variables, the model could experience target leakage or simply learn the target-generation rules. This needs investigation before interpreting predictive performance.

## **4. Self-critique and improvements**

| Figure / decision | Potential problem                                          | Improvement applied                                                      |
| ----------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------ |
| Figure 1          | Raw counts hide relative class imbalance.                  | Include percentages above bars.                                          |
| Figure 2          | Extreme values can compress boxplots.                      | Use readable, consistent axis formatting and show outliers.              |
| Figure 3          | Raw counts are misleading across differently sized groups. | Normalize each categorical group to 100%.                                |
| Figure 4          | Including `user_id` creates meaningless correlations.      | Exclude identifiers and use only numerical predictors.                   |
| Figure 5          | Violin plots can hide small sample distributions.          | Overlay boxplots and use a limited set of relevant features.             |
| Random Forest     | Default parameters may favor majority classes.             | Use stratified splitting and evaluate macro F1.                          |
| Evaluation        | Accuracy can hide poor minority-class performance.         | Include macro F1, balanced accuracy, and a confusion matrix.             |
| Feature selection | Including identifiers can introduce artificial patterns.   | Exclude `user_id`.                                                       |
| Data leakage      | Sleep variables might directly determine the target.       | Explicitly document this limitation and investigate target construction. |

One additional consideration is that `bedtime_hour` is cyclical. For example, 23:00 and 01:00 are only two hours apart, despite their numerical difference being 22. I would transform it into sine and cosine components.

## **5. Final Python code**

The following implementation assumes that `df` is already loaded. It uses only pandas, numpy, matplotlib, seaborn, and scikit-learn.

```python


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
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    balanced_accuracy_score,
    accuracy_score
)

# General visualization settings
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.figsize"] = (11, 6)

TARGET = "sleep_debt_category"

# --------------------------------------------------
# Initial data inspection
# --------------------------------------------------

print("Dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df[TARGET].value_counts())

print("\nTarget distribution (%):")
print(df[TARGET].value_counts(normalize=True) * 100)

print("\nDuplicate rows:", df.duplicated().sum())


# ==================================================
# Figure 1: Target distribution
# ==================================================

# Figure 1
plt.figure(figsize=(9, 5))

ax = sns.countplot(
    data=df,
    x=TARGET,
    order=df[TARGET].value_counts().index
)

total = len(df)

for bar in ax.patches:
    count = int(bar.get_height())
    percentage = count / total * 100

    ax.annotate(
        f"{count}\n({percentage:.1f}%)",
        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
        ha="center",
        va="bottom"
    )

plt.title("Figure 1: Distribution of Sleep Debt Categories")
plt.xlabel("Sleep Debt Category")
plt.ylabel("Number of Participants")
plt.tight_layout()
plt.show()


# ==================================================
# Figure 2: Numerical features versus target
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
        ax=ax,
        showfliers=True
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
# Figure 3: Categorical features versus target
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

for ax, feature in zip(axes.flatten(), categorical_features):

    proportions = pd.crosstab(
        df[feature],
        df[TARGET],
        normalize="index"
    )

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
    ax.tick_params(axis="x", rotation=25)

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
# Figure 4: Numerical feature correlation
# ==================================================

# Figure 4
correlation_features = df.select_dtypes(
    include=np.number
).drop(
    columns=["user_id"],
    errors="ignore"
)

correlation_matrix = correlation_features.corr(
    method="spearman"
)

plt.figure(figsize=(15, 11))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    linewidths=0.4,
    square=True
)

plt.title(
    "Figure 4: Spearman Correlation Between Numerical Features"
)

plt.tight_layout()
plt.show()


# ==================================================
# Figure 5: Feature separation across target classes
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

for ax, feature in zip(axes.flatten(), separation_features):

    sns.violinplot(
        data=df,
        x=TARGET,
        y=feature,
        inner=None,
        cut=0,
        ax=ax
    )

    sns.boxplot(
        data=df,
        x=TARGET,
        y=feature,
        width=0.18,
        showfliers=False,
        color="white",
        ax=ax
    )

    ax.set_title(f"Distribution of {feature}")
    ax.set_xlabel("Sleep Debt Category")
    ax.tick_params(axis="x", rotation=20)

plt.suptitle(
    "Figure 5: Distribution and Separation of Important Features",
    fontsize=15
)

plt.tight_layout()
plt.show()


# ==================================================
# Machine Learning: Feature Engineering
# ==================================================

# Work on a separate copy
model_df = df.copy()

# Remove identifier because it has no meaningful
# predictive interpretation.
model_df = model_df.drop(
    columns=["user_id"],
    errors="ignore"
)

# Handle cyclical bedtime information.
# 0 and 24 represent the same time.
model_df["bedtime_sin"] = np.sin(
    2 * np.pi * model_df["bedtime_hour"] / 24
)

model_df["bedtime_cos"] = np.cos(
    2 * np.pi * model_df["bedtime_hour"] / 24
)

model_df = model_df.drop(
    columns=["bedtime_hour"]
)

# Separate predictors and target
X = model_df.drop(columns=[TARGET])
y = model_df[TARGET]

# Identify categorical and numerical features
categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=np.number
).columns.tolist()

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

# Random Forest pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# ==================================================
# Train-Test Split
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))


# ==================================================
# Model Training
# ==================================================

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)


# ==================================================
# Model Evaluation
# ==================================================

print("\nMODEL EVALUATION")

print(
    "\nAccuracy:",
    round(accuracy_score(y_test, y_pred), 4)
)

print(
    "Macro F1-score:",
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
        zero_division=0
    )
)


# ==================================================
# Figure 6: Confusion Matrix
# ==================================================

# Figure 6
fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues",
    values_format="d",
    ax=ax
)

ax.set_title("Figure 6: Random Forest Confusion Matrix")

plt.tight_layout()
plt.show()


# ==================================================
# Figure 7: Feature Importance
# ==================================================

# Figure 7
rf = model.named_steps["classifier"]

feature_names = (
    model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf.feature_importances_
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
    "Figure 7: Top 15 Random Forest Feature Importances"
)

plt.xlabel("Feature Importance")
plt.ylabel("Feature")

plt.tight_layout()
plt.show()


# ==================================================
# Final Summary
# ==================================================

print("\nFINAL SUMMARY")

print("Recommended model: Random Forest Classifier")
print("Primary evaluation metric: Macro F1-score")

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

print(
    "\nTarget class distribution:\n",
    y.value_counts(normalize=True).round(3)
)

```

## **6. Final methodological considerations**

There are three important points to consider before treating the resulting model as reliable.

1\. **Potential target leakage:** If `sleep_debt_category` is calculated using sleep duration, sleep efficiency, or fatigue, including those variables may produce artificially strong performance. The target-generation methodology should be checked. A second model excluding directly derived variables would be useful.

2\. **Class imbalance:** Stratification preserves class proportions during splitting, while `class_weight="balanced"` gives additional importance to underrepresented classes. Macro F1 evaluates all four classes equally.

3\. **Generalization:** A random train-test split assumes observations are independent. If participants have repeated measurements or the data contains temporal dependencies, a group-based or time-based split may be more appropriate.

**My final recommendation:** Start with Random Forest and Macro F1, inspect the confusion matrix, and investigate target leakage before reporting the model's predictive performance. The EDA should guide the next iteration rather than treating feature importance as evidence of causality.