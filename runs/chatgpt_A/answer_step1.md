# **Exploratory Data Analysis (EDA) and Machine Learning Recommendation**

The dataset contains 8,500 observations and 23 columns describing participants' demographics, bedtime habits, screen usage, caffeine consumption, physical activity, sleep characteristics, and next-day fatigue.

The prediction target is `sleep_debt_category`, a categorical variable with four possible classes: `No Debt`, `Mild`, `Moderate`, and `Severe`.

The analysis below covers the target distribution, numerical and categorical feature relationships with the target, correlations between features, and a recommended classification model.

## **1. Initial dataset inspection**

The dataset contains 8,500 rows and 23 columns. All columns have 8,500 non-null observations according to the supplied descriptive statistics, suggesting that there are no missing values.

The dataset contains:

- 13 numerical features (excluding the identifier and target).
- 8 categorical or binary features.
- 1 identifier (`user_id`).
- 1 target variable (`sleep_debt_category`).

The `user_id` column should be excluded from model training because it uniquely identifies participants and does not provide meaningful predictive information.

Some initial observations from the descriptive statistics:

- The average participant age is approximately 28 years.
- Average sleep duration is 6.78 hours.
- Average sleep onset latency is 31.4 minutes.
- Average screen time before bed is approximately 54 minutes.
- Average daily caffeine consumption is 79.65 mg.
- Average sleep efficiency is approximately 82%.
- The most frequent target category is Mild, with 4,393 observations.

## **2. Target variable analysis**

The target variable is `sleep_debt_category`. Understanding its distribution is important because significant class imbalance could affect model training and evaluation.

The descriptive statistics show that Mild is the most frequent category, representing approximately 51.7% of all observations.

However, the frequencies of the other three classes are not provided, so the extent of class imbalance cannot yet be determined.

**Figure 1 – Distribution of sleep debt categories**

A count plot will show the number of observations belonging to each category.

**Figure 2 – Proportion of sleep debt categories**

A second visualization will show the relative proportion of each class, making potential class imbalance easier to identify.

## **3. Numerical features vs. target variable**

Numerical features provide information about participants' sleep habits and environmental conditions.

The most interesting features to investigate are:

- `total_sleep_hours`: Total amount of sleep obtained.
- `sleep_efficiency_pct`: Percentage of time in bed actually spent sleeping.
- `sleep_onset_latency_min`: Time required to fall asleep.
- `awakenings_count`: Number of sleep interruptions.
- `next_day_fatigue_score`: Self-reported next-day fatigue.
- `screen_time_before_bed_min`: Screen usage before sleeping.
- `caffeine_intake_mg`: Daily caffeine consumption.
- `physical_activity_min`: Daily physical activity.

Boxplots are useful because they show how the distributions of these numerical variables differ across sleep debt categories.

**Figure 3 – Numerical features grouped by sleep debt category**

The visualization will help identify whether participants belonging to different sleep debt categories exhibit different sleep durations, sleep efficiency, fatigue scores, and other behavioral characteristics.

For example, we would expect total sleep duration and sleep efficiency to be particularly informative predictors. However, these relationships must be confirmed using the actual visualizations.

The analysis should also investigate outliers, particularly in caffeine consumption, screen time, and physical activity.

## **4. Categorical features vs. target variable**

Categorical variables describe participant characteristics and behavioral preferences.

The main categorical variables are:

- `gender`
- `chronotype`
- `occupation`
- `primary_app_category`
- `blue_light_filter_on`

These variables may capture behavioral differences associated with sleep patterns.

For example, chronotype could be relevant because Early Birds and Night Owls may have different bedtime patterns. Similarly, occupation may be associated with differences in daily schedules.

**Figure 4 – Sleep debt category distribution across categorical features**

Stacked proportion bar charts will show the distribution of sleep debt categories within each categorical feature.

Using proportions instead of raw counts is important because the categories may contain different numbers of observations.

This visualization can help identify whether particular occupations, chronotypes, or screen usage preferences are associated with different sleep debt distributions.

## **5. Relationships between numerical features**

Investigating relationships between numerical variables is important for identifying correlations and potential multicollinearity.

For example:

- `total_sleep_hours` and `sleep_efficiency_pct` may be related.
- `screen_time_before_bed_min` and `sleep_onset_latency_min` may exhibit an association.
- `caffeine_intake_mg` and `caffeine_last_hour` may provide complementary information.
- `sleep_onset_latency_min` and `total_sleep_hours` may be negatively associated.

**Figure 5 – Correlation heatmap**

A Pearson correlation heatmap will help identify linear relationships between numerical variables.

Strong correlations between predictors may indicate redundant information. However, correlated variables do not necessarily need to be removed when using tree-based models.

One additional consideration is that `bedtime_hour` represents circular time. For example, 23:30 and 00:30 are only one hour apart, despite their numerical difference being large. A future feature-engineering step could represent bedtime using sine and cosine transformations.

## **6. Machine learning model recommendation**

Recommended model: Random Forest Classifier

I recommend using a **Random Forest Classifier** as the initial machine learning model.

This is a supervised multiclass classification problem because the objective is to predict one of four sleep debt categories.

Random Forest is a suitable starting point for several reasons:

1. It captures nonlinear relationships between numerical features.
2. It can learn interactions between behavioral, demographic, and sleep-related variables.
3. It does not require numerical features to follow a normal distribution.
4. It is relatively robust to outliers.
5. It provides feature importance estimates that can help interpret model predictions.

Categorical features should first be transformed using One-Hot Encoding.

The preprocessing pipeline should include:

- Removing `user_id`.
- Separating the predictors from `sleep_debt_category`.
- One-Hot Encoding categorical variables.
- Passing numerical variables through without unnecessary transformations.
- Splitting the data into training and testing sets using stratification.

I would initially use an 80/20 train-test split.

### **Evaluation metric**

Primary metric: Macro F1-score

I recommend **Macro F1-score** as the primary evaluation metric.

The F1-score combines precision and recall:

\\[ F1 = 2 \cdot \frac{Precision \cdot Recall}{Precision + Recall} \\]

Macro F1 calculates the F1-score independently for each class and then averages the results.

\\[ MacroF1 = \frac{F1_1+F1_2+F1_3+F1_4}{4} \\]

This is particularly useful when dealing with potentially imbalanced multiclass datasets because every category receives equal weight.

Additional evaluation metrics should include:

- **Accuracy:** Overall percentage of correct predictions.
- **Weighted F1-score:** F1-score weighted by class frequency.
- **Confusion matrix:** Identifies which sleep debt categories are most frequently confused.
- **Balanced accuracy:** Average recall across all classes.

One important consideration is potential target leakage. If `next_day_fatigue_score` is calculated using information that also determines the sleep debt category, it could artificially improve model performance. Its inclusion should therefore depend on how the target variable was originally constructed.

## **7. Complete Python implementation**

The following code assumes that `df` is already loaded in your notebook. It uses the requested libraries and generates all five figures.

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
```

## **8. Final conclusion**

The dataset provides a useful combination of demographic, behavioral, environmental, and sleep-related variables for predicting sleep debt categories.

The most important initial investigation should focus on total sleep duration, sleep efficiency, sleep onset latency, awakenings, and next-day fatigue.

A Random Forest Classifier is a reasonable baseline because it can capture nonlinear relationships and interactions between features without requiring extensive feature scaling.

Macro F1-score should be the primary evaluation metric, supported by balanced accuracy, weighted F1-score, and a confusion matrix.

**Final recommendation:** Start with Random Forest, evaluate it using stratified train-test splitting, and then compare its performance against Gradient Boosting or Extra Trees. Before finalizing the model, investigate potential target leakage and determine whether the target categories are imbalanced.

The actual model performance and the precise relationships between features should only be reported after executing the code on the complete dataset.