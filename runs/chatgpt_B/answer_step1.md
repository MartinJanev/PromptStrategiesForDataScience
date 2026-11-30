# **Complete Exploratory Data Analysis (EDA) and Machine Learning Package**

The following is a complete, notebook-ready solution for your assignment. It follows the requirements in `B.txt`, uses the existing pandas DataFrame `df`, and includes:

1. Dataset understanding and initial inspection.
2. Target variable analysis.
3. Numeric features versus the target.
4. Categorical features versus the target.
5. Relationships and correlations between features.
6. Data preprocessing and feature engineering.
7. Machine learning model recommendation.
8. Evaluation metric selection and justification.
9. A complete Python implementation in **one code block at the end**.

The dataset contains 8,500 observations and 23 columns. The prediction target is `sleep_debt_category`, which has four classes: No Debt, Mild, Moderate, and Severe.&#x20;

B.txt



The analysis distinguishes between exploratory findings supported by the provided statistics and questions that must be answered by running the notebook. I will not assume results that have not yet been calculated.

# **1. Dataset understanding and initial inspection**

The dataset contains demographic, behavioral, environmental, and sleep-related variables.

The features can be divided into the following groups:

| Feature group      | Relevant columns                                                                                                  |
| ------------------ | ----------------------------------------------------------------------------------------------------------------- |
| Demographic        | age, gender, occupation                                                                                           |
| Sleep preferences  | chronotype, bedtime_hour                                                                                          |
| Screen usage       | screen_time_before_bed_min, primary_app_category, screen_brightness_pct, blue_light_filter_on                     |
| Caffeine           | caffeine_intake_mg, caffeine_last_hour                                                                            |
| Physical activity  | physical_activity_min                                                                                             |
| Environment        | room_temperature_f, ambient_noise_db                                                                              |
| Sleep quality      | sleep_onset_latency_min, total_sleep_hours, rem_sleep_pct, deep_sleep_pct, awakenings_count, sleep_efficiency_pct |
| Next-day condition | next_day_fatigue_score                                                                                            |
| Target             | sleep_debt_category                                                                                               |

The `user_id` column is an identifier rather than a meaningful predictive feature.

The descriptive statistics reveal several initial observations:

- The average participant age is approximately 28.1 years.
- Average daily caffeine consumption is approximately 79.65 mg.
- Average screen time before bed is approximately 53.74 minutes.
- Average total sleep duration is approximately 6.78 hours.
- Average sleep efficiency is approximately 81.99%.
- Mild is the most frequent target category, appearing 4,393 times.

These observations suggest that sleep behavior, environmental conditions, and sleep-quality measurements may contain useful predictive information.&#x20;

B.txt



**Initial analysis decisions**

- Retain all meaningful demographic, behavioral, environmental, and sleep variables initially for EDA.
- Exclude `user_id` from modeling because it represents participant identity, not an underlying sleep-related characteristic.
- Check missing values before preprocessing. The provided descriptive statistics show 8,500 observations for every column, but this should also be verified programmatically.
- Do not automatically remove outliers. Values such as 180 minutes of physical activity or 500 mg of caffeine may be unusual, but unusual observations are not necessarily erroneous.

# **2. Target variable analysis**

**Question:** How are observations distributed across the four sleep debt categories, and is there evidence of class imbalance?

**Figure 1 – Distribution of sleep debt categories**

Figure 1

A count plot is appropriate because `sleep_debt_category` is a categorical variable with four possible classes. It directly shows the number of observations belonging to each class.

An alternative would be a pie chart. However, a count plot makes comparisons between categories easier, particularly when identifying differences in class frequencies.

The analysis should calculate both absolute counts and percentages.

This is important because the target distribution influences model training and evaluation. If Mild is substantially more frequent than the other classes, a model could achieve seemingly good accuracy while performing poorly on less frequent categories.

**What to examine:**

- Which category is dominant?
- Which category has the fewest observations?
- Are the classes relatively balanced?
- Does the dataset require class-weighted learning?

The provided statistics already establish that Mild is the dominant category, with 4,393 observations.

# **3. Numeric features versus the target**

The dataset contains several numeric variables that may be associated with sleep debt.

These include:

- age
- bedtime_hour
- screen_time_before_bed_min
- screen_brightness_pct
- caffeine_intake_mg
- caffeine_last_hour
- physical_activity_min
- room_temperature_f
- ambient_noise_db
- sleep_onset_latency_min
- total_sleep_hours
- rem_sleep_pct
- deep_sleep_pct
- awakenings_count
- sleep_efficiency_pct
- next_day_fatigue_score

## **Figure 2 – Distributions of numeric features**

**Question:** What are the distributions of numeric variables, and do they exhibit skewness or unusual observations?

Figure 2

Histograms are appropriate because the selected variables are continuous or discrete numeric measurements. They reveal the shape of each distribution, possible skewness, and potential extreme values.

An alternative would be boxplots, but histograms provide more information about distribution shape and frequency concentration.

This figure is useful for identifying variables that might require transformations or special treatment.

For example:

- `caffeine_intake_mg` may have a right-skewed distribution.
- `physical_activity_min` may contain a concentration of observations at lower activity levels.
- `total_sleep_hours` may be more concentrated around its mean.
- `screen_time_before_bed_min` may contain unusually high values.

These are hypotheses to investigate rather than assumed findings.

## **Figure 3 – Numeric features compared across sleep debt categories**

**Question:** How do numeric measurements differ between No Debt, Mild, Moderate, and Severe sleep debt?

Figure 3

Grouped boxplots are appropriate because they allow us to compare the distribution of a numeric variable across the four categorical target classes.

An alternative would be grouped bar charts showing mean values. However, boxplots are preferable because they display medians, quartiles, variability, and potential outliers rather than only averages.

The most relevant variables to examine include:

- `total_sleep_hours`
- `sleep_efficiency_pct`
- `next_day_fatigue_score`
- `sleep_onset_latency_min`
- `awakenings_count`
- `screen_time_before_bed_min`
- `caffeine_intake_mg`
- `physical_activity_min`

**Expected analytical questions:**

1. Does total sleep duration decrease as sleep debt severity increases?
2. Does next-day fatigue increase across sleep debt categories?
3. Are sleep efficiency and sleep onset latency associated with different debt levels?
4. Are screen usage and caffeine consumption distributed differently across the categories?

An important distinction is that an observed association does not establish causation.

Also, sleep-quality variables may be directly involved in how the target was originally constructed. Their predictive value must therefore be interpreted carefully.

# **4. Categorical features versus the target**

The categorical variables are:

- `gender`
- `chronotype`
- `occupation`
- `primary_app_category`
- `blue_light_filter_on`

## **Figure 4 – Sleep debt distribution by categorical feature**

**Question:** Does the distribution of sleep debt categories differ across demographic groups, chronotypes, occupations, app categories, and blue-light filter usage?

Figure 4

100% stacked bar charts are appropriate because the objective is to compare proportions of sleep debt categories within each categorical feature.

For example, the chart can reveal whether the proportion of Severe sleep debt differs between Early Bird and Night Owl participants.

An alternative would be grouped count plots. However, count plots can be misleading when categorical groups have different sample sizes. Normalized stacked bars make the comparison of proportions more meaningful.

The analysis should examine:

- Gender versus sleep debt.
- Chronotype versus sleep debt.
- Occupation versus sleep debt.
- Primary app category versus sleep debt.
- Blue-light filter usage versus sleep debt.

These comparisons may reveal behavioral or demographic patterns that are useful for prediction.

# **5. Relationships between features**

Understanding relationships between independent variables is important because some variables may contain overlapping information.

## **Figure 5 – Correlation matrix of numeric features**

**Question:** Which numeric features have strong positive or negative linear relationships with each other?

Figure 5

A Pearson correlation heatmap is appropriate because the dataset contains numerous numeric measurements.

It allows us to identify relationships such as:

- `total_sleep_hours` and `sleep_efficiency_pct`.
- `sleep_onset_latency_min` and `sleep_efficiency_pct`.
- `next_day_fatigue_score` and `total_sleep_hours`.
- `caffeine_intake_mg` and `caffeine_last_hour`.

An alternative would be a collection of pairwise scatterplots. However, with 16 numeric features, this would produce many charts and make the analysis difficult to interpret.

The correlation matrix offers a compact overview.

Correlation does not necessarily imply causation, and Pearson correlation primarily captures linear relationships.

Also, `bedtime_hour` and `caffeine_last_hour` represent clock times. Their values are circular: for example, 23:00 and 01:00 are only two hours apart, despite their numeric difference being large. Their correlations should therefore be interpreted cautiously.

## **Figure 6 – Sleep duration versus next-day fatigue**

**Question:** Is there an observable relationship between total sleep duration and next-day fatigue, and does the pattern differ across sleep debt categories?

Figure 6

A scatterplot is appropriate because both `total_sleep_hours` and `next_day_fatigue_score` are numeric variables.

Coloring observations according to `sleep_debt_category` adds a third dimension and allows us to inspect category separation.

An alternative would be a correlation coefficient alone. However, a scatterplot provides more information about nonlinear patterns, clusters, and overlapping observations.

This visualization is particularly relevant because sleep duration and fatigue represent two different aspects of sleep-related outcomes.

# **6. Data preprocessing and feature engineering**

Before training a model, several preprocessing decisions are necessary.

**Decision 1: Remove&#x20;**`user_id`**.**

Question: Does participant identity contain meaningful information about sleep debt?

Since `user_id` is a unique identifier, it should not be used as a predictive variable. A model could otherwise learn arbitrary patterns associated with record ordering.

An alternative would be retaining it as a numeric feature, but that would introduce an artificial numerical relationship.

**Decision 2: Encode categorical variables.**

Question: How can categorical information be represented numerically without introducing artificial ordering?

One-hot encoding is appropriate for `gender`, `chronotype`, `occupation`, and `primary_app_category` because their categories do not have a meaningful numerical order.

An alternative would be label encoding. However, label encoding could introduce artificial ordinal relationships.

The boolean variable `blue_light_filter_on` can be converted into a binary representation.

**Decision 3: Transform clock-time variables.**

Question: How can we represent bedtime and last caffeine intake while preserving the circular nature of time?

The variables `bedtime_hour` and `caffeine_last_hour` should be transformed using sine and cosine representations.

For a clock-time variable \\(h\\):

\\[ h\_{\sin}=\sin\left(\frac{2\pi h}{24}\right) \\]

\\[ h\_{\cos}=\cos\left(\frac{2\pi h}{24}\right) \\]

This represents the cyclical relationship between hours correctly.

An alternative would be using the original numeric values, but that would incorrectly treat midnight and late evening as distant values.

The original clock columns can then be removed from the model input after transformation.

**Decision 4: Handle missing values.**

Question: Are there missing observations that could prevent model training?

Numeric features should be imputed using the median, while categorical features should be imputed using the most frequent category.

Median imputation is preferable to mean imputation when numeric features may be skewed or contain extreme values.

An alternative would be deleting incomplete rows, but this could unnecessarily reduce the dataset.

**Decision 5: Handle outliers.**

Question: Should extreme numeric observations be removed or transformed?

Outliers should first be investigated rather than automatically removed.

A tree-based model is a reasonable choice because it generally does not require standardization and can handle nonlinear relationships and varied feature scales.

An alternative would be removing all observations outside the IQR boundaries, but this could discard legitimate participants with unusual sleep habits.

**Decision 6: Avoid target leakage.**

This is particularly important for this dataset.

Some sleep-related features may directly determine the target:

- `total_sleep_hours`
- `sleep_efficiency_pct`
- `sleep_onset_latency_min`
- `rem_sleep_pct`
- `deep_sleep_pct`
- `awakenings_count`
- `next_day_fatigue_score`

If `sleep_debt_category` was calculated using these variables, training on them would create target leakage.

For the main predictive model, I recommend using features available before the night's sleep, such as demographics, chronotype, bedtime, screen usage, caffeine, activity, and environmental measurements.

This produces a more realistic predictive task: estimating sleep debt using information available before the sleep outcome is observed.

A second, retrospective model could use sleep-quality measurements, but only if the intended application is post-sleep classification and the target definition does not directly reuse those measurements.

# **7. Machine learning model recommendation**



Recommended model

**Random Forest Classifier**



I recommend a Random Forest Classifier as the initial machine learning model.

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

It is appropriate for this dataset for several reasons:

1. The dataset contains 8,500 observations, which is a reasonable size for a tree-based ensemble.
2. It contains both numeric and categorical features.
3. Relationships between sleep behavior and sleep debt may be nonlinear.
4. Interactions may exist between variables, such as chronotype, bedtime, and screen usage.
5. Random Forest does not require numerical feature standardization.
6. It supports multiclass classification.
7. It can provide feature importance estimates.

An alternative would be Logistic Regression. However, Logistic Regression assumes a more restricted functional relationship unless nonlinear transformations and interactions are explicitly introduced.

Another alternative would be Gradient Boosting, which can often achieve excellent predictive performance but requires more careful hyperparameter tuning.

Random Forest provides a good balance between predictive capability, interpretability, and implementation simplicity for an initial model.

**Recommended training configuration:**

- Stratified train-test split.
- 80% training data.
- 20% testing data.
- `class_weight="balanced_subsample"` to account for potential class imbalance.
- One-hot encoding for categorical features.
- Median imputation for numeric features.
- Most-frequent imputation for categorical features.

The final model should be evaluated on data that was not used during training.

# **8. Evaluation metric recommendation**

Primary metric: Macro F1-score

I recommend using the **Macro F1-score** as the primary evaluation metric.

The F1-score combines precision and recall:

\\[ F1=2\cdot\frac{Precision\cdot Recall} {Precision+Recall} \\]

Macro F1 calculates the F1-score independently for each class and then takes their unweighted average:

\\[ Macro\ F1=\frac{1}{K}\sum\_{i=1}^{K}F1_i \\]

where \\(K=4\\) represents the four sleep debt categories.

This is appropriate because the target contains four classes, and the provided statistics indicate that Mild is substantially represented.

Macro F1 gives equal importance to No Debt, Mild, Moderate, and Severe.

Consequently, a model cannot obtain an artificially strong primary evaluation simply by predicting the dominant class correctly.

**Additional metrics to report:**

| Metric            | Purpose                                             |
| ----------------- | --------------------------------------------------- |
| Macro F1          | Primary metric; balances performance across classes |
| Accuracy          | Overall proportion of correct predictions           |
| Balanced accuracy | Average recall across classes                       |
| Precision         | Reliability of positive predictions per class       |
| Recall            | Ability to identify each class                      |
| Confusion matrix  | Shows which categories are confused                 |

I would also inspect the classification report because identifying Severe sleep debt incorrectly may have different practical consequences from confusing Mild and Moderate categories.

# **9. Additional model interpretation**

## **Figure 7 – Random Forest feature importance**

**Question:** Which input features contribute most to the Random Forest model's predictions?

A horizontal bar chart is appropriate because feature importance values are numeric and there may be several predictors to compare.

An alternative would be SHAP values, which provide more detailed explanations of individual predictions. However, feature importance is simpler to implement and sufficient for an initial EDA and baseline modeling assignment.

The chart should help identify whether the model relies more heavily on behavioral variables, demographic characteristics, or environmental conditions.

One limitation: Random Forest feature importance measures predictive contribution within the fitted model. It does not establish causality, and importance can be distributed across correlated features.

# **10. Complete Python implementation**

The following is the complete implementation. It assumes `df` is already loaded, as required by your assignment. It does not read any files.

The implementation includes all seven figures, data checks, feature engineering, preprocessing, model training, evaluation, and feature importance.


```python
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

```

# **11. Final conclusions for the assignment**

You can use the following as the concluding section of your EDA report.

The exploratory data analysis examines the relationships between demographic characteristics, lifestyle habits, environmental conditions, sleep measurements, and sleep debt categories.

The target variable, `sleep_debt_category`, represents a four-class classification problem. The provided descriptive statistics indicate that Mild is the most frequent category, making it important to investigate potential class imbalance.

Numeric features are examined through histograms and grouped boxplots, while categorical variables are analyzed using normalized stacked bar charts. Correlation analysis provides an overview of relationships between numeric variables, and scatterplot analysis helps investigate the relationship between sleep duration and next-day fatigue.

For predictive modeling, Random Forest is recommended because it can capture nonlinear relationships and interactions between different types of predictors without requiring feature standardization.

The preprocessing pipeline includes missing-value imputation, one-hot encoding, cyclical transformations of clock-time variables, and the removal of the unique participant identifier.

A particularly important consideration is target leakage. Sleep measurements that may have been used to construct the sleep debt categories are excluded from the primary prospective model. This ensures that the model uses information that could realistically be available before sleep.

Macro F1-score is selected as the primary evaluation metric because it gives equal importance to all four target categories, making it more informative than accuracy when class frequencies differ.

**Final recommendation:** Use a Random Forest Classifier with a preprocessing pipeline, stratified train-test split, and Macro F1-score evaluation. Further improvements could include hyperparameter tuning, cross-validation, and comparison against Gradient Boosting.

**One important note before submitting:** The assignment's dataset description does not specify the exact rule used to generate `sleep_debt_category`. You should verify that definition. If the target was generated from total sleep duration or sleep efficiency, those variables must not be included as ordinary predictors in a model intended to predict sleep debt before the sleep occurs. The code above takes the conservative approach and excludes sleep-outcome measurements from the primary model.