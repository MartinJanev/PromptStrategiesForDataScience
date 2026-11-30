The results reveal an important issue that changes how I would interpret the entire analysis: **the Random Forest performs extremely well on three classes, but completely fails to identify the Severe class.**

The accuracy of 98% initially looks excellent. However, the Macro F1-score of 0.7362 and the confusion matrix reveal that the model does not perform consistently across all four classes.

I would retain Random Forest as the baseline model, but make several changes to the EDA, feature analysis, and evaluation procedure.

# **1. Conclusions from each figure**

## **Figure 1 – Distribution of sleep debt categories**

Observed result

The distribution is highly imbalanced:

| Category | Observations | Percentage |
| -------- | ------------ | ---------- |
| Mild     | 4,393        | 51.7%      |
| Moderate | 2,361        | 27.8%      |
| No Debt  | 1,721        | 20.2%      |
| Severe   | 25           | 0.3%       |

The most important observation is that Severe represents only 25 out of 8,500 participants.

This is much more problematic than a typical moderate class imbalance. The Severe category has approximately 176 times fewer observations than Mild.

**Conclusion:** Class imbalance is a major challenge, particularly for predicting Severe. A model can achieve high accuracy while failing to identify this category.

This figure confirms that Macro F1 is a better primary evaluation metric than accuracy.

## **Figure 2 – Numerical features versus sleep debt**

Several interesting patterns appear in the boxplots.

**Total sleep hours**

There is a clear relationship between sleep duration and the target:

- No Debt has the highest median, approximately 7.6 hours.
- Mild has a median around 6.8 hours.
- Moderate has a median around 5.9 hours.
- Severe has the lowest median, approximately 4.7 hours.

This is one of the strongest visible differences between categories.

**Sleep efficiency**

No Debt and Mild have relatively similar distributions, with median values around 82–83%. Moderate is slightly lower, while Severe has a median around 79%.

The separation is weaker than for total sleep hours.

**Sleep onset latency**

Severe has the highest median latency, approximately 39 minutes. No Debt has the lowest median, around 28 minutes.

This suggests that participants with more sleep debt may experience longer periods before falling asleep.

**Next-day fatigue**

The differences are particularly clear:

- No Debt: approximately 3.7.
- Mild: approximately 4.5.
- Moderate: approximately 5.2.
- Severe: approximately 6.0.

This feature has a strong relationship with the target.

**Awakenings count**

All four categories have approximately the same median, around two awakenings.

This variable does not provide much visible separation between the classes in this visualization.

**Caffeine intake**

Severe has a higher median caffeine intake than the other categories, but the distribution is highly variable.

The relationship is less convincing than the relationships observed for sleep duration and fatigue.

**Conclusion:** Total sleep hours and next-day fatigue are particularly informative. Awakenings count appears less useful as an individual distinguishing feature.

One important qualification: Severe contains only 25 observations, so its boxplots are less statistically reliable.

## **Figure 3 – Categorical features versus sleep debt**

The categorical variables show different levels of association with the target.

**Chronotype**

This is the most interesting categorical feature.

Early Birds have a noticeably larger proportion of No Debt participants than Night Owls.

Night Owls have a substantially larger Moderate proportion and a smaller No Debt proportion.

This suggests that chronotype could provide useful predictive information.

**Occupation**

The distributions are relatively similar across occupations.

There are some differences, but none appear particularly strong.

**Primary app category**

The proportions are relatively consistent across app categories.

There are small variations, but the visualization does not demonstrate a strong relationship between the dominant app category and sleep debt.

**Blue-light filter**

The distributions for True and False are almost identical.

There is little visible evidence that this variable distinguishes sleep debt categories in this dataset.

**Conclusion:** Chronotype appears to be the most informative categorical variable. Occupation, app category, and blue-light filter usage show weaker associations.

## **Figure 4 – Spearman correlation heatmap**

This figure reveals several important relationships.

The strongest correlations include:

| Feature pair                           | Spearman correlation |
| -------------------------------------- | -------------------- |
| Total sleep hours – Fatigue            | -0.68                |
| Sleep efficiency – Awakenings          | -0.60                |
| Age – Total sleep hours                | -0.53                |
| Sleep onset latency – Sleep efficiency | -0.48                |
| Sleep onset latency – Fatigue          | 0.45                 |
| Awakenings – Fatigue                   | 0.41                 |

Several observations are worth highlighting.

First, total sleep hours and next-day fatigue have a strong negative correlation. Participants with more sleep tend to report lower fatigue.

Second, sleep efficiency and awakenings have a relatively strong negative relationship.

Third, sleep onset latency is positively associated with fatigue and negatively associated with sleep efficiency.

There are also relationships between lifestyle features and sleep characteristics. For example, screen time before bed has a positive correlation of 0.32 with sleep onset latency.

**Conclusion:** The numerical features are not independent. Random Forest is a reasonable choice because it can capture nonlinear relationships and interactions without requiring feature standardization.

One correction is necessary, however: bedtime is cyclical. The raw `bedtime_hour` variable should not be interpreted as an ordinary linear numerical feature in a correlation analysis. I would replace it with sine and cosine representations.

## **Figure 5 – Feature distributions and separation**

This figure confirms the observations from Figure 2 using distribution shapes.

The most clearly separated features are:

- `total_sleep_hours`
- `next_day_fatigue_score`

The No Debt category has a higher sleep duration and lower fatigue, while Severe has the opposite pattern.

Sleep efficiency shows considerable overlap between Mild, Moderate, and No Debt.

Sleep onset latency also provides some separation, particularly for Severe.

An important issue is the Severe violin plot. With only 25 observations, its estimated density can be misleading. A violin plot can make a small sample appear to have a smooth, well-established distribution.

**Conclusion:** The violin plots support the importance of sleep duration and fatigue, but I would replace them with boxplots and individual observations, especially for the Severe category.

## **Figure 6 – Confusion matrix**

Most important finding

This figure changes the interpretation of the model's performance.

The model produces:

| Actual category | Correct predictions |
| --------------- | ------------------- |
| Mild            | 857 / 879           |
| Moderate        | 472 / 472           |
| No Debt         | 337 / 344           |
| Severe          | 0 / 5               |

The model correctly identifies every Moderate observation and performs very well for Mild and No Debt.

However, it fails to identify a single Severe observation.

All five Severe observations in the test set are classified as Moderate.

This explains why accuracy and Macro F1 differ so significantly.

The model achieves 98% accuracy because most observations belong to the three larger classes. But its Severe-class F1-score is zero.

**Conclusion:** The current model is not suitable if identifying Severe sleep debt is an important objective.

The problem is not necessarily that Random Forest is a bad model. The Severe category has only 25 training observations in the entire dataset, and only five test observations.

## **Figure 7 – Random Forest feature importance**

The feature importance ranking is particularly informative.

The most important features are:

1. `total_sleep_hours` – approximately 0.36.
2. `next_day_fatigue_score` – approximately 0.11.
3. `age` – approximately 0.10.
4. `bedtime_sin` – approximately 0.07.
5. `sleep_onset_latency_min` – approximately 0.04.
6. `sleep_efficiency_pct` – approximately 0.03.

Total sleep hours dominates the importance ranking.

This reinforces the conclusion from Figures 2 and 5 that sleep duration is strongly associated with sleep debt.

However, feature importance does not establish causality. Also, Random Forest's built-in impurity importance can favor continuous variables with many possible split points.

**Conclusion:** Sleep duration is the most influential predictor according to this model. I would use permutation importance as an additional evaluation because it measures how much predictive performance deteriorates when a feature is shuffled.

# **2. Do the results change the earlier decisions?**

Yes. I would make the following changes.

| Decision             | Previous approach       | Updated decision                           | Reason                                                           |
| -------------------- | ----------------------- | ------------------------------------------ | ---------------------------------------------------------------- |
| Figure 1             | Count plot              | Keep, with percentages                     | Clearly demonstrates severe imbalance.                           |
| Figure 2             | Boxplots                | Keep                                       | Effective for comparing numerical distributions.                 |
| Figure 3             | Stacked percentage bars | Keep                                       | Makes categorical comparisons meaningful.                        |
| Figure 4             | Spearman heatmap        | Modify bedtime representation              | Raw bedtime is cyclical.                                         |
| Figure 5             | Violin plots            | Replace with boxplots and observations     | Severe has too few observations for reliable density estimation. |
| `user_id`            | Drop                    | Keep dropping                              | Identifier has no meaningful predictive value.                   |
| `bedtime_hour`       | Convert to sine/cosine  | Keep                                       | Correctly represents the cyclical nature of time.                |
| Categorical encoding | One-hot encoding        | Keep                                       | Appropriate for nominal categories.                              |
| Model                | Random Forest           | Keep as baseline, investigate alternatives | Strong performance on three classes, poor Severe recall.         |
| Metric               | Macro F1                | Keep                                       | Exposes the Severe-class failure.                                |
| Class imbalance      | Balanced class weights  | Keep, but investigate resampling           | Existing weighting did not solve the problem.                    |

There are three additional methodological changes I consider important.

**First: investigate target leakage.**

The importance of `total_sleep_hours` and `next_day_fatigue_score` raises a question: were these variables used to construct `sleep_debt_category`?

If the target was generated using these features, the model might simply be learning the rules used to assign the labels.

I would train a second model without potentially target-derived sleep outcome variables and compare the results.

**Second: investigate the Severe category.**

Only 25 observations are available. I would not immediately merge Severe with Moderate because that would change the meaning of the prediction task.

Instead, I would investigate whether more Severe observations can be collected and compare class-weighted learning with resampling.

**Third: use cross-validation.**

A single test split is not sufficient to establish that the model generalizes well, especially with only five Severe observations in the test set.

Repeated stratified cross-validation would provide a more informative assessment.

# **3. Full corrected Python code**

The updated implementation preserves the original seven figures, but improves Figure 4, Figure 5, and Figure 7. It also adds two important model diagnostics:

- A comparison between the full model and a model excluding potentially target-derived sleep variables.
- Stratified cross-validation to assess model stability.

The original Random Forest remains the baseline so that its results can be compared fairly.

```python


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

```

# **4. Final recommendation**

My recommendation after seeing the actual results is:

- **Baseline:** Random Forest Classifier.
- **Primary metric:** Macro F1-score.
- **Additional metrics:** Balanced accuracy and per-class recall.
- **Feature engineering:** Cyclical bedtime encoding.
- **Class imbalance:** Investigate resampling and additional Severe observations.
- **Model validation:** Repeated stratified cross-validation.
- **Further investigation:** Determine whether sleep duration and fatigue were used to generate the target.

The most important next step is to investigate the Severe category and the target-generation process.

A model achieving 98% accuracy but failing to identify Severe observations should not be described as an excellent four-class classifier. Its performance is excellent for three classes, but inadequate for the fourth.