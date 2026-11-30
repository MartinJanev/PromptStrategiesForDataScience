# **Analysis of the EDA results and revision of the ML approach**

The results reveal something important that was not apparent from the initial descriptive statistics: **the target variable is extremely imbalanced, particularly the Severe category.**

This changes how we should interpret the model's performance. Although the Random Forest appears to achieve excellent classification results, it completely fails to identify the Severe category.

I would keep Random Forest as the baseline model, but I would revise the feature engineering, evaluation strategy, and interpretation of its performance.

## **1. Conclusions from each figure**

### **Figure 1 – Distribution of sleep debt categories**

Observed class distribution

The Mild category is clearly dominant, followed by Moderate and No Debt. Severe has very few observations.

The approximate distribution is:

| Category | Percentage |
| -------- | ---------- |
| Mild     | 51.7%      |
| Moderate | 27.8%      |
| No Debt  | 20.2%      |
| Severe   | 0.3%       |

The Severe category is particularly problematic because it contains only approximately 25 observations out of 8,500.

This creates a significant class imbalance. A classifier can achieve high overall accuracy while performing poorly on a minority class.

**Conclusion:** The target is highly imbalanced, and the Severe category requires special attention during model training and evaluation.

### **Figure 2 – Proportion of sleep debt categories**

This figure confirms the observations from Figure 1.

More than half of the dataset belongs to the Mild category, while Severe represents approximately 0.3%.

The difference between the largest and smallest categories is substantial. Consequently, accuracy alone would not be a sufficient evaluation metric.

**Conclusion:** Macro F1-score remains the appropriate primary evaluation metric because it gives equal importance to every class, regardless of its frequency.

### **Figure 3 – Numerical features vs. sleep debt category**

This is one of the most informative visualizations in the analysis.

Several numerical features exhibit clear differences between the target categories.

**Total sleep hours**

This is one of the strongest predictors visible in the figure.

- No Debt has the highest median sleep duration, approximately 7.6 hours.
- Mild has a median around 6.8 hours.
- Moderate has a median around 5.8 hours.
- Severe has the lowest median, approximately 4.7 hours.

There is a clear separation between the categories, suggesting that total sleep duration contains substantial predictive information.

**Next-day fatigue score**

The fatigue score also exhibits a clear relationship with sleep debt.

- No Debt has the lowest median fatigue.
- Mild has a higher median.
- Moderate has a higher median still.
- Severe has the highest median fatigue.

This suggests that fatigue could be an important predictor.

**Sleep efficiency**

No Debt has the highest median sleep efficiency, while Severe has the lowest.

This indicates that sleep efficiency may also help distinguish between sleep debt categories.

**Sleep onset latency**

Severe exhibits the highest median sleep onset latency. No Debt has the lowest.

This suggests that longer times required to fall asleep are associated with more severe sleep debt in this dataset.

**Other observations**

- Screen time distributions overlap considerably between categories.
- Caffeine consumption has some differences, but the distributions overlap.
- Physical activity does not show a particularly strong separation.
- Room temperature is relatively similar across categories.
- Awakenings count has very similar median values across all four categories.
- REM and deep sleep percentages show less obvious separation than total sleep duration.

**Conclusion:** Total sleep hours, next-day fatigue, sleep efficiency, and sleep onset latency appear to be the most informative numerical features based on the observed distributions.

An important caveat is that these associations do not establish causality.

### **Figure 4 – Categorical features vs. sleep debt category**

The categorical features generally show weaker differences than the numerical features.

**Gender**

The distributions are very similar across Female, Male, and Non-Binary participants.

There is no obvious strong relationship between gender and sleep debt category in this visualization.

**Chronotype**

This feature shows a more noticeable difference.

Night Owls have a considerably larger Moderate proportion and a smaller No Debt proportion than Early Birds.

Intermediate participants also show differences compared with Early Birds.

Chronotype therefore appears to contain useful predictive information.

**Occupation**

The distributions across Freelancer, Professional, Retired, Student, and Unemployed are relatively similar.

There are no particularly strong differences that would justify removing any occupation category.

**Primary app category**

The distributions are also relatively similar across the seven application categories.

There are some differences, but none are particularly pronounced.

**Blue-light filter**

Participants using and not using blue-light filters exhibit very similar category proportions.

This feature does not appear particularly informative based on the observed distributions.

**Conclusion:** Chronotype appears to be the most informative categorical feature. Gender, occupation, primary app category, and blue-light filter show comparatively weaker relationships.

However, weaker visual relationships do not necessarily mean that these features have no predictive value. Random Forest can capture interactions between features that individual plots cannot reveal.

### **Figure 5 – Correlation matrix**

The correlation matrix reveals several interesting relationships.

The strongest correlations include:

| Feature pair                           | Correlation |
| -------------------------------------- | ----------- |
| Total sleep hours – Next-day fatigue   | -0.69       |
| Awakenings – Sleep efficiency          | -0.63       |
| Age – Total sleep hours                | -0.51       |
| Sleep onset latency – Sleep efficiency | -0.51       |
| Sleep onset latency – Next-day fatigue | 0.48        |
| Awakenings – Next-day fatigue          | 0.44        |
| Caffeine intake – Sleep onset latency  | 0.42        |
| Physical activity – Deep sleep         | 0.40        |

The most interesting observation is the negative correlation of -0.69 between total sleep hours and next-day fatigue.

Participants obtaining more sleep tend to report lower fatigue scores.

Similarly, sleep efficiency has a negative correlation with awakenings, suggesting that more frequent awakenings are associated with lower sleep efficiency.

There are also some moderate relationships between caffeine intake, sleep onset latency, and fatigue.

Most other feature pairs have relatively weak linear correlations.

**Conclusion:** There is no evidence of severe multicollinearity across the majority of numerical predictors. However, some related features should be examined when interpreting feature importance.

One limitation of this figure is that `bedtime_hour` is missing from the correlation matrix. This is important because bedtime represents a time of day, meaning that it should be treated as a circular variable rather than an ordinary numerical variable.

### **Figure 6 – Random Forest confusion matrix**

Important: Severe class is not detected

This figure changes the interpretation of the model considerably.

The confusion matrix shows the following results:

| Actual category | Predicted Mild | Predicted Moderate | Predicted No Debt | Predicted Severe |
| --------------- | -------------- | ------------------ | ----------------- | ---------------- |
| Mild            | 858            | 20                 | 1                 | 0                |
| Moderate        | 0              | 472                | 0                 | 0                |
| No Debt         | 11             | 0                  | 333               | 0                |
| Severe          | 0              | 5                  | 0                 | 0                |

The model correctly classifies almost all Mild, Moderate, and No Debt observations.

However, it fails to classify even one Severe observation correctly.

All five Severe observations in the test set are classified as Moderate.

This is especially concerning because the Severe category is precisely the category that we would want the model to recognize reliably.

From the confusion matrix, we can calculate:

- Total test observations: 1,700.
- Correct predictions: 1,663.
- Accuracy: approximately 97.82%.
- Severe recall: 0%.
- Severe F1-score: 0%.

The approximate Macro F1-score calculated directly from the confusion matrix is **73.45%**, despite the accuracy of almost 98%.

This demonstrates exactly why accuracy is insufficient for this problem.

**Conclusion:** The Random Forest performs very well on the majority classes but fails completely on Severe. Its overall accuracy gives an overly optimistic impression of its classification capabilities.

## **2. Do the results change the earlier decisions?**

Yes. I would make four important adjustments.

### **Change 1: Keep Macro F1-score, but make class-specific recall essential**

The original recommendation to use Macro F1-score is confirmed.

The confusion matrix demonstrates that accuracy is misleading: the model achieves approximately 97.82% accuracy but has zero recall for Severe.

I would therefore report:

- Macro F1-score as the primary metric.
- Balanced accuracy as a secondary metric.
- Per-class precision, recall, and F1-score.
- Confusion matrix for error analysis.

In particular, Severe recall must be explicitly monitored.

### **Change 2: Introduce cyclical encoding for time features**

The initial implementation did not include `bedtime_hour` in Figure 3 or Figure 5, even though it is an important feature.

More importantly, ordinary numerical representation is inappropriate for time-of-day variables.

For example:

- 23:00 is represented as 23.
- 01:00 is represented as 1.

Numerically, the difference is 22, although the actual time difference is only two hours.

I would transform `bedtime_hour` into two features:

\\[ bedtime\\\_sin = \sin\left(\frac{2\pi \cdot bedtime\\\_hour}{24}\right) \\]

\\[ bedtime\\\_cos = \cos\left(\frac{2\pi \cdot bedtime\\\_hour}{24}\right) \\]

I would apply the same transformation to `caffeine_last_hour`, since it also represents a time of day.

The original time columns would then be removed from the model predictors.

### **Change 3: Keep the existing categorical encoding and preprocessing**

I would not change the One-Hot Encoding approach.

It is appropriate for gender, chronotype, occupation, and application category because these variables represent nominal categories without a meaningful numerical ordering.

I would also retain `blue_light_filter_on` as a categorical binary feature.

I would continue excluding `user_id`, because it is an identifier rather than a meaningful predictor.

I would not remove features simply because their individual visualizations show weak relationships with the target. Some features may contribute through interactions with other variables.

### **Change 4: Keep Random Forest, but reconsider the class imbalance strategy**

I would retain Random Forest as the baseline model.

The confusion matrix demonstrates that it handles the three larger categories very well. However, it completely misses Severe.

The existing `class_weight="balanced"` setting is a reasonable starting point, but it does not compensate for having so few Severe observations.

There are approximately 25 Severe observations in the entire dataset. After an 80/20 split, only approximately 20 are available for training.

This is a major limitation.

I would not immediately introduce SMOTE or aggressive oversampling because generating synthetic examples from such a small number of observations could create misleading patterns.

Instead, I would:

1. Keep stratified splitting.
2. Retain class weighting.
3. Collect additional Severe observations if possible.
4. Compare Random Forest against other classifiers.
5. Use stratified cross-validation, while recognizing that even five-fold validation provides very few Severe observations per fold.

### **An additional consideration: Potential target leakage**

The boxplots show particularly strong relationships between sleep debt and total sleep hours, sleep efficiency, and next-day fatigue.

These features should be investigated in relation to how `sleep_debt_category` was constructed.

If sleep debt categories were originally assigned using total sleep duration, then using total sleep duration to predict those categories may produce artificially high performance.

Similarly, if next-day fatigue was involved in defining the target, it could introduce target leakage.

This does not mean these features must automatically be removed. It depends on the intended prediction task:

- If the goal is to classify sleep debt after sleep measurements are available, these features may be legitimate predictors.
- If the goal is to predict sleep debt before the participant goes to sleep, these measurements would not be available and should be excluded.

The target-generation methodology needs to be checked before making that decision.

## **3. Full corrected Python code**

The following version incorporates the changes while preserving the original EDA structure.

The main modifications are cyclical encoding of time features, a more complete evaluation, and explicit examination of minority-class performance.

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

```

## **4. Final recommendations**

My final decisions are:

| Component                    | Decision                                            |
| ---------------------------- | --------------------------------------------------- |
| Target variable              | Keep all four categories                            |
| `user_id`                    | Drop                                                |
| Numerical features           | Keep                                                |
| Categorical features         | Keep                                                |
| Categorical encoding         | One-Hot Encoding                                    |
| Bedtime representation       | Cyclical encoding                                   |
| Caffeine time representation | Cyclical encoding                                   |
| Missing values               | No imputation currently necessary                   |
| Baseline model               | Random Forest                                       |
| Class imbalance              | Retain class weighting; obtain more Severe examples |
| Primary metric               | Macro F1-score                                      |
| Secondary metrics            | Balanced accuracy, weighted F1, per-class recall    |

**My most important recommendation:** Do not consider the model successful based on its 97.82% accuracy. Its inability to recognize Severe observations is a substantial limitation. Improving minority-class performance should be the priority before attempting to optimize overall accuracy.

Also, the original confusion matrix contains only five Severe test examples, so its observed zero recall is concerning but statistically very uncertain. More representative Severe observations are necessary for a reliable assessment.