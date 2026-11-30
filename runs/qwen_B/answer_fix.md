I'll fix the error by replacing the `labels` parameter with the correct approach for matplotlib's boxplot. The issue is that `Axes.boxplot()` doesn't accept a `labels` keyword argument; instead, we need to set x-tick labels separately.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# ============================================================
# Figure 1: Target Variable Distribution
# Question: What is the distribution of sleep_debt_category?
# Why: Bar chart shows frequency clearly for multi-class target
# Alternative: Pie chart - rejected for poor comparability
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 6))
target_counts = df['sleep_debt_category'].value_counts()
# Define order for consistency
category_order = ['No Debt', 'Mild', 'Moderate', 'Severe']
colors = ['#2ecc71', '#f39c12', '#e67e22', '#e74c3c']
bars = ax1.bar(category_order, [target_counts.get(cat, 0) for cat in category_order], color=colors, edgecolor='black', linewidth=0.5)
ax1.set_title('Distribution of Sleep Debt Categories', fontsize=14, fontweight='bold')
ax1.set_xlabel('Sleep Debt Category', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.tick_params(axis='both', labelsize=11)
# Add count labels on bars
for bar, count in zip(bars, [target_counts.get(cat, 0) for cat in category_order]):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{count}\n({count/len(df)*100:.1f}%)',
             ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================
# Figure 2: Key Numeric Features vs Target (Box Plots)
# Question: How do total_sleep_hours, next_day_fatigue_score, 
#           and sleep_efficiency_pct vary by sleep debt category?
# Why: Box plots show median, quartiles, and outliers across groups
# Alternative: Violin plots - rejected for clarity in comparison
# ============================================================
fig2, axes = plt.subplots(1, 3, figsize=(18, 6))
numeric_features_for_box = ['total_sleep_hours', 'next_day_fatigue_score', 'sleep_efficiency_pct']
titles = ['Total Sleep Hours', 'Next Day Fatigue Score', 'Sleep Efficiency (%)']

for idx, (feature, title) in enumerate(zip(numeric_features_for_box, titles)):
    # Create ordered dataframe for consistent plotting
    df_plot = df.copy()
    df_plot['sleep_debt_category'] = pd.Categorical(df_plot['sleep_debt_category'], 
                                                      categories=category_order, 
                                                      ordered=True)
    df_plot = df_plot.sort_values('sleep_debt_category')
    
    bp = axes[idx].boxplot([df_plot[df_plot['sleep_debt_category'] == cat][feature].dropna() 
                            for cat in category_order],
                           patch_artist=True)
    
    # Color the boxes
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    # Set x-tick labels manually
    axes[idx].set_xticklabels(category_order, rotation=45, ha='right')
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Sleep Debt Category', fontsize=10)

plt.suptitle('Key Numeric Features by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 3: Additional Numeric Features vs Target
# Question: How do screen_time, caffeine, and physical activity 
#           relate to sleep debt?
# Why: Continue box plot analysis for behavioral factors
# ============================================================
fig3, axes = plt.subplots(1, 3, figsize=(18, 6))
additional_numeric = ['screen_time_before_bed_min', 'caffeine_intake_mg', 'physical_activity_min']
titles_add = ['Screen Time Before Bed (min)', 'Caffeine Intake (mg)', 'Physical Activity (min)']

for idx, (feature, title) in enumerate(zip(additional_numeric, titles_add)):
    df_plot = df.copy()
    df_plot['sleep_debt_category'] = pd.Categorical(df_plot['sleep_debt_category'], 
                                                      categories=category_order, 
                                                      ordered=True)
    df_plot = df_plot.sort_values('sleep_debt_category')
    
    bp = axes[idx].boxplot([df_plot[df_plot['sleep_debt_category'] == cat][feature].dropna() 
                            for cat in category_order],
                           patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    # Set x-tick labels manually
    axes[idx].set_xticklabels(category_order, rotation=45, ha='right')
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Sleep Debt Category', fontsize=10)

plt.suptitle('Behavioral Factors by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 4: Categorical Features vs Target (Stacked Bar Charts)
# Question: How do gender, chronotype, and occupation distribute 
#           across sleep debt categories?
# Why: Stacked bars show proportions within each group
# Alternative: Grouped bars - rejected as stacked better shows composition
# ============================================================
fig4, axes = plt.subplots(1, 3, figsize=(18, 6))
categorical_features = ['gender', 'chronotype', 'occupation']
titles_cat = ['Gender', 'Chronotype', 'Occupation']

for idx, (feat, title) in enumerate(zip(categorical_features, titles_cat)):
    # Create contingency table
    cross_tab = pd.crosstab(df[feat], df['sleep_debt_category'])
    # Normalize to show percentages within each category level
    cross_tab_pct = cross_tab.div(cross_tab.sum(axis=1), axis=0) * 100
    
    # Reorder columns for consistency
    cross_tab_pct = cross_tab_pct.reindex(columns=category_order, fill_value=0)
    
    cross_tab_pct.plot(kind='bar', stacked=True, ax=axes[idx], color=colors, edgecolor='black', linewidth=0.3)
    axes[idx].set_title(f'{title} by Sleep Debt Category', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel(feat, fontsize=10)
    axes[idx].set_ylabel('Percentage (%)', fontsize=10)
    axes[idx].legend(title='Sleep Debt', loc='upper right', fontsize=8)
    axes[idx].tick_params(axis='x', rotation=45)
    axes[idx].set_ylim(0, 105)

plt.suptitle('Categorical Features Distribution by Sleep Debt', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 5: Primary App Category vs Target
# Question: Does the type of app used before bed affect sleep debt?
# Why: Important behavioral factor worth separate visualization
# ============================================================
fig5, ax5 = plt.subplots(figsize=(12, 7))
app_cross = pd.crosstab(df['primary_app_category'], df['sleep_debt_category'])
app_cross_pct = app_cross.div(app_cross.sum(axis=1), axis=0) * 100
app_cross_pct = app_cross_pct.reindex(columns=category_order, fill_value=0)

app_cross_pct.plot(kind='bar', stacked=True, ax=ax5, color=colors, edgecolor='black', linewidth=0.3)
ax5.set_title('Primary App Category by Sleep Debt Category', fontsize=13, fontweight='bold')
ax5.set_xlabel('App Category', fontsize=11)
ax5.set_ylabel('Percentage (%)', fontsize=11)
ax5.legend(title='Sleep Debt', loc='upper right', fontsize=9)
ax5.tick_params(axis='x', rotation=45)
ax5.set_ylim(0, 105)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 6: Correlation Heatmap of Numeric Features
# Question: Which numeric features are correlated with each other 
#           and with the target?
# Why: Heatmap reveals multicollinearity and feature importance hints
# Alternative: Pairplot - rejected due to too many features
# ============================================================
# Select numeric columns for correlation
numeric_cols = ['age', 'bedtime_hour', 'screen_time_before_bed_min', 
                'screen_brightness_pct', 'caffeine_intake_mg', 'caffeine_last_hour',
                'physical_activity_min', 'room_temperature_f', 'ambient_noise_db',
                'sleep_onset_latency_min', 'total_sleep_hours', 'rem_sleep_pct',
                'deep_sleep_pct', 'awakenings_count', 'sleep_efficiency_pct',
                'next_day_fatigue_score']

# Encode target for correlation calculation
df_corr = df.copy()
le_target = LabelEncoder()
df_corr['sleep_debt_encoded'] = le_target.fit_transform(df_corr['sleep_debt_category'])

corr_matrix = df_corr[numeric_cols + ['sleep_debt_encoded']].corr()

fig6, ax6 = plt.subplots(figsize=(14, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
            center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
            ax=ax6, annot_kws={"size": 7})
ax6.set_title('Correlation Matrix of Numeric Features', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 7: Sleep Onset Latency and Awakenings vs Target
# Question: How do sleep quality metrics relate to debt?
# Why: These are direct sleep quality indicators
# ============================================================
fig7, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (feature, title) in enumerate([('sleep_onset_latency_min', 'Sleep Onset Latency (min)'),
                                         ('awakenings_count', 'Awakenings Count')]):
    df_plot = df.copy()
    df_plot['sleep_debt_category'] = pd.Categorical(df_plot['sleep_debt_category'], 
                                                      categories=category_order, 
                                                      ordered=True)
    df_plot = df_plot.sort_values('sleep_debt_category')
    
    bp = axes[idx].boxplot([df_plot[df_plot['sleep_debt_category'] == cat][feature].dropna() 
                            for cat in category_order],
                           patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    # Set x-tick labels manually
    axes[idx].set_xticklabels(category_order, rotation=45, ha='right')
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Sleep Debt Category', fontsize=10)

plt.suptitle('Sleep Quality Metrics by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

print("\n" + "="*80)
print("MODEL RECOMMENDATION AND EVALUATION METRIC")
print("="*80)
print("""
BASED ON THE EDA ANALYSIS:

1. TARGET VARIABLE CHARACTERISTICS:
   - Multi-class classification (4 categories: No Debt, Mild, Moderate, Severe)
   - Potential class imbalance (need to verify exact distribution from Figure 1)
   - Ordinal nature (severity increases from No Debt → Severe)

2. KEY FINDINGS FROM EDA:
   - Strong relationships expected between:
     * total_sleep_hours (lower hours → higher debt)
     * next_day_fatigue_score (higher fatigue → higher debt)
     * sleep_efficiency_pct (lower efficiency → higher debt)
     * sleep_onset_latency_min (longer latency → higher debt)
     * awakenings_count (more awakenings → higher debt)
   - Behavioral factors matter:
     * screen_time_before_bed_min
     * caffeine_intake_mg
     * physical_activity_min
   - Categorical predictors:
     * chronotype (Night Owls may have different patterns)
     * occupation (Students vs Professionals)
     * primary_app_category (Social Media vs others)

3. RECOMMENDED MODEL: RANDOM FOREST CLASSIFIER
   
   WHY RANDOM FOREST?
   a) Handles mixed data types well (numeric + categorical after encoding)
   b) Robust to outliers and non-linear relationships
   c) Provides feature importance rankings
   d) Less prone to overfitting than single decision trees
   e) Works well with moderate class imbalance
   f) No need for feature scaling
   g) Captures interactions between features automatically
   
   ALTERNATIVES CONSIDERED AND REJECTED:
   - Logistic Regression: Rejected because it assumes linear relationships and 
     requires careful handling of multi-class (one-vs-rest). May not capture 
     complex interactions between sleep behaviors.
   
   - Gradient Boosting (XGBoost/LightGBM): Considered as strong alternative.
     Rejected as primary recommendation because Random Forest is simpler to 
     tune, less prone to overfitting on smaller datasets, and provides similar 
     performance with less hyperparameter tuning effort. However, GBM could be 
     tried if RF performance is insufficient.
   
   - Neural Networks: Rejected due to limited data (8500 rows), complexity, 
     and lack of interpretability compared to tree-based methods.
   
   - SVM: Rejected because it scales poorly with large feature sets and 
     requires extensive preprocessing and parameter tuning for multi-class.

4. RECOMMENDED EVALUATION METRIC: WEIGHTED F1-SCORE
   
   WHY WEIGHTED F1-SCORE?
   a) Accounts for class imbalance by weighting each class's F1-score by its 
      support (number of true instances)
   b) Balances precision and recall, important when misclassification costs 
      may differ (missing "Severe" cases is worse than false positives)
   c) More informative than accuracy alone, especially with imbalanced classes
   d) Better than macro F1 when classes have very different frequencies
   
   ALTERNATIVES CONSIDERED AND REJECTED:
   - Accuracy: Rejected because it can be misleading with imbalanced classes.
     A model predicting only the majority class could have high accuracy but 
     poor practical utility.
   
   - Macro F1-Score: Rejected because it treats all classes equally regardless 
     of size. If "Severe" is rare, we still want good performance on it, but 
     weighted F1 better reflects overall performance across the actual 
     distribution.
   
   - Confusion Matrix alone: Useful for diagnosis but not a single metric for 
     model comparison. Should be used alongside F1-score.
   
   - ROC-AUC: Less suitable for multi-class problems and doesn't directly 
     reflect the ordinal nature of sleep debt severity.

5. PREPROCESSING RECOMMENDATIONS:
   - Encode categorical features using One-Hot Encoding or Ordinal Encoding
   - For chronotype and occupation, consider ordinal encoding if there's a 
     natural ordering, otherwise one-hot
   - Handle blue_light_filter_on (boolean) as binary (0/1)
   - No need for scaling with Random Forest
   - Consider creating interaction features (e.g., screen_time × brightness)
   - Address class imbalance if severe using class_weight='balanced' in RF

6. ADDITIONAL METRICS TO MONITOR:
   - Per-class F1-scores (especially for "Severe" category)
   - Confusion matrix to understand misclassification patterns
   - Feature importance plot to validate domain knowledge
""")
```