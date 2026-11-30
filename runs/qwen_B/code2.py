import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import warnings

warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# Define consistent category order
category_order = ['No Debt', 'Mild', 'Moderate', 'Severe']
colors = ['#2ecc71', '#f39c12', '#e67e22', '#e74c3c']

# ============================================================
# Figure 1: Target Variable Distribution
# Question: What is the distribution of sleep_debt_category?
# Why: Bar chart clearly shows extreme class imbalance (Severe=0.3%)
# Alternative: Pie chart - rejected for poor comparability of small slices
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 6))
target_counts = df['sleep_debt_category'].value_counts()
bars = ax1.bar(category_order, [target_counts.get(cat, 0) for cat in category_order],
               color=colors, edgecolor='black', linewidth=0.5)
ax1.set_title('Distribution of Sleep Debt Categories', fontsize=14, fontweight='bold')
ax1.set_xlabel('Sleep Debt Category', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.tick_params(axis='both', labelsize=11)
for bar, count in zip(bars, [target_counts.get(cat, 0) for cat in category_order]):
    height = bar.get_height()
    pct = count / len(df) * 100
    ax1.text(bar.get_x() + bar.get_width() / 2., height,
             f'{count}\n({pct:.1f}%)',
             ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================
# Figure 2: Key Numeric Features vs Target (Box Plots)
# Question: How do total_sleep_hours, next_day_fatigue_score,
#           and sleep_efficiency_pct vary by sleep debt category?
# Why: Box plots reveal strong monotonic trends and class separation
# Alternative: Violin plots - rejected; box plots clearer for median comparison
# ============================================================
fig2, axes = plt.subplots(1, 3, figsize=(18, 6))
numeric_features_for_box = ['total_sleep_hours', 'next_day_fatigue_score', 'sleep_efficiency_pct']
titles = ['Total Sleep Hours', 'Next Day Fatigue Score', 'Sleep Efficiency (%)']

for idx, (feature, title) in enumerate(zip(numeric_features_for_box, titles)):
    df_plot = df.copy()
    df_plot['sleep_debt_category'] = pd.Categorical(df_plot['sleep_debt_category'],
                                                    categories=category_order, ordered=True)
    df_plot = df_plot.sort_values('sleep_debt_category')

    # FIXED: Removed 'labels' parameter; set xticklabels separately
    bp = axes[idx].boxplot([df_plot[df_plot['sleep_debt_category'] == cat][feature].dropna()
                            for cat in category_order],
                           patch_artist=True)

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    axes[idx].set_xticklabels(category_order, rotation=45, ha='right')
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Sleep Debt Category', fontsize=10)

plt.suptitle('Key Numeric Features by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 3: Behavioral Factors vs Target
# Question: Do screen_time, caffeine, and physical activity predict debt?
# Why: Box plots show screen_time has signal; caffeine/activity do not
# Alternative: Scatter plots - rejected; too much overlap for categorical target
# ============================================================
fig3, axes = plt.subplots(1, 3, figsize=(18, 6))
# NOTE: caffeine_intake_mg and physical_activity_min dropped from analysis
# due to no discrimination, but kept here for completeness of EDA
behavioral_numeric = ['screen_time_before_bed_min', 'caffeine_intake_mg', 'physical_activity_min']
titles_add = ['Screen Time Before Bed (min)', 'Caffeine Intake (mg)', 'Physical Activity (min)']

for idx, (feature, title) in enumerate(zip(behavioral_numeric, titles_add)):
    df_plot = df.copy()
    df_plot['sleep_debt_category'] = pd.Categorical(df_plot['sleep_debt_category'],
                                                    categories=category_order, ordered=True)
    df_plot = df_plot.sort_values('sleep_debt_category')

    # FIXED: Removed 'labels' parameter
    bp = axes[idx].boxplot([df_plot[df_plot['sleep_debt_category'] == cat][feature].dropna()
                            for cat in category_order],
                           patch_artist=True)

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    axes[idx].set_xticklabels(category_order, rotation=45, ha='right')
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Sleep Debt Category', fontsize=10)

plt.suptitle('Behavioral Factors by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 4: Categorical Features vs Target (Stacked Bar Charts)
# Question: How do gender, chronotype, and occupation relate to debt?
# Why: Stacked bars show composition; chronotype is key predictor
# Alternative: Grouped bars - rejected; stacked better for proportional view
# ============================================================
fig4, axes = plt.subplots(1, 3, figsize=(18, 6))
categorical_features = ['gender', 'chronotype', 'occupation']
titles_cat = ['Gender', 'Chronotype', 'Occupation']

for idx, (feat, title) in enumerate(zip(categorical_features, titles_cat)):
    cross_tab = pd.crosstab(df[feat], df['sleep_debt_category'])
    cross_tab_pct = cross_tab.div(cross_tab.sum(axis=1), axis=0) * 100
    cross_tab_pct = cross_tab_pct.reindex(columns=category_order, fill_value=0)

    cross_tab_pct.plot(kind='bar', stacked=True, ax=axes[idx],
                       color=colors, edgecolor='black', linewidth=0.3)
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
# Question: Does app type before bed affect sleep debt?
# Why: E-Reading shows protective effect; Gaming/Streaming show risk
# Alternative: Mosaic plot - rejected; stacked bars more intuitive
# ============================================================
fig5, ax5 = plt.subplots(figsize=(12, 7))
app_cross = pd.crosstab(df['primary_app_category'], df['sleep_debt_category'])
app_cross_pct = app_cross.div(app_cross.sum(axis=1), axis=0) * 100
app_cross_pct = app_cross_pct.reindex(columns=category_order, fill_value=0)

app_cross_pct.plot(kind='bar', stacked=True, ax=ax5,
                   color=colors, edgecolor='black', linewidth=0.3)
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
# Question: Which numeric features correlate with target and each other?
# Why: Identifies multicollinearity and weak predictors (caffeine, awakenings)
# Alternative: Pairplot - rejected; too many features for readable grid
# ============================================================
numeric_cols = ['age', 'bedtime_hour', 'screen_time_before_bed_min',
                'screen_brightness_pct', 'caffeine_last_hour',
                'room_temperature_f', 'ambient_noise_db',
                'sleep_onset_latency_min', 'total_sleep_hours', 'rem_sleep_pct',
                'deep_sleep_pct', 'sleep_efficiency_pct',
                'next_day_fatigue_score']
# NOTE: caffeine_intake_mg, physical_activity_min, awakenings_count excluded
# from heatmap focus as they showed no signal in boxplots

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
# Figure 7: Sleep Quality Metrics vs Target
# Question: How do sleep onset latency and awakenings relate to debt?
# Why: Latency shows clear trend; awakenings shows NO discrimination
# Alternative: KDE plots - rejected; box plots better for outlier detection
# ============================================================
fig7, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (feature, title) in enumerate([('sleep_onset_latency_min', 'Sleep Onset Latency (min)'),
                                        ('awakenings_count', 'Awakenings Count')]):
    df_plot = df.copy()
    df_plot['sleep_debt_category'] = pd.Categorical(df_plot['sleep_debt_category'],
                                                    categories=category_order, ordered=True)
    df_plot = df_plot.sort_values('sleep_debt_category')

    # FIXED: Removed 'labels' parameter
    bp = axes[idx].boxplot([df_plot[df_plot['sleep_debt_category'] == cat][feature].dropna()
                            for cat in category_order],
                           patch_artist=True)

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    axes[idx].set_xticklabels(category_order, rotation=45, ha='right')
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Sleep Debt Category', fontsize=10)

plt.suptitle('Sleep Quality Metrics by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

print("\n" + "=" * 80)
print("UPDATED MODEL RECOMMENDATION AND EVALUATION METRIC")
print("=" * 80)
print("""
BASED ON COMPREHENSIVE EDA ANALYSIS:

1. CRITICAL FINDING - EXTREME CLASS IMBALANCE:
   - "Severe" class has only 25 samples (0.3%) - statistically insufficient
   - RECOMMENDATION: Merge "Severe" into "Moderate" for robust 3-class model
   - ALTERNATIVE: If 4-class required, use SMOTE or class_weight='balanced'
     BUT expect poor performance on "Severe" due to sample size

2. FEATURE SELECTION UPDATES:
   KEEP (Strong Signal):
   - total_sleep_hours (r=-0.51, clear boxplot separation)
   - next_day_fatigue_score (r=0.48, monotonic increase with debt)
   - sleep_efficiency_pct (r=-0.54, strong negative correlation)
   - sleep_onset_latency_min (clear boxplot trend despite low linear r)
   - chronotype (Night Owls >> Early Birds for debt)
   - primary_app_category (E-Reading protective, Gaming/Streaming risky)

   DROP (No Discriminative Power):
   - caffeine_intake_mg (identical distributions across all classes)
   - physical_activity_min (no meaningful variation by debt category)
   - awakenings_count (medians identical ~2 across all categories)
   - ambient_noise_db, room_temperature_f (near-zero correlations)

3. RECOMMENDED MODEL: GRADIENT BOOSTING (XGBoost/LightGBM)

   WHY GRADIENT BOOSTING OVER RANDOM FOREST?
   a) Superior handling of extreme class imbalance via scale_pos_weight
   b) Better performance on tabular data with mixed signal/noise features
   c) Built-in feature importance helps validate our EDA findings
   d) More robust to the dropped noisy features than RF
   e) Can naturally handle the ordinal nature of sleep debt

   RANDOM FOREST REMAINS VALID BUT:
   - Less effective at leveraging the strong signals we identified
   - May overfit to noise from dropped features without careful tuning
   - Requires more manual imbalance handling

4. RECOMMENDED EVALUATION METRIC: MACRO F1-SCORE + CONFUSION MATRIX

   WHY MACRO F1 (if keeping 4 classes)?
   a) Treats all classes equally - critical when "Severe" has only 25 samples
   b) Prevents model from ignoring minority class entirely
   c) More honest assessment than weighted F1 with extreme imbalance

   IF MERGING TO 3 CLASSES: Use WEIGHTED F1-SCORE
   a) Reflects actual distribution after merging
   b) Balances precision/recall across meaningful categories

   MANDATORY ADDITIONAL METRICS:
   - Per-class F1 scores (especially monitor "Severe" if kept)
   - Confusion matrix (essential to see misclassification patterns)
   - Precision-Recall curve (better than ROC for imbalanced data)

5. PREPROCESSING PIPELINE:
   Step 1: Merge "Severe" → "Moderate" (recommended) OR apply SMOTE
   Step 2: Drop caffeine_intake_mg, physical_activity_min, awakenings_count
   Step 3: Ordinal encode chronotype (Early Bird=0, Intermediate=1, Night Owl=2)
   Step 4: One-hot encode gender, occupation, primary_app_category
   Step 5: Binary encode blue_light_filter_on (0/1)
   Step 6: NO scaling needed for tree-based models
   Step 7: Create interaction: screen_time × screen_brightness (optional)

6. VALIDATION STRATEGY:
   - Stratified K-Fold (k=5) to preserve class ratios in folds
   - Monitor per-class metrics, not just aggregate
   - Feature importance plot to confirm EDA-driven feature selection
""")