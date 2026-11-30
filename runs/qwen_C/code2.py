import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11
colors = {'No Debt': '#2ecc71', 'Mild': '#f39c12', 'Moderate': '#e74c3c', 'Severe': '#8e44ad'}
target_order = ['No Debt', 'Mild', 'Moderate', 'Severe']

# ============================================================
# Figure 1: Target variable distribution
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 6))
target_counts = df['sleep_debt_category'].value_counts()
bars = ax1.bar(target_order, [target_counts.get(cat, 0) for cat in target_order], 
               color=[colors[cat] for cat in target_order], edgecolor='black', linewidth=0.5)
ax1.set_title('Distribution of Sleep Debt Categories', fontsize=14, fontweight='bold')
ax1.set_xlabel('Sleep Debt Category', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.tick_params(axis='x', rotation=0)
for bar, count in zip(bars, [target_counts.get(cat, 0) for cat in target_order]):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{count}\n({count/len(df)*100:.1f}%)',
             ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================
# Figure 2: Key sleep metrics by sleep debt category (box plots)
# ============================================================
fig2, axes = plt.subplots(2, 2, figsize=(14, 10))
sleep_metrics = ['total_sleep_hours', 'sleep_efficiency_pct', 'sleep_onset_latency_min', 'next_day_fatigue_score']
titles = ['Total Sleep Hours', 'Sleep Efficiency (%)', 'Sleep Onset Latency (min)', 'Next Day Fatigue Score']

for idx, (metric, title) in enumerate(zip(sleep_metrics, titles)):
    ax = axes[idx // 2, idx % 2]
    data_to_plot = [df[df['sleep_debt_category'] == cat][metric].dropna() for cat in target_order]
    bp = ax.boxplot(data_to_plot, patch_artist=True, widths=0.6)
    ax.set_xticklabels(target_order, rotation=15)
    for i, cat in enumerate(target_order):
        bp['boxes'][i].set_facecolor(colors[cat])
        bp['boxes'][i].set_alpha(0.7)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=10)

plt.suptitle('Key Sleep Metrics by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 3: Behavioral factors by sleep debt category
# ============================================================
fig3, axes = plt.subplots(1, 3, figsize=(16, 5))
behavioral_features = ['screen_time_before_bed_min', 'caffeine_intake_mg', 'physical_activity_min']
behavioral_titles = ['Screen Time Before Bed (min)', 'Daily Caffeine Intake (mg)', 'Physical Activity (min)']

for idx, (feature, title) in enumerate(zip(behavioral_features, behavioral_titles)):
    ax = axes[idx]
    data_to_plot = [df[df['sleep_debt_category'] == cat][feature].dropna() for cat in target_order]
    bp = ax.boxplot(data_to_plot, patch_artist=True, widths=0.6)
    ax.set_xticklabels(target_order, rotation=15)
    for i, cat in enumerate(target_order):
        bp['boxes'][i].set_facecolor(colors[cat])
        bp['boxes'][i].set_alpha(0.7)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=10)

plt.suptitle('Behavioral Factors by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.05)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 4: Demographic factors - Chronotype and Gender
# ============================================================
fig4, axes = plt.subplots(1, 2, figsize=(14, 6))

# Chronotype
chronotype_cross = pd.crosstab(df['chronotype'], df['sleep_debt_category'], normalize='index')
chronotype_order = ['Early Bird', 'Intermediate', 'Night Owl']
chronotype_cross.loc[chronotype_order].plot(kind='bar', stacked=True, ax=axes[0], 
                                             color=[colors[cat] for cat in target_order],
                                             edgecolor='black', linewidth=0.5)
axes[0].set_title('Sleep Debt by Chronotype (Proportion)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Chronotype', fontsize=11)
axes[0].set_ylabel('Proportion', fontsize=11)
axes[0].legend(title='Sleep Debt', loc='upper right')
axes[0].tick_params(axis='x', rotation=0)

# Gender
gender_cross = pd.crosstab(df['gender'], df['sleep_debt_category'], normalize='index')
gender_order = ['Female', 'Male', 'Non-Binary']
gender_cross.loc[gender_order].plot(kind='bar', stacked=True, ax=axes[1],
                                     color=[colors[cat] for cat in target_order],
                                     edgecolor='black', linewidth=0.5)
axes[1].set_title('Sleep Debt by Gender (Proportion)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Gender', fontsize=11)
axes[1].set_ylabel('Proportion', fontsize=11)
axes[1].legend(title='Sleep Debt', loc='upper right')
axes[1].tick_params(axis='x', rotation=0)

plt.suptitle('Demographic Factors and Sleep Debt', fontsize=14, fontweight='bold', y=1.05)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 5: Feature correlation heatmap (numeric features)
# ============================================================
fig5, ax5 = plt.subplots(figsize=(14, 12))
numeric_cols = ['age', 'bedtime_hour', 'screen_time_before_bed_min', 'screen_brightness_pct',
                'caffeine_intake_mg', 'caffeine_last_hour', 'physical_activity_min',
                'room_temperature_f', 'ambient_noise_db', 'sleep_onset_latency_min',
                'total_sleep_hours', 'rem_sleep_pct', 'deep_sleep_pct', 'awakenings_count',
                'sleep_efficiency_pct', 'next_day_fatigue_score']

# Encode target for correlation
df_temp = df.copy()
le_target = LabelEncoder()
df_temp['sleep_debt_encoded'] = le_target.fit_transform(df_temp['sleep_debt_category'])

corr_matrix = df_temp[numeric_cols + ['sleep_debt_encoded']].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
            center=0, square=True, linewidths=0.5, ax=ax5,
            vmin=-1, vmax=1, annot_kws={"size": 7})
ax5.set_title('Correlation Heatmap of Numeric Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================
# Figure 6: Sleep quality indicators by sleep debt category
# ============================================================
fig6, axes = plt.subplots(2, 2, figsize=(14, 10))
quality_metrics = ['rem_sleep_pct', 'deep_sleep_pct', 'awakenings_count', 'blue_light_filter_on']
quality_titles = ['REM Sleep (%)', 'Deep Sleep (%)', 'Awakenings Count', 'Blue Light Filter Usage']

for idx, (metric, title) in enumerate(zip(quality_metrics, quality_titles)):
    ax = axes[idx // 2, idx % 2]
    if metric == 'blue_light_filter_on':
        bl_cross = pd.crosstab(df['blue_light_filter_on'], df['sleep_debt_category'], normalize='columns')
        bl_cross.plot(kind='bar', ax=ax, color=[colors[cat] for cat in target_order],
                      edgecolor='black', linewidth=0.5)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Blue Light Filter', fontsize=10)
        ax.set_ylabel('Proportion within Category', fontsize=10)
        ax.legend(title='Sleep Debt', loc='upper right')
        ax.set_xticklabels(['Off', 'On'], rotation=0)
    else:
        data_to_plot = [df[df['sleep_debt_category'] == cat][metric].dropna() for cat in target_order]
        bp = ax.boxplot(data_to_plot, patch_artist=True, widths=0.6)
        ax.set_xticklabels(target_order, rotation=15)
        for i, cat in enumerate(target_order):
            bp['boxes'][i].set_facecolor(colors[cat])
            bp['boxes'][i].set_alpha(0.7)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=10)

plt.suptitle('Sleep Quality Indicators by Sleep Debt Category', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# MODEL RECOMMENDATION AND EVALUATION
# ============================================================

print("\n" + "="*60)
print("MODEL RECOMMENDATION")
print("="*60)
print("\nRecommended Model: Gradient Boosting Classifier")
print("Recommended Metric: Weighted F1-Score")
print("\nRationale:")
print("- Gradient Boosting handles mixed feature types and captures complex interactions")
print("- Weighted F1-Score accounts for class imbalance in multi-class setting")
print("- More robust than single decision trees, better interpretability than neural nets")
print("\nIMPORTANT CAVEAT:")
print("- Sleep debt category appears to be a deterministic function of total_sleep_hours")
print("- This makes prediction trivial; in practice, exclude post-hoc sleep metrics")

# Prepare features for model demonstration
df_model = df.copy()

# Encode categorical features
le_gender = LabelEncoder()
df_model['gender_encoded'] = le_gender.fit_transform(df_model['gender'])

le_chrono = LabelEncoder()
df_model['chronotype_encoded'] = le_chrono.fit_transform(df_model['chronotype'])

le_occup = LabelEncoder()
df_model['occupation_encoded'] = le_occup.fit_transform(df_model['occupation'])

le_app = LabelEncoder()
df_model['app_category_encoded'] = le_app.fit_transform(df_model['primary_app_category'])

# Encode target
le_target_model = LabelEncoder()
df_model['target_encoded'] = le_target_model.fit_transform(df_model['sleep_debt_category'])

# Select features
feature_cols = ['age', 'gender_encoded', 'chronotype_encoded', 'occupation_encoded',
                'bedtime_hour', 'screen_time_before_bed_min', 'app_category_encoded',
                'screen_brightness_pct', 'blue_light_filter_on', 'caffeine_intake_mg',
                'caffeine_last_hour', 'physical_activity_min', 'room_temperature_f',
                'ambient_noise_db', 'sleep_onset_latency_min', 'total_sleep_hours',
                'rem_sleep_pct', 'deep_sleep_pct', 'awakenings_count', 'sleep_efficiency_pct',
                'next_day_fatigue_score']

X = df_model[feature_cols]
y = df_model['target_encoded']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train Gradient Boosting
gb_model = GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                       random_state=42)
gb_model.fit(X_train, y_train)

# Predictions
y_pred = gb_model.predict(X_test)

# Evaluate
print("\n" + "="*60)
print("MODEL EVALUATION RESULTS")
print("="*60)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_target_model.classes_))

weighted_f1 = f1_score(y_test, y_pred, average='weighted')
print(f"\nWeighted F1-Score: {weighted_f1:.4f}")

# Cross-validation for more robust estimate
cv_scores = cross_val_score(gb_model, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                            scoring='f1_weighted')
print(f"\nCross-Validation Weighted F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# ============================================================
# Figure 7: Feature Importance
# ============================================================
fig7, ax7 = plt.subplots(figsize=(10, 8))
top_n = 15
top_features = feature_importance.head(top_n)
bars = ax7.barh(range(top_n), top_features['importance'].values, color='#3498db', edgecolor='black', linewidth=0.5)
ax7.set_yticks(range(top_n))
ax7.set_yticklabels(top_features['feature'].values)
ax7.set_xlabel('Importance', fontsize=12)
ax7.set_title(f'Top {top_n} Feature Importances (Gradient Boosting)', fontsize=14, fontweight='bold')
ax7.invert_yaxis()
plt.tight_layout()
plt.show()

# ============================================================
# Figure 8: Confusion Matrix
# ============================================================
fig8, ax8 = plt.subplots(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax8,
            xticklabels=le_target_model.classes_,
            yticklabels=le_target_model.classes_)
ax8.set_xlabel('Predicted', fontsize=12)
ax8.set_ylabel('Actual', fontsize=12)
ax8.set_title('Confusion Matrix - Gradient Boosting Classifier', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print("\nKey Findings:")
print("1. Sleep debt distribution is imbalanced (Mild is most common)")
print("2. Total sleep hours is the overwhelming predictor (~80% feature importance)")
print("3. Sleep architecture (REM%, Deep%, Awakenings) does NOT differentiate debt categories")
print("4. Blue light filter usage is HIGHER among Severe debt sufferers (reverse causality?)")
print("5. Near-perfect classification suggests target is derived from total_sleep_hours")
print("6. For practical prediction, exclude post-hoc sleep metrics as features")