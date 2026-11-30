import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, make_scorer

# Assume df is already loaded
# Drop pure identifier
df = df.drop(columns=['user_id'])

# ---------- Figure 1 ----------
# Target distribution
plt.figure(figsize=(8, 5))
ax = sns.countplot(data=df, x='sleep_debt_category',
                   order=['No Debt', 'Mild', 'Moderate', 'Severe'],
                   palette='viridis')
total = len(df)
for p in ax.patches:
    height = p.get_height()
    ax.annotate(f'{height}\n({height/total:.1%})',
                (p.get_x() + p.get_width()/2., height),
                ha='center', va='bottom', fontsize=9)
plt.title('Figure 1: Distribution of sleep_debt_category')
plt.xlabel('Sleep Debt Category')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# ---------- Figure 2 ----------
# Key numeric features vs target (box-plots)
key_nums = ['total_sleep_hours', 'sleep_efficiency_pct',
            'next_day_fatigue_score', 'sleep_onset_latency_min',
            'awakenings_count', 'screen_time_before_bed_min',
            'caffeine_intake_mg', 'physical_activity_min', 'age']

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
axes = axes.flatten()
order = ['No Debt', 'Mild', 'Moderate', 'Severe']
for i, col in enumerate(key_nums):
    sns.boxplot(data=df, x='sleep_debt_category', y=col,
                order=order, ax=axes[i], palette='Set2')
    axes[i].set_title(col)
    axes[i].tick_params(axis='x', rotation=30)
plt.suptitle('Figure 2: Key numeric features vs sleep_debt_category', y=1.02)
plt.tight_layout()
plt.show()

# ---------- Figure 3 ----------
# Correlation heatmap of numeric columns
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
corr = df[num_cols].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, annot=False, cmap='coolwarm', center=0,
            square=True, linewidths=0.5)
plt.title('Figure 3: Pearson correlation heatmap of numeric features')
plt.tight_layout()
plt.show()

# ---------- Figure 4 ----------
# Categorical features vs target
cats = ['gender', 'chronotype', 'occupation',
        'primary_app_category', 'blue_light_filter_on']
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for i, col in enumerate(cats):
    ct = pd.crosstab(df[col], df['sleep_debt_category'], normalize='index')
    ct = ct.reindex(columns=order)
    ct.plot(kind='bar', stacked=True, ax=axes[i], colormap='viridis')
    axes[i].set_title(f'{col} vs target (normalized)')
    axes[i].legend(title='Debt', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=7)
    axes[i].tick_params(axis='x', rotation=45)
# hide unused subplot
axes[-1].set_visible(False)
plt.suptitle('Figure 4: Categorical features vs sleep_debt_category (row-normalized)', y=1.02)
plt.tight_layout()
plt.show()

# ---------- Figure 5 ----------
# Joint relationship of two strong predictors colored by target
plt.figure(figsize=(9, 7))
sns.scatterplot(data=df, x='total_sleep_hours', y='next_day_fatigue_score',
                hue='sleep_debt_category', hue_order=order,
                palette='viridis', alpha=0.6, s=25)
plt.title('Figure 5: total_sleep_hours vs next_day_fatigue_score by debt category')
plt.legend(title='Debt category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# ---------- Figure 6 ----------
# Bedtime hour distribution (shows wrap-around)
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x='bedtime_hour', hue='sleep_debt_category',
             hue_order=order, element='step', stat='density',
             common_norm=False, palette='viridis')
plt.title('Figure 6: Density of bedtime_hour by sleep_debt_category\n(note circular nature around midnight)')
plt.xlabel('Bedtime hour (0–24)')
plt.tight_layout()
plt.show()

# ---------- Quick model sanity check (not a full CV pipeline) ----------
# Prepare simple features for a baseline Random Forest
X = df.drop(columns=['sleep_debt_category'])
y = df['sleep_debt_category']

# Encode target
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Simple preprocessing: one-hot for object/bool columns
cat_cols = X.select_dtypes(include=['object', 'bool']).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])

pipe = Pipeline([
    ('prep', preprocessor),
    ('rf', RandomForestClassifier(n_estimators=200, max_depth=12,
                                  class_weight='balanced_subsample',
                                  random_state=42, n_jobs=-1))
])

# Macro-F1 via 5-fold CV (quick check)
macro_f1 = make_scorer(f1_score, average='macro')
scores = cross_val_score(pipe, X, y_enc, cv=5, scoring=macro_f1, n_jobs=-1)
print(f'Baseline RF 5-fold macro-F1: {scores.mean():.3f} ± {scores.std():.3f}')
print('Recommended model: RandomForestClassifier (with class_weight or balanced sampling)')
print('Recommended metric: macro-averaged F1-score')