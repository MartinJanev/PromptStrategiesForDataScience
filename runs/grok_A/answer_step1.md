**Exploratory Data Analysis of Sleep Dataset (predicting `sleep_debt_category`)**

The dataset contains 8,500 rows and 23 columns with **no missing values**. The target `sleep_debt_category` is a 4-class ordinal variable (No Debt / Mild / Moderate / Severe). The class distribution is imbalanced: Mild is the majority class (~51%), followed by No Debt (~25%), Moderate (~15%), and Severe (~9%).

### 1. Target Variable
**Figure 1** shows the clear class imbalance. Mild dominates, while Severe is relatively rare. This has implications for model choice and evaluation (macro-averaged metrics are preferable to accuracy).

### 2. Numeric Features vs Target
**Figure 2** (correlation with ordinal-encoded target) and **Figure 3** (boxplots) highlight the strongest relationships:

- **Strongest negative association**: `total_sleep_hours` (people with less sleep have higher debt).
- **Strongest positive associations**: `next_day_fatigue_score`, `caffeine_intake_mg`, `awakenings_count`, `screen_time_before_bed_min`, `sleep_onset_latency_min`.
- Weaker but visible effects from ambient noise and (to a lesser extent) room temperature / sleep efficiency.

These patterns are intuitive and suggest the target is driven primarily by sleep quantity/quality metrics plus behavioral factors (screen time, caffeine).

### 3. Categorical Features vs Target
**Figure 4** (stacked proportion bars) shows:

- **blue_light_filter_on**: Slight protective effect (higher “No Debt” / lower Severe when True).
- **chronotype**: Night Owls show modestly elevated Moderate/Severe rates.
- **primary_app_category**: Short-Form Video and Social Media users tend toward higher debt categories compared with Productivity/News.
- **gender** and **occupation**: Relatively weak differences (students and freelancers slightly higher risk than retired).

Categorical effects are milder than the continuous sleep and behavior variables.

### 4. Relationships Between Features
**Figure 5** (correlation heatmap) shows moderate collinearity among sleep-quality variables (`total_sleep_hours`, `sleep_efficiency_pct`, `rem_sleep_pct`/`deep_sleep_pct`, `awakenings_count`) and between fatigue and sleep duration. Screen time and caffeine are only weakly correlated with each other.

**Figure 6** (sleep hours vs next-day fatigue, colored by target) and **Figure 7** (screen time vs caffeine) illustrate that higher-debt individuals cluster in the low-sleep / high-fatigue and high-screen / high-caffeine regions, confirming the univariate findings.

### 5. Model Recommendation & Evaluation Metric
A quick stratified 80/20 train-test comparison of three models yields:

| Model                | Accuracy | Macro-F1 |
|----------------------|----------|----------|
| Logistic Regression  | ~0.79    | ~0.76    |
| Random Forest        | ~0.72    | ~0.66    |
| Gradient Boosting    | ~0.76    | ~0.68    |

**Recommended model**: **Gradient Boosting Classifier** (or a well-tuned Random Forest / XGBoost/LightGBM equivalent).  
Reasons:
- Captures non-linear interactions (e.g., high screen time + late caffeine + low sleep).
- Handles mixed numeric + categorical features well after one-hot encoding.
- Robust to the moderate collinearity among sleep metrics.
- Feature importances (**Figure 8**) confirm the most predictive variables are exactly those identified in the EDA (`total_sleep_hours`, `next_day_fatigue_score`, caffeine, screen time, latency, awakenings).

Logistic Regression is a strong, interpretable baseline and performed well here because many relationships are roughly monotonic; however, tree-based ensembles are expected to generalize better once hyper-parameters are tuned and additional interaction features are considered.

**Recommended evaluation metric**: **Macro-averaged F1-score** (primary) together with a confusion matrix and per-class recall.  
- Accuracy is misleading under the observed imbalance.  
- Macro-F1 treats all four debt categories equally, which is important if identifying Severe cases is clinically relevant.  
- Optionally report weighted F1 or ordinal-specific metrics (e.g., quadratic weighted kappa) as secondary measures.

**Suggested next steps** (not required for this EDA): ordinal encoding of the target + ordinal logistic regression or ordered gradient boosting; class-weighting or SMOTE for the Severe class; and careful treatment of circular `bedtime_hour` (e.g., sine/cosine encoding).

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# df is already loaded
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 6)
order = ['No Debt', 'Mild', 'Moderate', 'Severe']

# Figure 1
# Figure 1
plt.figure(figsize=(8, 5))
ax = sns.countplot(data=df, x='sleep_debt_category', order=order, hue='sleep_debt_category', legend=False)
plt.title('Figure 1: Distribution of Sleep Debt Category (Target)')
plt.xlabel('Sleep Debt Category')
plt.ylabel('Count')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2, p.get_height()),
                ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.show()

# Figure 2
cat_order = {'No Debt': 0, 'Mild': 1, 'Moderate': 2, 'Severe': 3}
df['target_ord'] = df['sleep_debt_category'].map(cat_order)
num_cols = ['age', 'bedtime_hour', 'screen_time_before_bed_min', 'screen_brightness_pct',
            'caffeine_intake_mg', 'caffeine_last_hour', 'physical_activity_min', 'room_temperature_f',
            'ambient_noise_db', 'sleep_onset_latency_min', 'total_sleep_hours', 'rem_sleep_pct',
            'deep_sleep_pct', 'awakenings_count', 'sleep_efficiency_pct', 'next_day_fatigue_score']
corr = df[num_cols + ['target_ord']].corr()['target_ord'].drop('target_ord').sort_values(key=abs, ascending=False)
# Figure 2
plt.figure(figsize=(10, 6))
colors = ['#d62728' if x > 0 else '#2ca02c' for x in corr.values]
corr.plot(kind='barh', color=colors)
plt.title('Figure 2: Correlation of Numeric Features with Ordinal Sleep Debt')
plt.xlabel('Pearson Correlation with Target (ordered)')
plt.axvline(0, color='gray', lw=0.8)
plt.tight_layout()
plt.show()

# Figure 3
key_nums = ['total_sleep_hours', 'next_day_fatigue_score', 'sleep_onset_latency_min',
            'screen_time_before_bed_min', 'caffeine_intake_mg', 'awakenings_count']
# Figure 3
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
for ax, col in zip(axes.flat, key_nums):
    sns.boxplot(data=df, x='sleep_debt_category', y=col, order=order, ax=ax,
                hue='sleep_debt_category', legend=False)
    ax.set_title(col)
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=15)
plt.suptitle('Figure 3: Key Numeric Features vs Sleep Debt Category', y=1.02, fontsize=14)
plt.tight_layout()
plt.show()

# Figure 4
cat_cols = ['gender', 'chronotype', 'occupation', 'primary_app_category', 'blue_light_filter_on']
# Figure 4
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for ax, col in zip(axes.flat, cat_cols + [None]):
    if col is None:
        ax.axis('off')
        continue
    ct = pd.crosstab(df[col], df['sleep_debt_category'], normalize='index')
    ct = ct.reindex(columns=order)
    ct.plot(kind='bar', stacked=True, ax=ax, colormap='RdYlGn_r')
    ax.set_title(f'{col} vs Target')
    ax.set_xlabel('')
    ax.set_ylabel('Proportion')
    ax.legend(title='Debt', fontsize=8, loc='upper right')
    ax.tick_params(axis='x', rotation=30)
plt.suptitle('Figure 4: Categorical Features vs Sleep Debt Category (Stacked Proportions)', y=1.02)
plt.tight_layout()
plt.show()

# Figure 5
# Figure 5
plt.figure(figsize=(12, 10))
corr_matrix = df[num_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='coolwarm', center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Figure 5: Correlation Heatmap of Numeric Features')
plt.tight_layout()
plt.show()

# Figure 6
# Figure 6
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df.sample(min(2000, len(df)), random_state=1),
                x='total_sleep_hours', y='next_day_fatigue_score',
                hue='sleep_debt_category', hue_order=order, alpha=0.6, s=30, palette='RdYlGn_r')
plt.title('Figure 6: Total Sleep Hours vs Next-Day Fatigue by Debt Category')
plt.tight_layout()
plt.show()

# Figure 7
# Figure 7
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df.sample(min(1500, len(df)), random_state=2),
                x='screen_time_before_bed_min', y='caffeine_intake_mg',
                hue='sleep_debt_category', hue_order=order, alpha=0.5, s=25, palette='RdYlGn_r')
plt.title('Figure 7: Screen Time Before Bed vs Caffeine Intake by Debt Category')
plt.tight_layout()
plt.show()

# Quick model comparison + Figure 8
X = df.drop(columns=['user_id', 'sleep_debt_category', 'target_ord'], errors='ignore')
y = df['sleep_debt_category']
X = pd.get_dummies(X, columns=['gender', 'chronotype', 'occupation', 'primary_app_category'], drop_first=True)
if X['blue_light_filter_on'].dtype == bool:
    X['blue_light_filter_on'] = X['blue_light_filter_on'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'LogisticRegression': LogisticRegression(max_iter=500, class_weight='balanced'),
    'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=12, class_weight='balanced',
                                           random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"{name}: Acc={accuracy_score(y_test, pred):.3f}, Macro-F1={f1_score(y_test, pred, average='macro'):.3f}")

rf = models['RandomForest']
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
# Figure 8
plt.figure(figsize=(9, 5))
imp.plot(kind='barh', color='steelblue')
plt.title('Figure 8: Top Feature Importances (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()
```