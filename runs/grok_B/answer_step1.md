**Exploratory Data Analysis (EDA) plan and decisions**

The target `sleep_debt_category` is a 4-class ordinal/string categorical variable (No Debt / Mild / Moderate / Severe). From the provided `df.describe(include='all')`, Mild is the modal class (~51.7 %). This is a multiclass classification problem with moderate imbalance. `user_id` is a pure identifier and will be dropped for modeling; it is never used in visualizations or analysis. All other columns are retained initially. Blue-light filter is Boolean and will be treated as categorical. No missing values are indicated in the summary statistics, so no imputation step is required. Outliers exist (e.g., caffeine up to 500 mg, screen time up to 240 min, awakenings up to 11) but will be examined rather than automatically clipped, because they may be genuine extreme behaviors relevant to sleep debt.

**Target variable**

**Figure 1 – Target class distribution**  
1. Question answered: What is the base-rate / imbalance of the four sleep-debt categories?  
2. Why a countplot (seaborn) fits: the target is a low-cardinality string categorical; a simple bar chart of counts (with percentages annotated) directly shows frequency and imbalance.  
3. Alternative considered: pie chart – rejected because absolute counts and relative differences are harder to judge visually, especially with four slices.

**Numeric features vs target**

Key continuous predictors that theory and domain knowledge link to sleep debt are: `total_sleep_hours`, `sleep_efficiency_pct`, `next_day_fatigue_score`, `sleep_onset_latency_min`, `awakenings_count`, `screen_time_before_bed_min`, `caffeine_intake_mg`, `physical_activity_min`, `age`.  

**Figure 2 – Box-plots of the most predictive numeric features by target class**  
1. Question: How do the distributions of the strongest numeric sleep-quality and lifestyle variables differ across the four debt categories?  
2. Why box-plots: they summarize median, IQR and outliers for continuous variables stratified by a categorical target; the data types (float/int vs ordered string) match perfectly.  
3. Alternative: violin plots – rejected for the first pass because the sample is large (8 500) and the extra density detail can clutter a multi-panel figure; box-plots remain more readable.

**Figure 3 – Correlation heatmap of all numeric features**  
1. Question: Which numeric variables are linearly associated with each other and (indirectly) with the target via proxies such as fatigue or total sleep?  
2. Why Pearson heatmap (seaborn): all selected columns are continuous or discrete numeric; a correlation matrix quickly surfaces multicollinearity and strong pairwise relationships.  
3. Alternative: Spearman rank correlation – considered because some variables (caffeine, awakenings) are right-skewed, but Pearson is still the default first look and easier to interpret for linear models later.

**Categorical features vs target**

**Figure 4 – Stacked or grouped bar charts of the main categoricals vs target**  
1. Question: Do gender, chronotype, occupation, primary app category and blue-light-filter use show different class distributions of sleep debt?  
2. Why countplots with `hue=sleep_debt_category` (or normalized stacked bars): both the predictors and the target are low-cardinality categoricals; the plot directly visualizes conditional frequencies.  
3. Alternative: chi-squared heat-map of residuals – more statistical but less intuitive for an EDA audience; visual counts/proportions were preferred.

**Relationships among features / additional diagnostics**

**Figure 5 – Pair-wise scatter / joint view of the two strongest continuous predictors colored by target**  
1. Question: Is there a clear joint relationship (e.g., total sleep vs fatigue) that separates the debt classes?  
2. Why a seaborn jointplot or scatter with hue: both axes are continuous, the target is categorical, and the plot reveals both marginal distributions and the class-conditional cloud.  
3. Alternative: 3-D scatter – rejected because it is harder to read in static form.

**Figure 6 – Distribution of bedtime_hour (circular nature) and its relation to target**  
1. Question: Does the circular “late-night vs early-morning” pattern of bedtime differ by debt class?  
2. Why a histogram / KDE faceted by target (or polar if needed): bedtime is recorded on a 0–24 scale that wraps around midnight; a simple density plot still shows the bimodal pattern (early evening vs after-midnight).  
3. Alternative: convert to minutes-from-midnight and treat as linear – possible later for modeling, but the raw histogram first reveals the data as-is.

**Modeling recommendation (after the above EDA)**

- Algorithm: Random Forest Classifier (scikit-learn).  
  Reasons: handles mixed numeric + categorical features after simple ordinal/one-hot encoding, is robust to outliers and non-linearities, provides feature-importance rankings that match the EDA findings, and works well on moderately imbalanced multiclass data without heavy tuning.  
  Alternatives considered: Logistic Regression (rejected because many relationships look non-linear and interactions are expected); GradientBoostingClassifier (also strong, but Random Forest is faster to train/interpret for a first baseline and less sensitive to hyper-parameters).

- Evaluation metric: Macro-averaged F1-score.  
  Reasons: four classes, Mild dominates, so accuracy alone would be optimistic; macro-F1 treats every class equally and penalizes poor performance on the rarer Severe/Moderate classes.  
  Alternative: Weighted F1 – considered, but macro is preferred when the rarer severe-debt class is clinically important; balanced accuracy is another option but F1 is more standard for reporting.

Encoding plan (to be reflected in code comments):  
- Ordinal for chronotype if ordered, otherwise one-hot.  
- One-hot for gender, occupation, primary_app_category.  
- Boolean already numeric for blue_light_filter_on.  
- Drop user_id.  
- No scaling needed for tree models.

All code that produces the figures and performs the minimal checks is collected in a single block at the end.

```python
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
```