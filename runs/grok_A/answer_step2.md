**1. Conclusions from each figure (what is actually visible)**

**Figure 1**  
Severe class is almost non-existent (only 25 samples). Mild dominates (4393), followed by Moderate (2361) and No Debt (1721). The target is extremely imbalanced; any model that ignores this will look artificially good on accuracy.

**Figure 2**  
`total_sleep_hours` has a strong negative correlation (~–0.65) and `next_day_fatigue_score` a strong positive correlation (~+0.55) with the ordinal target. `sleep_onset_latency_min`, `caffeine_intake_mg` and `screen_time_before_bed_min` show weaker positive associations. `bedtime_hour` is moderately negative. Most other numeric features are near zero.

**Figure 3**  
- `total_sleep_hours` and `next_day_fatigue_score` show clear, almost monotonic separation across the four categories (boxes barely overlap).  
- `sleep_onset_latency_min` has a mild upward trend but heavy overlap.  
- `screen_time_before_bed_min` and `caffeine_intake_mg` show only slight median shifts and massive overlap + many outliers.  
- `awakenings_count` shows essentially no difference across categories.

**Figure 4**  
Categorical effects are weak.  
- Gender proportions are virtually identical.  
- Night Owls have visibly less “No Debt” and more Moderate.  
- Occupation and primary app category show only minor shifts.  
- Blue-light filter on/off is almost indistinguishable.

**Figure 5**  
Strong negative correlation between `total_sleep_hours` and `next_day_fatigue_score`. Moderate positive links among caffeine, latency and screen time. Sleep-efficiency / awakenings / fatigue form another correlated block. Pre-bed behavioural features are only weakly correlated with each other and with the sleep-outcome block.

**Figure 6**  
Very clean visual separation: No-Debt points sit in the high-sleep / low-fatigue region; Severe points sit in the low-sleep / high-fatigue region; Mild and Moderate form intermediate bands with some overlap. The two axes alone already separate the classes well.

**Figure 7**  
Heavy overlap. Higher screen-time / higher-caffeine regions contain more Moderate points, but No-Debt, Mild and Moderate are thoroughly mixed. Severe points are too few to form a clear pattern.

**Figure 8**  
`total_sleep_hours` dominates importance (~0.37), followed by `next_day_fatigue_score` (~0.12) and age (~0.11). Everything else is secondary. This matches the near-perfect GradientBoosting / RandomForest scores reported earlier and confirms that the model is largely recovering the definition of the target from post-sleep measurements.

**2. Do these results change earlier decisions?**

Yes — several material changes are required.

| Decision | Change? | What & Why |
|----------|---------|------------|
| Columns to keep/drop | **Yes** | Drop the post-sleep / concurrent-sleep columns (`total_sleep_hours`, `next_day_fatigue_score`, `sleep_onset_latency_min`, `sleep_efficiency_pct`, `awakenings_count`, `rem_sleep_pct`, `deep_sleep_pct`). They are either part of the target definition or measured after the fact; keeping them produces leakage and unrealistically high scores. Keep only pre-bed information. |
| Class imbalance handling | **Yes** | Severe has only 25 samples. Must use `class_weight='balanced'`, stratified splits, and possibly oversampling or treating Severe as a rare-event class. Macro-F1 remains appropriate but will be unstable for Severe. |
| Model choice | **Partially** | After leakage removal the near-perfect scores disappear. Gradient Boosting or Random Forest are still preferred (they capture the remaining non-linearities and interactions). Logistic Regression becomes a stronger, more interpretable baseline. |
| Encoding / feature engineering | **Minor** | One-hot encoding of categoricals stays. `bedtime_hour` is circular → add sine/cosine transform. No other major changes needed. |
| Evaluation metric | **No** | Macro-F1 is still the right primary metric given the imbalance (especially the tiny Severe class). Accuracy alone is misleading. |
| Chart choices | **No** | The existing visualisations remain useful; after dropping leakage columns the boxplots, scatter and importance plots will simply become more realistic. |

**3. Corrected code (full pipeline)**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# df is already loaded
sns.set_theme(style="whitegrid", palette="muted")

# ---------- 1. Remove leakage / post-sleep columns ----------
leakage = [
    'total_sleep_hours', 'next_day_fatigue_score',
    'sleep_onset_latency_min', 'sleep_efficiency_pct',
    'awakenings_count', 'rem_sleep_pct', 'deep_sleep_pct'
]
df_clean = df.drop(columns=leakage + ['user_id'], errors='ignore')

print("Remaining columns:", df_clean.columns.tolist())
print("\nTarget distribution:")
print(df_clean['sleep_debt_category'].value_counts())

# ---------- 2. Feature preparation ----------
y = df_clean['sleep_debt_category']
X = df_clean.drop(columns=['sleep_debt_category'])

# cyclic encoding for bedtime
X['bedtime_sin'] = np.sin(2 * np.pi * X['bedtime_hour'] / 24)
X['bedtime_cos'] = np.cos(2 * np.pi * X['bedtime_hour'] / 24)
X = X.drop(columns=['bedtime_hour'])

# one-hot categoricals
cat_cols = ['gender', 'chronotype', 'occupation', 'primary_app_category']
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
if X['blue_light_filter_on'].dtype == bool:
    X['blue_light_filter_on'] = X['blue_light_filter_on'].astype(int)

# ---------- 3. Train / evaluate ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'RandomForest': RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight='balanced',
        random_state=42, n_jobs=-1
    ),
    'GradientBoosting': GradientBoostingClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42
    )
}

print("\n=== Performance AFTER removing leakage columns ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"{name}: Acc={accuracy_score(y_test, pred):.3f}, "
          f"Macro-F1={f1_score(y_test, pred, average='macro'):.3f}")

# ---------- 4. Updated importance plot ----------
rf = models['RandomForest']
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)

plt.figure(figsize=(9, 5))
imp.plot(kind='barh', color='steelblue')
plt.title('Top Feature Importances AFTER leakage removal (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()

print("\nTop features:\n", imp.round(4))
print("\nClassification report (GradientBoosting):")
print(classification_report(y_test, models['GradientBoosting'].predict(X_test), zero_division=0))
```

After this change the near-perfect scores disappear and the remaining pre-bed features (screen time, caffeine amount/timing, chronotype, ambient noise, blue-light filter, etc.) give a realistic assessment of what can actually be predicted before the night begins. Macro-F1 stays the primary metric.