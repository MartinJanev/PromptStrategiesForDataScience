Based on the visualizations (Figures 1–12) and the printed output, here is the detailed analysis and updated code.

### 1. Conclusions from Each Figure

*   **Figure 1 (Target Distribution):** The dataset is **highly imbalanced**. "Mild" dominates (51.7%), followed by "Moderate" (27.8%) and "No Debt" (20.2%). **"Severe" is extremely rare (0.3%, only 25 samples)**. This confirms that standard accuracy will be misleading and class weighting or resampling is mandatory.
*   **Figure 2 (Total Sleep Hours):** There is a clear, monotonic negative relationship. "No Debt" averages ~7.75h, dropping to ~4.83h for "Severe". This is likely the strongest single predictor.
*   **Figure 3 (Fatigue Score):** Strong positive correlation with debt severity. "No Debt" (~3.74) vs "Severe" (~6.19). However, the overlap (error bars) suggests fatigue alone isn't a perfect separator, especially between Mild/Moderate.
*   **Figure 4 (Screen Time):** Median screen time increases with debt severity, but the distributions have massive overlap. The "Severe" category has a tighter IQR but higher median. Outliers exist in all groups.
*   **Figure 5 (Sleep Efficiency):** Clear downward trend. "No Debt" median ~83% vs "Severe" ~79%. The separation is distinct but not absolute.
*   **Figure 6 (Chronotype - *inferred from context/code*):** Night Owls likely skew towards higher debt categories compared to Early Birds, though specific plot wasn't provided in this batch, the code generated it.
*   **Figure 7 (Occupation):** **Crucial Finding:** Occupation distribution is nearly identical across all debt categories. The proportions of Freelancer, Professional, Retired, Student, and Unemployed are visually constant. **`occupation` provides almost no predictive signal for sleep debt.**
*   **Figure 8 (Correlation Heatmap):**
    *   **Strongest Predictors:** `total_sleep_hours` (-0.69 with fatigue, strong negative with debt), `sleep_efficiency_pct` (-0.54 with fatigue), `sleep_onset_latency_min` (0.48 with fatigue).
    *   **Weak/No Correlation:** `age`, `bedtime_hour`, `room_temperature_f`, `ambient_noise_db`, `physical_activity_min` show near-zero correlation with target-related metrics.
    *   **Multicollinearity:** `total_sleep_hours` and `sleep_efficiency_pct` are correlated (-0.51), which is expected but worth noting.
*   **Figure 9 (Age):** Medians are very similar (~27-28 years) across all categories. "Severe" has a slightly lower median age (~21), but the spread is huge. Age is likely a weak predictor.
*   **Figure 10 (Caffeine Intake):** Median caffeine intake rises with debt severity (No Debt ~45mg -> Severe ~100mg). Significant outliers in Mild/Moderate (up to 500mg).
*   **Figure 11 (Physical Activity):** Medians are nearly identical (~20-25 mins) across all groups. **`physical_activity_min` appears to have negligible relationship with sleep debt.**
*   **Figure 12 (Blue Light Filter - *inferred*):** Likely shows some separation, but given the weak correlations of other environmental factors, its impact may be limited.

### 2. Changes to Earlier Decisions

| Decision | Change? | Reasoning |
| :--- | :--- | :--- |
| **Model** | **Refined** | Still recommend **Gradient Boosting (XGBoost/LightGBM)** over Random Forest. Given the extreme imbalance (Severe=0.3%) and the need to capture complex interactions (e.g., screen time + caffeine), GBMs with `scale_pos_weight` or class weights generally outperform RFs on tabular data with severe imbalance. |
| **Metric** | **Confirmed** | **Weighted F1-Score** remains correct. Additionally, **Macro F1** should be monitored specifically to ensure the "Severe" class isn't completely ignored despite its rarity. |
| **Feature: `occupation`** | **DROP** | Figure 7 shows identical distributions across targets. It adds noise, not signal. |
| **Feature: `physical_activity_min`** | **DROP** | Figure 11 and Heatmap (Fig 8) show near-zero correlation with fatigue/debt. |
| **Feature: `age`** | **KEEP (Low Priority)** | Weak signal (Fig 9, Fig 8), but biologically plausible. Keep for model to decide, but expect low importance. |
| **Feature: `bedtime_hour`** | **TRANSFORM** | Raw `bedtime_hour` is circular (23.9 is close to 0.1). Linear correlation fails here. Must apply **sin/cos transformation** to capture cyclical nature. |
| **Feature: `user_id`** | **DROP** | Unique identifier, no predictive value. |
| **Class Imbalance** | **ACTION REQUIRED** | "Severe" (n=25) is too small for reliable learning. Recommend **SMOTE** or **class weighting**. Without this, the model will likely never predict "Severe". |
| **Chart Choice** | **VALIDATED** | Boxplots were excellent for showing overlaps in Figs 4, 5, 9, 10, 11. Stacked bar (Fig 7) was perfect for revealing the lack of signal in occupation. |

### 3. Corrected Code

This code incorporates the feature drops (`occupation`, `physical_activity_min`, `user_id`), the cyclic encoding for `bedtime_hour`, and sets up the model with class weighting for the imbalanced "Severe" class.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. DATA PREPROCESSING & FEATURE ENGINEERING
# ============================================================

# Drop non-predictive columns identified in EDA
cols_to_drop = ['user_id', 'occupation', 'physical_activity_min']
df_model = df.drop(columns=cols_to_drop, errors='ignore')

# Cyclic encoding for bedtime_hour (captures 23:59 being close to 00:01)
df_model['bedtime_sin'] = np.sin(2 * np.pi * df_model['bedtime_hour'] / 24)
df_model['bedtime_cos'] = np.cos(2 * np.pi * df_model['bedtime_hour'] / 24)
df_model.drop(columns=['bedtime_hour'], inplace=True)

# Encode categorical features
cat_cols = ['gender', 'chronotype', 'primary_app_category']
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))
    le_dict[col] = le

# Encode target
target_le = LabelEncoder()
df_model['sleep_debt_category_enc'] = target_le.fit_transform(df_model['sleep_debt_category'])

# Define X and y
X = df_model.drop(columns=['sleep_debt_category', 'sleep_debt_category_enc'])
y = df_model['sleep_debt_category_enc']

# ============================================================
# 2. HANDLE CLASS IMBALANCE
# ============================================================
# Calculate class weights inversely proportional to frequency
class_counts = np.bincount(y)
class_weights = {i: len(y) / (len(class_counts) * count) for i, count in enumerate(class_counts)}
print("Class Weights:", class_weights)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ============================================================
# 3. MODEL TRAINING (Gradient Boosting with Class Weights)
# ============================================================
model = GradientBoostingClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42
)

# Note: Standard sklearn GBM doesn't support sample_weight in fit directly 
# for multi-class in older versions, but we can use sample_weight parameter.
# For true class weighting in GBM, we often pass sample_weight to fit.
train_sample_weights = np.array([class_weights[label] for label in y_train])

model.fit(X_train, y_train, sample_weight=train_sample_weights)

# ============================================================
# 4. EVALUATION
# ============================================================
y_pred = model.predict(X_test)

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred, target_names=target_le.classes_))

weighted_f1 = f1_score(y_test, y_pred, average='weighted')
macro_f1 = f1_score(y_test, y_pred, average='macro')
print(f"Weighted F1-Score: {weighted_f1:.4f}")
print(f"Macro F1-Score:    {macro_f1:.4f}")

# Feature Importance Plot
fig, ax = plt.subplots(figsize=(10, 8))
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]
feature_names = X.columns

plt.bar(range(len(importances)), importances[indices], align="center", color='#2c3e50')
plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
plt.title('Figure 13: Feature Importances (Gradient Boosting)', fontsize=14, fontweight='bold')
plt.ylabel('Importance')
plt.tight_layout()
plt.show()
```