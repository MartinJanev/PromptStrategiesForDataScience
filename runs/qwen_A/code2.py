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