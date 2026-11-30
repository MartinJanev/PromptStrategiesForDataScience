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