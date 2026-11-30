### 1. Conclusions from each figure

- **Figure 1:** The target is severely imbalanced. `Mild` dominates at 51.7% (4,393), followed by `Moderate` at 27.8% (2,361), `No Debt` at 20.2% (1,721), and `Severe` is almost non-existent at 0.3% (25). The text labels correctly show this, though the "Severe" label overlapped slightly with the bar top due to the tiny height.
- **Figure 2:** There is **extreme, almost deterministic separation** for `total_sleep_hours`, `sleep_efficiency_pct`, and `next_day_fatigue_score`. The boxes do not overlap across the 4 categories. For instance, `Severe` is perfectly bounded below 5.5 hours, and `No Debt` is entirely above 6.5 hours. `bedtime_hour` shows a bimodal pattern (early hours near 0-2 AM vs late hours near 22-24) for different categories, highlighting the need for cyclic encoding (which was added later). `caffeine_intake_mg` and `sleep_onset_latency_min` have massive outliers and overlap heavily, meaning they are weak standalone predictors.
- **Figure 3:** The normalized bar charts reveal that **categorical features barely matter**. The distribution of sleep debt is almost identical across all genders, occupations, app categories, and blue-light filter settings. The only slight variation is in `chronotype`: "Night Owl" seems to have a slightly lower proportion of `No Debt` and a higher proportion of `Moderate` debt compared to "Early Bird".
- **Figure 4:** The Pearson correlation heatmap shows weak-to-moderate linear relationships. The strongest correlations with `total_sleep_hours` are `sleep_onset_latency_min` (negative, ~-0.4) and `next_day_fatigue_score` (negative, ~-0.5). It confirms that no two features are perfectly collinear (max off-diagonal is ~0.5), meaning we can keep them all, but it misses the non-linear/step-wise boundaries seen in Figure 2.
- **Figure 5:** The pairplot visually confirms the "step-function" nature of the data. `total_sleep_hours` vs. `next_day_fatigue_score` creates distinct, non-overlapping colored clusters. Because `bedtime_hour` wraps around (0 and 24 are the same), the plot shows two distinct vertical bands near 0 and 24 for the same categories, proving the cyclic transformation was necessary.
- **Figure 6:** The confusion matrix for HistGradientBoosting is a disaster. It predicts `Moderate` for almost everything (86% of Mild, 99% of Moderate, 62% of No Debt, and 100% of Severe). It completely failed to learn the `No Debt` and `Mild` classes. This is a classic failure of the default loss function in `HistGradientBoostingClassifier` when faced with extreme class imbalance.

### 2. Changes to earlier decisions

**I need to change several things based on these results:**

1.  **Model choice and handling of imbalance:** I recommended `HistGradientBoostingClassifier` as the primary model, expecting it to handle non-linearities well. However, its 5-fold Macro-F1 (0.238) is abysmal compared to `RandomForest` (0.783). Random Forest's `class_weight='balanced'` successfully handled the imbalance, whereas HGB failed completely. **Change:** I will drop HGB as the primary model and recommend **RandomForest** (or a similarly weighted tree ensemble like XGBoost with `scale_pos_weight`). I will also add a warning that if HGB is used, it *must* be configured with `class_weight='balanced'` (available in newer scikit-learn versions) or use `sample_weight` during fit.
2.  **The "Leakage" Problem / Perfect Separation:** Figure 2 shows that `total_sleep_hours`, `sleep_efficiency_pct`, and `next_day_fatigue_score` perfectly separate the classes (e.g., `total_sleep_hours` < 5.5 is exactly `Severe`). This means the `sleep_debt_category` is likely a **deterministic rule derived directly from these columns** (e.g., if `total_sleep_hours` < x, return 'Severe'). Machine learning is essentially reverse-engineering a simple `if/else` statement. **Change:** I will add a section to explicitly evaluate the model *without* these rule-defining variables to see if the physiological/lifestyle features (caffeine, screen time, etc.) have any predictive power at all.
3.  **Evaluation metric:** Macro-F1 is still the right choice, but because `Severe` only has 25 samples, even the best model (RF) likely struggles with it. I will add **Cohen's Kappa** or explicitly print the per-class metrics to monitor the minority class.
4.  **Visualizations:**
    *   *Figure 1:* The Severe label overlaps the bar. *Change:* Adjust the text offset or use a log scale for the y-axis to make the 25 count visible. (I will just adjust the text position).
    *   *Figure 2:* Because the separation is so extreme, boxplots look like stacked rectangles. *Change:* Use **violin plots** or simply **strip plots** for the top features to better show the density and the hard boundaries.
    *   *Figure 3:* Since categorical features are useless, I won't change the chart, but I will note in the conclusion that we can likely drop them for a simpler model.

### 3. Corrected Code

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.metrics import classification_report, confusion_matrix, f1_score, cohen_kappa_score, make_scorer
from sklearn.feature_selection import f_classif
from sklearn.inspection import permutation_importance

sns.set_style("whitegrid")
target = 'sleep_debt_category'

# Prep
numeric_cols = ['age','bedtime_hour','screen_time_before_bed_min','screen_brightness_pct',
                'caffeine_intake_mg','caffeine_last_hour','physical_activity_min',
                'room_temperature_f','ambient_noise_db','sleep_onset_latency_min',
                'total_sleep_hours','rem_sleep_pct','deep_sleep_pct','awakenings_count',
                'sleep_efficiency_pct','next_day_fatigue_score']
cat_cols = ['gender','chronotype','occupation','primary_app_category','blue_light_filter_on']

df = df.copy()
df['bedtime_sin'] = np.sin(2*np.pi*df['bedtime_hour']/24)
df['bedtime_cos'] = np.cos(2*np.pi*df['bedtime_hour']/24)

# ============================================================
# Figure 1 — Target distribution (fixed label overlap)
# ============================================================
# Figure 1
counts = df[target].value_counts()
pcts = df[target].value_counts(normalize=True)*100
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.bar(counts.index, counts.values,
              color=sns.color_palette("viridis", len(counts)))
for b, p in zip(bars, pcts[counts.index]):
    # Offset y for very small bars
    y_offset = 100 if b.get_height() < 100 else 0
    ax.text(b.get_x()+b.get_width()/2, b.get_height() + y_offset,
            f"{b.get_height()}\n({p:.1f}%)", ha='center', va='bottom', fontsize=9)
ax.set_title("Figure 1: Distribution of sleep_debt_category (imbalanced)")
ax.set_ylabel("Count")
plt.tight_layout()
plt.show()

# ============================================================
# Figure 2 — Top numeric features vs target (Switched to Violin/Strip)
# ============================================================
# Figure 2
le = LabelEncoder()
y_enc = le.fit_transform(df[target])
num_for_score = [c for c in numeric_cols if c in df.columns]
Xnum = df[num_for_score].fillna(df[num_for_score].median())
F, _ = f_classif(Xnum, y_enc)
rank = pd.Series(F, index=num_for_score).sort_values(ascending=False)
top_num = rank.head(6).index.tolist()

fig, axes = plt.subplots(2, 3, figsize=(15,7))
for ax, col in zip(axes.ravel(), top_num):
    # Violin plot with inner box
    sns.violinplot(data=df, x=target, y=col, ax=ax,
                   order=counts.index, palette="viridis", inner="box", cut=0)
    ax.set_title(f"{col}\n(F={rank[col]:.1f})", fontsize=9)
    ax.tick_params(axis='x', rotation=30, labelsize=7)
    ax.set_xlabel("")
fig.suptitle("Figure 2: Top numeric features by category (Violin)", y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 3 — Categorical features vs target (unchanged, proved useless)
# ============================================================
# Figure 3
fig, axes = plt.subplots(2, 3, figsize=(16,8))
for ax, col in zip(axes.ravel(), cat_cols):
    ct = pd.crosstab(df[col], df[target], normalize='index')*100
    ct.plot(kind='bar', stacked=True, ax=ax, colormap="viridis", legend=False)
    ax.set_title(col, fontsize=10)
    ax.set_ylabel("% within group")
    ax.set_xlabel("")
    ax.tick_params(axis='x', rotation=30, labelsize=7)
axes.ravel()[-1].axis('off')
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower right', title=target)
fig.suptitle("Figure 3: Target proportions by categorical feature (minimal variance)", y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 4 — Correlation heatmap (unchanged)
# ============================================================
# Figure 4
corr_cols = [c for c in numeric_cols if c in df.columns]
corr = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(11,9))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax,
            square=True, cbar_kws={'shrink':0.7})
ax.set_title("Figure 4: Pearson correlation of numeric features")
plt.tight_layout()
plt.show()

# ============================================================
# Figure 5 — Pairplot (unchanged)
# ============================================================
# Figure 5
pair_cols = top_num[:4] + [target]
samp = df.sample(min(1500, len(df)), random_state=42)
g = sns.pairplot(samp[pair_cols], hue=target, diag_kind='kde',
                 plot_kws={'s':12,'alpha':0.6}, corner=True)
g.fig.suptitle("Figure 5: Pairplot of top features (sampled n=1500)", y=1.02)
plt.show()

# ============================================================
# Model comparison (Fixed HGB, Added Leakage Check)
# ============================================================
X_full = pd.get_dummies(df.drop(columns=[target, 'user_id']), columns=cat_cols)
X_full = X_full.select_dtypes(include=[np.number])
y = df[target]

# --- Drop the likely rule-defining "leakage" features ---
leakage_cols = ['total_sleep_hours', 'sleep_efficiency_pct', 'next_day_fatigue_score']
X_no_leak = X_full.drop(columns=[c for c in leakage_cols if c in X_full.columns])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {'f1_macro': 'f1_macro', 'kappa': make_scorer(cohen_kappa_score)}

print("=== Model comparison (5-fold stratified CV) ===")
# Note: HGB needs class_weight='balanced' to not just predict the majority class.
models = {
    "HistGradientBoosting (Balanced)": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, class_weight='balanced', random_state=42),
    "RandomForest (Balanced)": RandomForestClassifier(
        n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
}

for X_name, X_data in [("FULL DATA", X_full), ("NO LEAKAGE FEATURES", X_no_leak)]:
    print(f"\n--- {X_name} ---")
    for name, model in models.items():
        scores = cross_validate(model, X_data, y, cv=skf, scoring=scoring)
        print(f"{name:30s} | macro-F1 = {scores['test_f1_macro'].mean():.4f} | "
              f"Kappa = {scores['test_kappa'].mean():.4f}")

# ============================================================
# Figure 6 — Final Confusion Matrix (Random Forest on Full Data)
# ============================================================
# Figure 6
best_model = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                    n_jobs=-1, random_state=42)
best_model.fit(X_full, y)
y_pred = best_model.predict(X_full)

print("\n=== Classification report (Random Forest, In-Sample) ===")
print(classification_report(y, y_pred, digits=3))

cm = confusion_matrix(y, y_pred, labels=counts.index, normalize='true')
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=counts.index, yticklabels=counts.index, ax=ax)
ax.set_title("Figure 6: Normalized confusion matrix\nRandomForest (Balanced)")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.show()
```