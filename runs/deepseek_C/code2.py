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