import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.feature_selection import f_classif

sns.set_style("whitegrid")

# ---------- Basic prep (no file I/O; df already loaded) ----------
target = 'sleep_debt_category'
numeric_cols = ['age','bedtime_hour','screen_time_before_bed_min','screen_brightness_pct',
                'caffeine_intake_mg','caffeine_last_hour','physical_activity_min',
                'room_temperature_f','ambient_noise_db','sleep_onset_latency_min',
                'total_sleep_hours','rem_sleep_pct','deep_sleep_pct','awakenings_count',
                'sleep_efficiency_pct','next_day_fatigue_score']
cat_cols = ['gender','chronotype','occupation','primary_app_category','blue_light_filter_on']

# cyclic bedtime feature (wrap-around 0-24) — helps modeling, noted in critique
df = df.copy()
df['bedtime_sin'] = np.sin(2*np.pi*df['bedtime_hour']/24)
df['bedtime_cos'] = np.cos(2*np.pi*df['bedtime_hour']/24)

# ============================================================
# Figure 1 — Target distribution (with %)
# ============================================================
# Figure 1
counts = df[target].value_counts()
pcts = df[target].value_counts(normalize=True)*100
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.bar(counts.index, counts.values,
              color=sns.color_palette("viridis", len(counts)))
for b, p in zip(bars, pcts[counts.index]):
    ax.text(b.get_x()+b.get_width()/2, b.get_height(),
            f"{b.get_height()}\n({p:.1f}%)", ha='center', va='bottom', fontsize=9)
ax.set_title("Figure 1: Distribution of sleep_debt_category (imbalanced)")
ax.set_ylabel("Count")
plt.tight_layout()
plt.show()

# ============================================================
# Figure 2 — Top numeric features vs target (ANOVA-ranked boxplots)
# ============================================================
# Figure 2
# rank numeric features by ANOVA F-score on label-encoded target
le = LabelEncoder()
y_enc = le.fit_transform(df[target])
num_for_score = [c for c in numeric_cols if c in df.columns]
Xnum = df[num_for_score].fillna(df[num_for_score].median())
F, _ = f_classif(Xnum, y_enc)
rank = pd.Series(F, index=num_for_score).sort_values(ascending=False)
top_num = rank.head(6).index.tolist()

fig, axes = plt.subplots(2, 3, figsize=(15,7))
for ax, col in zip(axes.ravel(), top_num):
    sns.boxplot(data=df, x=target, y=col, ax=ax,
                order=counts.index, palette="viridis")
    ax.set_title(f"{col}\n(F={rank[col]:.1f})", fontsize=9)
    ax.tick_params(axis='x', rotation=30, labelsize=7)
    ax.set_xlabel("")
fig.suptitle("Figure 2: Top numeric features by category (ANOVA-ranked)", y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 3 — Categorical features vs target (normalized proportions)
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
fig.suptitle("Figure 3: Target proportions by categorical feature", y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Figure 4 — Correlation heatmap of numeric features
# ============================================================
# Figure 4
corr_cols = [c for c in numeric_cols if c in df.columns]
corr = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(11,9))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax,
            square=True, cbar_kws={'shrink':0.7})
ax.set_title("Figure 4: Pearson correlation of numeric features\n"
             "(note: misses non-linear & categorical relationships)")
plt.tight_layout()
plt.show()

# ============================================================
# Figure 5 — Pairplot of top features colored by target (sampled)
# ============================================================
# Figure 5
pair_cols = top_num[:4] + [target]
samp = df.sample(min(1500, len(df)), random_state=42)
g = sns.pairplot(samp[pair_cols], hue=target, diag_kind='kde',
                 plot_kws={'s':12,'alpha':0.6}, corner=True)
g.fig.suptitle("Figure 5: Pairplot of top features (sampled n=1500)", y=1.02)
plt.show()

# ============================================================
# Step 3 — Model recommendation demo
# ============================================================
# Encode categoricals (one-hot) and build feature matrix
X = pd.get_dummies(df.drop(columns=[target, 'user_id']),
                   columns=[c for c in cat_cols if c in df.columns],
                   drop_first=False)
# ensure numeric only (bedtime_hour is cyclical but kept too; sin/cos added)
X = X.select_dtypes(include=[np.number])
y = df[target]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, random_state=42),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
}
print("=== Model comparison (5-fold stratified CV) ===")
for name, model in models.items():
    f1 = cross_val_score(model, X, y, cv=skf, scoring='f1_macro')
    bal = cross_val_score(model, X, y, cv=skf, scoring='balanced_accuracy')
    print(f"{name:22s} macro-F1 = {f1.mean():.4f} (+/-{f1.std():.4f}) | "
          f"balanced_acc = {bal.mean():.4f}")

# Fit primary model and show per-class report + confusion matrix
best = HistGradientBoostingClassifier(max_iter=200, random_state=42).fit(X, y)
y_pred = best.predict(X)
print("\n=== Classification report (HistGradientBoosting, in-sample for illustration) ===")
print(classification_report(y, y_pred, digits=3))
print("Macro-F1:", f1_score(y, y_pred, average='macro'))

# Figure 6 — Confusion matrix (normalized) for the recommended model
# Figure 6
cm = confusion_matrix(y, y_pred, labels=counts.index, normalize='true')
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=counts.index, yticklabels=counts.index, ax=ax)
ax.set_title("Figure 6: Normalized confusion matrix\nHistGradientBoosting")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.show()