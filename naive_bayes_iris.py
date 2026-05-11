# ================================================================
#  SPPU TE Computer Engineering
#  Practical: Data Analytics III
#
#  Q1: Implement Simple Naïve Bayes Classification on iris dataset
#  Q2: Compute Confusion Matrix — TP, FP, TN, FN,
#      Accuracy, Error Rate, Precision, Recall
# ================================================================

# ── IMPORTS ──────────────────────────────────────────────────
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets        import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes     import GaussianNB
from sklearn.metrics         import (confusion_matrix, accuracy_score,
                                     classification_report)

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)


# ================================================================
# Q1 — NAÏVE BAYES CLASSIFICATION
# ================================================================
print("=" * 65)
print("  Q1 — NAÏVE BAYES CLASSIFICATION ON IRIS DATASET")
print("=" * 65)

# ── STEP 1: Load the Iris dataset ────────────────────────────
iris = load_iris()

# Convert to a readable DataFrame
df = pd.DataFrame(iris.data, columns=['sepal_length', 'sepal_width',
                                       'petal_length', 'petal_width'])
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("\n DATASET OVERVIEW")
print(f"  Shape           : {df.shape}  (rows × columns)")
print(f"  Target Classes  : {list(iris.target_names)}")
print(f"\n  First 5 rows:")
print(df.head().to_string(index=False))

print(f"\n  Statistical Summary:")
print(df.describe().round(2))

print(f"\n  Class Distribution:")
print(df['species'].value_counts().rename('Count'))

print(f"\n  Missing Values  : {df.isnull().sum().sum()}")


# ── STEP 2: Theory — What is Naïve Bayes? ────────────────────
print("\n" + "-" * 65)
print("  NAÏVE BAYES — THEORY")
print("-" * 65)
print("""
  Naïve Bayes is a probabilistic classifier based on Bayes' Theorem.
  It assumes that all features are conditionally INDEPENDENT given the class.

  Bayes' Theorem:
  ───────────────
       P(C | X)  =  [ P(X | C) × P(C) ]  /  P(X)

  where:
    C  = Class (setosa / versicolor / virginica)
    X  = Feature vector (sepal_length, sepal_width, ...)
    P(C|X)  = Posterior  — probability of class C given features X
    P(X|C)  = Likelihood — probability of X given class C
    P(C)    = Prior      — how common is class C in training data
    P(X)    = Evidence   — constant normaliser (ignored for classification)

  Gaussian Naïve Bayes (used here):
    Assumes each feature follows a normal (Gaussian) distribution.

    P(xi | C) = (1 / √(2π σ²)) × exp( -(xi - μ)² / (2σ²) )

    where μ and σ are the mean and std of feature xi for class C.
""")


# ── STEP 3: Prepare Features and Labels ──────────────────────
X = iris.data    # shape (150, 4) — 4 features
y = iris.target  # 0=setosa, 1=versicolor, 2=virginica

print("-" * 65)
print("  STEP 3: TRAIN / TEST SPLIT  (70% train, 30% test)")
print("-" * 65)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,     # 30% for testing
    random_state=42    # fix seed for reproducibility
)

print(f"\n  Total samples : {len(X)}")
print(f"  Training set  : {len(X_train)} samples  ({len(X_train)/len(X)*100:.0f}%)")
print(f"  Testing set   : {len(X_test)}  samples  ({len(X_test)/len(X)*100:.0f}%)")


# ── STEP 4: Train Gaussian Naïve Bayes model ─────────────────
print("\n" + "-" * 65)
print("  STEP 4: TRAINING THE GAUSSIAN NAÏVE BAYES MODEL")
print("-" * 65)

gnb = GaussianNB()          # create model
gnb.fit(X_train, y_train)   # train on training data

print("\n  Model trained successfully!")
print(f"  Classes learned   : {gnb.classes_}  → {list(iris.target_names)}")
print(f"\n  Class Priors (P(C)) — how common each class is in training:")
for cls, prior in zip(iris.target_names, gnb.class_prior_):
    print(f"    {cls:<12} : {prior:.4f}  ({prior*100:.1f}%)")

print(f"\n  Per-class Feature Means (θ_c) learnt from training data:")
mean_df = pd.DataFrame(gnb.theta_,
                        columns=['sepal_length','sepal_width','petal_length','petal_width'],
                        index=iris.target_names)
print(mean_df.round(3).to_string())

print(f"\n  Per-class Feature Variances (σ²_c):")
var_df = pd.DataFrame(gnb.var_,
                       columns=['sepal_length','sepal_width','petal_length','petal_width'],
                       index=iris.target_names)
print(var_df.round(4).to_string())


# ── STEP 5: Predict on test set ──────────────────────────────
print("\n" + "-" * 65)
print("  STEP 5: PREDICTIONS ON TEST SET")
print("-" * 65)

y_pred       = gnb.predict(X_test)
y_pred_proba = gnb.predict_proba(X_test)

label_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}

print(f"\n  Sample predictions (first 15 test samples):")
print(f"\n  {'#':<4} {'Actual':<14} {'Predicted':<14} {'Correct?':<10} "
      f"{'P(setosa)':<12} {'P(versicolor)':<15} {'P(virginica)'}")
print(f"  {'─'*4} {'─'*13} {'─'*13} {'─'*9} {'─'*11} {'─'*14} {'─'*12}")
for i in range(min(15, len(y_test))):
    actual    = label_map[y_test[i]]
    predicted = label_map[y_pred[i]]
    correct   = "✓" if y_test[i] == y_pred[i] else "✗"
    p = y_pred_proba[i]
    print(f"  {i+1:<4} {actual:<14} {predicted:<14} {correct:<10} "
          f"{p[0]:<12.4f} {p[1]:<15.4f} {p[2]:.4f}")


# ================================================================
# Q2 — CONFUSION MATRIX + ALL METRICS
# ================================================================
print("\n" + "=" * 65)
print("  Q2 — CONFUSION MATRIX & PERFORMANCE METRICS")
print("=" * 65)

# ── STEP 6: Compute Confusion Matrix ─────────────────────────
cm = confusion_matrix(y_test, y_pred)
class_names = list(iris.target_names)

print("\n  CONFUSION MATRIX  (rows = Actual, cols = Predicted):")
print(f"\n  {'':12}", end="")
for c in class_names: print(f"  {'Pred:'+c:<16}", end="")
print()
print(f"  {'─'*65}")
for i, row_name in enumerate(class_names):
    print(f"  Act:{row_name:<9}", end="")
    for j in range(len(class_names)):
        print(f"  {cm[i,j]:<18}", end="")
    print()

print(f"\n  Raw matrix:\n{cm}")


# ── STEP 7: Compute TP, FP, FN, TN per class ─────────────────
print("\n" + "-" * 65)
print("  PER-CLASS  TP / FP / FN / TN")
print("-" * 65)

print(f"\n  How to read the 3×3 confusion matrix:")
print(f"  For each class  (One-vs-Rest approach):")
print(f"    TP = diagonal cell          — correctly predicted as this class")
print(f"    FP = column sum − TP        — other classes wrongly predicted as this class")
print(f"    FN = row sum − TP           — this class wrongly predicted as another class")
print(f"    TN = total − TP − FP − FN   — everything else correctly excluded")
print()

results = {}
for i, cls in enumerate(class_names):
    TP = cm[i, i]
    FP = cm[:, i].sum() - TP          # others predicted as this class
    FN = cm[i, :].sum() - TP          # this class predicted as others
    TN = cm.sum() - TP - FP - FN      # correct negatives

    precision   = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall      = TP / (TP + FN) if (TP + FN) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    f1_score    = (2 * precision * recall / (precision + recall)
                   if (precision + recall) > 0 else 0)
    accuracy    = (TP + TN) / (TP + FP + FN + TN)
    error_rate  = 1 - accuracy

    results[cls] = {
        'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
        'Precision'  : round(precision,   4),
        'Recall'     : round(recall,      4),
        'Specificity': round(specificity, 4),
        'F1-Score'   : round(f1_score,    4),
        'Accuracy'   : round(accuracy,    4),
        'Error Rate' : round(error_rate,  4),
    }

    print(f"  ┌─ Class: {cls.upper()} {'─'*(40-len(cls))}")
    print(f"  │  TP (True Positive)   = {TP:>3}   — {cls} correctly identified")
    print(f"  │  FP (False Positive)  = {FP:>3}   — other classes misclassified as {cls}")
    print(f"  │  FN (False Negative)  = {FN:>3}   — {cls} misclassified as other")
    print(f"  │  TN (True Negative)   = {TN:>3}   — non-{cls} correctly excluded")
    print(f"  ├────────────────────────────────────────")
    print(f"  │  Accuracy    = (TP+TN)/(TP+FP+FN+TN) = ({TP}+{TN})/({TP}+{FP}+{FN}+{TN}) = {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  │  Error Rate  = 1 − Accuracy           = {error_rate:.4f}  ({error_rate*100:.2f}%)")
    print(f"  │  Precision   = TP/(TP+FP)             = {TP}/({TP}+{FP}) = {precision:.4f}  ({precision*100:.2f}%)")
    print(f"  │  Recall      = TP/(TP+FN)             = {TP}/({TP}+{FN}) = {recall:.4f}  ({recall*100:.2f}%)")
    print(f"  │  Specificity = TN/(TN+FP)             = {TN}/({TN}+{FP}) = {specificity:.4f}  ({specificity*100:.2f}%)")
    print(f"  │  F1-Score    = 2×P×R/(P+R)            = {f1_score:.4f}  ({f1_score*100:.2f}%)")
    print(f"  └{'─'*50}")
    print()


# ── STEP 8: Summary table of all metrics ─────────────────────
print("-" * 65)
print("  COMPLETE METRICS TABLE")
print("-" * 65)

metrics_df = pd.DataFrame(results).T
print(f"\n{metrics_df.to_string()}")


# ── STEP 9: Overall (macro-average) metrics ──────────────────
print("\n" + "-" * 65)
print("  OVERALL MODEL PERFORMANCE")
print("-" * 65)

overall_accuracy = accuracy_score(y_test, y_pred)
overall_error    = 1 - overall_accuracy
macro_precision  = metrics_df['Precision'].mean()
macro_recall     = metrics_df['Recall'].mean()
macro_f1         = metrics_df['F1-Score'].mean()
total_correct    = int(np.trace(cm))
total_wrong      = len(y_test) - total_correct

print(f"""
  Formula Reference:
  ──────────────────────────────────────────────────────
  Accuracy    = (Total Correct) / (Total Samples)
              = {total_correct} / {len(y_test)} = {overall_accuracy:.4f}

  Error Rate  = 1 − Accuracy  OR  (Wrong) / (Total)
              = {total_wrong} / {len(y_test)} = {overall_error:.4f}

  Precision   = TP / (TP + FP)   [macro avg across classes]
              = {macro_precision:.4f}

  Recall      = TP / (TP + FN)   [macro avg across classes]
              = {macro_recall:.4f}

  F1-Score    = 2 × Precision × Recall / (Precision + Recall)
              = {macro_f1:.4f}
  ──────────────────────────────────────────────────────
  Overall Accuracy   : {overall_accuracy*100:.2f}%
  Overall Error Rate : {overall_error*100:.2f}%
  Macro Precision    : {macro_precision*100:.2f}%
  Macro Recall       : {macro_recall*100:.2f}%
  Macro F1-Score     : {macro_f1*100:.2f}%
  Correctly Classified : {total_correct} / {len(y_test)}
  Misclassified        : {total_wrong} / {len(y_test)}
""")

# sklearn's built-in classification report (for comparison)
print("  sklearn classification_report (cross-check):")
print(classification_report(y_test, y_pred, target_names=iris.target_names))


# ── STEP 10: Visualizations ──────────────────────────────────
print("-" * 65)
print("  GENERATING PLOTS...")
print("-" * 65)

fig, axes = plt.subplots(2, 3, figsize=(17, 11))
fig.suptitle("Naïve Bayes on Iris — Confusion Matrix & Metrics  |  SPPU TE Comp",
             fontsize=14, fontweight='bold', y=0.99)

# Plot 1 — Confusion Matrix heatmap
ax = axes[0, 0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            linewidths=1.5, linecolor='white',
            xticklabels=class_names, yticklabels=class_names,
            ax=ax, annot_kws={'size': 16, 'weight': 'bold'}, cbar=False)
ax.set_title('Confusion Matrix', fontweight='bold', fontsize=12)
ax.set_xlabel('Predicted Label', fontsize=10)
ax.set_ylabel('Actual Label', fontsize=10)

# Plot 2 — TP/FP/FN/TN grouped bar
ax = axes[0, 1]
tp_v = [results[c]['TP'] for c in class_names]
fp_v = [results[c]['FP'] for c in class_names]
fn_v = [results[c]['FN'] for c in class_names]
tn_v = [results[c]['TN'] for c in class_names]
xpos = np.arange(len(class_names)); w = 0.2

b1 = ax.bar(xpos - 1.5*w, tp_v, w, label='TP', color='#2ecc71')
b2 = ax.bar(xpos - 0.5*w, fp_v, w, label='FP', color='#e74c3c')
b3 = ax.bar(xpos + 0.5*w, fn_v, w, label='FN', color='#e67e22')
b4 = ax.bar(xpos + 1.5*w, tn_v, w, label='TN', color='#3498db')
for bars in [b1, b2, b3, b4]:
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.annotate(str(int(h)),
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', fontsize=9, fontweight='bold')
ax.set_title('TP / FP / FN / TN per Class', fontweight='bold', fontsize=12)
ax.set_xticks(xpos); ax.set_xticklabels(class_names)
ax.set_ylabel('Count'); ax.legend(fontsize=9)
ax.set_ylim(0, max(tn_v) + 8)

# Plot 3 — Per-class Precision, Recall, F1, Accuracy
ax = axes[0, 2]
prec_v = [results[c]['Precision']  for c in class_names]
rec_v  = [results[c]['Recall']     for c in class_names]
f1_v   = [results[c]['F1-Score']   for c in class_names]
acc_v  = [results[c]['Accuracy']   for c in class_names]
w2 = 0.18
colors2 = ['#9b59b6', '#1abc9c', '#e74c3c', '#3498db']
for mi, (vals, name) in enumerate(zip([prec_v, rec_v, f1_v, acc_v],
                                       ['Precision', 'Recall', 'F1-Score', 'Accuracy'])):
    bars = ax.bar(xpos + (mi - 1.5) * w2, vals, w2,
                  label=name, color=colors2[mi], alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2), textcoords='offset points',
                    ha='center', fontsize=7)
ax.set_title('Per-Class: Precision / Recall / F1 / Accuracy',
             fontweight='bold', fontsize=11)
ax.set_xticks(xpos); ax.set_xticklabels(class_names)
ax.set_ylabel('Score'); ax.set_ylim(0, 1.15)
ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.8)
ax.legend(fontsize=8)

# Plot 4 — Sepal scatter: actual vs predicted (test set)
ax = axes[1, 0]
palette_map = {0: '#e74c3c', 1: '#f39c12', 2: '#3498db'}
marker_map  = {0: 'o', 1: 's', 2: '^'}
for cls_id, cls_name in enumerate(class_names):
    mask = y_test == cls_id
    ax.scatter(X_test[mask, 0], X_test[mask, 1],
               c=palette_map[cls_id], marker=marker_map[cls_id],
               label=cls_name, s=60, alpha=0.8, edgecolors='white', linewidth=0.5)
# Mark misclassified
wrong_mask = y_pred != y_test
ax.scatter(X_test[wrong_mask, 0], X_test[wrong_mask, 1],
           c='black', marker='x', s=120, zorder=5, linewidths=2, label='Misclassified')
ax.set_title('Sepal Length vs Sepal Width\n(Test Set — ✕ = misclassified)',
             fontweight='bold', fontsize=11)
ax.set_xlabel('Sepal Length (cm)'); ax.set_ylabel('Sepal Width (cm)')
ax.legend(fontsize=8)

# Plot 5 — Petal scatter
ax = axes[1, 1]
for cls_id, cls_name in enumerate(class_names):
    mask = y_test == cls_id
    ax.scatter(X_test[mask, 2], X_test[mask, 3],
               c=palette_map[cls_id], marker=marker_map[cls_id],
               label=cls_name, s=60, alpha=0.8, edgecolors='white', linewidth=0.5)
ax.scatter(X_test[wrong_mask, 2], X_test[wrong_mask, 3],
           c='black', marker='x', s=120, zorder=5, linewidths=2, label='Misclassified')
ax.set_title('Petal Length vs Petal Width\n(Test Set — ✕ = misclassified)',
             fontweight='bold', fontsize=11)
ax.set_xlabel('Petal Length (cm)'); ax.set_ylabel('Petal Width (cm)')
ax.legend(fontsize=8)

# Plot 6 — Overall metrics summary (table)
ax = axes[1, 2]
ax.axis('off')
table_data = [
    ['Metric',                   'Value'],
    ['Overall Accuracy',         f'{overall_accuracy*100:.2f} %'],
    ['Error Rate',               f'{overall_error*100:.2f} %'],
    ['Macro Precision',          f'{macro_precision*100:.2f} %'],
    ['Macro Recall',             f'{macro_recall*100:.2f} %'],
    ['Macro F1-Score',           f'{macro_f1*100:.2f} %'],
    ['Training Samples',         str(len(X_train))],
    ['Testing Samples',          str(len(X_test))],
    ['Correctly Classified',     f'{total_correct} / {len(y_test)}'],
    ['Misclassified',            f'{total_wrong} / {len(y_test)}'],
]
cell_colors = [['#2c3e50', '#2c3e50']] + \
              [(['#ecf0f1', '#f8f9fa'] if i % 2 == 0 else ['#dfe6e9', '#f1f2f6'])
               for i in range(len(table_data) - 1)]
tbl = ax.table(cellText=table_data[1:], colLabels=table_data[0],
               cellLoc='center', loc='center',
               cellColours=cell_colors[1:], colColours=cell_colors[0])
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1.35, 1.85)
for j in range(2):
    tbl[0, j].set_text_props(color='white', fontweight='bold')
ax.set_title('Overall Model Performance', fontweight='bold', fontsize=12, pad=15)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()

print("=" * 65)
print("  Practical Complete! Naïve Bayes + Confusion Matrix done.")
print("=" * 65)
