# ============================================================
#  Data Visualization III
#  Practical: Iris Dataset - Feature Analysis, Histograms,
#             Box Plots, Outlier Detection
#  Dataset  : seaborn built-in 'iris'
#             (same as UCI Iris flower dataset)
#  College  : SPPU TE Computer Engineering
# ============================================================

import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')          # change to 'Qt5Agg' if TkAgg not available
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ============================================================
# STEP 1 — Load Dataset
# ============================================================
iris = sns.load_dataset('iris')

print("=" * 60)
print("             IRIS DATASET — OVERVIEW")
print("=" * 60)
print(f"\nShape   : {iris.shape}  (rows x columns)")
print(f"\nColumns : {list(iris.columns)}")
print(f"\nFirst 5 rows:\n")
print(iris.head().to_string(index=False))

# ============================================================
# STEP 2 — Features and their Types
# ============================================================
print("\n" + "=" * 60)
print("  STEP 1 : Features and Their Types")
print("=" * 60)

feature_info = {
    'sepal_length': ('Numeric (Continuous)', 'cm', 'Independent'),
    'sepal_width' : ('Numeric (Continuous)', 'cm', 'Independent'),
    'petal_length': ('Numeric (Continuous)', 'cm', 'Independent'),
    'petal_width' : ('Numeric (Continuous)', 'cm', 'Independent'),
    'species'     : ('Nominal (Categorical)', '—',  'Target / Class Label'),
}

print(f"\n{'Feature':<15} {'Type':<28} {'Unit':<6} {'Role'}")
print("-" * 70)
for feature, (ftype, unit, role) in feature_info.items():
    print(f"{feature:<15} {ftype:<28} {unit:<6} {role}")

print(f"\nClass labels in 'species': {list(iris['species'].unique())}")
print(f"Class distribution:\n{iris['species'].value_counts().to_string()}")

print("\nDescriptive Statistics (numeric features):")
print(iris.describe().round(2).to_string())

# ============================================================
# STEP 3 — Histograms for each feature
# ============================================================
print("\n" + "=" * 60)
print("  STEP 2 : Histograms for Each Feature")
print("=" * 60)

numeric_features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
colors = {'setosa': '#5588CC', 'versicolor': '#E07070', 'virginica': '#55AA77'}

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Iris Dataset — Histograms for Each Feature\n(colored by species)',
             fontsize=14, fontweight='bold', y=1.01)

for ax, feature in zip(axes.flatten(), numeric_features):
    for species, grp in iris.groupby('species'):
        ax.hist(grp[feature], bins=15, alpha=0.65,
                label=species.capitalize(), color=colors[species],
                edgecolor='white', linewidth=0.5)
    ax.set_title(feature.replace('_', ' ').title(), fontsize=12, fontweight='bold')
    ax.set_xlabel('Value (cm)', fontsize=10)
    ax.set_ylabel('Frequency',  fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('iris_histograms.png', dpi=150, bbox_inches='tight')
print("Histograms saved as 'iris_histograms.png'")
plt.show()

# ============================================================
# STEP 4 — Box Plots for each feature
# ============================================================
print("\n" + "=" * 60)
print("  STEP 3 : Box Plots for Each Feature")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Iris Dataset — Box Plots for Each Feature\n(grouped by species)',
             fontsize=14, fontweight='bold', y=1.01)

palette = {'setosa': '#5588CC', 'versicolor': '#E07070', 'virginica': '#55AA77'}

for ax, feature in zip(axes.flatten(), numeric_features):
    sns.boxplot(
        data      = iris,
        x         = 'species',
        y         = feature,
        palette   = palette,
        ax        = ax,
        width     = 0.5,
        linewidth = 1.5,
        flierprops= dict(marker='o', markerfacecolor='gray',
                         markersize=5, alpha=0.7)
    )
    ax.set_title(feature.replace('_', ' ').title(), fontsize=12, fontweight='bold')
    ax.set_xlabel('Species', fontsize=10)
    ax.set_ylabel('Value (cm)', fontsize=10)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('iris_boxplots.png', dpi=150, bbox_inches='tight')
print("Box plots saved as 'iris_boxplots.png'")
plt.show()

# ============================================================
# STEP 5 — Outlier Detection using IQR method
# ============================================================
print("\n" + "=" * 60)
print("  STEP 4 : Outlier Detection (IQR Method)")
print("=" * 60)

print(f"\n{'Feature':<15} {'Q1':>6} {'Q3':>6} {'IQR':>6} "
      f"{'Lower Fence':>12} {'Upper Fence':>12} {'Outliers':>9}")
print("-" * 70)

total_outliers = 0
for feature in numeric_features:
    q1  = iris[feature].quantile(0.25)
    q3  = iris[feature].quantile(0.75)
    iqr = q3 - q1
    lo  = q1 - 1.5 * iqr
    hi  = q3 + 1.5 * iqr
    out = iris[(iris[feature] < lo) | (iris[feature] > hi)]
    total_outliers += len(out)
    print(f"{feature:<15} {q1:>6.2f} {q3:>6.2f} {iqr:>6.2f} "
          f"{lo:>12.2f} {hi:>12.2f} {len(out):>9}")

print(f"\nTotal outlier data points detected: {total_outliers}")

# ============================================================
# OBSERVATIONS
# ============================================================
print("""
============================================================
 OBSERVATIONS
============================================================

Features & Types:
  - sepal_length, sepal_width, petal_length, petal_width
    are all Numeric (Continuous) measured in cm.
  - species is Nominal (Categorical) with 3 classes:
    setosa, versicolor, virginica (50 samples each).

Histograms:
  - petal_length and petal_width show clear bimodal /
    trimodal distributions — setosa is well separated
    from versicolor and virginica.
  - sepal_length shows an approximately normal distribution
    across all species combined.
  - sepal_width is the most normally distributed feature
    overall, with setosa having the widest sepals.

Box Plots:
  - Setosa has distinctly smaller petal dimensions (length
    and width) compared to the other two species.
  - Virginica has the largest petal_length and petal_width
    on average.
  - Versicolor values generally fall between setosa and
    virginica for all features.

Outliers:
  - sepal_width has the highest number of outliers,
    mainly in the setosa class (unusually wide sepals).
  - petal dimensions have very few or no outliers,
    indicating more consistent measurements.
  - Overall the Iris dataset is very clean with minimal
    noise — making it ideal for classification tasks.
============================================================
""")
