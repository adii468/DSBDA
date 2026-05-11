# ============================================================
#  SPPU TE Computer Engineering
#  Practical: Data Visualization I — Titanic Dataset
#
#  Topics Covered:
#   Q1  – Load & Explore Dataset
#   Q2  – Histogram of Fare Distribution
#   Q3  – Count Plot: Survival Count
#   Q4  – Count Plot: Survival by Gender
#   Q5  – Count Plot: Survival by Passenger Class
#   Q6  – Histogram: Age Distribution
#   Q7  – Box Plot: Fare by Class
#   Q8  – Heatmap: Correlation Matrix
#   Q9  – Violin Plot: Age by Class & Survival
#   Q10 – Pair Plot: All Numeric Features
# ============================================================

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────
# GLOBAL SETTINGS — apply once, affects all plots
# ─────────────────────────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)

# ─────────────────────────────────────────────────────────────
# Q1 — LOAD & EXPLORE THE TITANIC DATASET
# ─────────────────────────────────────────────────────────────
print("=" * 65)
print("Q1 — LOADING & EXPLORING THE TITANIC DATASET")
print("=" * 65)

df = sns.load_dataset('titanic')   # inbuilt seaborn dataset

print(f"\n Dataset Shape : {df.shape}  (rows × columns)")
print(f"\n Column Names  : {list(df.columns)}")

print("\n First 5 Rows:")
print(df.head())

print("\n Dataset Info:")
print(df.info())

print("\n Statistical Summary:")
print(df.describe())

print("\n Missing Values per Column:")
print(df.isnull().sum())

print("\n Survival Rate:")
print(f"  Survived : {df['survived'].sum()}  ({df['survived'].mean()*100:.1f}%)")
print(f"  Died     : {(df['survived']==0).sum()}  ({(df['survived']==0).mean()*100:.1f}%)")


# ─────────────────────────────────────────────────────────────
# Q2 — HISTOGRAM: FARE DISTRIBUTION
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q2 — HISTOGRAM: DISTRIBUTION OF TICKET FARE")
print("=" * 65)

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x='fare',
    bins=40,           # number of bins
    kde=True,          # draw KDE (smooth curve) on top
    color='steelblue',
    edgecolor='white',
    linewidth=0.5
)

plt.title('Distribution of Ticket Fare (Fare Histogram)', fontsize=14, fontweight='bold')
plt.xlabel('Fare (£)', fontsize=12)
plt.ylabel('Number of Passengers', fontsize=12)
plt.axvline(df['fare'].mean(),   color='red',    linestyle='--', linewidth=1.5, label=f"Mean  = £{df['fare'].mean():.2f}")
plt.axvline(df['fare'].median(), color='orange', linestyle='--', linewidth=1.5, label=f"Median = £{df['fare'].median():.2f}")
plt.legend()
plt.tight_layout()
plt.show()

print(f"\n  Mean Fare   : £{df['fare'].mean():.2f}")
print(f"  Median Fare : £{df['fare'].median():.2f}")
print(f"  Max Fare    : £{df['fare'].max():.2f}")
print(f"  Min Fare    : £{df['fare'].min():.2f}")
print("\n  Observation: The fare distribution is right-skewed.")
print("  Most passengers paid low fares; a few paid very high.")


# ─────────────────────────────────────────────────────────────
# Q3 — COUNT PLOT: SURVIVAL COUNT
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q3 — COUNT PLOT: TOTAL SURVIVAL COUNT")
print("=" * 65)

plt.figure(figsize=(5, 5))

ax = sns.countplot(
    data=df,
    x='alive',
    hue='alive',
    palette={'no': '#e74c3c', 'yes': '#2ecc71'},
    order=['no', 'yes'],
    legend=False
)

# Add count labels on top of each bar
for p in ax.patches:
    ax.annotate(
        f'{int(p.get_height())}',
        (p.get_x() + p.get_width() / 2, p.get_height() + 5),
        ha='center', fontsize=12, fontweight='bold'
    )

plt.title('Total Survival Count', fontsize=14, fontweight='bold')
plt.xlabel('Survived', fontsize=12)
plt.ylabel('Number of Passengers', fontsize=12)
plt.xticks([0, 1], ['No (Died)', 'Yes (Survived)'])
plt.tight_layout()
plt.show()

print(f"\n  Did not survive : {(df['survived']==0).sum()} passengers")
print(f"  Survived        : {(df['survived']==1).sum()} passengers")
print("\n  Observation: Fewer than 40% of passengers survived.")


# ─────────────────────────────────────────────────────────────
# Q4 — COUNT PLOT: SURVIVAL BY GENDER
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q4 — COUNT PLOT: SURVIVAL BY GENDER")
print("=" * 65)

plt.figure(figsize=(6, 5))

sns.countplot(
    data=df,
    x='sex',
    hue='alive',
    palette={'no': '#e74c3c', 'yes': '#2ecc71'}
)

plt.title('Survival Count by Gender', fontsize=14, fontweight='bold')
plt.xlabel('Gender', fontsize=12)
plt.ylabel('Number of Passengers', fontsize=12)
plt.legend(title='Survived', labels=['No', 'Yes'])
plt.tight_layout()
plt.show()

# Summary table
print("\n  Survival table by Gender:")
print(df.groupby('sex')['survived'].value_counts().unstack().rename(columns={0:'Died',1:'Survived'}))
print("\n  Survival Rate by Gender:")
print((df.groupby('sex')['survived'].mean() * 100).round(1).rename('Survival %'))
print("\n  Observation: Women had a much higher survival rate ('Women and children first').")


# ─────────────────────────────────────────────────────────────
# Q5 — COUNT PLOT: SURVIVAL BY PASSENGER CLASS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q5 — COUNT PLOT: SURVIVAL BY PASSENGER CLASS")
print("=" * 65)

plt.figure(figsize=(6, 5))

sns.countplot(
    data=df,
    x='pclass',
    hue='alive',
    palette={'no': '#e74c3c', 'yes': '#2ecc71'}
)

plt.title('Survival Count by Passenger Class', fontsize=14, fontweight='bold')
plt.xlabel('Passenger Class (1=First, 2=Second, 3=Third)', fontsize=11)
plt.ylabel('Number of Passengers', fontsize=12)
plt.legend(title='Survived', labels=['No', 'Yes'])
plt.tight_layout()
plt.show()

print("\n  Survival Rate by Passenger Class:")
print((df.groupby('pclass')['survived'].mean() * 100).round(1).rename('Survival %'))
print("\n  Observation: First-class passengers had the highest survival rate.")
print("  Third-class passengers had the lowest survival rate.")


# ─────────────────────────────────────────────────────────────
# Q6 — HISTOGRAM: AGE DISTRIBUTION
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q6 — HISTOGRAM: AGE DISTRIBUTION OF PASSENGERS")
print("=" * 65)

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x='age',
    bins=30,
    kde=True,
    color='darkorange',
    edgecolor='white'
)

plt.title('Age Distribution of Passengers', fontsize=14, fontweight='bold')
plt.xlabel('Age (years)', fontsize=12)
plt.ylabel('Number of Passengers', fontsize=12)
plt.axvline(df['age'].mean(),   color='red',    linestyle='--', linewidth=1.5, label=f"Mean  = {df['age'].mean():.1f} yrs")
plt.axvline(df['age'].median(), color='blue',   linestyle='--', linewidth=1.5, label=f"Median = {df['age'].median():.1f} yrs")
plt.legend()
plt.tight_layout()
plt.show()

print(f"\n  Mean Age     : {df['age'].mean():.1f} years  (177 missing values excluded)")
print(f"  Median Age   : {df['age'].median():.1f} years")
print(f"  Youngest     : {df['age'].min():.0f} years")
print(f"  Oldest       : {df['age'].max():.0f} years")
print("\n  Observation: Most passengers were between 20–40 years old.")


# ─────────────────────────────────────────────────────────────
# Q7 — BOX PLOT: FARE BY PASSENGER CLASS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q7 — BOX PLOT: FARE DISTRIBUTION BY PASSENGER CLASS")
print("=" * 65)

plt.figure(figsize=(7, 5))

sns.boxplot(
    data=df,
    x='class',
    y='fare',
    hue='class',
    palette='Set2',
    order=['First', 'Second', 'Third'],
    legend=False
)

plt.title('Fare Distribution by Passenger Class (Box Plot)', fontsize=14, fontweight='bold')
plt.xlabel('Passenger Class', fontsize=12)
plt.ylabel('Fare (£)', fontsize=12)
plt.tight_layout()
plt.show()

print("\n  Median Fare by Class:")
print(df.groupby('class')['fare'].median().round(2).rename('Median Fare (£)'))
print("\n  Observation: First-class tickets were significantly more expensive.")
print("  All classes show right skew — a few passengers paid very high fares.")


# ─────────────────────────────────────────────────────────────
# Q8 — HEATMAP: CORRELATION MATRIX
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q8 — HEATMAP: CORRELATION MATRIX")
print("=" * 65)

plt.figure(figsize=(8, 6))

numeric_cols = ['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']
corr_matrix  = df[numeric_cols].corr()

sns.heatmap(
    corr_matrix,
    annot=True,          # show numbers in each cell
    fmt='.2f',           # 2 decimal places
    cmap='coolwarm',     # red = positive, blue = negative
    linewidths=0.5,
    linecolor='white',
    square=True,
    vmin=-1, vmax=1
)

plt.title('Correlation Heatmap of Numeric Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n  Correlation Matrix:")
print(corr_matrix.round(2))
print("\n  Key Observations:")
print("  • pclass vs fare     : Strong negative (-) — higher class = lower number = higher fare")
print("  • pclass vs survived : Negative — lower class number = better survival")
print("  • sibsp vs parch     : Positive — travelling with family (spouse+children)")


# ─────────────────────────────────────────────────────────────
# Q9 — VIOLIN PLOT: AGE BY CLASS & SURVIVAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q9 — VIOLIN PLOT: AGE BY PASSENGER CLASS AND SURVIVAL")
print("=" * 65)

plt.figure(figsize=(9, 5))

sns.violinplot(
    data=df.dropna(subset=['age']),
    x='class',
    y='age',
    hue='alive',
    split=True,             # split violin left/right by hue
    palette={'no': '#e74c3c', 'yes': '#2ecc71'},
    order=['First', 'Second', 'Third'],
    inner='quart'           # show quartile lines inside
)

plt.title('Age Distribution by Passenger Class and Survival (Violin Plot)',
          fontsize=13, fontweight='bold')
plt.xlabel('Passenger Class', fontsize=12)
plt.ylabel('Age (years)', fontsize=12)
plt.legend(title='Survived', labels=['No', 'Yes'])
plt.tight_layout()
plt.show()

print("\n  Observation:")
print("  • In 1st class, survivors and non-survivors had similar age distributions.")
print("  • In 3rd class, younger passengers had a slightly better survival rate.")
print("  • Children (low age) visible especially in 3rd class.")


# ─────────────────────────────────────────────────────────────
# Q10 — PAIR PLOT: ALL NUMERIC FEATURES
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Q10 — PAIR PLOT: NUMERIC FEATURES COLOURED BY SURVIVAL")
print("=" * 65)

pair_df = df[['survived', 'pclass', 'age', 'fare', 'sibsp', 'parch']].dropna().copy()
pair_df['Survived'] = pair_df['survived'].map({0: 'No', 1: 'Yes'})

g = sns.pairplot(
    pair_df.drop(columns='survived'),
    hue='Survived',
    palette={'No': '#e74c3c', 'Yes': '#2ecc71'},
    plot_kws={'alpha': 0.5, 's': 20},
    diag_kind='kde'         # diagonal shows KDE instead of histogram
)

g.figure.suptitle('Pair Plot of Numeric Features (Coloured by Survival)',
                   y=1.01, fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n  Observation:")
print("  • Fare vs pclass shows clear separation — higher fare = lower class number.")
print("  • Survivors (green) tend to cluster at higher fares.")
print("  • Most features overlap — no single feature fully predicts survival.")


# ─────────────────────────────────────────────────────────────
# SUMMARY TABLE (print all key stats at the end)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("SUMMARY — KEY INSIGHTS FROM TITANIC DATASET")
print("=" * 65)
print(f"""
  Total Passengers     : {len(df)}
  Survived             : {df['survived'].sum()} ({df['survived'].mean()*100:.1f}%)
  Died                 : {(df['survived']==0).sum()} ({(df['survived']==0).mean()*100:.1f}%)

  Gender Split         : {df['sex'].value_counts()['male']} male / {df['sex'].value_counts()['female']} female
  Female Survival Rate : {df[df['sex']=='female']['survived'].mean()*100:.1f}%
  Male Survival Rate   : {df[df['sex']=='male']['survived'].mean()*100:.1f}%

  Class 1 Survival     : {df[df['pclass']==1]['survived'].mean()*100:.1f}%
  Class 2 Survival     : {df[df['pclass']==2]['survived'].mean()*100:.1f}%
  Class 3 Survival     : {df[df['pclass']==3]['survived'].mean()*100:.1f}%

  Avg Age              : {df['age'].mean():.1f} years
  Avg Fare             : £{df['fare'].mean():.2f}
  Max Fare             : £{df['fare'].max():.2f}
""")

print("=" * 65)
print("  Practical Complete! All 10 visualizations done.")
print("=" * 65)
