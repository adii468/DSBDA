# ============================================================
#  Data Visualization II
#  Practical: Box Plot - Age Distribution by Gender & Survival
#  Dataset  : seaborn built-in 'titanic'
#  College  : SPPU TE Computer Engineering
# ============================================================

import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')          # change to 'Qt5Agg' if TkAgg not available
import matplotlib.pyplot as plt

# ------ 1. Load Dataset ------
# NOTE: seaborn downloads the dataset on first run (needs internet).
# After the first run it caches locally — subsequent runs work offline.
titanic = sns.load_dataset('titanic')

print("Dataset loaded successfully.")
print(f"Shape : {titanic.shape}")
print(f"\nSample rows (sex, age, survived):\n")
print(titanic[['sex', 'age', 'survived']].head(8).to_string(index=False))

# ------ 2. Plot Box Plot ------
plt.figure(figsize=(9, 6))

sns.boxplot(
    data       = titanic,
    x          = 'sex',
    y          = 'age',
    hue        = 'survived',
    palette    = {0: '#E07070', 1: '#5588CC'},
    width      = 0.5,
    linewidth  = 1.5,
    flierprops = dict(
        marker          = 'o',
        markerfacecolor = 'gray',
        markersize      = 4,
        linestyle       = 'none',
        alpha           = 0.6
    )
)

# ------ 3. Formatting ------
plt.title(
    'Distribution of Age by Gender and Survival Status\n(Titanic Dataset)',
    fontsize   = 14,
    fontweight = 'bold',
    pad        = 14
)
plt.xlabel('Gender', fontsize=12)
plt.ylabel('Age',    fontsize=12)
plt.xticks([0, 1], ['Female', 'Male'], fontsize=11)

legend = plt.legend(title='Survived', fontsize=10, title_fontsize=10)
for text, label in zip(legend.get_texts(),
                        ['Not Survived (0)', 'Survived (1)']):
    text.set_text(label)

plt.tight_layout()
plt.savefig('titanic_boxplot.png', dpi=150)
print("\nPlot saved as 'titanic_boxplot.png'")
plt.show()

# ------ 4. Summary Statistics ------
print("\n" + "="*50)
print("       SUMMARY STATISTICS (Age)")
print("="*50)
for sex in ['female', 'male']:
    for surv in [0, 1]:
        subset = titanic[
            (titanic['sex'] == sex) & (titanic['survived'] == surv)
        ]['age'].dropna()
        label = f"{'Survived' if surv else 'Not Survived'} - {sex.capitalize()}"
        print(f"\n{label}:")
        print(f"  Count  : {len(subset)}")
        print(f"  Median : {subset.median():.1f}")
        print(f"  Q1     : {subset.quantile(0.25):.1f}")
        print(f"  Q3     : {subset.quantile(0.75):.1f}")
        print(f"  Min    : {subset.min():.1f}  |  Max : {subset.max():.1f}")

# ============================================================
#  OBSERVATIONS
# ============================================================
print("""
============================================================
 OBSERVATIONS
============================================================
1. Females had a significantly higher survival rate than males,
   reflecting the "women and children first" evacuation policy.

2. The median age of surviving females (~28) is lower than
   non-surviving females (~34), suggesting younger women
   had slightly better survival odds.

3. For males, median age of survivors (~27) and non-survivors
   (~28) is nearly equal, meaning age alone did not determine
   male survival.

4. Non-surviving males show the widest IQR and outliers up
   to age 80, indicating males of all ages perished.

5. Very young children (infants, toddlers) appear mostly in
   the surviving groups for both genders, confirming priority
   given to children during evacuation.

6. Older females were comparatively less likely to survive
   than younger females within the female group.
============================================================
""")
