# ================================================================
# STATISTICAL ANALYSIS
# Part 1 : Summary Statistics grouped by AgeGroup (demographics.csv)
# Part 2 : Iris dataset species-wise statistical details (iris.csv)
# ================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

# ── Colour palette ───────────────────────────────────────────────
BG      = '#F8FAFC'
BLUE    = '#2563EB'
RED     = '#DC2626'
GREEN   = '#16A34A'
ORANGE  = '#EA580C'
PURPLE  = '#7C3AED'
TEAL    = '#0D9488'
PINK    = '#DB2777'
COLORS  = [BLUE, GREEN, ORANGE, RED, PURPLE]
IRIS_C  = {'setosa': TEAL, 'versicolor': ORANGE, 'virginica': PURPLE}

plt.rcParams.update({
    'figure.facecolor' : BG,
    'axes.facecolor'   : BG,
    'font.family'      : 'DejaVu Sans',
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'axes.grid'        : True,
    'grid.alpha'       : 0.3,
    'grid.linestyle'   : '--',
})

# ================================================================
# PART 1 — DEMOGRAPHICS DATASET
# ================================================================
print("=" * 68)
print("  PART 1 — DEMOGRAPHICS DATASET: SUMMARY STATISTICS BY AGE GROUP")
print("=" * 68)

demo = pd.read_csv('/home/claude/demographics.csv')

print(f"\nDataset shape : {demo.shape[0]} rows × {demo.shape[1]} columns")
print("\nFirst 5 rows:")
print(demo.head().to_string(index=False))

# ── Dataset info ─────────────────────────────────────────────────
print("\n\nDataset Info:")
print(f"  {'Column':<20} {'Dtype':<12} {'Non-Null':<10} {'Unique'}")
print("  " + "-" * 52)
for col in demo.columns:
    print(f"  {col:<20} {str(demo[col].dtype):<12} "
          f"{demo[col].notna().sum():<10} {demo[col].nunique()}")

# ── Categorical variable: AgeGroup ───────────────────────────────
print("\n\n── Categorical Variable : AgeGroup ──────────────────────────")
print("  Unique categories :", sorted(demo['AgeGroup'].unique()))
order = ['18-25','26-35','36-45','46-55','56+']

# Numeric list per category (Income values per group)
print("\n── Numeric list (Income) for each AgeGroup ──────────────────")
income_by_group = {}
for grp in order:
    vals = demo.loc[demo['AgeGroup']==grp, 'Income'].round(2).tolist()
    income_by_group[grp] = vals
    print(f"\n  [{grp}]  n={len(vals)}")
    print(f"   {vals[:6]} ... (showing first 6)")

# ── Summary statistics grouped by AgeGroup ───────────────────────
numeric_vars = ['Income', 'Savings', 'Experience_Years', 'Age']

print("\n\n── Summary Statistics of Numeric Variables grouped by AgeGroup ─")
for var in numeric_vars:
    print(f"\n  Variable : {var}")
    print(f"  {'AgeGroup':<10} {'Count':>6} {'Mean':>10} {'Median':>10} "
          f"{'Std':>10} {'Min':>10} {'Max':>10}")
    print("  " + "-" * 68)
    for grp in order:
        vals = demo.loc[demo['AgeGroup']==grp, var].dropna()
        print(f"  {grp:<10} {len(vals):>6} {vals.mean():>10.2f} "
              f"{vals.median():>10.2f} {vals.std():>10.2f} "
              f"{vals.min():>10.2f} {vals.max():>10.2f}")

# ── groupby aggregation ───────────────────────────────────────────
print("\n\n── pandas groupby — Income summary by AgeGroup ──────────────")
grp_stats = (demo.groupby('AgeGroup')['Income']
               .agg(Count='count', Mean='mean', Median='median',
                    Std='std', Min='min', Max='max')
               .reindex(order)
               .round(2))
print(grp_stats.to_string())

print("\n\n── pandas groupby — All numeric variables by AgeGroup ───────")
full_stats = (demo.groupby('AgeGroup')[numeric_vars]
                .agg(['mean','median','std','min','max'])
                .reindex(order)
                .round(2))
print(full_stats.to_string())

# ── Percentile summary ────────────────────────────────────────────
print("\n\n── Percentile Summary of Income by AgeGroup (25th / 75th / 90th) ─")
print(f"  {'AgeGroup':<10} {'P25':>10} {'P50':>10} {'P75':>10} {'P90':>10}")
print("  " + "-" * 44)
for grp in order:
    vals = demo.loc[demo['AgeGroup']==grp,'Income']
    p = np.percentile(vals, [25,50,75,90])
    print(f"  {grp:<10} {p[0]:>10.2f} {p[1]:>10.2f} {p[2]:>10.2f} {p[3]:>10.2f}")

# ================================================================
# PART 2 — IRIS DATASET
# ================================================================
print("\n\n" + "=" * 68)
print("  PART 2 — IRIS DATASET: SPECIES-WISE STATISTICAL DETAILS")
print("=" * 68)

iris = pd.read_csv('/home/claude/iris.csv')
# Standardise column names
iris.columns = [c.replace('(cm)','').replace(' ','_').strip('_').lower()
                for c in iris.columns]
print(f"\nDataset shape : {iris.shape[0]} rows × {iris.shape[1]} columns")
print("\nColumn names  :", iris.columns.tolist())
print("\nSpecies distribution:")
print(iris['species'].value_counts().to_string())

features = ['sepal_length','sepal_width','petal_length','petal_width']
species_list = ['setosa','versicolor','virginica']

for sp in species_list:
    sub = iris[iris['species']==sp][features]
    print(f"\n\n{'═'*55}")
    print(f"  Species : Iris-{sp.upper()}   (n={len(sub)})")
    print(f"{'═'*55}")
    print(f"\n  {'Statistic':<18} {'sepal_len':>10} {'sepal_wid':>10} "
          f"{'petal_len':>10} {'petal_wid':>10}")
    print("  " + "-" * 58)

    stats_rows = {
        'Count'    : sub.count(),
        'Mean'     : sub.mean(),
        'Median'   : sub.median(),
        'Std Dev'  : sub.std(),
        'Variance' : sub.var(),
        'Min'      : sub.min(),
        'Max'      : sub.max(),
        'Range'    : sub.max() - sub.min(),
        'P10'      : sub.quantile(0.10),
        'P25 (Q1)' : sub.quantile(0.25),
        'P50 (Q2)' : sub.quantile(0.50),
        'P75 (Q3)' : sub.quantile(0.75),
        'P90'      : sub.quantile(0.90),
        'IQR'      : sub.quantile(0.75) - sub.quantile(0.25),
        'Skewness' : sub.skew(),
        'Kurtosis' : sub.kurtosis(),
    }
    for stat_name, vals in stats_rows.items():
        print(f"  {stat_name:<18} {vals.iloc[0]:>10.4f} {vals.iloc[1]:>10.4f} "
              f"{vals.iloc[2]:>10.4f} {vals.iloc[3]:>10.4f}")

# ── Combined species describe() ───────────────────────────────────
print("\n\n── iris.groupby('species').describe() ───────────────────────")
desc = iris.groupby('species')[features].describe().round(4)
print(desc.to_string())

print("\n\n" + "=" * 68)
print("  STATISTICAL ANALYSIS COMPLETE")
print("=" * 68)


# ================================================================
# VISUALISATIONS
# ================================================================
print("\nGenerating charts ...")

fig = plt.figure(figsize=(22, 30), facecolor=BG)
fig.suptitle('Statistical Analysis Report\nDemographics & Iris Datasets',
             fontsize=22, fontweight='bold', y=0.995, color='#1E293B')

gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.55, wspace=0.40)

# ── R0: Box plot — Income by AgeGroup ────────────────────────────
ax0 = fig.add_subplot(gs[0, :2])
data_box = [demo.loc[demo['AgeGroup']==g,'Income'].values for g in order]
bp = ax0.boxplot(data_box, patch_artist=True, widths=0.55,
                 medianprops=dict(color='white', linewidth=2.5),
                 whiskerprops=dict(color=BLUE, linewidth=1.4),
                 capprops=dict(color=BLUE, linewidth=1.4),
                 flierprops=dict(marker='o', markerfacecolor=RED,
                                 markersize=5, alpha=0.6))
for patch, col in zip(bp['boxes'], COLORS):
    patch.set_facecolor(col); patch.set_alpha(0.75)
ax0.set_xticklabels(order, fontsize=10)
ax0.set_title('Income Distribution by Age Group',
              fontsize=13, fontweight='bold', color='#1E293B')
ax0.set_xlabel('Age Group', fontsize=10)
ax0.set_ylabel('Income (USD)', fontsize=10)
ax0.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x:,.0f}'))
ax0.set_facecolor(BG)

# ── R0 col2: Count bar ───────────────────────────────────────────
ax0b = fig.add_subplot(gs[0, 2])
counts = [demo[demo['AgeGroup']==g].shape[0] for g in order]
bars = ax0b.bar(order, counts, color=COLORS, alpha=0.8, edgecolor='white', linewidth=1.2)
for bar, cnt in zip(bars, counts):
    ax0b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
              str(cnt), ha='center', va='bottom', fontsize=9, fontweight='bold')
ax0b.set_title('Sample Count per Age Group',
               fontsize=13, fontweight='bold', color='#1E293B')
ax0b.set_xlabel('Age Group', fontsize=10)
ax0b.set_ylabel('Count', fontsize=10)
ax0b.set_facecolor(BG)

# ── R1: Mean Income bar + Savings violin ─────────────────────────
ax1 = fig.add_subplot(gs[1, :2])
means  = [demo.loc[demo['AgeGroup']==g,'Income'].mean() for g in order]
stds   = [demo.loc[demo['AgeGroup']==g,'Income'].std()  for g in order]
bars2  = ax1.bar(order, means, yerr=stds, capsize=5,
                 color=COLORS, alpha=0.78, edgecolor='white',
                 error_kw=dict(ecolor='#374151', elinewidth=1.5))
for bar, m in zip(bars2, means):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+500,
             f'${m:,.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax1.set_title('Mean Income ± Std Dev by Age Group',
              fontsize=13, fontweight='bold', color='#1E293B')
ax1.set_xlabel('Age Group', fontsize=10)
ax1.set_ylabel('Mean Income (USD)', fontsize=10)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x:,.0f}'))
ax1.set_facecolor(BG)

ax1b = fig.add_subplot(gs[1, 2])
parts = ax1b.violinplot([demo.loc[demo['AgeGroup']==g,'Savings'].values for g in order],
                        positions=range(len(order)), showmedians=True)
for pc, col in zip(parts['bodies'], COLORS):
    pc.set_facecolor(col); pc.set_alpha(0.7)
parts['cmedians'].set_color(RED)
ax1b.set_xticks(range(len(order)))
ax1b.set_xticklabels(order, fontsize=8)
ax1b.set_title('Savings Violin by Age Group',
               fontsize=13, fontweight='bold', color='#1E293B')
ax1b.set_ylabel('Savings (USD)', fontsize=10)
ax1b.set_facecolor(BG)

# ── R2: Percentile heatmap + Experience scatter ───────────────────
ax2 = fig.add_subplot(gs[2, :2])
pcts   = [10,25,50,75,90]
heat   = np.array([[np.percentile(demo.loc[demo['AgeGroup']==g,'Income'],p)
                    for g in order] for p in pcts])
im = ax2.imshow(heat, cmap='Blues', aspect='auto')
ax2.set_xticks(range(len(order))); ax2.set_xticklabels(order, fontsize=10)
ax2.set_yticks(range(len(pcts)));  ax2.set_yticklabels([f'P{p}' for p in pcts], fontsize=10)
for i in range(len(pcts)):
    for j in range(len(order)):
        ax2.text(j, i, f'${heat[i,j]:,.0f}', ha='center', va='center',
                 fontsize=8, color='white' if heat[i,j] > heat.mean() else '#1E293B')
ax2.set_title('Income Percentile Heatmap by Age Group',
              fontsize=13, fontweight='bold', color='#1E293B')
plt.colorbar(im, ax=ax2, label='Income (USD)')

ax2b = fig.add_subplot(gs[2, 2])
for grp, col in zip(order, COLORS):
    sub = demo[demo['AgeGroup']==grp]
    ax2b.scatter(sub['Experience_Years'], sub['Income'],
                 color=col, alpha=0.5, s=25, label=grp)
ax2b.set_title('Income vs Experience',
               fontsize=13, fontweight='bold', color='#1E293B')
ax2b.set_xlabel('Experience (Years)', fontsize=10)
ax2b.set_ylabel('Income (USD)', fontsize=10)
ax2b.legend(fontsize=7, title='Age Group')
ax2b.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x:,.0f}'))
ax2b.set_facecolor(BG)

# ── R3: Iris — pairwise sepal/petal scatter + box ────────────────
ax3a = fig.add_subplot(gs[3, 0])
for sp, col in IRIS_C.items():
    sub = iris[iris['species']==sp]
    ax3a.scatter(sub['sepal_length'], sub['sepal_width'],
                 color=col, alpha=0.6, s=35, label=f'I. {sp}')
ax3a.set_title('Iris: Sepal Length vs Width',
               fontsize=12, fontweight='bold', color='#1E293B')
ax3a.set_xlabel('Sepal Length (cm)'); ax3a.set_ylabel('Sepal Width (cm)')
ax3a.legend(fontsize=8); ax3a.set_facecolor(BG)

ax3b = fig.add_subplot(gs[3, 1])
for sp, col in IRIS_C.items():
    sub = iris[iris['species']==sp]
    ax3b.scatter(sub['petal_length'], sub['petal_width'],
                 color=col, alpha=0.6, s=35, label=f'I. {sp}')
ax3b.set_title('Iris: Petal Length vs Width',
               fontsize=12, fontweight='bold', color='#1E293B')
ax3b.set_xlabel('Petal Length (cm)'); ax3b.set_ylabel('Petal Width (cm)')
ax3b.legend(fontsize=8); ax3b.set_facecolor(BG)

ax3c = fig.add_subplot(gs[3, 2])
feat_means = iris.groupby('species')[features].mean().reindex(species_list)
x  = np.arange(len(features))
w  = 0.25
for i, (sp, col) in enumerate(IRIS_C.items()):
    ax3c.bar(x + i*w, feat_means.loc[sp], w,
             label=f'I. {sp}', color=col, alpha=0.8, edgecolor='white')
ax3c.set_xticks(x + w)
ax3c.set_xticklabels(['Sep.Len','Sep.Wid','Pet.Len','Pet.Wid'], fontsize=9)
ax3c.set_title('Iris: Mean Feature Values by Species',
               fontsize=12, fontweight='bold', color='#1E293B')
ax3c.set_ylabel('cm'); ax3c.legend(fontsize=8); ax3c.set_facecolor(BG)

# ── R4: Iris — box plots per feature ─────────────────────────────
for i, feat in enumerate(features):
    ax = fig.add_subplot(gs[4, i] if i < 3 else gs[4, 2])
    data_iris = [iris.loc[iris['species']==sp, feat].values
                 for sp in species_list]
    bp2 = ax.boxplot(data_iris, patch_artist=True, widths=0.5,
                     medianprops=dict(color='white', linewidth=2),
                     whiskerprops=dict(linewidth=1.3),
                     capprops=dict(linewidth=1.3),
                     flierprops=dict(marker='o', markersize=4, alpha=0.5))
    for patch, (sp, col) in zip(bp2['boxes'], IRIS_C.items()):
        patch.set_facecolor(col); patch.set_alpha(0.75)
    ax.set_xticks([1,2,3])
    ax.set_xticklabels(['setosa','versicolor','virginica'], fontsize=8, rotation=10)
    ax.set_title(f'Iris: {feat.replace("_"," ").title()}',
                 fontsize=12, fontweight='bold', color='#1E293B')
    ax.set_ylabel('cm'); ax.set_facecolor(BG)
    if i == 3:
        break

plt.savefig('/home/claude/statistics_report.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
print("Chart saved : statistics_report.png")
print("Script complete.")
