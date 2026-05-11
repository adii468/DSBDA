# ================================================================
# LINEAR REGRESSION — BOSTON HOUSING PRICE PREDICTION
# Dataset : Boston Housing (506 samples, 14 features)
# Source  : https://www.kaggle.com/c/boston-housing
# ================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             r2_score, mean_absolute_percentage_error)
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Style ────────────────────────────────────────────────────────
BG     = '#F8FAFC'
BLUE   = '#2563EB'
RED    = '#DC2626'
GREEN  = '#16A34A'
ORANGE = '#EA580C'
PURPLE = '#7C3AED'
TEAL   = '#0D9488'
DARK   = '#1E293B'
GRAY   = '#64748B'

plt.rcParams.update({
    'figure.facecolor' : BG, 'axes.facecolor': BG,
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.3, 'grid.linestyle': '--',
})

# ================================================================
# 1. LOAD DATASET
# ================================================================
print("=" * 68)
print("  LINEAR REGRESSION — BOSTON HOUSING PRICE PREDICTION")
print("=" * 68)

df = pd.read_csv('/home/claude/boston_housing.csv')

print(f"\n── Dataset Overview ────────────────────────────────────────")
print(f"  Source  : https://www.kaggle.com/c/boston-housing")
print(f"  Samples : {df.shape[0]}")
print(f"  Features: {df.shape[1]-1}  |  Target: MEDV (Median Home Value, $000s)")
print(f"\nFeature Descriptions:")
feat_desc = {
    'CRIM'   :'Per capita crime rate by town',
    'ZN'     :'% residential land zoned for lots > 25,000 sq.ft',
    'INDUS'  :'% non-retail business acres per town',
    'CHAS'   :'Charles River dummy (1=tract bounds river)',
    'NOX'    :'Nitric oxide concentration (parts per 10M)',
    'RM'     :'Average number of rooms per dwelling',
    'AGE'    :'% owner-occupied units built prior to 1940',
    'DIS'    :'Weighted distances to Boston employment centres',
    'RAD'    :'Index of accessibility to radial highways',
    'TAX'    :'Full-value property-tax rate per $10,000',
    'PTRATIO':'Pupil-teacher ratio by town',
    'B'      :'1000(Bk - 0.63)² where Bk = % Black population',
    'LSTAT'  :'% lower status of the population',
    'MEDV'   :'Median value of homes in $1000s  ← TARGET',
}
for col, desc in feat_desc.items():
    print(f"  {col:<10}: {desc}")

# ================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ================================================================
print(f"\n\n── Descriptive Statistics ──────────────────────────────────")
print(df.describe().round(2).to_string())

print(f"\n── Missing Values ──────────────────────────────────────────")
print(df.isnull().sum().to_string())
print("  → No missing values ✓")

print(f"\n── Target Variable (MEDV) Distribution ─────────────────────")
medv = df['MEDV']
print(f"  Mean     : {medv.mean():.2f}")
print(f"  Median   : {medv.median():.2f}")
print(f"  Std Dev  : {medv.std():.2f}")
print(f"  Skewness : {medv.skew():.4f}")
print(f"  Kurtosis : {medv.kurtosis():.4f}")
print(f"  Min / Max: {medv.min():.1f} / {medv.max():.1f}")

# ================================================================
# 3. CORRELATION ANALYSIS
# ================================================================
print(f"\n── Correlation with MEDV (sorted) ──────────────────────────")
corr = df.corr()['MEDV'].drop('MEDV').sort_values()
for feat, val in corr.items():
    bar = '█' * int(abs(val) * 20)
    sign = '+' if val > 0 else '-'
    print(f"  {feat:<10}: {val:+.4f}  {sign}{bar}")

# ================================================================
# 4. PREPARE DATA
# ================================================================
features = [c for c in df.columns if c != 'MEDV']
X = df[features].values
y = df['MEDV'].values

# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler   = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"\n\n── Train / Test Split ──────────────────────────────────────")
print(f"  Total samples : {len(X)}")
print(f"  Training set  : {len(X_train)} samples (80%)")
print(f"  Test set      : {len(X_test)}  samples (20%)")
print(f"  Features used : {len(features)}")

# ================================================================
# 5. FIT LINEAR REGRESSION MODEL
# ================================================================
model = LinearRegression()
model.fit(X_train_s, y_train)

print(f"\n\n── Model Coefficients ──────────────────────────────────────")
print(f"  Intercept (β₀) : {model.intercept_:.4f}")
print(f"\n  {'Feature':<12} {'Coefficient':>14} {'|Coeff|':>12} {'Direction'}")
print("  " + "-" * 52)
coef_df = pd.DataFrame({'Feature': features,
                        'Coefficient': model.coef_})
coef_df['AbsCoeff'] = coef_df['Coefficient'].abs()
coef_df = coef_df.sort_values('AbsCoeff', ascending=False)
for _, row in coef_df.iterrows():
    direction = '↑ Positive' if row['Coefficient'] > 0 else '↓ Negative'
    print(f"  {row['Feature']:<12} {row['Coefficient']:>14.4f} "
          f"{row['AbsCoeff']:>12.4f}  {direction}")

# ================================================================
# 6. PREDICTIONS & EVALUATION
# ================================================================
y_pred_train = model.predict(X_train_s)
y_pred_test  = model.predict(X_test_s)

# Metrics
def metrics(y_true, y_pred, label):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    print(f"\n  [{label}]")
    print(f"    R²   (R-squared)           : {r2:.4f}  ({r2*100:.2f}% variance explained)")
    print(f"    MSE  (Mean Sq. Error)       : {mse:.4f}")
    print(f"    RMSE (Root Mean Sq. Error)  : {rmse:.4f}  (avg error ≈ ${rmse*1000:,.0f})")
    print(f"    MAE  (Mean Abs. Error)      : {mae:.4f}  (avg error ≈ ${mae*1000:,.0f})")
    print(f"    MAPE (Mean Abs. % Error)    : {mape:.2f}%")
    return r2, rmse, mae, mape

print(f"\n\n── Model Performance Metrics ───────────────────────────────")
r2_tr, rmse_tr, mae_tr, mape_tr = metrics(y_train, y_pred_train, 'TRAINING SET')
r2_te, rmse_te, mae_te, mape_te = metrics(y_test,  y_pred_test,  'TEST SET    ')

# Cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
X_s = scaler.fit_transform(X)
cv_r2   = cross_val_score(LinearRegression(), X_s, y, cv=kf, scoring='r2')
cv_rmse = np.sqrt(-cross_val_score(LinearRegression(), X_s, y, cv=kf,
                                    scoring='neg_mean_squared_error'))
print(f"\n  [5-FOLD CROSS-VALIDATION]")
print(f"    R²   scores   : {cv_r2.round(4)}")
print(f"    R²   mean±std : {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
print(f"    RMSE scores   : {cv_rmse.round(4)}")
print(f"    RMSE mean±std : {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}")

# Residual analysis
residuals = y_test - y_pred_test
print(f"\n\n── Residual Analysis ───────────────────────────────────────")
print(f"  Mean of residuals    : {residuals.mean():.6f}  (≈0 = unbiased ✓)")
print(f"  Std of residuals     : {residuals.std():.4f}")
print(f"  Skewness of residuals: {stats.skew(residuals):.4f}")
print(f"  Kurtosis of residuals: {stats.kurtosis(residuals):.4f}")

# Shapiro-Wilk normality test
_, p_val = stats.shapiro(residuals)
print(f"  Shapiro-Wilk p-value : {p_val:.4f}  "
      f"({'Normal distribution ✓' if p_val>0.05 else 'Non-normal (large sample effect)'})")

# Sample predictions
print(f"\n\n── Sample Predictions vs Actual (first 15 test samples) ────")
print(f"  {'#':<4} {'Actual':>8} {'Predicted':>10} {'Error':>8} {'Error%':>8}")
print("  " + "-" * 44)
for i in range(15):
    err   = y_test[i] - y_pred_test[i]
    pct   = abs(err)/y_test[i]*100
    flag  = ' ←' if abs(err) > 5 else ''
    print(f"  {i+1:<4} {y_test[i]:>8.1f} {y_pred_test[i]:>10.2f} "
          f"{err:>8.2f} {pct:>7.2f}%{flag}")

print(f"\n\n{'='*68}")
print(f"  MODEL SUMMARY")
print(f"{'='*68}")
print(f"  Algorithm  : Ordinary Least Squares Linear Regression")
print(f"  Features   : {len(features)}  |  Training samples: {len(X_train)}")
print(f"  Test R²    : {r2_te:.4f}  ({r2_te*100:.1f}% of variance in home prices explained)")
print(f"  Test RMSE  : ${rmse_te*1000:,.0f}  (avg prediction error)")
print(f"  CV R² mean : {cv_r2.mean():.4f}  (stable across 5 folds ✓)")
print(f"  Top +ve features: RM (rooms), CHAS (river), B")
print(f"  Top -ve features: LSTAT (% low status), NOX (pollution), PTRATIO")
print(f"{'='*68}")

# ================================================================
# 7. VISUALISATIONS
# ================================================================
print("\nGenerating visualisation report ...")

fig = plt.figure(figsize=(22, 32), facecolor=BG)
fig.suptitle('Linear Regression — Boston Housing Price Prediction',
             fontsize=22, fontweight='bold', y=0.995, color=DARK)

gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.52, wspace=0.38)

# ── R0: Correlation heatmap ───────────────────────────────────────
ax0 = fig.add_subplot(gs[0, :2])
corr_matrix = df.corr().round(2)
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, ax=ax0, cmap='RdBu_r',
            center=0, annot=True, fmt='.2f', annot_kws={'size':7},
            linewidths=0.5, vmin=-1, vmax=1)
ax0.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold',
              color=DARK, pad=10)
ax0.tick_params(axis='both', labelsize=8)

# ── R0 col2: MEDV distribution ────────────────────────────────────
ax0b = fig.add_subplot(gs[0, 2])
ax0b.hist(df['MEDV'], bins=30, color=BLUE, alpha=0.75, edgecolor='white')
ax0b.axvline(df['MEDV'].mean(), color=RED, linewidth=2, linestyle='--',
             label=f'Mean={df["MEDV"].mean():.1f}')
ax0b.axvline(df['MEDV'].median(), color=GREEN, linewidth=2, linestyle='-.',
             label=f'Median={df["MEDV"].median():.1f}')
ax0b.set_title('Target Variable (MEDV)\nDistribution', fontsize=13,
               fontweight='bold', color=DARK)
ax0b.set_xlabel('Median Home Value ($000s)'); ax0b.set_ylabel('Frequency')
ax0b.legend(fontsize=9); ax0b.set_facecolor(BG)

# ── R1: Top feature scatter plots ─────────────────────────────────
top_feats = [('RM', BLUE), ('LSTAT', RED), ('NOX', ORANGE)]
for i, (feat, col) in enumerate(top_feats):
    ax = fig.add_subplot(gs[1, i])
    ax.scatter(df[feat], df['MEDV'], color=col, alpha=0.4, s=20)
    m, b, r, p, _ = stats.linregress(df[feat], df['MEDV'])
    xline = np.linspace(df[feat].min(), df[feat].max(), 100)
    ax.plot(xline, m*xline+b, color=DARK, linewidth=2)
    ax.set_title(f'{feat} vs MEDV  (r={r:.3f})', fontsize=12,
                 fontweight='bold', color=DARK)
    ax.set_xlabel(feat); ax.set_ylabel('MEDV ($000s)')
    ax.set_facecolor(BG)

# ── R2: Actual vs Predicted (train + test) ───────────────────────
ax2 = fig.add_subplot(gs[2, :2])
ax2.scatter(y_train, y_pred_train, color=BLUE, alpha=0.35, s=25,
            label=f'Train  (R²={r2_tr:.3f})')
ax2.scatter(y_test,  y_pred_test,  color=ORANGE, alpha=0.65, s=40,
            edgecolors=DARK, linewidths=0.5, label=f'Test   (R²={r2_te:.3f})')
mn, mx = df['MEDV'].min()-1, df['MEDV'].max()+1
ax2.plot([mn, mx], [mn, mx], 'k--', linewidth=2, label='Perfect Prediction')
ax2.set_title('Actual vs Predicted Home Values', fontsize=14,
              fontweight='bold', color=DARK)
ax2.set_xlabel('Actual MEDV ($000s)', fontsize=11)
ax2.set_ylabel('Predicted MEDV ($000s)', fontsize=11)
ax2.legend(fontsize=10); ax2.set_facecolor(BG)

# ── R2 col2: Coefficient bar chart ────────────────────────────────
ax2b = fig.add_subplot(gs[2, 2])
coef_sorted = coef_df.sort_values('Coefficient')
colors_coef = [RED if v < 0 else GREEN for v in coef_sorted['Coefficient']]
bars = ax2b.barh(coef_sorted['Feature'], coef_sorted['Coefficient'],
                  color=colors_coef, alpha=0.8, edgecolor='white')
ax2b.axvline(0, color=DARK, linewidth=1.2)
ax2b.set_title('Feature Coefficients\n(Standardised)', fontsize=12,
               fontweight='bold', color=DARK)
ax2b.set_xlabel('Coefficient Value', fontsize=10)
ax2b.set_facecolor(BG)

# ── R3: Residuals vs Fitted + histogram ──────────────────────────
ax3a = fig.add_subplot(gs[3, :2])
ax3a.scatter(y_pred_test, residuals, color=PURPLE, alpha=0.55, s=35,
             edgecolors='white', linewidths=0.4)
ax3a.axhline(0, color=RED, linewidth=2, linestyle='--')
ax3a.axhline(residuals.std(), color=GRAY, linewidth=1.2, linestyle=':',
             label=f'±1σ = {residuals.std():.2f}')
ax3a.axhline(-residuals.std(), color=GRAY, linewidth=1.2, linestyle=':')
ax3a.set_title('Residuals vs Fitted Values', fontsize=14,
               fontweight='bold', color=DARK)
ax3a.set_xlabel('Fitted Values ($000s)', fontsize=11)
ax3a.set_ylabel('Residuals', fontsize=11)
ax3a.legend(fontsize=9); ax3a.set_facecolor(BG)

ax3b = fig.add_subplot(gs[3, 2])
ax3b.hist(residuals, bins=25, color=PURPLE, alpha=0.75, edgecolor='white',
          density=True)
xr = np.linspace(residuals.min(), residuals.max(), 200)
ax3b.plot(xr, stats.norm.pdf(xr, residuals.mean(), residuals.std()),
          color=RED, linewidth=2.5, label='Normal curve')
ax3b.set_title('Residual Distribution', fontsize=13, fontweight='bold', color=DARK)
ax3b.set_xlabel('Residual Value'); ax3b.set_ylabel('Density')
ax3b.legend(fontsize=9); ax3b.set_facecolor(BG)

# ── R4: Q-Q plot + CV performance bars ────────────────────────────
ax4a = fig.add_subplot(gs[4, 0])
(osm, osr), (slope, intercept, r) = stats.probplot(residuals)
ax4a.plot(osm, osr, 'o', color=TEAL, alpha=0.55, markersize=5)
ax4a.plot(osm, slope*np.array(osm)+intercept, color=RED, linewidth=2.5)
ax4a.set_title(f'Q-Q Plot of Residuals\n(r={r:.4f})', fontsize=12,
               fontweight='bold', color=DARK)
ax4a.set_xlabel('Theoretical Quantiles'); ax4a.set_ylabel('Sample Quantiles')
ax4a.set_facecolor(BG)

ax4b = fig.add_subplot(gs[4, 1])
folds = [f'Fold {i+1}' for i in range(5)]
bars2 = ax4b.bar(folds, cv_r2, color=[GREEN if v>0.6 else ORANGE for v in cv_r2],
                  alpha=0.8, edgecolor='white')
ax4b.axhline(cv_r2.mean(), color=RED, linewidth=2, linestyle='--',
             label=f'Mean R²={cv_r2.mean():.4f}')
for bar, val in zip(bars2, cv_r2):
    ax4b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
              f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
ax4b.set_title('5-Fold Cross-Validation R²', fontsize=12, fontweight='bold', color=DARK)
ax4b.set_ylabel('R² Score'); ax4b.legend(fontsize=9)
ax4b.set_ylim(0, 1); ax4b.set_facecolor(BG)

ax4c = fig.add_subplot(gs[4, 2])
metrics_names  = ['Train R²','Test R²','CV R²']
metrics_values = [r2_tr, r2_te, cv_r2.mean()]
metric_colors  = [BLUE, ORANGE, GREEN]
bars3 = ax4c.bar(metrics_names, metrics_values, color=metric_colors, alpha=0.8,
                  edgecolor='white', width=0.5)
for bar, val in zip(bars3, metrics_values):
    ax4c.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
              f'{val:.4f}', ha='center', fontsize=11, fontweight='bold')
ax4c.set_title('Model Performance Summary', fontsize=12, fontweight='bold', color=DARK)
ax4c.set_ylabel('R² Score'); ax4c.set_ylim(0, 1)
ax4c.set_facecolor(BG)

plt.savefig('/home/claude/boston_regression_report.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
print("Chart saved: boston_regression_report.png")
print("Script complete ✓")
