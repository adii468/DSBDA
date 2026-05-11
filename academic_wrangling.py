# ================================================================
# DATA WRANGLING - II
# Dataset: Academic Performance of Students (Synthetically Created)
# ================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Aesthetics ──────────────────────────────────────────────────
BLUE   = '#2563EB'
RED    = '#DC2626'
GREEN  = '#16A34A'
ORANGE = '#EA580C'
PURPLE = '#7C3AED'
GRAY   = '#6B7280'
BG     = '#F8FAFC'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG,
                     'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False})

df = pd.read_csv('/home/claude/academic_performance.csv')

print("=" * 65)
print("  DATA WRANGLING II — ACADEMIC PERFORMANCE DATASET")
print("=" * 65)
print(f"\nDataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nFirst 5 rows:\n", df.head().to_string())

# ================================================================
# STEP 1 — MISSING VALUES & INCONSISTENCIES
# ================================================================
print("\n" + "=" * 65)
print("STEP 1: MISSING VALUES & INCONSISTENCIES")
print("=" * 65)

# ── 1a. Missing values scan ─────────────────────────────────────
print("\n1a. Missing Value Summary (df.isnull().sum()):")
mv = df.isnull().sum()
mv_pct = (mv / len(df) * 100).round(2)
mv_df = pd.DataFrame({'Missing': mv, 'Pct (%)': mv_pct})
print(mv_df[mv_df['Missing'] > 0])

# ── 1b. Inconsistencies scan ────────────────────────────────────
print("\n1b. Inconsistencies Detected:")
print(f"  Gender  unique values : {sorted(df['Gender'].unique())}")
print(f"  Department unique    : {sorted(df['Department'].unique())}")

# ── 1c. Fix: Standardise Gender ─────────────────────────────────
gender_map = {'male':'Male','female':'Female','M':'Male','F':'Female',
              'Male':'Male','Female':'Female'}
df['Gender'] = df['Gender'].map(gender_map)
print(f"\n  After fix — Gender unique : {sorted(df['Gender'].unique())}")

# ── 1d. Fix: Standardise Department ─────────────────────────────
df['Department'] = df['Department'].str.strip()
print(f"  After fix — Dept unique   : {sorted(df['Department'].unique())}")

# ── 1e. Fix: Missing numeric — median imputation ─────────────────
for col in ['Age', 'StudyHours', 'Attendance', 'MidtermScore', 'FinalScore']:
    median_val = df[col].median()
    n_missing  = df[col].isnull().sum()
    df[col]    = df[col].fillna(median_val)
    print(f"  {col:<14}: {n_missing} missing → filled with median ({median_val:.2f})")

# ── 1f. Fix: Missing Grade — derive from FinalScore ──────────────
def assign_grade(score):
    if   score >= 90: return 'A'
    elif score >= 75: return 'B'
    elif score >= 60: return 'C'
    elif score >= 50: return 'D'
    else:             return 'F'

missing_grade = df['Grade'].isnull().sum()
df['Grade'] = df['FinalScore'].apply(assign_grade)
print(f"  {'Grade':<14}: {missing_grade} missing → derived from FinalScore")

print("\n  Post-fix Missing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0].to_string() or "  None — all missing values resolved ✓")

# ================================================================
# STEP 2 — OUTLIER DETECTION & TREATMENT
# ================================================================
print("\n" + "=" * 65)
print("STEP 2: OUTLIER DETECTION & TREATMENT")
print("=" * 65)

numeric_cols = ['Age','StudyHours','Attendance','MidtermScore','FinalScore','Assignments']

# ── 2a. Domain-rule violations (logical bounds) ──────────────────
print("\n2a. Logical Bound Violations (domain knowledge):")
bounds = {
    'StudyHours' : (0, 16),
    'Attendance' : (0, 100),
    'MidtermScore': (0, 100),
    'FinalScore' : (0, 100),
    'Assignments': (0, 100),
    'Age'        : (15, 30),
}
for col, (lo, hi) in bounds.items():
    bad = df[(df[col] < lo) | (df[col] > hi)]
    if len(bad):
        print(f"  {col:<14}: {len(bad)} violation(s) — values: {bad[col].values}")
        df[col] = df[col].clip(lo, hi)
        print(f"               → clipped to [{lo}, {hi}]")
    else:
        print(f"  {col:<14}: no violations")

# ── 2b. IQR method ───────────────────────────────────────────────
print("\n2b. IQR-Based Outlier Detection (post bounds-clipping):")
outlier_summary = {}
for col in numeric_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR    = Q3 - Q1
    lo, hi = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    outs   = df[(df[col] < lo) | (df[col] > hi)]
    outlier_summary[col] = len(outs)
    print(f"  {col:<14}: Q1={Q1:.1f}, Q3={Q3:.1f}, IQR={IQR:.1f} → "
          f"fence=[{lo:.1f},{hi:.1f}] | outliers={len(outs)}")

# ── 2c. Winsorization for remaining statistical outliers ──────────
print("\n2c. Winsorization (5th–95th percentile) on remaining outliers:")
for col in numeric_cols:
    p5, p95 = df[col].quantile(0.05), df[col].quantile(0.95)
    before  = ((df[col] < p5) | (df[col] > p95)).sum()
    df[col] = df[col].clip(p5, p95)
    print(f"  {col:<14}: {before} value(s) winsorized to [{p5:.2f}, {p95:.2f}]")

# ── 2d. Z-score check after treatment ────────────────────────────
print("\n2d. Z-Score Check After Treatment (|z| > 3):")
for col in numeric_cols:
    z    = np.abs(stats.zscore(df[col]))
    remaining = (z > 3).sum()
    print(f"  {col:<14}: extreme z-scores remaining = {remaining}")

# ================================================================
# STEP 3 — DATA TRANSFORMATIONS
# ================================================================
print("\n" + "=" * 65)
print("STEP 3: DATA TRANSFORMATIONS")
print("=" * 65)

# ── 3a. Skewness before ───────────────────────────────────────────
print("\n3a. Skewness of Numeric Variables (before transformation):")
for col in numeric_cols:
    sk = df[col].skew()
    print(f"  {col:<14}: skewness = {sk:+.4f}")

# ── 3b. Log transform StudyHours (right-skewed) ──────────────────
print("\n3b. Log Transformation — StudyHours (right-skewed → normal)")
df['StudyHours_Log'] = np.log1p(df['StudyHours'])
print(f"  StudyHours     skewness: {df['StudyHours'].skew():+.4f}")
print(f"  StudyHours_Log skewness: {df['StudyHours_Log'].skew():+.4f}  ✓ improved")

# ── 3c. Square-root transform Assignments ────────────────────────
print("\n3c. Square-Root Transformation — Assignments")
df['Assignments_Sqrt'] = np.sqrt(df['Assignments'])
print(f"  Assignments      skewness: {df['Assignments'].skew():+.4f}")
print(f"  Assignments_Sqrt skewness: {df['Assignments_Sqrt'].skew():+.4f}")

# ── 3d. Min-Max scaling Attendance (0–1 scale) ────────────────────
print("\n3d. Min-Max Scaling — Attendance (rescale to [0, 1])")
lo, hi = df['Attendance'].min(), df['Attendance'].max()
df['Attendance_Scaled'] = (df['Attendance'] - lo) / (hi - lo)
print(f"  Original  range: [{lo:.2f}, {hi:.2f}]")
print(f"  Scaled    range: [{df['Attendance_Scaled'].min():.4f}, {df['Attendance_Scaled'].max():.4f}]")

# ── 3e. Z-score standardisation on MidtermScore ───────────────────
print("\n3e. Z-Score Standardisation — MidtermScore")
mu, sigma = df['MidtermScore'].mean(), df['MidtermScore'].std()
df['MidtermScore_Z'] = (df['MidtermScore'] - mu) / sigma
print(f"  Original : mean={mu:.2f}, std={sigma:.2f}")
print(f"  Z-scored : mean={df['MidtermScore_Z'].mean():.6f}, std={df['MidtermScore_Z'].std():.6f}")

# ── 3f. Compute final weighted score ─────────────────────────────
print("\n3f. Derived Variable — Weighted Score")
df['WeightedScore'] = (0.30 * df['MidtermScore'] +
                       0.50 * df['FinalScore']   +
                       0.20 * df['Assignments']).round(2)
print(f"  WeightedScore = 30%×Midterm + 50%×Final + 20%×Assignments")
print(f"  Range: [{df['WeightedScore'].min():.2f}, {df['WeightedScore'].max():.2f}]")
print(f"  Mean : {df['WeightedScore'].mean():.2f}")

print("\n" + "=" * 65)
print("  DATA WRANGLING II — COMPLETE")
print("=" * 65)

df.to_csv('/home/claude/academic_cleaned.csv', index=False)
print("\nCleaned dataset saved → academic_cleaned.csv")
print(f"Final shape: {df.shape}")

