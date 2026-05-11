# ============================================================
# DATA WRANGLING - I
# Dataset : Titanic Passenger Survival Dataset
# Source  : https://www.kaggle.com/datasets/yasserh/titanic-dataset
#           https://github.com/datasciencedojo/datasets/blob/master/titanic.csv
# ============================================================

# -----------------------------------------------
# STEP 1: Import all required Python Libraries
# -----------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

print("=" * 60)
print("STEP 1: Libraries Imported Successfully")
print(f"  pandas  : {pd.__version__}")
print(f"  numpy   : {np.__version__}")
print(f"  sklearn : imported")
print("=" * 60)

# -----------------------------------------------
# STEP 2: Dataset Description
# -----------------------------------------------
print("""
STEP 2: Dataset Information
----------------------------------------------------------
Name   : Titanic Passenger Survival Dataset
Source : https://www.kaggle.com/datasets/yasserh/titanic-dataset
         (Also: https://github.com/datasciencedojo/datasets)

Description:
  The Titanic dataset contains records of 891 passengers aboard
  the RMS Titanic (sank April 15, 1912). It is used to predict
  passenger survival (binary classification problem).

Variables:
  PassengerId : Unique passenger identifier          [Integer]
  Survived    : 0 = No, 1 = Yes (TARGET variable)   [Binary/Category]
  Pclass      : Ticket class (1 = 1st, 2nd, 3rd)    [Ordinal/Category]
  Name        : Passenger full name                  [String]
  Sex         : Gender (male / female)               [Nominal/Category]
  Age         : Age in years                         [Float, has NaN]
  SibSp       : # siblings / spouses aboard          [Integer]
  Parch       : # parents / children aboard          [Integer]
  Ticket      : Ticket number                        [String]
  Fare        : Passenger fare paid (USD)            [Float]
  Cabin       : Cabin number                         [String, many NaN]
  Embarked    : Port: C=Cherbourg Q=Queenstown S=Southampton [Nominal]
""")

# -----------------------------------------------
# STEP 3: Load Dataset into Pandas DataFrame
# -----------------------------------------------
df = pd.read_csv('titanic.csv')

print("STEP 3: Dataset Loaded into Pandas DataFrame")
print(f"  Shape : {df.shape[0]} rows × {df.shape[1]} columns\n")
print("First 5 rows:")
print(df.head().to_string())
print("=" * 60)

# -----------------------------------------------
# STEP 4: Data Preprocessing
# -----------------------------------------------
print("\nSTEP 4: Data Preprocessing")
print("-" * 60)

# 4a. Missing Values — isnull()
print("\n4a. Missing Values — df.isnull().sum():")
missing      = df.isnull().sum()
missing_pct  = (missing / len(df) * 100).round(2)
missing_info = pd.DataFrame({'Missing Count': missing, 'Missing (%)': missing_pct})
print(missing_info[missing_info['Missing Count'] > 0])

# 4b. Descriptive Statistics — describe()
print("\n4b. Descriptive Statistics — df.describe():")
print(df.describe().to_string())

print("\n4c. Categorical Columns — df.describe(include='object'):")
print(df.describe(include='object').to_string())

# 4c. Variable types overview
print("\n4d. DataFrame Info — df.info():")
df.info()

# 4d. Dimensions
print(f"\n4e. Dimensions:")
print(f"  Rows    : {df.shape[0]}")
print(f"  Columns : {df.shape[1]}")

print("\n" + "=" * 60)

# -----------------------------------------------
# STEP 5: Data Formatting and Normalization
# -----------------------------------------------
print("\nSTEP 5: Data Formatting & Normalization")
print("-" * 60)

# 5a. Current types
print("\n5a. Current Variable Data Types:")
print(df.dtypes.to_string())

# 5b. Identify type categories
numeric_cols   = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
character_cols = df.select_dtypes(include=['object', 'str']).columns.tolist()
print(f"\n  Numeric  (int64/float64) : {numeric_cols}")
print(f"  Character (object/str)   : {character_cols}")

# 5c. Type conversions
print("\n5b. Applying Type Conversions:")
df['Survived'] = df['Survived'].astype('category')
df['Pclass']   = df['Pclass'].astype('category')
df['Age']      = pd.to_numeric(df['Age'], errors='coerce')
df['Fare']     = df['Fare'].astype('float64')
print("  Survived → category  | Pclass → category")
print("  Age      → float64   | Fare   → float64")

# 5d. Handle missing values
print("\n5c. Handling Missing Values:")
df['Age']      = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Cabin']    = df['Cabin'].fillna('Unknown')
print(f"  Age      → filled with median ({df['Age'].median()})")
print(f"  Embarked → filled with mode   ('{df['Embarked'].mode()[0]}')")
print(f"  Cabin    → filled with 'Unknown'")

# 5e. Min-Max Normalization
print("\n5d. Min-Max Normalization (Age, Fare, SibSp, Parch):")
scaler   = MinMaxScaler()
norm_cols = ['Age', 'Fare', 'SibSp', 'Parch']
df_norm   = df.copy()
df_norm[norm_cols] = scaler.fit_transform(df[norm_cols])
print(df_norm[norm_cols].describe().round(4).to_string())

print("\n" + "=" * 60)

# -----------------------------------------------
# STEP 6: Categorical Variables → Quantitative
# -----------------------------------------------
print("\nSTEP 6: Encoding Categorical Variables → Quantitative")
print("-" * 60)

# Method A: Label Encoding for Sex (binary)
le = LabelEncoder()
df['Sex_encoded'] = le.fit_transform(df['Sex'])
print(f"\nA. Label Encoding — 'Sex':")
print(f"   Mapping : {dict(zip(le.classes_, le.transform(le.classes_)))}")
print(df[['Sex', 'Sex_encoded']].drop_duplicates().to_string(index=False))

# Method B: One-Hot Encoding for Embarked (nominal, >2 categories)
embarked_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked')
df = pd.concat([df, embarked_dummies], axis=1)
print(f"\nB. One-Hot Encoding — 'Embarked':")
print(f"   New columns : {list(embarked_dummies.columns)}")
print(df[['Embarked','Embarked_C','Embarked_Q','Embarked_S']].head(8).to_string(index=False))

# Method C: Category codes for Pclass (ordinal)
df['Pclass_int'] = df['Pclass'].cat.codes + 1
print(f"\nC. Category Code — 'Pclass' (ordinal):")
print(df[['Pclass','Pclass_int']].drop_duplicates().sort_values('Pclass_int').to_string(index=False))

# Method D: Binary integer for Survived
df['Survived_int'] = df['Survived'].cat.codes
print(f"\nD. Binary Integer — 'Survived':")
print(df[['Survived','Survived_int']].drop_duplicates().to_string(index=False))

# Final quantitative-only view
quant_cols = ['PassengerId','Survived_int','Pclass_int','Sex_encoded',
              'Age','SibSp','Parch','Fare','Embarked_C','Embarked_Q','Embarked_S']
print(f"\nE. Final Quantitative DataFrame (first 10 rows):")
print(df[quant_cols].head(10).to_string(index=False))

# Save outputs
df[quant_cols].to_csv('titanic_processed.csv', index=False)
print("\n" + "=" * 60)
print("DATA WRANGLING - I : COMPLETE")
print("  Output saved → titanic_processed.csv")
print("=" * 60)
