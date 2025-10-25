"""
Debug script to check feature data
"""

import pandas as pd
from pathlib import Path

print("="*60)
print("Checking Feature Data")
print("="*60)

# Load the features file
filepath = Path("data/features/t20s_features.csv")

if not filepath.exists():
    print(f"❌ File not found: {filepath}")
    exit()

print(f"\n✓ File found: {filepath}")

# Load data
df = pd.read_csv(filepath)

print(f"\n📊 Dataset Info:")
print(f"  Total rows: {len(df):,}")
print(f"  Total columns: {len(df.columns)}")
print(f"  Unique matches: {df['match_id'].nunique()}")

print(f"\n📋 Column Names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

print(f"\n🎯 Target Variable Check:")
if 'batting_team_won' in df.columns:
    print(f"  ✓ 'batting_team_won' exists")
    print(f"  Total values: {df['batting_team_won'].count():,}")
    print(f"  Missing values: {df['batting_team_won'].isna().sum():,}")
    print(f"  Unique values: {df['batting_team_won'].unique()}")
    print(f"  Value counts:")
    print(df['batting_team_won'].value_counts())
else:
    print(f"  ❌ 'batting_team_won' NOT found!")

print(f"\n🔍 First Few Rows:")
print(df.head())

print(f"\n🔍 Data Types:")
print(df.dtypes)

print(f"\n🔍 Missing Values Summary:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print("Columns with missing values:")
    for col, count in missing[missing > 0].items():
        print(f"  {col}: {count:,} ({count/len(df)*100:.1f}%)")
else:
    print("  ✓ No missing values!")

print("\n" + "="*60)
print("Diagnostic Complete")
print("="*60)

