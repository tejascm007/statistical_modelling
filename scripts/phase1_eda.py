# Phase 1: Exploratory Data Analysis (EDA)
# This script performs comprehensive EDA on the health and economic indicators dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load the dataset
print("=" * 80)
print("PHASE 1: EXPLORATORY DATA ANALYSIS")
print("=" * 80)

df = pd.read_csv('../data/india_health_economic_indicators.csv')

print("\n1. DATASET OVERVIEW")
print("-" * 80)
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nColumn Names and Data Types:")
print(df.dtypes)

print("\n2. FIRST FEW ROWS")
print("-" * 80)
print(df.head(10))

print("\n3. BASIC STATISTICS")
print("-" * 80)
print(df.describe())

print("\n4. MISSING VALUES CHECK")
print("-" * 80)
missing = df.isnull().sum()
print(missing)
print(f"\nTotal missing values: {missing.sum()}")

print("\n5. DATA INFORMATION")
print("-" * 80)
df.info()

# Unique values
print("\n6. UNIQUE VALUES")
print("-" * 80)
print(f"Number of States: {df['State'].nunique()}")
print(f"States: {sorted(df['State'].unique())}")
print(f"\nNumber of Years: {df['Year'].nunique()}")
print(f"Years: {sorted(df['Year'].unique())}")

# Save basic info to file
with open('../outputs/eda_summary.txt', 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("EXPLORATORY DATA ANALYSIS SUMMARY\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("1. DATASET OVERVIEW\n")
    f.write("-" * 80 + "\n")
    f.write(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
    f.write(f"Number of States: {df['State'].nunique()}\n")
    f.write(f"Number of Years: {df['Year'].nunique()}\n")
    f.write(f"Years covered: {min(df['Year'])} - {max(df['Year'])}\n\n")
    
    f.write("2. COLUMNS AND DATA TYPES\n")
    f.write("-" * 80 + "\n")
    f.write(df.dtypes.to_string() + "\n\n")
    
    f.write("3. BASIC STATISTICS\n")
    f.write("-" * 80 + "\n")
    f.write(df.describe().to_string() + "\n\n")
    
    f.write("4. MISSING VALUES\n")
    f.write("-" * 80 + "\n")
    f.write(f"Total missing values: {df.isnull().sum().sum()}\n")

print("\n[ok] EDA summary saved to ../outputs/eda_summary.txt")

# Create visualizations
print("\n7. CREATING VISUALIZATIONS")
print("-" * 80)

# Numeric columns only
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols.remove('Year')  # Remove Year as it's not a feature

# 1. Distribution plots
fig, axes = plt.subplots(4, 3, figsize=(20, 16))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols):
    axes[idx].hist(df[col], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[idx].set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel(col, fontsize=10)
    axes[idx].set_ylabel('Frequency', fontsize=10)
    axes[idx].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/01_distributions.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 01_distributions.png")
plt.close()

# 2. Correlation heatmap
plt.figure(figsize=(14, 12))
correlation_matrix = df[numeric_cols].corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix of Health and Economic Indicators', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('../visualizations/02_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 02_correlation_heatmap.png")
plt.close()

# 3. Box plots for outlier detection
fig, axes = plt.subplots(4, 3, figsize=(20, 16))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols):
    axes[idx].boxplot(df[col], vert=True, patch_artist=True,
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2))
    axes[idx].set_title(f'Box Plot: {col}', fontsize=12, fontweight='bold')
    axes[idx].set_ylabel(col, fontsize=10)
    axes[idx].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/03_boxplots.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 03_boxplots.png")
plt.close()

# 4. Pairplot for key variables (subset due to computational cost)
key_vars = ['Life_Expectancy', 'Healthcare_Expenditure_Percent', 'GDP_Per_Capita', 
            'Literacy_Rate', 'Infant_Mortality_Rate']
plt.figure(figsize=(16, 14))
sns.pairplot(df[key_vars], diag_kind='kde', plot_kws={'alpha': 0.6, 's': 30}, 
             diag_kws={'alpha': 0.7, 'linewidth': 2})
plt.suptitle('Pairplot of Key Health and Economic Indicators', y=1.01, fontsize=16, fontweight='bold')
plt.savefig('../visualizations/04_pairplot_key_variables.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 04_pairplot_key_variables.png")
plt.close()

# 5. Time series trends
avg_by_year = df.groupby('Year')[numeric_cols].mean()

fig, axes = plt.subplots(3, 4, figsize=(20, 14))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols):
    axes[idx].plot(avg_by_year.index, avg_by_year[col], marker='o', linewidth=2, 
                   markersize=8, color='steelblue')
    axes[idx].set_title(f'Trend: {col}', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Year', fontsize=10)
    axes[idx].set_ylabel(col, fontsize=10)
    axes[idx].grid(alpha=0.3)
    
# Hide the last subplot if there are fewer variables
if len(numeric_cols) < 12:
    for idx in range(len(numeric_cols), 12):
        axes[idx].axis('off')

plt.tight_layout()
plt.savefig('../visualizations/05_time_trends.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 05_time_trends.png")
plt.close()

# 6. Life Expectancy by State (Average across years)
avg_by_state = df.groupby('State')['Life_Expectancy'].mean().sort_values()

plt.figure(figsize=(14, 10))
plt.barh(avg_by_state.index, avg_by_state.values, color='teal', alpha=0.7)
plt.xlabel('Average Life Expectancy (years)', fontsize=12, fontweight='bold')
plt.ylabel('State', fontsize=12, fontweight='bold')
plt.title('Average Life Expectancy by State (2018-2022)', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('../visualizations/06_life_expectancy_by_state.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 06_life_expectancy_by_state.png")
plt.close()

# 7. Scatter plots: Life Expectancy vs other variables
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

scatter_vars = ['Healthcare_Expenditure_Percent', 'GDP_Per_Capita', 'Literacy_Rate', 
                'Hospital_Beds_Per_1000', 'Doctors_Per_1000', 'Poverty_Rate']

for idx, var in enumerate(scatter_vars):
    axes[idx].scatter(df[var], df['Life_Expectancy'], alpha=0.5, s=40, color='darkblue')
    axes[idx].set_xlabel(var, fontsize=10, fontweight='bold')
    axes[idx].set_ylabel('Life Expectancy', fontsize=10, fontweight='bold')
    axes[idx].set_title(f'Life Expectancy vs {var}', fontsize=11, fontweight='bold')
    axes[idx].grid(alpha=0.3)
    
    # Add trend line
    z = np.polyfit(df[var], df['Life_Expectancy'], 1)
    p = np.poly1d(z)
    axes[idx].plot(df[var], p(df[var]), "r--", alpha=0.8, linewidth=2)

plt.tight_layout()
plt.savefig('../visualizations/07_life_expectancy_relationships.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 07_life_expectancy_relationships.png")
plt.close()

print("\n" + "=" * 80)
print("PHASE 1 COMPLETE: All EDA visualizations saved!")
print("=" * 80)
