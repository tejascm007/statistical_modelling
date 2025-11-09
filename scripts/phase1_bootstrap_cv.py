# Phase 1: Bootstrap and Cross-Validation for Estimator Validation
# Obtain empirical sampling distribution and compare with theoretical OLS values

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

print("=" * 80)
print("PHASE 1: BOOTSTRAP & CROSS-VALIDATION FOR ESTIMATOR VALIDATION")
print("=" * 80)

# Load data
df = pd.read_csv('../data/india_health_economic_indicators.csv')

feature_cols = ['GDP_Per_Capita', 'Healthcare_Expenditure_Percent', 'Literacy_Rate',
                'Infant_Mortality_Rate', 'Unemployment_Rate', 'Hospital_Beds_Per_1000',
                'Doctors_Per_1000', 'Urbanization_Rate', 'Poverty_Rate']

X = df[feature_cols]
y = df['Life_Expectancy']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)

# Fit original OLS model for theoretical values
X_train_full = sm.add_constant(X_train_scaled_df)
ols_model = sm.OLS(y_train, X_train_full).fit()

print("\n1. THEORETICAL OLS VALUES")
print("-" * 80)
print("\nCoefficients (excluding intercept):")
theoretical_coefs = ols_model.params[1:]
theoretical_se = ols_model.bse[1:]

for feature, coef, se in zip(feature_cols, theoretical_coefs, theoretical_se):
    print(f"  {feature:35s}: {coef:8.4f} (SE: {se:.4f})")

print("\n2. BOOTSTRAP VALIDATION")
print("-" * 80)

# Bootstrap parameters
n_bootstrap = 1000
bootstrap_coefs = {feature: [] for feature in feature_cols}
bootstrap_intercepts = []

print(f"\nRunning {n_bootstrap} bootstrap iterations...")

# Perform bootstrap
np.random.seed(42)
n_samples = len(X_train)

for i in range(n_bootstrap):
    if (i + 1) % 200 == 0:
        print(f"  Completed {i + 1}/{n_bootstrap} iterations...")
    
    # Sample with replacement
    indices = np.random.choice(n_samples, size=n_samples, replace=True)
    X_boot = X_train_scaled_df.iloc[indices]
    y_boot = y_train.iloc[indices]
    
    # Fit model
    X_boot_full = sm.add_constant(X_boot)
    boot_model = sm.OLS(y_boot, X_boot_full).fit()
    
    # Store coefficients
    bootstrap_intercepts.append(boot_model.params[0])
    for j, feature in enumerate(feature_cols):
        bootstrap_coefs[feature].append(boot_model.params[j + 1])

print(f"[ok] Bootstrap complete!")

# Calculate bootstrap statistics
bootstrap_stats = pd.DataFrame({
    'Feature': feature_cols,
    'Theoretical_Mean': theoretical_coefs.values,
    'Theoretical_SE': theoretical_se.values,
    'Bootstrap_Mean': [np.mean(bootstrap_coefs[f]) for f in feature_cols],
    'Bootstrap_SE': [np.std(bootstrap_coefs[f]) for f in feature_cols],
    'Bootstrap_Median': [np.median(bootstrap_coefs[f]) for f in feature_cols],
    'Bootstrap_CI_Lower': [np.percentile(bootstrap_coefs[f], 2.5) for f in feature_cols],
    'Bootstrap_CI_Upper': [np.percentile(bootstrap_coefs[f], 97.5) for f in feature_cols]
})

print("\n3. BOOTSTRAP STATISTICS")
print("-" * 80)
print(bootstrap_stats.to_string(index=False))

# Save bootstrap statistics
bootstrap_stats.to_csv('../outputs/bootstrap_statistics.csv', index=False)
print("\n[ok] Bootstrap statistics saved to ../outputs/bootstrap_statistics.csv")

# Compare means and variances
print("\n4. COMPARISON: THEORETICAL vs BOOTSTRAP")
print("-" * 80)
print("\nMean Comparison:")
print(f"  {'Feature':35s} {'Theoretical':>12s} {'Bootstrap':>12s} {'Difference':>12s}")
print("  " + "-" * 75)
for _, row in bootstrap_stats.iterrows():
    diff = row['Bootstrap_Mean'] - row['Theoretical_Mean']
    print(f"  {row['Feature']:35s} {row['Theoretical_Mean']:12.4f} {row['Bootstrap_Mean']:12.4f} {diff:12.4f}")

print("\nStandard Error Comparison:")
print(f"  {'Feature':35s} {'Theoretical':>12s} {'Bootstrap':>12s} {'Ratio':>12s}")
print("  " + "-" * 75)
for _, row in bootstrap_stats.iterrows():
    ratio = row['Bootstrap_SE'] / row['Theoretical_SE'] if row['Theoretical_SE'] != 0 else np.nan
    print(f"  {row['Feature']:35s} {row['Theoretical_SE']:12.4f} {row['Bootstrap_SE']:12.4f} {ratio:12.4f}")

print("\n5. K-FOLD CROSS-VALIDATION")
print("-" * 80)

# Perform k-fold cross-validation
k_folds = [5, 10]
cv_results = {}

for k in k_folds:
    print(f"\n{k}-Fold Cross-Validation:")
    kfold = KFold(n_splits=k, shuffle=True, random_state=42)
    
    # Use sklearn LinearRegression for CV
    lr_model = LinearRegression()
    
    # Calculate scores
    cv_scores = cross_val_score(lr_model, X_train_scaled, y_train, 
                                cv=kfold, scoring='r2')
    cv_mse = -cross_val_score(lr_model, X_train_scaled, y_train, 
                              cv=kfold, scoring='neg_mean_squared_error')
    cv_mae = -cross_val_score(lr_model, X_train_scaled, y_train, 
                              cv=kfold, scoring='neg_mean_absolute_error')
    
    cv_results[k] = {
        'R2_scores': cv_scores,
        'R2_mean': cv_scores.mean(),
        'R2_std': cv_scores.std(),
        'MSE_scores': cv_mse,
        'RMSE_mean': np.sqrt(cv_mse.mean()),
        'MAE_scores': cv_mae,
        'MAE_mean': cv_mae.mean()
    }
    
    print(f"  R² Scores: {cv_scores}")
    print(f"  R² Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    print(f"  RMSE: {np.sqrt(cv_mse.mean()):.4f}")
    print(f"  MAE: {cv_mae.mean():.4f}")

# Save CV results
cv_summary = pd.DataFrame({
    'K_Folds': k_folds,
    'R2_Mean': [cv_results[k]['R2_mean'] for k in k_folds],
    'R2_Std': [cv_results[k]['R2_std'] for k in k_folds],
    'RMSE_Mean': [cv_results[k]['RMSE_mean'] for k in k_folds],
    'MAE_Mean': [cv_results[k]['MAE_mean'] for k in k_folds]
})
cv_summary.to_csv('../outputs/cross_validation_summary.csv', index=False)
print("\n[ok] Cross-validation summary saved to ../outputs/cross_validation_summary.csv")

print("\n6. CREATING VISUALIZATIONS")
print("-" * 80)

# Create comprehensive bootstrap visualization
fig = plt.figure(figsize=(20, 16))

# Plot bootstrap distributions for each coefficient
for idx, feature in enumerate(feature_cols):
    ax = plt.subplot(3, 3, idx + 1)
    
    # Histogram
    ax.hist(bootstrap_coefs[feature], bins=50, alpha=0.7, color='skyblue', 
            edgecolor='black', density=True, label='Bootstrap')
    
    # Theoretical normal overlay
    mu = bootstrap_stats[bootstrap_stats['Feature'] == feature]['Theoretical_Mean'].values[0]
    sigma = bootstrap_stats[bootstrap_stats['Feature'] == feature]['Theoretical_SE'].values[0]
    x = np.linspace(min(bootstrap_coefs[feature]), max(bootstrap_coefs[feature]), 100)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Theoretical Normal')
    
    # Add vertical lines for means
    boot_mean = bootstrap_stats[bootstrap_stats['Feature'] == feature]['Bootstrap_Mean'].values[0]
    ax.axvline(mu, color='red', linestyle='--', linewidth=2, label=f'Theoretical: {mu:.4f}')
    ax.axvline(boot_mean, color='blue', linestyle='--', linewidth=2, label=f'Bootstrap: {boot_mean:.4f}')
    
    # Confidence intervals
    ci_lower = bootstrap_stats[bootstrap_stats['Feature'] == feature]['Bootstrap_CI_Lower'].values[0]
    ci_upper = bootstrap_stats[bootstrap_stats['Feature'] == feature]['Bootstrap_CI_Upper'].values[0]
    ax.axvline(ci_lower, color='green', linestyle=':', linewidth=1.5, alpha=0.7)
    ax.axvline(ci_upper, color='green', linestyle=':', linewidth=1.5, alpha=0.7)
    
    ax.set_xlabel('Coefficient Value', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.set_title(f'{feature}', fontsize=10, fontweight='bold')
    ax.legend(fontsize=7, loc='best')
    ax.grid(alpha=0.3)

plt.suptitle('Bootstrap Distribution of Coefficients vs Theoretical Normal', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('../visualizations/14_bootstrap_distributions.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 14_bootstrap_distributions.png")
plt.close()

# Comparison plot: Theoretical vs Bootstrap
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Mean comparison
ax = axes[0, 0]
x_pos = np.arange(len(feature_cols))
width = 0.35
ax.bar(x_pos - width/2, bootstrap_stats['Theoretical_Mean'], width, 
       label='Theoretical', alpha=0.7, color='red')
ax.bar(x_pos + width/2, bootstrap_stats['Bootstrap_Mean'], width, 
       label='Bootstrap', alpha=0.7, color='blue')
ax.set_xlabel('Features', fontsize=11, fontweight='bold')
ax.set_ylabel('Mean Coefficient', fontsize=11, fontweight='bold')
ax.set_title('Mean Coefficients: Theoretical vs Bootstrap', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(feature_cols, rotation=45, ha='right')
ax.legend()
ax.grid(alpha=0.3)

# Plot 2: Standard Error comparison
ax = axes[0, 1]
ax.bar(x_pos - width/2, bootstrap_stats['Theoretical_SE'], width, 
       label='Theoretical', alpha=0.7, color='red')
ax.bar(x_pos + width/2, bootstrap_stats['Bootstrap_SE'], width, 
       label='Bootstrap', alpha=0.7, color='blue')
ax.set_xlabel('Features', fontsize=11, fontweight='bold')
ax.set_ylabel('Standard Error', fontsize=11, fontweight='bold')
ax.set_title('Standard Errors: Theoretical vs Bootstrap', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(feature_cols, rotation=45, ha='right')
ax.legend()
ax.grid(alpha=0.3)

# Plot 3: Bootstrap Confidence Intervals
ax = axes[1, 0]
y_pos = np.arange(len(feature_cols))
ax.barh(y_pos, bootstrap_stats['Bootstrap_Mean'], xerr=[
    bootstrap_stats['Bootstrap_Mean'] - bootstrap_stats['Bootstrap_CI_Lower'],
    bootstrap_stats['Bootstrap_CI_Upper'] - bootstrap_stats['Bootstrap_Mean']
], capsize=5, alpha=0.7, color='steelblue')
ax.set_yticks(y_pos)
ax.set_yticklabels(feature_cols)
ax.set_xlabel('Coefficient Value', fontsize=11, fontweight='bold')
ax.set_title('Bootstrap Coefficients with 95% CI', fontsize=12, fontweight='bold')
ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
ax.grid(axis='x', alpha=0.3)

# Plot 4: Cross-Validation Scores
ax = axes[1, 1]
for k in k_folds:
    ax.plot(range(1, k+1), cv_results[k]['R2_scores'], 
            marker='o', linewidth=2, markersize=8, label=f'{k}-Fold CV')
ax.axhline(y=ols_model.rsquared, color='red', linestyle='--', 
           linewidth=2, label='Full Model R²')
ax.set_xlabel('Fold Number', fontsize=11, fontweight='bold')
ax.set_ylabel('R² Score', fontsize=11, fontweight='bold')
ax.set_title('Cross-Validation R² Scores by Fold', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/15_bootstrap_cv_comparison.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 15_bootstrap_cv_comparison.png")
plt.close()

# QQ plots for bootstrap distributions
fig = plt.figure(figsize=(20, 16))

for idx, feature in enumerate(feature_cols):
    ax = plt.subplot(3, 3, idx + 1)
    stats.probplot(bootstrap_coefs[feature], dist="norm", plot=ax)
    ax.set_title(f'Q-Q Plot: {feature}', fontsize=10, fontweight='bold')
    ax.grid(alpha=0.3)

plt.suptitle('Q-Q Plots of Bootstrap Distributions', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('../visualizations/16_bootstrap_qq_plots.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 16_bootstrap_qq_plots.png")
plt.close()

print("\n" + "=" * 80)
print("PHASE 1: BOOTSTRAP & CROSS-VALIDATION COMPLETE")
print("=" * 80)
