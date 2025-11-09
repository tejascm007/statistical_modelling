# Phase 1: OLS Regression Models
# Fitting Simple and Multiple Linear Regression Models

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

print("=" * 80)
print("PHASE 1: OLS REGRESSION MODELS")
print("=" * 80)

# Load data
df = pd.read_csv('../data/india_health_economic_indicators.csv')

# Target variable: Life_Expectancy
# Features: All numeric columns except Year and target
feature_cols = ['GDP_Per_Capita', 'Healthcare_Expenditure_Percent', 'Literacy_Rate',
                'Infant_Mortality_Rate', 'Unemployment_Rate', 'Hospital_Beds_Per_1000',
                'Doctors_Per_1000', 'Urbanization_Rate', 'Poverty_Rate']

X = df[feature_cols]
y = df['Life_Expectancy']

print("\n1. DATA PREPARATION")
print("-" * 80)
print(f"Features: {feature_cols}")
print(f"Target: Life_Expectancy")
print(f"Dataset size: {X.shape[0]} observations, {X.shape[1]} features")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set: {X_train.shape[0]} observations")
print(f"Test set: {X_test.shape[0]} observations")

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for better readability
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

print("\n2. SIMPLE LINEAR REGRESSION MODELS")
print("-" * 80)

# Fit simple linear regression for each feature
simple_results = {}

for feature in feature_cols:
    X_simple = sm.add_constant(X_train_scaled[[feature]])
    model = sm.OLS(y_train, X_simple).fit()
    simple_results[feature] = {
        'model': model,
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'coefficient': model.params[1],
        'p_value': model.pvalues[1],
        'aic': model.aic,
        'bic': model.bic
    }
    
    print(f"\nFeature: {feature}")
    print(f"  R²: {model.rsquared:.4f}")
    print(f"  Adj R²: {model.rsquared_adj:.4f}")
    print(f"  Coefficient: {model.params[1]:.4f}")
    print(f"  P-value: {model.pvalues[1]:.4e}")
    print(f"  AIC: {model.aic:.2f}, BIC: {model.bic:.2f}")

# Save simple regression results
simple_df = pd.DataFrame({
    'Feature': list(simple_results.keys()),
    'R_squared': [v['r_squared'] for v in simple_results.values()],
    'Adj_R_squared': [v['adj_r_squared'] for v in simple_results.values()],
    'Coefficient': [v['coefficient'] for v in simple_results.values()],
    'P_value': [v['p_value'] for v in simple_results.values()],
    'AIC': [v['aic'] for v in simple_results.values()],
    'BIC': [v['bic'] for v in simple_results.values()]
})
simple_df = simple_df.sort_values('R_squared', ascending=False)
simple_df.to_csv('../outputs/simple_regression_results.csv', index=False)
print("\n[ok] Simple regression results saved to ../outputs/simple_regression_results.csv")

# Visualize simple regression results
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: R² comparison
ax = axes[0, 0]
simple_df_sorted = simple_df.sort_values('R_squared')
ax.barh(simple_df_sorted['Feature'], simple_df_sorted['R_squared'], color='steelblue', alpha=0.7)
ax.set_xlabel('R² Score', fontsize=12, fontweight='bold')
ax.set_title('R² Scores for Simple Linear Regression Models', fontsize=13, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

# Plot 2: Coefficients
ax = axes[0, 1]
colors = ['green' if c > 0 else 'red' for c in simple_df_sorted['Coefficient']]
ax.barh(simple_df_sorted['Feature'], simple_df_sorted['Coefficient'], color=colors, alpha=0.7)
ax.set_xlabel('Standardized Coefficient', fontsize=12, fontweight='bold')
ax.set_title('Coefficients for Simple Linear Regression Models', fontsize=13, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
ax.grid(axis='x', alpha=0.3)

# Plot 3: P-values
ax = axes[1, 0]
ax.barh(simple_df_sorted['Feature'], -np.log10(simple_df_sorted['P_value']), 
        color='purple', alpha=0.7)
ax.set_xlabel('-log10(P-value)', fontsize=12, fontweight='bold')
ax.set_title('Statistical Significance (P-values)', fontsize=13, fontweight='bold')
ax.axvline(x=-np.log10(0.05), color='red', linestyle='--', linewidth=2, label='α=0.05')
ax.legend()
ax.grid(axis='x', alpha=0.3)

# Plot 4: AIC comparison
ax = axes[1, 1]
simple_df_sorted_aic = simple_df.sort_values('AIC')
ax.barh(simple_df_sorted_aic['Feature'], simple_df_sorted_aic['AIC'], color='orange', alpha=0.7)
ax.set_xlabel('AIC (lower is better)', fontsize=12, fontweight='bold')
ax.set_title('AIC Scores for Simple Linear Regression Models', fontsize=13, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/08_simple_regression_comparison.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 08_simple_regression_comparison.png")
plt.close()

print("\n3. MULTIPLE LINEAR REGRESSION MODEL")
print("-" * 80)

# Fit multiple linear regression with all features
X_train_full = sm.add_constant(X_train_scaled)
X_test_full = sm.add_constant(X_test_scaled)

mlr_model = sm.OLS(y_train, X_train_full).fit()

print("\nMultiple Linear Regression Summary:")
print(mlr_model.summary())

# Save the summary
with open('../outputs/mlr_summary.txt', 'w') as f:
    f.write(str(mlr_model.summary()))
print("\n[ok] MLR summary saved to ../outputs/mlr_summary.txt")

# Extract key metrics
mlr_metrics = {
    'R_squared': mlr_model.rsquared,
    'Adj_R_squared': mlr_model.rsquared_adj,
    'AIC': mlr_model.aic,
    'BIC': mlr_model.bic,
    'F_statistic': mlr_model.fvalue,
    'F_pvalue': mlr_model.f_pvalue,
    'MSE': mlr_model.mse_resid
}

print("\nKey Metrics:")
for metric, value in mlr_metrics.items():
    if 'pvalue' in metric.lower():
        print(f"{metric}: {value:.4e}")
    else:
        print(f"{metric}: {value:.4f}")

# Predictions
y_train_pred = mlr_model.predict(X_train_full)
y_test_pred = mlr_model.predict(X_test_full)

# Calculate metrics on test set
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print("\nTest Set Performance:")
print(f"RMSE: {test_rmse:.4f}")
print(f"MAE: {test_mae:.4f}")
print(f"R²: {test_r2:.4f}")

# Coefficient visualization
coefficients = mlr_model.params[1:]  # Exclude intercept
conf_int = mlr_model.conf_int().iloc[1:]  # Exclude intercept

plt.figure(figsize=(12, 8))
y_pos = np.arange(len(coefficients))
colors = ['green' if c > 0 else 'red' for c in coefficients]

plt.barh(y_pos, coefficients, color=colors, alpha=0.7)
plt.errorbar(coefficients, y_pos, 
             xerr=[coefficients - conf_int[0], conf_int[1] - coefficients],
             fmt='o', color='black', markersize=5, capsize=5, capthick=2)
plt.yticks(y_pos, coefficients.index)
plt.xlabel('Standardized Coefficient', fontsize=12, fontweight='bold')
plt.title('Multiple Linear Regression Coefficients with 95% CI', fontsize=14, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('../visualizations/09_mlr_coefficients.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 09_mlr_coefficients.png")
plt.close()

# Save coefficients to CSV
coef_df = pd.DataFrame({
    'Feature': coefficients.index,
    'Coefficient': coefficients.values,
    'CI_Lower': conf_int[0].values,
    'CI_Upper': conf_int[1].values,
    'P_value': mlr_model.pvalues[1:].values
})
coef_df.to_csv('../outputs/mlr_coefficients.csv', index=False)
print("[ok] MLR coefficients saved to ../outputs/mlr_coefficients.csv")

# Actual vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Training set
axes[0].scatter(y_train, y_train_pred, alpha=0.5, s=40, color='blue')
axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 
             'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Life Expectancy', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Predicted Life Expectancy', fontsize=12, fontweight='bold')
axes[0].set_title('Training Set: Actual vs Predicted', fontsize=13, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Test set
axes[1].scatter(y_test, y_test_pred, alpha=0.5, s=40, color='green')
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
axes[1].set_xlabel('Actual Life Expectancy', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Predicted Life Expectancy', fontsize=12, fontweight='bold')
axes[1].set_title(f'Test Set: Actual vs Predicted (R²={test_r2:.4f})', 
                  fontsize=13, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/10_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 10_actual_vs_predicted.png")
plt.close()

print("\n" + "=" * 80)
print("PHASE 1: OLS REGRESSION MODELS COMPLETE")
print("=" * 80)
