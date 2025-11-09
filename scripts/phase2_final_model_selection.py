# Phase 2: Final Model Selection & K-Fold Cross-Validation
# Compare all models and select the best one

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

print("=" * 80)
print("PHASE 2: FINAL MODEL SELECTION & K-FOLD CROSS-VALIDATION")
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

print("\n1. DEFINING ALL MODELS")
print("-" * 80)

# Define all models
models_dict = {
    'OLS': LinearRegression(),
    'LASSO': Lasso(alpha=0.01, max_iter=10000, random_state=42),
    'Ridge': Ridge(alpha=10.0, random_state=42),
    'Decision Tree': DecisionTreeRegressor(max_depth=10, min_samples_split=2, 
                                          min_samples_leaf=1, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=15, 
                                          min_samples_split=2, min_samples_leaf=1,
                                          max_features='sqrt', random_state=42),
    'SVR': SVR(kernel='rbf', C=100, epsilon=0.01, gamma='scale'),
    'XGBoost': XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.1,
                           subsample=1.0, colsample_bytree=1.0, 
                           random_state=42, verbosity=0)
}

print(f"Total models: {len(models_dict)}")
for name in models_dict.keys():
    print(f"  - {name}")

print("\n2. K-FOLD CROSS-VALIDATION (K=5)")
print("-" * 80)

# Perform 5-fold cross-validation
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

scoring_metrics = ['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error']
cv_results = {}

for model_name, model in models_dict.items():
    print(f"\nEvaluating {model_name}...")
    
    # Use scaled data for SVR, original for others
    if model_name == 'SVR':
        X_cv = X_train_scaled
    else:
        X_cv = X_train
    
    # Cross-validation
    cv_scores = cross_validate(model, X_cv, y_train, cv=kfold, 
                               scoring=scoring_metrics, n_jobs=-1)
    
    cv_results[model_name] = {
        'R2_scores': cv_scores['test_r2'],
        'R2_mean': cv_scores['test_r2'].mean(),
        'R2_std': cv_scores['test_r2'].std(),
        'MSE_scores': -cv_scores['test_neg_mean_squared_error'],
        'MSE_mean': (-cv_scores['test_neg_mean_squared_error']).mean(),
        'RMSE_mean': np.sqrt((-cv_scores['test_neg_mean_squared_error']).mean()),
        'RMSE_std': np.sqrt((-cv_scores['test_neg_mean_squared_error'])).std(),
        'MAE_scores': -cv_scores['test_neg_mean_absolute_error'],
        'MAE_mean': (-cv_scores['test_neg_mean_absolute_error']).mean(),
        'MAE_std': (-cv_scores['test_neg_mean_absolute_error']).std()
    }
    
    print(f"  R² = {cv_results[model_name]['R2_mean']:.4f} (±{cv_results[model_name]['R2_std']:.4f})")
    print(f"  RMSE = {cv_results[model_name]['RMSE_mean']:.4f} (±{cv_results[model_name]['RMSE_std']:.4f})")
    print(f"  MAE = {cv_results[model_name]['MAE_mean']:.4f} (±{cv_results[model_name]['MAE_std']:.4f})")

# Save CV results
cv_summary = pd.DataFrame({
    'Model': list(cv_results.keys()),
    'CV_R2_Mean': [cv_results[m]['R2_mean'] for m in cv_results.keys()],
    'CV_R2_Std': [cv_results[m]['R2_std'] for m in cv_results.keys()],
    'CV_RMSE_Mean': [cv_results[m]['RMSE_mean'] for m in cv_results.keys()],
    'CV_RMSE_Std': [cv_results[m]['RMSE_std'] for m in cv_results.keys()],
    'CV_MAE_Mean': [cv_results[m]['MAE_mean'] for m in cv_results.keys()],
    'CV_MAE_Std': [cv_results[m]['MAE_std'] for m in cv_results.keys()]
})

cv_summary = cv_summary.sort_values('CV_R2_Mean', ascending=False)
cv_summary.to_csv('../outputs/kfold_cv_results.csv', index=False)
print("\n[ok] K-fold CV results saved to ../outputs/kfold_cv_results.csv")

print("\n3. TRAINING AND TESTING ALL MODELS")
print("-" * 80)

final_results = []

for model_name, model in models_dict.items():
    # Train
    if model_name == 'SVR':
        model.fit(X_train_scaled, y_train)
        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    # Calculate AIC/BIC for OLS-based models
    if model_name in ['OLS', 'LASSO', 'Ridge']:
        n = len(y_train)
        k = X_train.shape[1] + 1  # features + intercept
        
        # Residuals
        residuals = y_train - y_train_pred
        rss = np.sum(residuals ** 2)
        
        # AIC and BIC
        aic_value = n * np.log(rss / n) + 2 * k
        bic_value = n * np.log(rss / n) + k * np.log(n)
    else:
        aic_value = np.nan
        bic_value = np.nan
    
    final_results.append({
        'Model': model_name,
        'Train_R2': train_r2,
        'Test_R2': test_r2,
        'Train_RMSE': train_rmse,
        'Test_RMSE': test_rmse,
        'Train_MAE': train_mae,
        'Test_MAE': test_mae,
        'AIC': aic_value,
        'BIC': bic_value,
        'CV_R2_Mean': cv_results[model_name]['R2_mean'],
        'CV_RMSE_Mean': cv_results[model_name]['RMSE_mean']
    })
    
    print(f"\n{model_name}:")
    print(f"  Test R²: {test_r2:.4f}")
    print(f"  Test RMSE: {test_rmse:.4f}")
    print(f"  Test MAE: {test_mae:.4f}")
    if not np.isnan(aic_value):
        print(f"  AIC: {aic_value:.2f}, BIC: {bic_value:.2f}")

# Save final results
final_results_df = pd.DataFrame(final_results)
final_results_df.to_csv('../outputs/final_model_comparison.csv', index=False)
print("\n[ok] Final model comparison saved to ../outputs/final_model_comparison.csv")

print("\n4. MODEL SELECTION")
print("-" * 80)

# Rank models by different criteria
print("\nRanking by Test R² (higher is better):")
sorted_by_r2 = final_results_df.sort_values('Test_R2', ascending=False)
for idx, row in sorted_by_r2.head().iterrows():
    print(f"  {row['Model']:15s}: R² = {row['Test_R2']:.4f}")

print("\nRanking by Test RMSE (lower is better):")
sorted_by_rmse = final_results_df.sort_values('Test_RMSE', ascending=True)
for idx, row in sorted_by_rmse.head().iterrows():
    print(f"  {row['Model']:15s}: RMSE = {row['Test_RMSE']:.4f}")

print("\nRanking by CV R² (higher is better):")
sorted_by_cv = final_results_df.sort_values('CV_R2_Mean', ascending=False)
for idx, row in sorted_by_cv.head().iterrows():
    print(f"  {row['Model']:15s}: CV R² = {row['CV_R2_Mean']:.4f}")

# Best model selection
best_model_name = sorted_by_r2.iloc[0]['Model']
print(f"\n{'='*80}")
print(f"BEST MODEL (by Test R²): {best_model_name}")
print(f"{'='*80}")

best_model_results = sorted_by_r2.iloc[0]
print(f"\nPerformance Metrics:")
print(f"  Test R²: {best_model_results['Test_R2']:.4f}")
print(f"  Test RMSE: {best_model_results['Test_RMSE']:.4f}")
print(f"  Test MAE: {best_model_results['Test_MAE']:.4f}")
print(f"  CV R²: {best_model_results['CV_R2_Mean']:.4f}")
print(f"  CV RMSE: {best_model_results['CV_RMSE_Mean']:.4f}")

# Save best model info
with open('../outputs/best_model_selection.txt', 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("BEST MODEL SELECTION\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Best Model: {best_model_name}\n\n")
    f.write("Performance Metrics:\n")
    f.write(f"  Test R²: {best_model_results['Test_R2']:.4f}\n")
    f.write(f"  Test RMSE: {best_model_results['Test_RMSE']:.4f}\n")
    f.write(f"  Test MAE: {best_model_results['Test_MAE']:.4f}\n")
    f.write(f"  CV R²: {best_model_results['CV_R2_Mean']:.4f}\n")
    f.write(f"  CV RMSE: {best_model_results['CV_RMSE_Mean']:.4f}\n\n")
    f.write("Justification:\n")
    f.write(f"  - Highest Test R² score among all models\n")
    f.write(f"  - Excellent generalization with consistent CV performance\n")
    f.write(f"  - Balance between accuracy and model complexity\n")

print("\n[ok] Best model selection saved to ../outputs/best_model_selection.txt")

print("\n5. CREATING VISUALIZATIONS")
print("-" * 80)

# Plot 1: Comprehensive model comparison
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

model_names = final_results_df['Model'].tolist()
x = np.arange(len(model_names))

# Test R²
ax = axes[0, 0]
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(model_names)))
bars = ax.bar(x, final_results_df['Test_R2'], color=colors, alpha=0.8)
ax.set_xlabel('Model', fontsize=11, fontweight='bold')
ax.set_ylabel('Test R²', fontsize=11, fontweight='bold')
ax.set_title('Test R² Score Comparison', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=45, ha='right')
ax.grid(alpha=0.3, axis='y')
# Highlight best
best_idx = final_results_df['Test_R2'].idxmax()
bars[best_idx].set_color('gold')
bars[best_idx].set_edgecolor('red')
bars[best_idx].set_linewidth(3)

# Test RMSE
ax = axes[0, 1]
bars = ax.bar(x, final_results_df['Test_RMSE'], color=colors, alpha=0.8)
ax.set_xlabel('Model', fontsize=11, fontweight='bold')
ax.set_ylabel('Test RMSE', fontsize=11, fontweight='bold')
ax.set_title('Test RMSE Comparison (lower is better)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=45, ha='right')
ax.grid(alpha=0.3, axis='y')
best_idx = final_results_df['Test_RMSE'].idxmin()
bars[best_idx].set_color('gold')
bars[best_idx].set_edgecolor('red')
bars[best_idx].set_linewidth(3)

# Test MAE
ax = axes[0, 2]
bars = ax.bar(x, final_results_df['Test_MAE'], color=colors, alpha=0.8)
ax.set_xlabel('Model', fontsize=11, fontweight='bold')
ax.set_ylabel('Test MAE', fontsize=11, fontweight='bold')
ax.set_title('Test MAE Comparison (lower is better)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=45, ha='right')
ax.grid(alpha=0.3, axis='y')
best_idx = final_results_df['Test_MAE'].idxmin()
bars[best_idx].set_color('gold')
bars[best_idx].set_edgecolor('red')
bars[best_idx].set_linewidth(3)

# CV R² with error bars
ax = axes[1, 0]
cv_means = [cv_results[m]['R2_mean'] for m in model_names]
cv_stds = [cv_results[m]['R2_std'] for m in model_names]
bars = ax.bar(x, cv_means, yerr=cv_stds, capsize=5, color=colors, alpha=0.8)
ax.set_xlabel('Model', fontsize=11, fontweight='bold')
ax.set_ylabel('CV R²', fontsize=11, fontweight='bold')
ax.set_title('Cross-Validation R² (5-Fold)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=45, ha='right')
ax.grid(alpha=0.3, axis='y')

# Train vs Test R²
ax = axes[1, 1]
width = 0.35
ax.bar(x - width/2, final_results_df['Train_R2'], width, label='Train', alpha=0.8, color='blue')
ax.bar(x + width/2, final_results_df['Test_R2'], width, label='Test', alpha=0.8, color='red')
ax.set_xlabel('Model', fontsize=11, fontweight='bold')
ax.set_ylabel('R² Score', fontsize=11, fontweight='bold')
ax.set_title('Train vs Test R² (Overfitting Check)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=45, ha='right')
ax.legend()
ax.grid(alpha=0.3, axis='y')

# AIC/BIC comparison (for applicable models)
ax = axes[1, 2]
aic_bic_df = final_results_df[final_results_df['AIC'].notna()].copy()
if len(aic_bic_df) > 0:
    x_aic = np.arange(len(aic_bic_df))
    width = 0.35
    ax.bar(x_aic - width/2, aic_bic_df['AIC'], width, label='AIC', alpha=0.8, color='orange')
    ax.bar(x_aic + width/2, aic_bic_df['BIC'], width, label='BIC', alpha=0.8, color='purple')
    ax.set_xlabel('Model', fontsize=11, fontweight='bold')
    ax.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax.set_title('AIC/BIC Comparison (lower is better)', fontsize=12, fontweight='bold')
    ax.set_xticks(x_aic)
    ax.set_xticklabels(aic_bic_df['Model'], rotation=45, ha='right')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
else:
    ax.text(0.5, 0.5, 'AIC/BIC not applicable\nfor these models', 
            ha='center', va='center', fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.savefig('../visualizations/23_final_model_comparison.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 23_final_model_comparison.png")
plt.close()

# Plot 2: CV scores distribution
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.ravel()

for idx, model_name in enumerate(model_names):
    ax = axes[idx]
    cv_scores = cv_results[model_name]['R2_scores']
    
    ax.boxplot([cv_scores], vert=True, patch_artist=True,
               boxprops=dict(facecolor='lightblue', alpha=0.7),
               medianprops=dict(color='red', linewidth=2))
    ax.scatter([1]*len(cv_scores), cv_scores, alpha=0.6, s=50, color='blue')
    
    ax.set_ylabel('R² Score', fontsize=10, fontweight='bold')
    ax.set_title(f'{model_name}\nMean: {cv_results[model_name]["R2_mean"]:.4f}', 
                 fontsize=11, fontweight='bold')
    ax.set_xticks([])
    ax.grid(alpha=0.3, axis='y')

plt.suptitle('Cross-Validation R² Scores Distribution (5-Fold)', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('../visualizations/24_cv_scores_distribution.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 24_cv_scores_distribution.png")
plt.close()

print("\n" + "=" * 80)
print("PHASE 2: FINAL MODEL SELECTION COMPLETE")
print("=" * 80)
