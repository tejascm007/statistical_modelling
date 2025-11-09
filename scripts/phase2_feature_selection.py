# Phase 2: Feature Selection
# Stepwise Selection (AIC/BIC), LASSO, and Ridge Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge, LassoCV, RidgeCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import statsmodels.api as sm
from statsmodels.tools.eval_measures import aic, bic
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

print("=" * 80)
print("PHASE 2: FEATURE SELECTION")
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
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

print("\n1. FORWARD STEPWISE SELECTION (AIC)")
print("-" * 80)

def forward_selection_aic(X, y):
    """Forward stepwise selection using AIC"""
    initial_features = []
    remaining_features = list(X.columns)
    best_aic = np.inf
    selection_history = []
    
    while remaining_features:
        aic_scores = []
        
        for feature in remaining_features:
            current_features = initial_features + [feature]
            X_subset = sm.add_constant(X[current_features])
            model = sm.OLS(y, X_subset).fit()
            aic_scores.append((feature, model.aic))
        
        # Find feature with lowest AIC
        aic_scores.sort(key=lambda x: x[1])
        best_feature, best_feature_aic = aic_scores[0]
        
        # Check if adding this feature improves AIC
        if best_feature_aic < best_aic:
            initial_features.append(best_feature)
            remaining_features.remove(best_feature)
            best_aic = best_feature_aic
            
            # Fit model with current features
            X_subset = sm.add_constant(X[initial_features])
            model = sm.OLS(y, X_subset).fit()
            
            selection_history.append({
                'step': len(initial_features),
                'feature_added': best_feature,
                'features': initial_features.copy(),
                'aic': model.aic,
                'bic': model.bic,
                'r_squared': model.rsquared,
                'adj_r_squared': model.rsquared_adj
            })
            
            print(f"Step {len(initial_features)}: Added '{best_feature}'")
            print(f"  AIC: {model.aic:.2f}, BIC: {model.bic:.2f}, Adj R²: {model.rsquared_adj:.4f}")
        else:
            break
    
    return initial_features, selection_history

forward_features_aic, forward_history_aic = forward_selection_aic(X_train_scaled_df, y_train)
print(f"\nSelected features (AIC): {forward_features_aic}")

print("\n2. FORWARD STEPWISE SELECTION (BIC)")
print("-" * 80)

def forward_selection_bic(X, y):
    """Forward stepwise selection using BIC"""
    initial_features = []
    remaining_features = list(X.columns)
    best_bic = np.inf
    selection_history = []
    
    while remaining_features:
        bic_scores = []
        
        for feature in remaining_features:
            current_features = initial_features + [feature]
            X_subset = sm.add_constant(X[current_features])
            model = sm.OLS(y, X_subset).fit()
            bic_scores.append((feature, model.bic))
        
        # Find feature with lowest BIC
        bic_scores.sort(key=lambda x: x[1])
        best_feature, best_feature_bic = bic_scores[0]
        
        # Check if adding this feature improves BIC
        if best_feature_bic < best_bic:
            initial_features.append(best_feature)
            remaining_features.remove(best_feature)
            best_bic = best_feature_bic
            
            # Fit model with current features
            X_subset = sm.add_constant(X[initial_features])
            model = sm.OLS(y, X_subset).fit()
            
            selection_history.append({
                'step': len(initial_features),
                'feature_added': best_feature,
                'features': initial_features.copy(),
                'aic': model.aic,
                'bic': model.bic,
                'r_squared': model.rsquared,
                'adj_r_squared': model.rsquared_adj
            })
            
            print(f"Step {len(initial_features)}: Added '{best_feature}'")
            print(f"  AIC: {model.aic:.2f}, BIC: {model.bic:.2f}, Adj R²: {model.rsquared_adj:.4f}")
        else:
            break
    
    return initial_features, selection_history

forward_features_bic, forward_history_bic = forward_selection_bic(X_train_scaled_df, y_train)
print(f"\nSelected features (BIC): {forward_features_bic}")

# Save stepwise selection results
stepwise_results = {
    'AIC_Selected_Features': ', '.join(forward_features_aic),
    'AIC_Number_Features': len(forward_features_aic),
    'BIC_Selected_Features': ', '.join(forward_features_bic),
    'BIC_Number_Features': len(forward_features_bic)
}

pd.DataFrame([stepwise_results]).to_csv('../outputs/stepwise_selection_summary.csv', index=False)
print("\n[ok] Stepwise selection summary saved")

print("\n3. LASSO REGRESSION")
print("-" * 80)

# LASSO with cross-validation to find optimal alpha
lasso_cv = LassoCV(alphas=np.logspace(-4, 1, 100), cv=5, random_state=42, max_iter=10000)
lasso_cv.fit(X_train_scaled, y_train)

print(f"Optimal alpha: {lasso_cv.alpha_:.6f}")

# Fit LASSO with optimal alpha
lasso_model = Lasso(alpha=lasso_cv.alpha_, max_iter=10000, random_state=42)
lasso_model.fit(X_train_scaled, y_train)

# Get non-zero coefficients
lasso_coefs = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': lasso_model.coef_
})
lasso_coefs['Abs_Coefficient'] = np.abs(lasso_coefs['Coefficient'])
lasso_coefs = lasso_coefs.sort_values('Abs_Coefficient', ascending=False)

print("\nLASSO Coefficients:")
print(lasso_coefs.to_string(index=False))

# Features selected by LASSO (non-zero coefficients)
lasso_selected = lasso_coefs[lasso_coefs['Coefficient'] != 0]['Feature'].tolist()
print(f"\nFeatures selected by LASSO: {lasso_selected}")
print(f"Number of features: {len(lasso_selected)}")

# Predictions
y_train_pred_lasso = lasso_model.predict(X_train_scaled)
y_test_pred_lasso = lasso_model.predict(X_test_scaled)

lasso_metrics = {
    'Train_R2': r2_score(y_train, y_train_pred_lasso),
    'Test_R2': r2_score(y_test, y_test_pred_lasso),
    'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred_lasso)),
    'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred_lasso)),
    'Train_MAE': mean_absolute_error(y_train, y_train_pred_lasso),
    'Test_MAE': mean_absolute_error(y_test, y_test_pred_lasso)
}

print("\nLASSO Performance:")
for metric, value in lasso_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\n4. RIDGE REGRESSION")
print("-" * 80)

# Ridge with cross-validation to find optimal alpha
ridge_cv = RidgeCV(alphas=np.logspace(-4, 4, 100), cv=5)
ridge_cv.fit(X_train_scaled, y_train)

print(f"Optimal alpha: {ridge_cv.alpha_:.6f}")

# Fit Ridge with optimal alpha
ridge_model = Ridge(alpha=ridge_cv.alpha_, random_state=42)
ridge_model.fit(X_train_scaled, y_train)

# Get coefficients
ridge_coefs = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': ridge_model.coef_
})
ridge_coefs['Abs_Coefficient'] = np.abs(ridge_coefs['Coefficient'])
ridge_coefs = ridge_coefs.sort_values('Abs_Coefficient', ascending=False)

print("\nRidge Coefficients:")
print(ridge_coefs.to_string(index=False))

# Predictions
y_train_pred_ridge = ridge_model.predict(X_train_scaled)
y_test_pred_ridge = ridge_model.predict(X_test_scaled)

ridge_metrics = {
    'Train_R2': r2_score(y_train, y_train_pred_ridge),
    'Test_R2': r2_score(y_test, y_test_pred_ridge),
    'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred_ridge)),
    'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred_ridge)),
    'Train_MAE': mean_absolute_error(y_train, y_train_pred_ridge),
    'Test_MAE': mean_absolute_error(y_test, y_test_pred_ridge)
}

print("\nRidge Performance:")
for metric, value in ridge_metrics.items():
    print(f"  {metric}: {value:.4f}")

# Save regularization results
lasso_coefs.to_csv('../outputs/lasso_coefficients.csv', index=False)
ridge_coefs.to_csv('../outputs/ridge_coefficients.csv', index=False)
print("\n[ok] Regularization coefficients saved")

print("\n5. CREATING VISUALIZATIONS")
print("-" * 80)

# Plot 1: Stepwise selection progression
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# AIC progression
ax = axes[0, 0]
steps_aic = [h['step'] for h in forward_history_aic]
aic_values = [h['aic'] for h in forward_history_aic]
ax.plot(steps_aic, aic_values, marker='o', linewidth=2, markersize=8, color='blue')
ax.set_xlabel('Number of Features', fontsize=11, fontweight='bold')
ax.set_ylabel('AIC', fontsize=11, fontweight='bold')
ax.set_title('Forward Selection: AIC Progression', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

# BIC progression
ax = axes[0, 1]
steps_bic = [h['step'] for h in forward_history_bic]
bic_values = [h['bic'] for h in forward_history_bic]
ax.plot(steps_bic, bic_values, marker='s', linewidth=2, markersize=8, color='red')
ax.set_xlabel('Number of Features', fontsize=11, fontweight='bold')
ax.set_ylabel('BIC', fontsize=11, fontweight='bold')
ax.set_title('Forward Selection: BIC Progression', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

# Adj R² progression for AIC
ax = axes[1, 0]
adj_r2_aic = [h['adj_r_squared'] for h in forward_history_aic]
ax.plot(steps_aic, adj_r2_aic, marker='o', linewidth=2, markersize=8, color='green')
ax.set_xlabel('Number of Features', fontsize=11, fontweight='bold')
ax.set_ylabel('Adjusted R²', fontsize=11, fontweight='bold')
ax.set_title('Forward Selection (AIC): Adjusted R² Progression', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

# Adj R² progression for BIC
ax = axes[1, 1]
adj_r2_bic = [h['adj_r_squared'] for h in forward_history_bic]
ax.plot(steps_bic, adj_r2_bic, marker='s', linewidth=2, markersize=8, color='purple')
ax.set_xlabel('Number of Features', fontsize=11, fontweight='bold')
ax.set_ylabel('Adjusted R²', fontsize=11, fontweight='bold')
ax.set_title('Forward Selection (BIC): Adjusted R² Progression', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/17_stepwise_selection.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 17_stepwise_selection.png")
plt.close()

# Plot 2: Regularization coefficients comparison
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# OLS coefficients
X_train_full = sm.add_constant(X_train_scaled_df)
ols_model = sm.OLS(y_train, X_train_full).fit()
ols_coefs_values = ols_model.params[1:]

ax = axes[0]
colors_ols = ['green' if c > 0 else 'red' for c in ols_coefs_values]
ax.barh(feature_cols, ols_coefs_values, color=colors_ols, alpha=0.7)
ax.set_xlabel('Coefficient Value', fontsize=11, fontweight='bold')
ax.set_title('OLS Coefficients', fontsize=12, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
ax.grid(axis='x', alpha=0.3)

# LASSO coefficients
ax = axes[1]
lasso_coefs_sorted = lasso_coefs.sort_values('Feature')
colors_lasso = ['green' if c > 0 else 'red' if c < 0 else 'gray' 
                for c in lasso_coefs_sorted['Coefficient']]
ax.barh(lasso_coefs_sorted['Feature'], lasso_coefs_sorted['Coefficient'], 
        color=colors_lasso, alpha=0.7)
ax.set_xlabel('Coefficient Value', fontsize=11, fontweight='bold')
ax.set_title(f'LASSO Coefficients (α={lasso_cv.alpha_:.4f})', fontsize=12, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
ax.grid(axis='x', alpha=0.3)

# Ridge coefficients
ax = axes[2]
ridge_coefs_sorted = ridge_coefs.sort_values('Feature')
colors_ridge = ['green' if c > 0 else 'red' for c in ridge_coefs_sorted['Coefficient']]
ax.barh(ridge_coefs_sorted['Feature'], ridge_coefs_sorted['Coefficient'], 
        color=colors_ridge, alpha=0.7)
ax.set_xlabel('Coefficient Value', fontsize=11, fontweight='bold')
ax.set_title(f'Ridge Coefficients (α={ridge_cv.alpha_:.4f})', fontsize=12, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/18_regularization_comparison.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 18_regularization_comparison.png")
plt.close()

# Plot 3: LASSO path (coefficient values vs alpha)
alphas = np.logspace(-4, 1, 100)
coefs = []

for alpha in alphas:
    lasso_temp = Lasso(alpha=alpha, max_iter=10000)
    lasso_temp.fit(X_train_scaled, y_train)
    coefs.append(lasso_temp.coef_)

plt.figure(figsize=(14, 8))
for i, feature in enumerate(feature_cols):
    plt.plot(alphas, [coef[i] for coef in coefs], label=feature, linewidth=2)

plt.xscale('log')
plt.xlabel('Alpha (Regularization Strength)', fontsize=12, fontweight='bold')
plt.ylabel('Coefficient Value', fontsize=12, fontweight='bold')
plt.title('LASSO Path: Coefficient Values vs Regularization Strength', fontsize=14, fontweight='bold')
plt.axvline(x=lasso_cv.alpha_, color='red', linestyle='--', linewidth=2, 
            label=f'Optimal α = {lasso_cv.alpha_:.4f}')
plt.legend(loc='right', bbox_to_anchor=(1.15, 0.5))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('../visualizations/19_lasso_path.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 19_lasso_path.png")
plt.close()

print("\n" + "=" * 80)
print("PHASE 2: FEATURE SELECTION COMPLETE")
print("=" * 80)
