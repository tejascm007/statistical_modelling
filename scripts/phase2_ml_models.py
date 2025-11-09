# Phase 2: Machine Learning Regression Models
# Decision Tree, Random Forest, SVR, XGBoost

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

print("=" * 80)
print("PHASE 2: MACHINE LEARNING REGRESSION MODELS")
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

# Standardize (important for SVR)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nDataset: {X.shape[0]} observations, {X.shape[1]} features")
print(f"Training set: {X_train.shape[0]} observations")
print(f"Test set: {X_test.shape[0]} observations")

# Store all models and results
models = {}
results = []

print("\n1. DECISION TREE REGRESSOR")
print("-" * 80)

# Grid search for Decision Tree
dt_params = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}

dt_grid = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    dt_params,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=0
)

print("Running GridSearchCV for Decision Tree...")
dt_grid.fit(X_train, y_train)

print(f"Best parameters: {dt_grid.best_params_}")
print(f"Best CV R² score: {dt_grid.best_score_:.4f}")

# Best model
dt_model = dt_grid.best_estimator_
models['Decision Tree'] = dt_model

# Predictions
y_train_pred_dt = dt_model.predict(X_train)
y_test_pred_dt = dt_model.predict(X_test)

# Metrics
dt_results = {
    'Model': 'Decision Tree',
    'Train_R2': r2_score(y_train, y_train_pred_dt),
    'Test_R2': r2_score(y_test, y_test_pred_dt),
    'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred_dt)),
    'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred_dt)),
    'Train_MAE': mean_absolute_error(y_train, y_train_pred_dt),
    'Test_MAE': mean_absolute_error(y_test, y_test_pred_dt),
    'Best_Params': str(dt_grid.best_params_)
}
results.append(dt_results)

print("\nDecision Tree Performance:")
print(f"  Train R²: {dt_results['Train_R2']:.4f}")
print(f"  Test R²: {dt_results['Test_R2']:.4f}")
print(f"  Test RMSE: {dt_results['Test_RMSE']:.4f}")
print(f"  Test MAE: {dt_results['Test_MAE']:.4f}")

# Feature importance
dt_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': dt_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance (Decision Tree):")
print(dt_importance.to_string(index=False))

print("\n2. RANDOM FOREST REGRESSOR")
print("-" * 80)

# Grid search for Random Forest
rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

rf_grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    rf_params,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=0
)

print("Running GridSearchCV for Random Forest...")
rf_grid.fit(X_train, y_train)

print(f"Best parameters: {rf_grid.best_params_}")
print(f"Best CV R² score: {rf_grid.best_score_:.4f}")

# Best model
rf_model = rf_grid.best_estimator_
models['Random Forest'] = rf_model

# Predictions
y_train_pred_rf = rf_model.predict(X_train)
y_test_pred_rf = rf_model.predict(X_test)

# Metrics
rf_results = {
    'Model': 'Random Forest',
    'Train_R2': r2_score(y_train, y_train_pred_rf),
    'Test_R2': r2_score(y_test, y_test_pred_rf),
    'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred_rf)),
    'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred_rf)),
    'Train_MAE': mean_absolute_error(y_train, y_train_pred_rf),
    'Test_MAE': mean_absolute_error(y_test, y_test_pred_rf),
    'Best_Params': str(rf_grid.best_params_)
}
results.append(rf_results)

print("\nRandom Forest Performance:")
print(f"  Train R²: {rf_results['Train_R2']:.4f}")
print(f"  Test R²: {rf_results['Test_R2']:.4f}")
print(f"  Test RMSE: {rf_results['Test_RMSE']:.4f}")
print(f"  Test MAE: {rf_results['Test_MAE']:.4f}")

# Feature importance
rf_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance (Random Forest):")
print(rf_importance.to_string(index=False))

print("\n3. SUPPORT VECTOR REGRESSOR (SVR)")
print("-" * 80)

# Grid search for SVR
svr_params = {
    'kernel': ['rbf', 'poly'],
    'C': [0.1, 1, 10, 100],
    'epsilon': [0.01, 0.1, 0.5],
    'gamma': ['scale', 'auto']
}

svr_grid = GridSearchCV(
    SVR(),
    svr_params,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=0
)

print("Running GridSearchCV for SVR...")
svr_grid.fit(X_train_scaled, y_train)

print(f"Best parameters: {svr_grid.best_params_}")
print(f"Best CV R² score: {svr_grid.best_score_:.4f}")

# Best model
svr_model = svr_grid.best_estimator_
models['SVR'] = svr_model

# Predictions
y_train_pred_svr = svr_model.predict(X_train_scaled)
y_test_pred_svr = svr_model.predict(X_test_scaled)

# Metrics
svr_results = {
    'Model': 'SVR',
    'Train_R2': r2_score(y_train, y_train_pred_svr),
    'Test_R2': r2_score(y_test, y_test_pred_svr),
    'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred_svr)),
    'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred_svr)),
    'Train_MAE': mean_absolute_error(y_train, y_train_pred_svr),
    'Test_MAE': mean_absolute_error(y_test, y_test_pred_svr),
    'Best_Params': str(svr_grid.best_params_)
}
results.append(svr_results)

print("\nSVR Performance:")
print(f"  Train R²: {svr_results['Train_R2']:.4f}")
print(f"  Test R²: {svr_results['Test_R2']:.4f}")
print(f"  Test RMSE: {svr_results['Test_RMSE']:.4f}")
print(f"  Test MAE: {svr_results['Test_MAE']:.4f}")

print("\n4. XGBOOST REGRESSOR")
print("-" * 80)

# Grid search for XGBoost
xgb_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

xgb_grid = GridSearchCV(
    XGBRegressor(random_state=42, verbosity=0),
    xgb_params,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=0
)

print("Running GridSearchCV for XGBoost...")
xgb_grid.fit(X_train, y_train)

print(f"Best parameters: {xgb_grid.best_params_}")
print(f"Best CV R² score: {xgb_grid.best_score_:.4f}")

# Best model
xgb_model = xgb_grid.best_estimator_
models['XGBoost'] = xgb_model

# Predictions
y_train_pred_xgb = xgb_model.predict(X_train)
y_test_pred_xgb = xgb_model.predict(X_test)

# Metrics
xgb_results = {
    'Model': 'XGBoost',
    'Train_R2': r2_score(y_train, y_train_pred_xgb),
    'Test_R2': r2_score(y_test, y_test_pred_xgb),
    'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred_xgb)),
    'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred_xgb)),
    'Train_MAE': mean_absolute_error(y_train, y_train_pred_xgb),
    'Test_MAE': mean_absolute_error(y_test, y_test_pred_xgb),
    'Best_Params': str(xgb_grid.best_params_)
}
results.append(xgb_results)

print("\nXGBoost Performance:")
print(f"  Train R²: {xgb_results['Train_R2']:.4f}")
print(f"  Test R²: {xgb_results['Test_R2']:.4f}")
print(f"  Test RMSE: {xgb_results['Test_RMSE']:.4f}")
print(f"  Test MAE: {xgb_results['Test_MAE']:.4f}")

# Feature importance
xgb_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': xgb_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance (XGBoost):")
print(xgb_importance.to_string(index=False))

# Save all results
results_df = pd.DataFrame(results)
results_df.to_csv('../outputs/ml_models_comparison.csv', index=False)
print("\n[ok] ML models comparison saved to ../outputs/ml_models_comparison.csv")

# Save feature importances
dt_importance.to_csv('../outputs/dt_feature_importance.csv', index=False)
rf_importance.to_csv('../outputs/rf_feature_importance.csv', index=False)
xgb_importance.to_csv('../outputs/xgb_feature_importance.csv', index=False)
print("[ok] Feature importances saved")

print("\n5. CREATING VISUALIZATIONS")
print("-" * 80)

# Plot 1: Model comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

model_names = results_df['Model'].tolist()

# R² comparison
ax = axes[0, 0]
x = np.arange(len(model_names))
width = 0.35
ax.bar(x - width/2, results_df['Train_R2'], width, label='Train', alpha=0.8, color='blue')
ax.bar(x + width/2, results_df['Test_R2'], width, label='Test', alpha=0.8, color='red')
ax.set_xlabel('Model', fontsize=11, fontweight='bold')
ax.set_ylabel('R² Score', fontsize=11, fontweight='bold')
ax.set_title('R² Score Comparison', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right')
ax.legend()
ax.grid(alpha=0.3, axis='y')

# RMSE comparison
ax = axes[0, 1]
ax.bar(x - width/2, results_df['Train_RMSE'], width, label='Train', alpha=0.8, color='blue')
ax.bar(x + width/2, results_df['Test_RMSE'], width, label='Test', alpha=0.8, color='red')
ax.set_xlabel('Model', fontsize=11, fontweight='bold')
ax.set_ylabel('RMSE', fontsize=11, fontweight='bold')
ax.set_title('RMSE Comparison (lower is better)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right')
ax.legend()
ax.grid(alpha=0.3, axis='y')

# MAE comparison
ax = axes[1, 0]
ax.bar(x - width/2, results_df['Train_MAE'], width, label='Train', alpha=0.8, color='blue')
ax.bar(x + width/2, results_df['Test_MAE'], width, label='Test', alpha=0.8, color='red')
ax.set_xlabel('Model', fontsize=11, fontweight='bold')
ax.set_ylabel('MAE', fontsize=11, fontweight='bold')
ax.set_title('MAE Comparison (lower is better)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right')
ax.legend()
ax.grid(alpha=0.3, axis='y')

# Test R² sorted
ax = axes[1, 1]
sorted_results = results_df.sort_values('Test_R2', ascending=True)
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_results)))
ax.barh(sorted_results['Model'], sorted_results['Test_R2'], color=colors, alpha=0.8)
ax.set_xlabel('Test R² Score', fontsize=11, fontweight='bold')
ax.set_title('Test R² Score Ranking', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('../visualizations/20_ml_models_comparison.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 20_ml_models_comparison.png")
plt.close()

# Plot 2: Feature importance comparison
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Decision Tree
ax = axes[0]
dt_sorted = dt_importance.sort_values('Importance')
ax.barh(dt_sorted['Feature'], dt_sorted['Importance'], color='steelblue', alpha=0.8)
ax.set_xlabel('Importance', fontsize=11, fontweight='bold')
ax.set_title('Decision Tree Feature Importance', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3, axis='x')

# Random Forest
ax = axes[1]
rf_sorted = rf_importance.sort_values('Importance')
ax.barh(rf_sorted['Feature'], rf_sorted['Importance'], color='green', alpha=0.8)
ax.set_xlabel('Importance', fontsize=11, fontweight='bold')
ax.set_title('Random Forest Feature Importance', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3, axis='x')

# XGBoost
ax = axes[2]
xgb_sorted = xgb_importance.sort_values('Importance')
ax.barh(xgb_sorted['Feature'], xgb_sorted['Importance'], color='purple', alpha=0.8)
ax.set_xlabel('Importance', fontsize=11, fontweight='bold')
ax.set_title('XGBoost Feature Importance', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('../visualizations/21_feature_importance_comparison.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 21_feature_importance_comparison.png")
plt.close()

# Plot 3: Actual vs Predicted for all models
fig, axes = plt.subplots(2, 2, figsize=(16, 14))

predictions_dict = {
    'Decision Tree': y_test_pred_dt,
    'Random Forest': y_test_pred_rf,
    'SVR': y_test_pred_svr,
    'XGBoost': y_test_pred_xgb
}

for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
    ax = axes[idx // 2, idx % 2]
    
    ax.scatter(y_test, y_pred, alpha=0.6, s=50, color='blue')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
            'r--', lw=2, label='Perfect Prediction')
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    ax.set_xlabel('Actual Life Expectancy', fontsize=11, fontweight='bold')
    ax.set_ylabel('Predicted Life Expectancy', fontsize=11, fontweight='bold')
    ax.set_title(f'{model_name}\nR² = {r2:.4f}, RMSE = {rmse:.4f}', 
                 fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/22_actual_vs_predicted_ml_models.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 22_actual_vs_predicted_ml_models.png")
plt.close()

print("\n" + "=" * 80)
print("PHASE 2: MACHINE LEARNING MODELS COMPLETE")
print("=" * 80)
