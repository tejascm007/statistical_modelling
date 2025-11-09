# Phase 1: Assumption Checks for OLS Regression
# Checking: Linearity, Independence, Homoscedasticity, Normality, Multicollinearity

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.stattools import durbin_watson
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

print("=" * 80)
print("PHASE 1: OLS REGRESSION ASSUMPTION CHECKS")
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
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

# Fit model
X_train_full = sm.add_constant(X_train_scaled)
model = sm.OLS(y_train, X_train_full).fit()

# Get residuals and predictions
residuals = model.resid
predictions = model.fittedvalues
standardized_residuals = (residuals - residuals.mean()) / residuals.std()

print("\n1. MULTICOLLINEARITY CHECK (VIF)")
print("-" * 80)

# Calculate VIF for each feature
vif_data = pd.DataFrame()
vif_data["Feature"] = feature_cols
vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) 
                   for i in range(X_train_scaled.shape[1])]
vif_data = vif_data.sort_values('VIF', ascending=False)

print(vif_data.to_string(index=False))
print("\nInterpretation:")
print("  VIF < 5: No multicollinearity")
print("  5 <= VIF < 10: Moderate multicollinearity")
print("  VIF >= 10: High multicollinearity (problematic)")

# Save VIF results
vif_data.to_csv('../outputs/vif_analysis.csv', index=False)
print("\n[ok] VIF analysis saved to ../outputs/vif_analysis.csv")

# Visualize VIF
plt.figure(figsize=(12, 6))
colors = ['green' if v < 5 else 'orange' if v < 10 else 'red' for v in vif_data['VIF']]
plt.barh(vif_data['Feature'], vif_data['VIF'], color=colors, alpha=0.7)
plt.axvline(x=5, color='orange', linestyle='--', linewidth=2, label='VIF = 5')
plt.axvline(x=10, color='red', linestyle='--', linewidth=2, label='VIF = 10')
plt.xlabel('VIF Score', fontsize=12, fontweight='bold')
plt.title('Variance Inflation Factor (VIF) Analysis', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('../visualizations/11_vif_analysis.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 11_vif_analysis.png")
plt.close()

print("\n2. HETEROSCEDASTICITY CHECK")
print("-" * 80)

# Breusch-Pagan Test
bp_test = het_breuschpagan(residuals, X_train_full)
bp_labels = ['Lagrange Multiplier statistic', 'LM p-value', 
             'F-statistic', 'F-test p-value']

print("\nBreusch-Pagan Test:")
for label, value in zip(bp_labels, bp_test):
    print(f"  {label}: {value:.4e}")

if bp_test[1] < 0.05:
    print("  -> Heteroscedasticity detected (p < 0.05)")
else:
    print("  -> No significant heteroscedasticity (p >= 0.05)")

# White Test
white_test = het_white(residuals, X_train_full)
white_labels = ['Test Statistic', 'Test p-value', 'F-statistic', 'F-test p-value']

print("\nWhite Test:")
for label, value in zip(white_labels, white_test):
    print(f"  {label}: {value:.4e}")

if white_test[1] < 0.05:
    print("  -> Heteroscedasticity detected (p < 0.05)")
else:
    print("  -> No significant heteroscedasticity (p >= 0.05)")

print("\n3. NORMALITY OF RESIDUALS CHECK")
print("-" * 80)

# Shapiro-Wilk Test
shapiro_stat, shapiro_p = stats.shapiro(residuals)
print(f"\nShapiro-Wilk Test:")
print(f"  Statistic: {shapiro_stat:.4f}")
print(f"  P-value: {shapiro_p:.4e}")

if shapiro_p < 0.05:
    print("  -> Residuals are NOT normally distributed (p < 0.05)")
else:
    print("  -> Residuals are normally distributed (p >= 0.05)")

# Jarque-Bera Test
jb_stat = stats.jarque_bera(residuals)
print(f"\nJarque-Bera Test:")
print(f"  Statistic: {jb_stat[0]:.4f}")
print(f"  P-value: {jb_stat[1]:.4e}")

if jb_stat[1] < 0.05:
    print("  -> Residuals are NOT normally distributed (p < 0.05)")
else:
    print("  -> Residuals are normally distributed (p >= 0.05)")

# Kolmogorov-Smirnov Test
ks_stat, ks_p = stats.kstest(standardized_residuals, 'norm')
print(f"\nKolmogorov-Smirnov Test:")
print(f"  Statistic: {ks_stat:.4f}")
print(f"  P-value: {ks_p:.4e}")

if ks_p < 0.05:
    print("  -> Residuals are NOT normally distributed (p < 0.05)")
else:
    print("  -> Residuals are normally distributed (p >= 0.05)")

print("\n4. INDEPENDENCE CHECK (AUTOCORRELATION)")
print("-" * 80)

# Durbin-Watson Test
dw_stat = durbin_watson(residuals)
print(f"\nDurbin-Watson Statistic: {dw_stat:.4f}")
print("\nInterpretation:")
print("  DW ~= 2: No autocorrelation")
print("  DW < 1.5: Positive autocorrelation")
print("  DW > 2.5: Negative autocorrelation")

if 1.5 <= dw_stat <= 2.5:
    print(f"  -> No significant autocorrelation (DW = {dw_stat:.4f})")
elif dw_stat < 1.5:
    print(f"  -> Positive autocorrelation detected (DW = {dw_stat:.4f})")
else:
    print(f"  -> Negative autocorrelation detected (DW = {dw_stat:.4f})")

# Save assumption check results
assumption_results = {
    'Test': [
        'Breusch-Pagan (Heteroscedasticity)',
        'White (Heteroscedasticity)',
        'Shapiro-Wilk (Normality)',
        'Jarque-Bera (Normality)',
        'Kolmogorov-Smirnov (Normality)',
        'Durbin-Watson (Independence)'
    ],
    'Statistic': [
        bp_test[0], white_test[0], shapiro_stat, 
        jb_stat[0], ks_stat, dw_stat
    ],
    'P_value': [
        bp_test[1], white_test[1], shapiro_p, 
        jb_stat[1], ks_p, np.nan
    ],
    'Result': [
        'Heteroscedasticity' if bp_test[1] < 0.05 else 'Homoscedasticity',
        'Heteroscedasticity' if white_test[1] < 0.05 else 'Homoscedasticity',
        'Non-normal' if shapiro_p < 0.05 else 'Normal',
        'Non-normal' if jb_stat[1] < 0.05 else 'Normal',
        'Non-normal' if ks_p < 0.05 else 'Normal',
        'No autocorrelation' if 1.5 <= dw_stat <= 2.5 else 'Autocorrelation present'
    ]
}

assumption_df = pd.DataFrame(assumption_results)
assumption_df.to_csv('../outputs/assumption_checks.csv', index=False)
print("\n[ok] Assumption check results saved to ../outputs/assumption_checks.csv")

print("\n5. CREATING DIAGNOSTIC PLOTS")
print("-" * 80)

# Create comprehensive diagnostic plots
fig = plt.figure(figsize=(18, 14))

# Plot 1: Residuals vs Fitted
ax1 = plt.subplot(3, 3, 1)
ax1.scatter(predictions, residuals, alpha=0.5, s=30)
ax1.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax1.set_xlabel('Fitted Values', fontsize=10, fontweight='bold')
ax1.set_ylabel('Residuals', fontsize=10, fontweight='bold')
ax1.set_title('Residuals vs Fitted', fontsize=11, fontweight='bold')
ax1.grid(alpha=0.3)

# Add LOWESS smoothing
from statsmodels.nonparametric.smoothers_lowess import lowess
smoothed = lowess(residuals, predictions, frac=0.3)
ax1.plot(smoothed[:, 0], smoothed[:, 1], color='blue', linewidth=2, label='LOWESS')
ax1.legend()

# Plot 2: Normal Q-Q plot
ax2 = plt.subplot(3, 3, 2)
stats.probplot(residuals, dist="norm", plot=ax2)
ax2.set_title('Normal Q-Q Plot', fontsize=11, fontweight='bold')
ax2.grid(alpha=0.3)

# Plot 3: Scale-Location plot (sqrt of standardized residuals vs fitted)
ax3 = plt.subplot(3, 3, 3)
sqrt_abs_std_resid = np.sqrt(np.abs(standardized_residuals))
ax3.scatter(predictions, sqrt_abs_std_resid, alpha=0.5, s=30)
smoothed = lowess(sqrt_abs_std_resid, predictions, frac=0.3)
ax3.plot(smoothed[:, 0], smoothed[:, 1], color='red', linewidth=2)
ax3.set_xlabel('Fitted Values', fontsize=10, fontweight='bold')
ax3.set_ylabel('√|Standardized Residuals|', fontsize=10, fontweight='bold')
ax3.set_title('Scale-Location', fontsize=11, fontweight='bold')
ax3.grid(alpha=0.3)

# Plot 4: Histogram of residuals
ax4 = plt.subplot(3, 3, 4)
ax4.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='skyblue', density=True)
mu, std = residuals.mean(), residuals.std()
xmin, xmax = ax4.get_xlim()
x = np.linspace(xmin, xmax, 100)
p = stats.norm.pdf(x, mu, std)
ax4.plot(x, p, 'r-', linewidth=2, label='Normal Distribution')
ax4.set_xlabel('Residuals', fontsize=10, fontweight='bold')
ax4.set_ylabel('Density', fontsize=10, fontweight='bold')
ax4.set_title('Distribution of Residuals', fontsize=11, fontweight='bold')
ax4.legend()
ax4.grid(alpha=0.3)

# Plot 5: Residuals vs Leverage
ax5 = plt.subplot(3, 3, 5)
influence = model.get_influence()
leverage = influence.hat_matrix_diag
ax5.scatter(leverage, standardized_residuals, alpha=0.5, s=30)
ax5.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax5.set_xlabel('Leverage', fontsize=10, fontweight='bold')
ax5.set_ylabel('Standardized Residuals', fontsize=10, fontweight='bold')
ax5.set_title('Residuals vs Leverage', fontsize=11, fontweight='bold')
ax5.grid(alpha=0.3)

# Plot 6: Cook's Distance
ax6 = plt.subplot(3, 3, 6)
cooks_d = influence.cooks_distance[0]
ax6.stem(range(len(cooks_d)), cooks_d, markerfmt=',', basefmt=" ")
ax6.axhline(y=4/len(residuals), color='r', linestyle='--', linewidth=2, 
            label="Cook's D threshold")
ax6.set_xlabel('Observation Index', fontsize=10, fontweight='bold')
ax6.set_ylabel("Cook's Distance", fontsize=10, fontweight='bold')
ax6.set_title("Cook's Distance Plot", fontsize=11, fontweight='bold')
ax6.legend()
ax6.grid(alpha=0.3)

# Plot 7: Residuals over time (observation order)
ax7 = plt.subplot(3, 3, 7)
ax7.plot(residuals.values, marker='o', linestyle='-', markersize=3, alpha=0.6)
ax7.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax7.set_xlabel('Observation Order', fontsize=10, fontweight='bold')
ax7.set_ylabel('Residuals', fontsize=10, fontweight='bold')
ax7.set_title('Residuals vs Observation Order', fontsize=11, fontweight='bold')
ax7.grid(alpha=0.3)

# Plot 8: Absolute residuals vs fitted
ax8 = plt.subplot(3, 3, 8)
ax8.scatter(predictions, np.abs(residuals), alpha=0.5, s=30, color='purple')
ax8.set_xlabel('Fitted Values', fontsize=10, fontweight='bold')
ax8.set_ylabel('|Residuals|', fontsize=10, fontweight='bold')
ax8.set_title('Absolute Residuals vs Fitted', fontsize=11, fontweight='bold')
ax8.grid(alpha=0.3)

# Plot 9: Box plot of residuals
ax9 = plt.subplot(3, 3, 9)
ax9.boxplot(residuals, vert=True, patch_artist=True,
            boxprops=dict(facecolor='lightblue', alpha=0.7),
            medianprops=dict(color='red', linewidth=2))
ax9.set_ylabel('Residuals', fontsize=10, fontweight='bold')
ax9.set_title('Box Plot of Residuals', fontsize=11, fontweight='bold')
ax9.grid(alpha=0.3)

plt.suptitle('OLS Regression Diagnostic Plots', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('../visualizations/12_diagnostic_plots.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 12_diagnostic_plots.png")
plt.close()

# Summary plot for assumptions
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Normality summary
axes[0, 0].hist(standardized_residuals, bins=30, edgecolor='black', alpha=0.7, 
                color='skyblue', density=True)
xmin, xmax = axes[0, 0].get_xlim()
x = np.linspace(xmin, xmax, 100)
axes[0, 0].plot(x, stats.norm.pdf(x, 0, 1), 'r-', linewidth=2, label='Standard Normal')
axes[0, 0].set_xlabel('Standardized Residuals', fontsize=11, fontweight='bold')
axes[0, 0].set_ylabel('Density', fontsize=11, fontweight='bold')
axes[0, 0].set_title(f'Normality Check\nShapiro-Wilk p-value: {shapiro_p:.4e}', 
                     fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Homoscedasticity summary
axes[0, 1].scatter(predictions, residuals, alpha=0.5, s=40, color='green')
axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel('Fitted Values', fontsize=11, fontweight='bold')
axes[0, 1].set_ylabel('Residuals', fontsize=11, fontweight='bold')
axes[0, 1].set_title(f'Homoscedasticity Check\nBreusch-Pagan p-value: {bp_test[1]:.4e}', 
                     fontsize=12, fontweight='bold')
axes[0, 1].grid(alpha=0.3)

# Multicollinearity summary
vif_sorted = vif_data.sort_values('VIF')
colors = ['green' if v < 5 else 'orange' if v < 10 else 'red' for v in vif_sorted['VIF']]
axes[1, 0].barh(vif_sorted['Feature'], vif_sorted['VIF'], color=colors, alpha=0.7)
axes[1, 0].axvline(x=5, color='orange', linestyle='--', linewidth=2, label='VIF = 5')
axes[1, 0].axvline(x=10, color='red', linestyle='--', linewidth=2, label='VIF = 10')
axes[1, 0].set_xlabel('VIF Score', fontsize=11, fontweight='bold')
axes[1, 0].set_title('Multicollinearity Check (VIF)', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(axis='x', alpha=0.3)

# Independence summary
axes[1, 1].plot(residuals.values, marker='o', linestyle='-', markersize=4, alpha=0.6)
axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Observation Order', fontsize=11, fontweight='bold')
axes[1, 1].set_ylabel('Residuals', fontsize=11, fontweight='bold')
axes[1, 1].set_title(f'Independence Check\nDurbin-Watson: {dw_stat:.4f}', 
                     fontsize=12, fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.suptitle('OLS Regression Assumptions Summary', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('../visualizations/13_assumptions_summary.png', dpi=300, bbox_inches='tight')
print("[ok] Saved: 13_assumptions_summary.png")
plt.close()

print("\n" + "=" * 80)
print("PHASE 1: ASSUMPTION CHECKS COMPLETE")
print("=" * 80)
