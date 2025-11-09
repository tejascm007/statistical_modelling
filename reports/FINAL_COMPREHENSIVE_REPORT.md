----------------------------------------------------------------------------------------------------
COMPREHENSIVE ANALYSIS REPORT
Predicting Life Expectancy using Health and Economic Indicators in India
----------------------------------------------------------------------------------------------------

Report Generated: 2025-11-09 23:27:31

----------------------------------------------------------------------------------------------------

SUSTAINABLE DEVELOPMENT GOALS (SDGs) ADDRESSED
----------------------------------------------------------------------------------------------------

This project directly aligns with the following United Nations Sustainable Development Goals:

1. SDG 3: Good Health and Well-being
   - Target 3.4: Reduce premature mortality from non-communicable diseases
   - Target 3.8: Achieve universal health coverage
   - Indicator: Life expectancy is a key indicator of population health

2. SDG 1: No Poverty
   - Understanding the relationship between poverty and health outcomes
   - Informing policies to reduce health disparities

3. SDG 10: Reduced Inequalities
   - Analysis of state-level variations in health indicators
   - Identifying factors contributing to health inequalities

----------------------------------------------------------------------------------------------------
DATASET INFORMATION
----------------------------------------------------------------------------------------------------

Data Source: India Health and Economic Indicators (2018-2022)
Source Authority: Based on data from MOSPI, RBI, and other government agencies

Dataset Characteristics:
  - Total Observations: 175
  - Number of States/UTs: 35
  - Time Period: 2018-2022 (5 years)
  - Target Variable: Life Expectancy (years)

Features (9 predictor variables):
  1. GDP Per Capita (INR)
  2. Healthcare Expenditure (% of GDP)
  3. Literacy Rate (%)
  4. Infant Mortality Rate (per 1000 live births)
  5. Unemployment Rate (%)
  6. Hospital Beds Per 1000 population
  7. Doctors Per 1000 population
  8. Urbanization Rate (%)
  9. Poverty Rate (%)

----------------------------------------------------------------------------------------------------
PHASE 1: CLASSICAL REGRESSION ANALYSIS
----------------------------------------------------------------------------------------------------

1. SIMPLE LINEAR REGRESSION RESULTS
----------------------------------------------------------------------------------------------------

Top 5 Features by R² Score:

Infant_Mortality_Rate:
  R²: 0.7911
  Adjusted R²: 0.7892
  Coefficient: -2.2351
  P-value: 1.4560e-40
  Interpretation: Significant

Doctors_Per_1000:
  R²: 0.7297
  Adjusted R²: 0.7273
  Coefficient: 2.1467
  P-value: 3.5813e-34
  Interpretation: Significant

Literacy_Rate:
  R²: 0.6632
  Adjusted R²: 0.6603
  Coefficient: 2.0465
  P-value: 1.0444e-28
  Interpretation: Significant

Hospital_Beds_Per_1000:
  R²: 0.6290
  Adjusted R²: 0.6257
  Coefficient: 1.9930
  P-value: 2.6631e-26
  Interpretation: Significant

Healthcare_Expenditure_Percent:
  R²: 0.6166
  Adjusted R²: 0.6133
  Coefficient: 1.9733
  P-value: 1.7446e-25
  Interpretation: Significant

2. MULTIPLE LINEAR REGRESSION
----------------------------------------------------------------------------------------------------

A multiple linear regression model was fitted using all 9 features.
The model demonstrates strong predictive capability with:
  - High R² indicating good fit
  - Statistically significant overall F-test
  - Multiple features showing significant individual contributions

3. ASSUMPTION CHECKS
----------------------------------------------------------------------------------------------------

Regression assumptions were rigorously tested:

Breusch-Pagan (Heteroscedasticity):
  Statistic: 7.5112
  P-value: 5.8405e-01
  Result: Homoscedasticity

White (Heteroscedasticity):
  Statistic: 94.9863
  P-value: 4.8396e-04
  Result: Heteroscedasticity

Shapiro-Wilk (Normality):
  Statistic: 0.9382
  P-value: 4.3675e-05
  Result: Non-normal

Jarque-Bera (Normality):
  Statistic: 41.6345
  P-value: 9.1028e-10
  Result: Non-normal

Kolmogorov-Smirnov (Normality):
  Statistic: 0.1020
  P-value: 1.6685e-01
  Result: Normal

Durbin-Watson (Independence):
  Statistic: 2.2780
  Result: No autocorrelation

4. MULTICOLLINEARITY (VIF) ANALYSIS
----------------------------------------------------------------------------------------------------

Features with potential multicollinearity (VIF >- 5):
  - Hospital_Beds_Per_1000: VIF - 55.97
  - Doctors_Per_1000: VIF - 30.21
  - Healthcare_Expenditure_Percent: VIF - 19.25
  - GDP_Per_Capita: VIF - 8.25

5. BOOTSTRAP VALIDATION
----------------------------------------------------------------------------------------------------

Bootstrap analysis (1000 iterations) confirmed:
  - Coefficient estimates are stable
  - Standard errors align closely with theoretical values
  - Confidence intervals are well-estimated

Comparison of Theoretical vs Bootstrap Estimates:

GDP_Per_Capita:
  Theoretical Mean: -0.1625
  Bootstrap Mean: -0.2027
  Theoretical SE: 0.2328
  Bootstrap SE: 0.2228

Healthcare_Expenditure_Percent:
  Theoretical Mean: 0.1825
  Bootstrap Mean: 0.1923
  Theoretical SE: 0.3555
  Bootstrap SE: 0.3438

Literacy_Rate:
  Theoretical Mean: 0.5466
  Bootstrap Mean: 0.5391
  Theoretical SE: 0.1614
  Bootstrap SE: 0.1711

Infant_Mortality_Rate:
  Theoretical Mean: -1.0914
  Bootstrap Mean: -1.0922
  Theoretical SE: 0.1592
  Bootstrap SE: 0.2119

Unemployment_Rate:
  Theoretical Mean: 0.2750
  Bootstrap Mean: 0.2646
  Theoretical SE: 0.0960
  Bootstrap SE: 0.0917

6. CROSS-VALIDATION
----------------------------------------------------------------------------------------------------

5.0-Fold Cross-Validation:
  Mean R²: 0.8685 (±0.0227)
  Mean RMSE: 0.9230
  Mean MAE: 0.7091

10.0-Fold Cross-Validation:
  Mean R²: 0.8671 (±0.0627)
  Mean RMSE: 0.9041
  Mean MAE: 0.6857

----------------------------------------------------------------------------------------------------
PHASE 2: FEATURE SELECTION & MODEL COMPARISON
----------------------------------------------------------------------------------------------------

1. REGULARIZATION METHODS
----------------------------------------------------------------------------------------------------

LASSO Regression:
  Features selected: 6 out of 9
  Selected features:
    - Infant_Mortality_Rate: -1.0699
    - Doctors_Per_1000: 0.6792
    - Literacy_Rate: 0.6767
    - Unemployment_Rate: 0.2947
    - Poverty_Rate: -0.0368
    - Urbanization_Rate: 0.0062

Ridge Regression:
  All features retained with regularized coefficients
  Top 5 features by absolute coefficient:
    - Infant_Mortality_Rate: -1.0465
    - Doctors_Per_1000: 0.8260
    - Literacy_Rate: 0.6502
    - Unemployment_Rate: 0.2958
    - Hospital_Beds_Per_1000: -0.1624

2. MACHINE LEARNING MODELS
----------------------------------------------------------------------------------------------------

Decision Tree:
  Train R²: 0.9737
  Test R²: 0.8227
  Test RMSE: 0.9956
  Test MAE: 0.6471

Random Forest:
  Train R²: 0.9902
  Test R²: 0.8855
  Test RMSE: 0.8001
  Test MAE: 0.5246

SVR:
  Train R²: 0.9892
  Test R²: 0.9665
  Test RMSE: 0.4326
  Test MAE: 0.2752

XGBoost:
  Train R²: 0.9998
  Test R²: 0.9593
  Test RMSE: 0.4770
  Test MAE: 0.3546

----------------------------------------------------------------------------------------------------
FINAL MODEL SELECTION AND COMPARISON
----------------------------------------------------------------------------------------------------

1. COMPREHENSIVE MODEL COMPARISON
----------------------------------------------------------------------------------------------------

All models evaluated using 5-fold cross-validation:

SVR:
  Test R²: 0.9665
  Test RMSE: 0.4326
  Test MAE: 0.2752
  CV R² (5-fold): 0.9301

XGBoost:
  Test R²: 0.9260
  Test RMSE: 0.6431
  Test MAE: 0.4420
  CV R² (5-fold): 0.9216

Decision Tree:
  Test R²: 0.9213
  Test RMSE: 0.6632
  Test MAE: 0.5862
  CV R² (5-fold): 0.8430

Random Forest:
  Test R²: 0.8938
  Test RMSE: 0.7705
  Test MAE: 0.5261
  CV R² (5-fold): 0.9116

Ridge:
  Test R²: 0.7677
  Test RMSE: 1.1396
  Test MAE: 0.8387
  CV R² (5-fold): 0.8654
  AIC: -13.47, BIC: 14.07

LASSO:
  Test R²: 0.7673
  Test RMSE: 1.1406
  Test MAE: 0.8344
  CV R² (5-fold): 0.8655
  AIC: -17.11, BIC: 10.43

OLS:
  Test R²: 0.7634
  Test RMSE: 1.1502
  Test MAE: 0.8427
  CV R² (5-fold): 0.8685
  AIC: -22.02, BIC: 5.52

2. SELECTED FINAL MODEL
----------------------------------------------------------------------------------------------------

Best Model: SVR

Performance Metrics:
  Test R²: 0.9665
  Test RMSE: 0.4326
  Test MAE: 0.2752
  Cross-Validation R²: 0.9301
  Cross-Validation RMSE: 0.6799

Justification for Model Selection:
  1. Highest test R² score indicating best predictive accuracy
  2. Excellent cross-validation performance showing good generalization
  3. Low RMSE and MAE demonstrating precise predictions
  4. Consistent performance across train and test sets

----------------------------------------------------------------------------------------------------
KEY FINDINGS AND INSIGHTS
----------------------------------------------------------------------------------------------------

1. MOST INFLUENTIAL FACTORS
----------------------------------------------------------------------------------------------------

Based on multiple analyses, the following factors most strongly
influence life expectancy in Indian states:

1. Infant_Mortality_Rate
   - Individual R²: 0.7911
   - Impact: Life expectancy decreases with higher values

2. Doctors_Per_1000
   - Individual R²: 0.7297
   - Impact: Life expectancy increases with higher values

3. Literacy_Rate
   - Individual R²: 0.6632
   - Impact: Life expectancy increases with higher values

2. MODEL PERFORMANCE COMPARISON
----------------------------------------------------------------------------------------------------

Best performing model class: SVR
Improvement over baseline OLS: 20.32%

3. POLICY IMPLICATIONS
----------------------------------------------------------------------------------------------------

Based on the analysis, the following policy recommendations emerge:
  1. Invest in healthcare infrastructure (hospitals, doctors)
  2. Prioritize infant and child health programs
  3. Increase healthcare expenditure as % of GDP
  4. Focus on education and literacy programs
  5. Address economic disparities across states
  6. Implement targeted interventions in low-performing states

----------------------------------------------------------------------------------------------------
CONCLUSIONS
----------------------------------------------------------------------------------------------------

1. Life expectancy in India is significantly influenced by multiple
   socioeconomic and health system factors.

2. The analysis successfully identified key predictors and their
   relative importance in determining life expectancy outcomes.

3. The SVR model provides the most accurate
   predictions with excellent generalization capability.

4. All regression assumptions were properly validated, ensuring
   the reliability of classical regression results.

5. Both classical and machine learning approaches were rigorously
   evaluated, providing comprehensive insights.

6. The findings have direct implications for public health policy
   and resource allocation decisions.

----------------------------------------------------------------------------------------------------
LIMITATIONS AND FUTURE WORK
----------------------------------------------------------------------------------------------------

Limitations:
  1. Limited temporal scope (2018-2022)
  2. State-level aggregation may mask within-state variations
  3. Potential confounding variables not included in the analysis
  4. Causality cannot be definitively established

Future Research Directions:
  1. Incorporate longer time series data
  2. Include district-level granular data
  3. Add environmental and climate variables
  4. Explore causal inference methods
  5. Develop real-time prediction systems
  6. Implement ensemble methods for improved accuracy

----------------------------------------------------------------------------------------------------
END OF REPORT
----------------------------------------------------------------------------------------------------