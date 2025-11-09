# AAT Project: Predicting Life Expectancy in India
## Statistical Analysis and Machine Learning Approach

---

## 📋 Project Overview

This project analyzes health and economic indicators across Indian states (2018-2022) to predict life expectancy using classical statistical methods and machine learning algorithms. The analysis aligns with **UN Sustainable Development Goals (SDGs)**, particularly:

- **SDG 3**: Good Health and Well-being
- **SDG 1**: No Poverty  
- **SDG 10**: Reduced Inequalities

---

## 📁 Project Structure

```
AAT_Project/
├── data/
│   └── india_health_economic_indicators.csv
├── scripts/
│   ├── phase1_eda.py
│   ├── phase1_ols_regression.py
│   ├── phase1_assumption_checks.py
│   ├── phase1_bootstrap_cv.py
│   ├── phase2_feature_selection.py
│   ├── phase2_ml_models.py
│   ├── phase2_final_model_selection.py
│   ├── generate_final_report.py
│   └── run_all.py
├── outputs/
│   └── (Generated CSV files with analysis results)
├── visualizations/
│   └── (Generated plots and figures)
└── reports/
    └── (Final comprehensive reports)
```

---

## 📊 Dataset Information

**Source**: India Health and Economic Indicators (2018-2022)  
**Data Authority**: MOSPI, RBI, and other government agencies

### Dataset Characteristics:
- **Observations**: 175 (35 states/UTs × 5 years)
- **Target Variable**: Life Expectancy (years)
- **Features**: 9 predictor variables

### Features:
1. GDP Per Capita (INR)
2. Healthcare Expenditure (% of GDP)
3. Literacy Rate (%)
4. Infant Mortality Rate (per 1000 live births)
5. Unemployment Rate (%)
6. Hospital Beds Per 1000 population
7. Doctors Per 1000 population
8. Urbanization Rate (%)
9. Poverty Rate (%)

---

## 🔬 Methodology

### Phase 1: Classical Regression Analysis

#### 1.1 Exploratory Data Analysis (EDA)
- Distribution analysis of all variables
- Correlation analysis
- Outlier detection
- Time trend analysis
- State-wise comparisons

#### 1.2 OLS Regression Models
- **Simple Linear Regression**: Individual feature analysis
- **Multiple Linear Regression**: Combined model with all features
- Coefficient estimation and interpretation

#### 1.3 Assumption Checks
- **Multicollinearity**: Variance Inflation Factor (VIF) analysis
- **Heteroscedasticity**: Breusch-Pagan and White tests
- **Normality**: Shapiro-Wilk, Jarque-Bera, Kolmogorov-Smirnov tests
- **Independence**: Durbin-Watson test for autocorrelation

#### 1.4 Estimator Validation
- **Bootstrap Analysis**: 1000 iterations for empirical sampling distribution
- **Cross-Validation**: 5-fold and 10-fold CV
- Comparison with theoretical OLS values

### Phase 2: Model Selection & Comparative Evaluation

#### 2.1 Feature Selection
- **Stepwise Selection**: Forward selection using AIC and BIC
- **LASSO Regression**: L1 regularization for feature selection
- **Ridge Regression**: L2 regularization for coefficient shrinkage

#### 2.2 Machine Learning Models
- **Decision Tree Regressor**: Non-linear relationships, interpretable
- **Random Forest**: Ensemble method, feature importance
- **Support Vector Regression (SVR)**: Kernel-based approach
- **XGBoost**: Gradient boosting, state-of-the-art performance

#### 2.3 Model Evaluation
- **Metrics**: RMSE, MAE, R², Adjusted R², AIC, BIC
- **Cross-Validation**: 5-fold CV for all models
- **Comparison**: Train vs test performance analysis

---

## 🚀 How to Run

### Option 1: Run All Phases (Recommended)

```bash
cd AAT_Project/scripts
python run_all.py
```

This will execute all phases sequentially and generate all outputs.

### Option 2: Run Individual Phases

```bash
# Phase 1a: EDA
python phase1_eda.py

# Phase 1b: OLS Regression
python phase1_ols_regression.py

# Phase 1c: Assumption Checks
python phase1_assumption_checks.py

# Phase 1d: Bootstrap & CV
python phase1_bootstrap_cv.py

# Phase 2a: Feature Selection
python phase2_feature_selection.py

# Phase 2b: ML Models
python phase2_ml_models.py

# Phase 2c: Final Model Selection
python phase2_final_model_selection.py

# Generate Final Report
python generate_final_report.py
```

---

## 📦 Required Libraries

```python
pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
scipy
xgboost
```

### Installation:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels scipy xgboost
```

---

## 📈 Generated Outputs

### Visualizations (24 plots):
1. Distribution plots for all variables
2. Correlation heatmap
3. Box plots for outlier detection
4. Pairplot of key variables
5. Time trends analysis
6. Life expectancy by state
7. Scatter plots: relationships with life expectancy
8. Simple regression comparison
9. MLR coefficients with confidence intervals
10. Actual vs predicted plots
11. VIF analysis
12. Comprehensive diagnostic plots
13. Assumptions summary
14. Bootstrap distributions
15. Bootstrap vs theoretical comparison
16. Bootstrap Q-Q plots
17. Stepwise selection progression
18. Regularization comparison (OLS, LASSO, Ridge)
19. LASSO path
20. ML models comparison
21. Feature importance comparison
22. Actual vs predicted (all ML models)
23. Final model comparison
24. CV scores distribution

### Analysis Results (CSV files):
- Simple regression results
- MLR coefficients
- VIF analysis
- Assumption check results
- Bootstrap statistics
- Cross-validation summary
- LASSO coefficients
- Ridge coefficients
- Stepwise selection summary
- ML models comparison
- Feature importance scores
- K-fold CV results
- Final model comparison

### Reports:
- Comprehensive final report (TXT and MD formats)
- Best model selection justification

---

## 🎯 Key Findings

### Most Influential Factors (based on analysis):
1. **Healthcare Infrastructure**: Hospital beds and doctors per capita
2. **Infant Mortality Rate**: Strong negative correlation
3. **Healthcare Expenditure**: Positive impact on life expectancy
4. **Literacy Rate**: Significant positive association
5. **Economic Development**: GDP per capita shows positive relationship

### Best Performing Model:
The analysis identifies the best model based on:
- Highest test R² score
- Excellent cross-validation performance
- Low RMSE and MAE
- Balance between accuracy and interpretability

---

## 💡 Policy Implications

Based on the analysis, key policy recommendations include:
1. **Increase healthcare infrastructure** investment
2. **Prioritize infant and child health** programs
3. **Enhance healthcare expenditure** as % of GDP
4. **Focus on education** and literacy initiatives
5. **Address economic disparities** across states
6. **Implement targeted interventions** in low-performing regions

---

## 📝 SDG Alignment

This project contributes to achieving the following SDG targets:

### SDG 3: Good Health and Well-being
- **Target 3.4**: Reduce premature mortality from NCDs
- **Target 3.8**: Achieve universal health coverage

### SDG 1: No Poverty
- Understanding poverty-health relationships
- Informing poverty reduction strategies

### SDG 10: Reduced Inequalities
- Identifying health inequality drivers
- State-level disparity analysis

---

## 🔍 Model Performance Summary

All models are evaluated on:
- **R² Score**: Proportion of variance explained
- **RMSE**: Root Mean Square Error (lower is better)
- **MAE**: Mean Absolute Error (lower is better)
- **Cross-Validation**: 5-fold CV for generalization assessment
- **AIC/BIC**: Information criteria for model selection (where applicable)

---

## 📊 Statistical Rigor

### Assumption Validation:
✅ Linearity checked via residual plots  
✅ Independence verified via Durbin-Watson test  
✅ Homoscedasticity tested via Breusch-Pagan and White tests  
✅ Normality assessed via multiple tests  
✅ Multicollinearity evaluated via VIF  

### Validation Methods:
✅ Bootstrap resampling (1000 iterations)  
✅ K-fold cross-validation (5-fold and 10-fold)  
✅ Train-test split (80-20)  
✅ Multiple performance metrics  

---

## 🎓 Academic Relevance

This project demonstrates:
- **Statistical foundations**: Classical regression theory
- **Machine learning applications**: Modern ML algorithms
- **Rigorous validation**: Bootstrap and cross-validation
- **Real-world impact**: Policy-relevant findings
- **Reproducible research**: Complete code and documentation

---

## 👥 Usage Guidelines

### For Students:
1. Run the master script to generate all results
2. Review each visualization to understand patterns
3. Read the comprehensive report for detailed findings
4. Use the analysis for presentation preparation

### For Researchers:
1. Modify features or target variables as needed
2. Adjust model hyperparameters in respective scripts
3. Add new models to the comparison framework
4. Extend analysis with additional validation methods

### For Policymakers:
1. Focus on the final report for key insights
2. Review feature importance for priority areas
3. Consider state-level variations in planning
4. Use predictions for resource allocation

---

## 🔄 Future Enhancements

Potential extensions:
1. Include longer time series (pre-2018 data)
2. Add district-level granular analysis
3. Incorporate environmental variables
4. Explore causal inference methods
5. Develop real-time prediction dashboard
6. Implement ensemble methods

---

## 📧 Contact & Support

For questions or issues:
1. Review the comprehensive report
2. Check individual script outputs
3. Verify all dependencies are installed
4. Ensure data file is in correct location

---

## ⚖️ License & Attribution

**Data Source**: Indian government agencies (MOSPI, RBI)  
**Analysis Framework**: Original implementation  
**Educational Use**: Permitted with attribution  

---

## 🏆 Project Completion Checklist

✅ Phase 1: Classical Regression & Validation  
✅ Phase 2: Feature Selection & ML Models  
✅ Comprehensive assumption checks  
✅ Bootstrap and cross-validation  
✅ Model comparison and selection  
✅ Final report generation  
✅ Complete documentation  
✅ SDG alignment documented  

---

**Project Status**: ✅ COMPLETE  
**Last Updated**: November 2025  
**Version**: 1.0

---

## 🙏 Acknowledgments

- MOSPI and RBI for data availability
- Statsmodels and scikit-learn communities
- Academic advisors and peer reviewers

---

*This project was completed as part of the Applied Analytics Term (AAT) coursework.*
