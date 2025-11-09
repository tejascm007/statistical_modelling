# QUICK START GUIDE
## AAT Project: Life Expectancy Prediction

---

## 🚀 Getting Started in 5 Minutes

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Navigate to Scripts Directory
```bash
cd AAT_Project/scripts
```

### Step 3: Run All Analyses
```bash
python run_all.py
```

That's it! The analysis will run automatically and generate all outputs.

---

## 📁 What Gets Generated?

### After running, you'll have:

#### 1. Visualizations (24 plots)
Location: `AAT_Project/visualizations/`
- 01-07: Phase 1 exploratory and regression analysis
- 08-16: Phase 1 validation and diagnostics
- 17-19: Phase 2 feature selection
- 20-22: Phase 2 ML models
- 23-24: Final model comparison

#### 2. Analysis Results (CSV files)
Location: `AAT_Project/outputs/`
- Simple and multiple regression results
- Assumption check results
- Bootstrap statistics
- Cross-validation results
- Feature selection results
- Model comparison metrics

#### 3. Final Reports
Location: `AAT_Project/reports/`
- Comprehensive analysis report (TXT and MD)
- Best model selection justification

---

## 🎯 Key Files to Review

### Must Read:
1. `reports/FINAL_COMPREHENSIVE_REPORT.txt` - Complete analysis summary
2. `visualizations/23_final_model_comparison.png` - Model performance
3. `outputs/final_model_comparison.csv` - Detailed metrics

---

## ⏱️ Expected Runtime

- **Full Analysis**: 5-10 minutes
- **Individual Phase**: 30-90 seconds
- **Report Generation**: < 5 seconds

---

## 📞 Quick Reference

### Most Important Scripts:
- `run_all.py` - Execute everything
- `generate_final_report.py` - Create summary report

### Most Important Outputs:
- Final comprehensive report
- Model comparison visualizations
- Feature importance plots

---

**Ready to start? Just run: `python run_all.py`**
