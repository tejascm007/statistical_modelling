"""
MASTER EXECUTION SCRIPT
Run all phases of the AAT project sequentially

This script executes all analysis phases in the correct order:
- Phase 1: EDA, OLS Regression, Assumption Checks, Bootstrap & CV
- Phase 2: Feature Selection, ML Models, Final Model Selection
- Report Generation

Author: AAT Project Team
Date: November 2025
"""

import subprocess
import sys
import time
from datetime import datetime

def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80 + "\n")

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print_header(f"RUNNING: {description}")
    print(f"Script: {script_name}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    start_time = time.time()
    
    try:
        # Run the script
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=True,
            text=True,
            check=True
        )
        
        # Print output
        print(result.stdout)
        if result.stderr:
            print("Warnings/Errors:")
            print(result.stderr)
        
        elapsed_time = time.time() - start_time
        print(f"\n[ok] Completed successfully in {elapsed_time:.2f} seconds")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error running {script_name}:")
        print(e.stdout)
        print(e.stderr)
        elapsed_time = time.time() - start_time
        print(f"\nFailed after {elapsed_time:.2f} seconds")
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error: {str(e)}")
        return False

def main():
    """Main execution function"""
    print_header("AAT PROJECT - MASTER EXECUTION SCRIPT")
    print("This script will run all analysis phases sequentially.")
    print("Estimated total time: 5-10 minutes")
    print("\nPhases:")
    print("  Phase 1a: Exploratory Data Analysis")
    print("  Phase 1b: OLS Regression Models")
    print("  Phase 1c: Assumption Checks")
    print("  Phase 1d: Bootstrap & Cross-Validation")
    print("  Phase 2a: Feature Selection")
    print("  Phase 2b: Machine Learning Models")
    print("  Phase 2c: Final Model Selection")
    print("  Phase 3:  Report Generation")
    
    input("\nPress Enter to start...")
    
    overall_start = time.time()
    
    # Define all scripts in execution order
    scripts = [
        ("phase1_eda.py", "Phase 1a: Exploratory Data Analysis"),
        ("phase1_ols_regression.py", "Phase 1b: OLS Regression Models"),
        ("phase1_assumption_checks.py", "Phase 1c: Assumption Checks"),
        ("phase1_bootstrap_cv.py", "Phase 1d: Bootstrap & Cross-Validation"),
        ("phase2_feature_selection.py", "Phase 2a: Feature Selection"),
        ("phase2_ml_models.py", "Phase 2b: Machine Learning Models"),
        ("phase2_final_model_selection.py", "Phase 2c: Final Model Selection"),
        ("generate_final_report.py", "Phase 3: Report Generation")
    ]
    
    results = []
    
    # Execute each script
    for script, description in scripts:
        success = run_script(script, description)
        results.append((description, success))
        
        if not success:
            print_header("EXECUTION FAILED")
            print(f"The script '{script}' failed to complete.")
            print("Please check the error messages above.")
            print("\nCompleted phases:")
            for desc, status in results:
                status_symbol = "[ok]" if status else "✗"
                print(f"  {status_symbol} {desc}")
            return
        
        time.sleep(1)  # Brief pause between scripts
    
    # Summary
    overall_time = time.time() - overall_start
    
    print_header("EXECUTION COMPLETE - ALL PHASES SUCCESSFUL")
    print("Summary of completed phases:\n")
    
    for desc, status in results:
        status_symbol = "[ok]" if status else "✗"
        print(f"  {status_symbol} {desc}")
    
    print(f"\nTotal execution time: {overall_time:.2f} seconds ({overall_time/60:.2f} minutes)")
    
    print("\nGenerated Outputs:")
    print("  📊 Visualizations: 24 plots in ../visualizations/")
    print("  📄 Analysis Results: Multiple CSV files in ../outputs/")
    print("  📝 Final Report: ../reports/FINAL_COMPREHENSIVE_REPORT.txt")
    print("  📝 Markdown Report: ../reports/FINAL_COMPREHENSIVE_REPORT.md")

    

if __name__ == "__main__":
    main()
