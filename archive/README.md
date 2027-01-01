# Archive

Work that is **not part of the final pipeline** (`run_all.py`, `Project.ipynb`), kept for reference.
Most of it was written for the earlier nine-class version of the project, so the numbers in these
files are not comparable with the final five-class results, and the scripts are not maintained
(some paths may no longer match).

| File | Author | What it is |
|---|---|---|
| `BASELINE_ANALYSIS.md` | Ghadeer | Write-up of the baseline model comparison (nine classes) |
| `IMPROVEMENT_ANALYSIS.md` | Ghadeer | Write-up of the cost-sensitive XGBoost experiments (nine classes) |
| `scripts/experiment_*.py` | Ghadeer | Class-weighted XGBoost, weighted GA, joint and expanded PSO, PSO stability |
| `scripts/evaluate_improved_xgb.py`, `plot_improved_xgb.py` | Ghadeer | Final evaluation and plots of the improved XGBoost |
| `scripts/shap_real.py` | Deyaa | First SHAP prototype on a Random Forest, with timing |
| `scripts/feature_shift.py` | Tala | First KS test between January and February, replaced by `src/shift_tests.py` |
| `scripts/feature_engineering.py` | Tala | Byte and packet ratio features (not used in the final pipeline) |
| `scripts/check_*.py` | Tala | Checks of the training file, rare categories and train/test duplicates |
| `scripts/exploration/` | Menna, Deyaa | First look at the raw files (columns, classes, dates) |
| `scripts/run_with_saved_models.py` | Tala | Reran the drift and emerging-class steps with saved models, during the switch to five classes |
| `results/` | Ghadeer, Tala | Outputs of the scripts above |
