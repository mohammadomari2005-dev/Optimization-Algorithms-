# Optimization Project

Data files are on the shared Drive, not on GitHub.

Data (Google Drive): https://drive.google.com/drive/folders/13gIJvRKZyqcVFrnQYoD9D4B5EES4cTUS?usp=sharing

## Current version: 5 classes

- Classes used for training: **Normal, DoS, Exploits, Fuzzers, Generic**. Attack types under 1% of the training data (Analysis, Backdoors, Shellcode, Worms) are removed and saved in `data/rare_classes.parquet`. Reconnaissance is still the emerging class.
- 32,125 hidden duplicate rows (identical after dropping IPs, ports and time) are removed.
- Best model: XGBoost with 12 GA features and PSO settings, macro-F1 **0.732** on the January test set (all 41 features, default settings: 0.715).
- Do not compare these scores with the earlier nine-class results. They were measured on a different task.
- All tables: `results/tables/report_tables.md`. Explanations: `Project.ipynb`.

### Run everything

```bash
python src/data_loading.py
python run_all.py              # about 4.5 hours, stops at the first error
python run_all.py ga_run       # continue from a step
```

---

## Data and Scenarios: Guide for the Team (Tasks 1 to 5)

This file explains the part of the project covering **Tasks 1 to 5**: the data, the preprocessing, the old/new split, and the four shift scenarios. It tells you how to run everything on your laptop and which files each later task should use. Feature selection (Tasks 6 and 7) is done separately and is not part of this guide.

Dataset: UNSW-NB15. Target column: `attack_cat` (10 classes in the raw data: Normal plus 9 attacks; 5 are used for training).

---

## 1. Setup on your laptop

### 1.1 Get the code

```bash
git clone <repo-url>
cd Optimization-Algorithms-
git switch main
```

### 1.2 Create the environment and install packages

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (the prompt should start with (.venv))
pip install -r requirements.txt
```

This installs everything the project needs, including `xgboost` and `shap`. `pandas` is kept below version 3, because `scenario_covariate.py` fails on pandas 3.

### 1.3 Put the raw data in place

`data/` is **not in Git** (it is in `.gitignore`), so everyone downloads the data once. Download UNSW-NB15 from the shared Google Drive (link above) or the official UNSW Canberra page, and put these 5 files in `data/raw/`:

```text
data/raw/UNSW-NB15_1.csv
data/raw/UNSW-NB15_2.csv
data/raw/UNSW-NB15_3.csv
data/raw/UNSW-NB15_4.csv
data/raw/NUSW-NB15_features.csv
```

Note the spelling: **NUSW** in the features file name.

### 1.4 Hardware

About 8 GB of RAM is comfortable. `data_loading.py` loads 2.5 million rows, so close other programs while it runs. If you see `ArrayMemoryError`, it ran out of memory: close everything and run it again.

---

## 2. Run order (from the project root)

Always run the scripts from the **project root** (the folder that contains `config.py`), with `(.venv)` active:

| Step | Command | Takes (rough) | Creates |
|---|---|---|---|
| 1 | `python src/data_loading.py` | 1 to 3 min | `data/clean_full.parquet` |
| 2 | `python src/split_data.py` | seconds | prints the split table only |
| 3 | `python src/sample_data.py` | under 1 min | `data/splits/*.parquet`, `data/rare_classes.parquet` |
| 4 | `python src/preprocess.py` | seconds | `models/preprocessor.joblib` |
| 5 | `python src/scenario_covariate.py` | under 1 min | `data/scenarios/covariate_shift.parquet` |
| 6 | `python src/scenario_label_shift.py` | seconds | `label_shift_20`, `label_shift_40` |
| 7 | `python src/scenario_concept_drift.py` | seconds | six `concept_drift_*` files |
| 8 | `python src/scenario_concept_drift_swap.py` | seconds | three `concept_drift_swap_*` files (needs step 7) |
| 9 | `python src/scenario_emerging.py` | seconds | `emerging_class`, `emerging_class_january_control` |
| 10 | `python src/scenario_summary.py` | 1 to 2 min | `results/scenario_comparison.csv`, `results/scenario_class_proportions.csv` |

`sample_data.py` imports the split function from `split_data.py`, so keep both files. Running `split_data.py` alone only prints counts and saves nothing.

---

## 3. What each folder contains

| Folder | What is in it |
|---|---|
| `data/raw/` | The original CSVs (not in Git) |
| `data/clean_full.parquet` | All cleaned rows (2,027,290 rows, 46 columns) |
| `data/rare_classes.parquet` | The four rare attack types, not used for training. `period` is `old` (January) or `new` (February) |
| `data/splits/` | The training, validation and test files, **all 41 features** |
| `data/scenarios/` | The four shift scenarios, **all 41 features** |
| `models/` | The saved preprocessor (`.joblib`) |
| `results/` | CSV tables for the report |
| `xai_datasets/` | Reserved for the SHAP tables |

### Files in `data/splits/`

| File | Rows | What it is |
|---|---|---|
| `train.parquet` | 37,469 | January training set (Normal capped at 30,000) |
| `val.parquet` | 7,976 | January validation set (Normal capped at 6,500). **Use for tuning** |
| `test_old_full.parquet` | 151,937 | January test set, natural class proportions. **Use for final results** |
| `new.parquet` | 149,999 | February data (the "future"), natural proportions, includes Reconnaissance |
| `held_out.parquet` | 1,395 | January Reconnaissance, never used in training |

### Files in `data/scenarios/`

| File | Rows | What changes |
|---|---|---|
| `covariate_shift.parquet` | 50,000 | Feature values (P(X)); class proportions unchanged |
| `label_shift_20.parquet`, `label_shift_40.parquet` | about 20,000 | Class proportions (P(Y)); 20% and 40% attacks |
| `concept_drift_randomclass_15/30/45.parquet` | 50,000 | Labels flipped to a random other class (P(Y\|X)) |
| `concept_drift_normalattack_15/30/45.parquet` | 50,000 | Labels flipped between Normal and attack (P(Y\|X)) |
| `concept_drift_swap_15/30/45.parquet` | 50,000 | Attack and Normal records exchange labels (P(Y\|X)); class counts unchanged |
| `emerging_class.parquet` | 149,999 | February including Reconnaissance (unseen class) |
| `emerging_class_january_control.parquet` | 1,395 | January Reconnaissance, a control set |

In the concept drift files, `attack_cat` is the **flipped** label (the one to evaluate against) and `attack_cat_orig` is the true label before flipping.

---

## 4. The rules everyone must follow

1. **Never use `label`, `stime`, `ltime` or `period` as features.** `label` tells the answer directly (leakage). The preprocessor already excludes them.
2. **Fit anything that learns (scaler, encoder, feature selection, model, hyperparameter search) on `train` only.** Tune on `val`.
3. **Never use `test_old_full` or any scenario file for training, feature selection or tuning.** They are only for evaluation.
4. **Final tables in the report use `test_old_full` and the scenario files.** The capped `val` is for working only. (The capped `test_old` was deleted on purpose, so there is one historical score per model.)
5. **Report macro-F1 and per-class recall, not just accuracy.** About 99% of the historical test set is Normal, so accuracy is always high.
6. **Use the same `scenario` names in `results/results.csv`**: the file name without `.parquet` (for example `covariate_shift`, `label_shift_40`, `test_old_full`).

---

## 5. How to load data and preprocess it

The files hold **raw values** (words in `proto`, `state`, `service`; unscaled numbers). A model needs the saved preprocessor first.

```python
import joblib, pandas as pd

pre = joblib.load("models/preprocessor.joblib")       # fitted on train only
train = pd.read_parquet("data/splits/train.parquet")
val = pd.read_parquet("data/splits/val.parquet")

X_train, y_train = pre.transform(train), train["attack_cat"]
X_val, y_val = pre.transform(val), val["attack_cat"]
```

This gives 53 columns (41 features after scaling and one-hot encoding).

### Evaluating on a scenario

```python
test = pd.read_parquet("data/scenarios/covariate_shift.parquet")
X_test, y_test = pre.transform(test), test["attack_cat"]
```

Never call `fit` or `fit_transform` on a validation, test or scenario file. Only `transform`.

### Saving results

`src/evaluate.py` writes one row per call to `results/results.csv`:

```python
from evaluate import evaluate
row, cm = evaluate(y_test, model.predict(X_test), model="rf_baseline", scenario="covariate_shift")
```

`evaluate.py` saves to the project's `results/results.csv` from any folder. Rerunning a model on the same scenario replaces its old row instead of adding a duplicate.

---

## 6. What each upcoming task needs from this part

| Task | What it needs | Which files and code |
|---|---|---|
| **8. Compare classifiers** | Train on `train`, compare on `val` | `data/splits/` + `preprocessor.joblib` |
| **9, 10. Hyperparameter optimization** | Objective = 1 − macro-F1 on `val`, using the chosen classifier | `data/splits/train` and `val`, `preprocessor.joblib` |
| **11. Evaluate on the historical test and the four scenarios** | Final numbers, evaluated once | `test_old_full` and the files in `data/scenarios/` |
| **12. SGD vs Adam vs RMSprop (or GD, SGD, Newton)** | Same data for each optimizer | `train` and `val` (capped files) |
| **13. GA vs PSO vs SA at the same budget** | A fixed number of evaluations per method | Needs the GA code from the feature-selection part |
| **14, 15. SHAP / LIME** | Explain the tuned model | `data/splits/`, `preprocessor.joblib` |
| **16, 17. SHAP table, saved in `xai_datasets/`** | One row per record, one SHAP column per original feature, plus the label. Sum the SHAP values of the one-hot columns of `proto`, `state` and `service` back to one value each | `preprocessor.joblib` (column names via `get_feature_names_out()`) |
| **18, 19. Retrain on the SHAP table and tune again** | Fit on SHAP values from `train`, tune on SHAP values from `val` | Same train/val, SHAP computed with the model trained on `train` only |
| **20. Evaluate on the four scenarios** | SHAP values for each scenario file, computed with the **same trained model** (never refit on future data). For Reconnaissance, report detection as unknown and performance after adding labeled examples | `data/scenarios/`; `held_out` as a control |
| **21. Discussion** | What helps and what does not | `results/scenario_comparison.csv` |
| **22. Report tables** | Baseline, optimized, XAI-retrained, XAI-optimized, per scenario | `results/results.csv` filtered by `scenario` |
| **23, 24. Discussion and submission** | Dataset description and scenario method | `results/*.csv`, `scenarios_guide.md` |

If the feature-selection work later produces a reduced set of columns, it will need its own preprocessor. Never use `preprocessor.joblib` on files that have fewer columns: it fails with a "columns are missing" error.

### SHAP tips

- SHAP on all 37,469 training rows with a Random Forest is slow. Use a documented stratified subset (the project text allows this), and say its size in the report.
- Tree models: `shap.TreeExplainer` is much faster than the generic explainers.

---

## 7. Important numbers and limits

| Fact | Detail |
|---|---|
| Periods | January 22 = old; February 18 = new; the biggest gap between records is about 26 days |
| Duplicates removed | 480,632 exact duplicate rows, then 32,125 rows that became identical after dropping IPs, ports and time |
| Training attack share | about 19.9% (Normal capped at 30,000) |
| Historical test attack share | about 1.0% (`test_old_full`, natural) |
| Feature counts | 41 features → 53 columns after preprocessing |
| Emerging class | Reconnaissance (absent from train, val, test_old and all scenarios except `emerging_class`) |
| Removed classes | Analysis, Backdoors, Shellcode and Worms (17 to 209 training rows each) |
| Weakest class | DoS: F1 0.29 on `test_old_full` with the best model |

Because training uses an attack-heavy mix and the test set is natural, expect **lower attack precision on `test_old_full`** than you saw during tuning. This is expected and honest, not a bug.

---

## 8. Common problems

| Problem | Cause and fix |
|---|---|
| `ImportError: Unable to find a usable engine` | `pip install pyarrow` |
| `ModuleNotFoundError: No module named 'sklearn'` | `pip install scikit-learn` |
| `FileNotFoundError` for a data file | Check that the files are in `data/raw/` and that you ran the scripts in the order above, from the project root |
| `ArrayMemoryError` | Out of RAM: close other programs and rerun |
| A script ends instantly with no output | The file was not saved (white dot on the VS Code tab), or the `if __name__ == "__main__":` block is missing |
| Terminal shows `:` or `(press RETURN)` after a Git command | Git's pager is open: press `q` |
| Git pull says files would be overwritten | Commit or stash your own changes first. Commit new files straight away, because untracked files can be lost when switching branches |

---

## 9. Feature selection (Tasks 6 and 7)

Done in `ga_experiments.py` (seven GA settings, three seeds each) and `ga_run.py` (final run with the best setting). Both use the capped `train` and `val` only. The 12 selected features are in `results/ga_best_features.csv`.

## 10. Scripts in this part

| Script | Purpose |
|---|---|
| `data_loading.py` | Load, name columns, clean labels, fill blank FTP/HTTP fields with 0, remove duplicates, drop IPs and ports, remove duplicates again |
| `split_data.py` | 70/15/15 split of January (stratified), hold out Reconnaissance |
| `sample_data.py` | Set the rare classes aside, cap Normal in train and val, sample February, drop val and test rows that also appear in train |
| `preprocess.py` | Scaler plus one-hot encoder fitted on train (41 features) |
| `feature_shift.py` | KS test between January and February Normal traffic |
| `scenario_covariate.py` | Weighted sampling on `ct_dst_src_ltm` (z-score weights, within each class) |
| `scenario_label_shift.py` | Resample to 20% and 40% attacks, keeping the attack mix |
| `scenario_concept_drift.py` | Flip 15/30/45% of labels in two modes |
| `scenario_concept_drift_swap.py` | Exchange labels between attacks and Normal, class counts unchanged |
| `scenario_emerging.py` | Save February with Reconnaissance, and the January control |
| `scenario_summary.py` | Comparison tables of every scenario against January |
| `check_infrequent.py` | Share of rare categories in January vs February |
