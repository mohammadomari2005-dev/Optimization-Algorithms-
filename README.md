# Optimization Algorithms Project: distribution shift on UNSW-NB15

Five classes are modelled (DoS, Exploits, Fuzzers, Generic, Normal). Reconnaissance is the emerging class.
Analysis, Backdoors, Shellcode and Worms are removed from training and tested only as unseen attacks.

Data files are on the shared Drive, not on GitHub:
https://drive.google.com/drive/folders/13gIJvRKZyqcVFrnQYoD9D4B5EES4cTUS?usp=sharing

## Setup

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Put UNSW-NB15_1.csv to UNSW-NB15_4.csv and NUSW-NB15_features.csv in `data/raw/`,
and the submitted `xgb_optimized.joblib` in `models/`.
Run every command from the project root.

## Check the reported results (does not repeat the searches)

This overwrites files in data, models and results, so use a copy of the project.

    python src/data_loading.py          # only if data/clean_full.parquet is missing
    python src/feature_shift.py
    python run_with_saved_models.py     # about 35 minutes
    python src/run_optimizer_real.py
    python src/baseline_models.py
    python src/plot_comparison.py
    python src/plot_mlp_loss.py
    python src/evaluate_improved_xgb.py --final
    python src/plot_improved_xgb.py
    python src/make_tables.py

## Redo everything, including the searches

Much slower, replaces the saved models and results, and numbers can differ from the report.

    python src/data_loading.py
    python run_all.py

## Folders

| Folder | Contents |
|---|---|
| `src/` | code |
| `data/splits/`, `data/scenarios/`, `data/selected/` | splits and shift scenarios (not on GitHub) |
| `models/` | trained models (not on GitHub) |
| `xai_datasets/` | SHAP tables (not on GitHub) |
| `results/` | scores and plots; report tables are in `results/tables/report_tables.md` |

## Concept drift

Attack and Normal records with the largest `smeansz` exchange labels (15%, 30%, 45% of attack records).
Features and class counts do not change.