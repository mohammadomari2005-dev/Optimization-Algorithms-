# Adaptation to Data Distribution Shifts and Emerging Classes Using Optimization Algorithms and XAI

Optimization Algorithms course project on UNSW-NB15 (network intrusion detection).
Team: Mohammad, Tala, Menna, Ghadeer, Deyaa.

**Start with `Project.ipynb`.** It explains every step of the project, shows the core code of each
script and the saved results, and runs in seconds without retraining anything.

Five classes are modelled (DoS, Exploits, Fuzzers, Generic, Normal). Reconnaissance is the emerging
class. Analysis, Backdoors, Shellcode and Worms are removed from training and tested as unseen attacks.

## Setup

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Data, trained models and SHAP tables are on the shared Drive, not on GitHub:
https://drive.google.com/drive/folders/13gIJvRKZyqcVFrnQYoD9D4B5EES4cTUS?usp=sharing

## Running

- **Read the results:** open `Project.ipynb` from the project folder and run all cells.
- **Rerun everything:** put `UNSW-NB15_1.csv` to `UNSW-NB15_4.csv` and `NUSW-NB15_features.csv` in
  `data/raw/`, then run from the project folder:

      python src/data_loading.py
      python run_all.py              # about 4 hours; python run_all.py <step> continues from a step

  or set `RUN_PIPELINE = True` in the notebook. Rerunning replaces the saved models and results;
  scores can differ slightly between computers (XGBoost and data-loading details), usually by less than 0.01 macro-F1 and at most about 0.02.

## Folders

| Folder | Contents |
|---|---|
| `Project.ipynb` | The whole project: explanations, core code and results |
| `src/` | The scripts of the pipeline, run in order by `run_all.py` |
| `results/` | Scores, plots, and the report tables in `results/tables/report_tables.md` |
| `data/`, `models/`, `xai_datasets/` | Splits and scenarios, trained models, SHAP tables (on the Drive) |
| `archive/` | Earlier and side experiments that are not part of the final pipeline (see `archive/README.md`) |
| `report/` | The report |

## Concept drift

The attack and Normal records with the largest `smeansz` exchange labels (15%, 30% or 45% of the
attack records). Features and class counts do not change.
