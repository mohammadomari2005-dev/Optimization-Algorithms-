"""Task 22: build the report tables from the saved results (no training).

Run after all experiments. Writes CSV files to results/tables/ and every table
as Markdown in results/tables/report_tables.md, ready to paste into the report.

Tables:
  1  overall performance on the historical test window (test_old_full)
  2  scenario-specific evaluation (accuracy, macro-F1, rare/emerging-class recall)
  3  per-class recall on the historical test window
  4  best hyperparameters of the tuned models
  5  emerging class: unknown detection and update with labeled examples
  5c removed rare classes tested as unseen attacks
  6  optimization algorithms: GA vs PSO vs SA, and GD vs SGD vs Newton
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "tables"

N_GA = len(pd.read_csv(RES / "ga_best_features.csv"))   # number of GA features

MODELS = {   # name in results.csv -> name in the report
    "XGBoost baseline": "Original model (all 41 features)",
    "XGBoost GA features": f"GA features ({N_GA}), default settings",
    "XGBoost optimized": "Optimized model (GA features + PSO)",
    "XAI retrained": "XAI-based retrained model",
    "XAI optimized": "XAI-based optimized model",
}
SCENARIOS = {  # file name -> (shift type, description)
    "covariate_shift": ("P(X) shift", "covariate shift (ct_dst_src_ltm)"),
    "label_shift_20": ("P(Y) shift", "20% attacks"),
    "label_shift_40": ("P(Y) shift", "40% attacks"),
    "concept_drift_swap_15": ("P(Y|X) concept drift", "15% of attack records swapped"),
    "concept_drift_swap_30": ("P(Y|X) concept drift", "30% of attack records swapped"),
    "concept_drift_swap_45": ("P(Y|X) concept drift", "45% of attack records swapped"),
    "concept_drift_randomclass_15": ("P(Y|X) concept drift", "15% of all labels flipped to a random class"),
    "concept_drift_randomclass_30": ("P(Y|X) concept drift", "30% of all labels flipped to a random class"),
    "concept_drift_randomclass_45": ("P(Y|X) concept drift", "45% of all labels flipped to a random class"),
    "concept_drift_normalattack_15": ("P(Y|X) concept drift", "15% of all labels flipped Normal <-> attack"),
    "concept_drift_normalattack_30": ("P(Y|X) concept drift", "30% of all labels flipped Normal <-> attack"),
    "concept_drift_normalattack_45": ("P(Y|X) concept drift", "45% of all labels flipped Normal <-> attack"),
    "emerging_class": ("Emerging class", "February incl. Reconnaissance"),
}


def md(df, digits=3):
    """DataFrame -> Markdown table (no extra package needed)."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.to_numpy()]
    return "\n".join(lines)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    results = pd.read_csv(RES / "results.csv")
    summary = pd.read_csv(RES / "scenario_table.csv")
    sections = []

    # numbers used in the titles, read from the results instead of typed by hand
    rows_of = summary.drop_duplicates("scenario").set_index("scenario")["rows"]
    n_test = rows_of["test_old_full"]
    n_recon = rows_of["emerging_class_january_control"]
    val_f1 = summary[summary["scenario"] == "val"].set_index("model")["macro_f1"]

    # 1. overall, historical test window
    t1 = results[(results["scenario"] == "test_old_full") & results["model"].isin(MODELS)]
    t1 = t1.set_index("model").loc[list(MODELS)]
    t1 = pd.DataFrame({"Model": t1.index.map(MODELS), "Accuracy": t1["accuracy"].values,
                       "Precision (macro)": t1["precision"].values,
                       "Recall (macro)": t1["recall"].values, "Macro-F1": t1["macro_f1"].values})
    sections.append(("Table 1. Overall performance on the historical test window "
                     f"(January, {n_test:,} records, natural class mix)", t1))

    # 2. scenario-specific
    rows = []
    for file, (kind, desc) in SCENARIOS.items():
        for model, label in MODELS.items():
            r = summary[(summary["scenario"] == file) & (summary["model"] == model)].iloc[0]
            rows.append({"Scenario": kind, "Setting": desc, "Model": label,
                         "Accuracy": r["accuracy"], "Macro-F1": r["macro_f1"],
                         "Rare/emerging-class recall": r["rare_or_emerging_recall"]})
    t2 = pd.DataFrame(rows)
    sections.append(("Table 2. Scenario-specific evaluation. Rare/emerging-class recall = "
                     "Reconnaissance recall for the emerging class; empty elsewhere, because the "
                     "rare classes were removed from the training data", t2))

    # 3. per-class recall, historical test window
    test = results[(results["scenario"] == "test_old_full") & results["model"].isin(MODELS)]
    test = test.set_index("model").loc[list(MODELS)]
    rec = [c for c in test.columns if c.startswith("recall_") and test[c].notna().any()]
    t3 = test[rec].T
    t3.columns = [MODELS[m] for m in t3.columns]
    t3.insert(0, "Class", [c.replace("recall_", "") for c in t3.index])
    sections.append(("Table 3. Per-class recall on the historical test window", t3))

    # 4. hyperparameters
    xgb = json.load(open(RES / "pso_xgb_best_params.json"))
    xai = json.load(open(RES / "pso_xai_best_params.json"))
    base = {"n_estimators": 50, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1}
    t4 = pd.DataFrame({
        "Hyperparameter": list(base),
        "PSO search range": [str(xgb["search_space"][k]) + (" (log10)" if k == "learning_rate" else "")
                             for k in base],
        "Original / XAI retrained (default)": [base[k] for k in base],
        "Optimized model": [xgb["params"][k] for k in base],
        "XAI-based optimized model": [xai["params"][k] for k in base],
    }, dtype=object)
    t4.loc[len(t4)] = ["Validation macro-F1", "", f"{val_f1['XGBoost baseline']:.3f} / {val_f1['XAI retrained']:.3f}",
                       round(xgb["val_macro_f1"], 3), round(xai["val_macro_f1"], 3)]
    sections.append(("Table 4. Best hyperparameters (PSO: 10 particles, 15 iterations, "
                     "w=0.7, c1=c2=1.5, objective = 1 - validation macro-F1)", t4.astype(str)))

    # 5. emerging class
    unk = pd.read_csv(RES / "unknown_detection.csv")
    upd = pd.read_csv(RES / "emerging_update.csv")
    t5a = pd.DataFrame({"Model": unk["model"],
                        "Validation records flagged": unk["val_flag_rate"].map("{:.0%}".format),
                        "Threshold": unk["threshold"],
                        "Reconnaissance flagged (recall)": unk["unknown_recall"],
                        "Known records flagged": unk["known_flagged"],
                        "Precision of 'unknown'": unk["unknown_precision"]})
    sections.append(("Table 5a. Emerging class, detection as unknown (highest class probability "
                     "below a threshold chosen on validation)", t5a))
    t5b = upd.rename(columns={"model": "Model", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
                              "Reconnaissance_recall": "Reconnaissance recall",
                              "Reconnaissance_precision": "Reconnaissance precision"})
    sections.append((f"Table 5b. Emerging class after adding {n_recon:,} labeled January "
                     "Reconnaissance records and retraining (tested on February). "
                     "Before: Reconnaissance recall 0", t5b))

    rare = pd.read_csv(RES / "rare_unseen.csv")
    t5c = rare.rename(columns={"model": "Model", "unseen_class": "Unseen class",
                               "records": "February records",
                               "flagged_unknown": "Flagged as unknown (recall)",
                               "mostly_predicted_as": "Mostly predicted as"})
    sections.append(("Table 5c. Removed rare classes tested as unseen attacks (February); "
                     "threshold flags 5% of known validation records", t5c))

    # 6. optimization algorithms
    fs = pd.read_csv(RES / "fs_compare_summary.csv")
    t6a = pd.DataFrame({"Method": fs["method"],
                        "Fitness (mean ± std)": [f"{m:.3f} ± {s:.3f}" for m, s in
                                                 zip(fs["fitness_mean"], fs["fitness_std"])],
                        "Val macro-F1": fs["f1_mean"], "Val accuracy": fs["accuracy_mean"],
                        "Features": fs["features_mean"].round(1).astype(str),
                        "Evaluations to near best": fs["evals_to_near_best_mean"].round().astype(int),
                        "Seconds per run": fs["seconds_mean"].round().astype(int),
                        "Subset similarity (Jaccard)": fs["subset_similarity_jaccard"]})
    sections.append(("Table 6a. Feature selection: GA vs PSO vs SA, 5 seeds, "
                     "450 fitness evaluations each", t6a))
    opt = pd.read_csv(RES / "optimizer_comparison_ga_selected.csv")
    t6b = opt[["method", "iterations", "final_train_loss", "time_sec", "val_accuracy",
               "val_macro_f1"]].rename(columns={
        "method": "Method", "iterations": "Iterations / epochs", "final_train_loss": "Final train loss",
        "time_sec": "Seconds (this machine)", "val_accuracy": "Val accuracy", "val_macro_f1": "Val macro-F1"})
    sections.append(("Table 6b. GD vs SGD vs Newton's method, softmax logistic regression", t6b))

    # 7. GA settings experiments
    ga = pd.read_csv(RES / "ga_experiments_summary.csv")
    t7 = ga.rename(columns={"experiment": "Experiment", "pop_size": "Population",
                            "crossover": "Crossover rate", "mutation": "Mutation rate",
                            "runs": "Runs", "fitness_mean": "Fitness (mean)",
                            "fitness_std": "Fitness (std)", "f1_mean": "Val macro-F1",
                            "features_mean": "Features"})
    sections.append(("Table 7. GA settings, one changed at a time, same number of "
                     "fitness evaluations", t7))

    # 8. tuned Random Forest against tuned XGBoost, same features, PSO and budget
    rf = pd.read_csv(RES / "rf_scenario_summary.csv")
    both = pd.concat([rf, summary[summary["model"].isin(["XGBoost GA features", "XGBoost optimized"])]])
    sets = {"val": "Validation", "test_old_full": "Test (January)", "covariate_shift": "Covariate shift",
            "label_shift_40": "Label shift 40%", "concept_drift_swap_45": "Swap drift 45%",
            "emerging_class": "Emerging class"}
    t8 = (both[both["scenario"].isin(sets)].pivot(index="model", columns="scenario", values="macro_f1")
          [list(sets)].rename(columns=sets).reset_index().rename(columns={"model": "Model"}))
    rfp = json.load(open(RES / "pso_rf_best_params.json"))["params"]
    sections.append((f"Table 8. Random Forest vs XGBoost on the {N_GA} GA features, default and tuned with "
                     f"the same PSO (macro-F1). Tuned Random Forest: {rfp}", t8))

    text = ["# Report tables (generated by src/make_tables.py)\n"]
    for i, (title, df) in enumerate(sections, 1):
        df.to_csv(OUT / f"table_{title.split('.')[0].split()[-1]}.csv", index=False)
        text += [f"**{title}**\n", md(df), ""]
    (OUT / "report_tables.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))