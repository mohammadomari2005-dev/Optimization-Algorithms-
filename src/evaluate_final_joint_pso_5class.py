"""Evaluate the frozen five-class Joint PSO winner on the official scenarios.

Place in check-2/src and run using venv-tala310 from the project root.
Does not perform optimization. Does not modify shared results or team models.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
from sklearn.preprocessing import LabelEncoder

import xgb_common as xc


FEATURES = [
    "sbytes", "dbytes", "sttl", "sloss", "dpkts", "dtcpb", "smeansz",
    "dmeansz", "synack", "ct_ftp_cmd", "ct_srv_src", "ct_src_dport_ltm"
]
KNOWN_CLASSES = {"DoS", "Exploits", "Fuzzers", "Generic", "Normal"}

SCENARIOS = {
    "val": "Validation",
    "test_old_full": "Historical test",
    "covariate_shift": "Covariate shift",
    "label_shift_20": "Label shift 20%",
    "label_shift_40": "Label shift 40%",
    "concept_drift_swap_15": "Concept drift 15%",
    "concept_drift_swap_30": "Concept drift 30%",
    "concept_drift_swap_45": "Concept drift 45%",
    "emerging_class": "Emerging class",
    "emerging_class_january_control": "Emerging-class control",
}


def metrics(y_true, y_pred):
    # Same macro averaging convention as the team's evaluate.py.
    labels = sorted(set(y_true) | set(y_pred))
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_cls, r_cls, f_cls, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    row = dict(accuracy=accuracy_score(y_true, y_pred),
               precision=p, recall=r, macro_f1=f, rows=len(y_true))
    for lab, pc, rc, fc, n in zip(labels, p_cls, r_cls, f_cls, support):
        row.update({f"precision_{lab}": float(pc), f"recall_{lab}": float(rc),
                    f"f1_{lab}": float(fc), f"support_{lab}": int(n)})
    return row


def plot_results(comparison, path):
    pink, lavender, ink, muted, grid, bg = (
        "#C34F83", "#8577BE", "#292534", "#6E6979", "#E9E5EC", "#FCFAFD"
    )
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "figure.facecolor": bg, "axes.facecolor": bg,
        "text.color": ink, "axes.labelcolor": ink,
        "xtick.color": muted, "ytick.color": ink, "grid.color": grid,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "legend.frameon": False
    })

    # Validation is a selection set, already shown in the first figure.
    # The all-Reconnaissance control is shown in the footnote rather than
    # dominating the score scale.
    labels = [s for s in SCENARIOS if s not in ("val", "emerging_class_january_control")]
    table = comparison.set_index("scenario").loc[labels]
    pos = np.arange(len(table))[::-1]

    fig, (ax, values) = plt.subplots(
        1, 2, figsize=(13, 6.9), gridspec_kw={"width_ratios": [3.0, 1.4]}
    )
    fig.subplots_adjust(left=.22, right=.97, bottom=.17, top=.75, wspace=.05)
    fig.text(.055, .95, "Robustness under distribution shift",
             fontsize=20, fontweight="bold", va="top")
    fig.text(.055, .89,
             "Five-class closed-set evaluation | frozen Joint PSO vs saved team PSO | Macro-F1",
             fontsize=10.5, color=muted, va="top")

    for i, (s, row) in enumerate(table.iterrows()):
        y = pos[i]
        a, b = float(row.team_macro_f1), float(row.joint_macro_f1)
        ax.hlines(y, min(a, b), max(a, b), lw=2, color="#C9C1D2", zorder=1)
        ax.scatter(a, y, color=lavender, s=76, edgecolor=bg, lw=.8, zorder=3,
                   label="Team PSO (saved)" if i == 0 else None)
        ax.scatter(b, y, color=pink, marker="D", s=68, edgecolor=bg, lw=.8, zorder=3,
                   label="Joint PSO (new)" if i == 0 else None)
        values.text(.15, y, f"{100*a:.2f}%", ha="center", va="center", color=lavender)
        values.text(.49, y, f"{100*b:.2f}%", ha="center", va="center", color=pink,
                    fontweight="semibold")
        values.text(.86, y, f"{row.delta_macro_f1_pp:+.2f}",
                    ha="center", va="center",
                    color="#357C79" if row.delta_macro_f1_pp > 0 else ink,
                    fontweight="semibold")

    ax.set_yticks(pos, [SCENARIOS[s] for s in labels])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-.65, len(table)-.35)
    ax.grid(axis="x", color=grid, lw=.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Macro-F1")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.055), fontsize=10,
              ncol=2, borderaxespad=0)

    values.set_xlim(0, 1)
    values.set_ylim(ax.get_ylim())
    values.axis("off")
    for x, text in [(0.15, "Team"), (.49, "Joint"), (.86, "Δ (pp)")]:
        values.text(x, len(table)-.05, text, color=muted, ha="center", va="bottom",
                    fontsize=10, fontweight="bold")

    control = comparison.loc[comparison.scenario.eq("emerging_class_january_control")].iloc[0]
    fig.text(.055, .063,
             f"All-Reconnaissance control: team {100*control.team_macro_f1:.2f}%, "
             f"Joint {100*control.joint_macro_f1:.2f}% Macro-F1. "
             "The five-class classifier has no Reconnaissance output; its recall is zero.",
             fontsize=9.5, color=muted)
    fig.text(.055, .033,
             "No threshold, feature or hyperparameter changes were made using these test scores.",
             fontsize=9.5, color=muted)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.23)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=xc.RESULTS / "xgb_scenario_summary.csv",
                        help="Unchanged team's saved-model scenario table")
    parser.add_argument("--reference-model", default="XGBoost optimized")
    args = parser.parse_args()

    exp = xc.RESULTS / "experiments_5class"
    out = exp / "final_evaluation"
    plots = exp / "discussion_plots"
    model_path = xc.MODELS / "joint_pso_5class_final.joblib"
    results_path = out / "joint_pso_scenario_results.csv"
    compare_path = out / "joint_pso_vs_team.csv"
    config_path = out / "frozen_joint_pso_config.json"
    plot_path = plots / "04_distribution_shift.png"

    # Intentionally refuse to overwrite an existing final evaluation.
    for p in (model_path, results_path, compare_path, config_path, plot_path):
        if p.exists():
            raise FileExistsError(f"Existing final artifact: {p}. Preserve it before any rerun.")

    if list(xc.SELECTED_FEATURES) != FEATURES:
        raise ValueError("Selected features/order differ from the completed Joint PSO run.")

    best = pd.read_csv(exp / "joint_pso_best_runs.csv")
    selection = best.loc[best.experiment.eq("Joint PSO")]
    if len(selection) != 1:
        raise ValueError("Expected one frozen Joint PSO winner.")
    selection = selection.iloc[0]
    params = {
        "n_estimators": int(selection["n_estimators"]),
        "max_depth": int(selection["max_depth"]),
        "learning_rate": float(selection["learning_rate"]),
        "subsample": float(selection["subsample"]),
        "colsample_bytree": float(selection["colsample_bytree"]),
        "min_child_weight": float(selection["min_child_weight"])
    }
    alpha = float(selection["alpha"])
    expected = float(selection["macro_f1"])

    # Verify compatibility of the report reference *before* touching test data.
    report = pd.read_csv(args.reference)
    reference = report.loc[report.model.eq(args.reference_model)].copy()
    reference = reference.loc[reference.scenario.isin(SCENARIOS)]
    if reference.scenario.duplicated().any():
        raise ValueError("Duplicate team reference scenario rows.")
    if set(reference.scenario) != set(SCENARIOS):
        raise ValueError(
            "Team reference lacks required scenarios. Use the unchanged latest-work report CSV."
        )
    reference = reference.set_index("scenario")
    reference_val = float(reference.loc["val", "macro_f1"])
    with (xc.RESULTS / "pso_xgb_best_params.json").open(encoding="utf-8") as f:
        official_val = float(json.load(f)["val_macro_f1"])
    if not np.isclose(reference_val, official_val, rtol=0, atol=1e-6):
        raise ValueError("The reference table does not match the saved team PSO validation score.")

    # Explicit paths: do not include alternative, obsolete concept drift scenarios.
    data = Path(xc.config.DATA_DIR)
    paths = {"val": data / "splits/val.parquet",
             "test_old_full": data / "splits/test_old_full.parquet"}
    paths.update({s: data / "scenarios" / f"{s}.parquet"
                  for s in SCENARIOS if s not in paths})
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing evaluation input(s): " + ", ".join(missing))

    if "rows" in reference.columns:
        for scenario, path in paths.items():
            reported = reference.loc[scenario, "rows"]
            if pd.notna(reported):
                actual = pq.ParquetFile(path).metadata.num_rows
                if actual != int(reported):
                    raise ValueError(
                        f"Report row count mismatch for {scenario}: "
                        f"{actual} vs {int(reported)}. Verify scenario inputs."
                    )

    train = xc.read_split("train")
    val = xc.read_split("val")
    y_train = train[xc.LABEL]
    y_val = val[xc.LABEL]
    if set(y_train) != KNOWN_CLASSES or set(y_val) != KNOWN_CLASSES:
        raise ValueError("Expected the official five-class train and validation splits.")

    pre = xc.build_pre(FEATURES)
    X_train = pre.fit_transform(train[FEATURES])
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_train)
    counts = y_train.value_counts()
    class_weights = (len(y_train) / (len(counts) * counts)) ** alpha
    weights = y_train.map(class_weights).to_numpy(dtype=float)
    weights /= weights.mean()

    model = xc.make_xgb(params)
    started = time.perf_counter()
    if alpha == 0:
        model.fit(X_train, y_encoded)
    else:
        model.fit(X_train, y_encoded, sample_weight=weights)
    training_time = time.perf_counter() - started

    def predict(df):
        X = pre.transform(df[FEATURES])
        return encoder.inverse_transform(model.predict(X).astype(int))

    pred_val = predict(val)
    reproduced = f1_score(y_val, pred_val, average="macro", zero_division=0)
    print(f"Expected validation Macro-F1:   {expected:.12f}")
    print(f"Reproduced validation Macro-F1: {reproduced:.12f}")
    if not np.isclose(reproduced, expected, rtol=0, atol=1e-6):
        raise RuntimeError("Validation did not reproduce the frozen winner; test evaluation stopped.")

    out.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    xc.MODELS.mkdir(parents=True, exist_ok=True)
    config = {"method": "Joint PSO", "params": params, "alpha": alpha,
              "features": FEATURES, "validation_macro_f1": reproduced,
              "training_time_s": training_time,
              "search_seed": 42, "particles": 10, "iterations": 15,
              "selection_scope": "validation only"}
    # Save the frozen candidate before testing, separately from team artifacts.
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    joblib.dump({"model": model, "preprocessor": pre, "encoder": encoder,
                 "features": FEATURES, "config": config}, model_path)

    rows = []
    for scenario in SCENARIOS:
        if scenario == "val":
            frame, prediction = val, pred_val
        else:
            frame = pd.read_parquet(paths[scenario])
            prediction = predict(frame)
        if "rows" in reference.columns and pd.notna(reference.loc[scenario, "rows"]):
            if len(frame) != int(reference.loc[scenario, "rows"]):
                raise ValueError(f"Report row count mismatch for {scenario}; verify scenario inputs.")
        row = metrics(frame[xc.LABEL], prediction)
        rows.append({"model": "Joint PSO 5-class", "scenario": scenario, **row})
        print(f"{scenario:32} rows={len(frame):7}  macro-F1={row['macro_f1']:.6f}", flush=True)

    evaluation = pd.DataFrame(rows)
    evaluation.to_csv(results_path, index=False)
    comp = evaluation[["scenario", "macro_f1", "rows"]].rename(
        columns={"macro_f1": "joint_macro_f1"}
    )
    comp["team_macro_f1"] = comp.scenario.map(reference.macro_f1)
    comp["delta_macro_f1_pp"] = 100 * (comp.joint_macro_f1 - comp.team_macro_f1)
    comp.to_csv(compare_path, index=False)
    plot_results(comp, plot_path)
    print("\nComparison with the saved team PSO reference:")
    print(comp[["scenario", "team_macro_f1", "joint_macro_f1", "delta_macro_f1_pp"]]
          .to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nNew files:")
    for p in (config_path, model_path, results_path, compare_path, plot_path):
        print(p)
    print("No shared result CSV or existing team model was modified.")


if __name__ == "__main__":
    main()
