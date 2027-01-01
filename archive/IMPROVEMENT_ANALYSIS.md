# XGBoost Optimization and Feature Selection — Improvement Analysis

**Contributor:** Ghadeer (Member 4)  
**Project:** Optimization Algorithms — UNSW-NB15 Multiclass Network Intrusion Detection  
**Branch:** `Ghadeer`  
**Experiment date:** 24 December 2026  
**Status:** Local experiments and final scenario evaluation completed; cross-environment reproduction of the original team PSO result is pending review.

## 1. Executive summary

This work extends the team's existing baseline, Genetic Algorithm (GA) feature selection, and Particle Swarm Optimization (PSO) pipeline. The main contribution is cost-sensitive training at two stages: Random Forest inside the GA feature-selection fitness function and XGBoost during hyperparameter optimization.

The selected improved pipeline is **Weighted GA + Cost-Sensitive XGBoost + Expanded Joint PSO**. It uses 16 of the original 41 features and obtains the following results:

| Metric | Baseline XGBoost | Team PSO (local refit) | Improved XGBoost |
|---|---:|---:|---:|
| Validation macro-F1 | 0.560912 | 0.588408 | **0.655670** |
| Historical test macro-F1 | 0.482741 | 0.541063 | **0.565506** |
| Historical test macro-recall | 0.528852 | 0.571683 | **0.655253** |
| Historical test accuracy | 0.994022 | **0.994080** | 0.993800 |
| Original input features | 41 | **13** | 16 |

Relative to the locally evaluated baseline, historical test macro-F1 improves by approximately 17.15% (8.28 percentage points). Relative to the locally refitted team PSO model, it improves by approximately 4.52% (2.44 percentage points). The final feature subset removes 25 of 41 original features (60.98%).

The improved model achieves the highest macro-F1 among the four locally evaluated models in **11 of 12 held-out evaluation sets**, with a tie on the January emerging-class control. This comparison is descriptive: the scenarios share underlying data and are not independent statistical trials.

**Reproducibility note:** the team's previously recorded PSO validation macro-F1 was 0.624636, not 0.588408. The latter is the score obtained by refitting the saved team hyperparameters locally. Both reference values are retained throughout this report; the cause of the difference has not yet been established.

## 2. Experimental protocol

### 2.1 Dataset and evaluation

| Item | Configuration |
|---|---|
| Dataset | UNSW-NB15 |
| Target | `attack_cat` |
| Training set | 38,777 January records |
| Validation set | 8,381 January records |
| Historical test set | 153,219 January records, natural class proportions |
| Future data | 150,001 February records |
| Known training classes | 9 |
| Emerging class | Reconnaissance, excluded from training and validation |
| Initial features | 41 original features (53 after full preprocessing) |
| Final selected features | 16 original features |
| Primary metric | Macro-F1 |
| Supporting metrics | Accuracy, macro-precision, macro-recall, per-class recall, training time |

The existing preprocessing configuration was reused: StandardScaler for numerical features, one-hot encoding for `proto`, `state`, and `service`, and infrequent-category grouping at 1%. The target and non-feature columns (`attack_cat`, `label`, `stime`, `ltime`, `period`) were excluded.

Preprocessors and models were fitted on training data only. All class weights were computed from training labels only. Validation data was used for feature-subset scoring, PSO objectives and model selection. The final test and scenario files were accessed only for the final evaluation, after freezing the selected configuration. No tuning was performed using their results.

### 2.2 Local environment

| Component | Observed local version |
|---|---|
| Python | 3.14.4 |
| XGBoost | 3.4.1 |
| scikit-learn | 1.9.1 |
| pandas | 2.3.3 for the final experiments |

The original weighting experiment was also run with pandas 3.1.1; changing to pandas 2.3.3 did not change its observed F1 values. This rules out the pandas version change alone as an explanation for the observed reproduction discrepancy. Other dependency versions and machine differences remain to be compared with the team environment.

## 3. Baseline models and selection

The original Member 4 baseline experiments evaluated all 41 input features.

| Model | Validation macro-F1 | Accuracy | Approx. training time (s) |
|---|---:|---:|---:|
| Logistic Regression | 0.4329 | 0.9391 | 2.894 |
| Random Forest | 0.4980 | 0.9487 | **0.416** |
| XGBoost | **0.5609** | **0.9501** | 3.789 |
| MLP | 0.4701 | 0.9442 | 12.696 |

XGBoost was selected as the final classifier because it achieved the best baseline macro-F1. The faster Random Forest was retained as the wrapper classifier inside GA feature selection. The MLP was included as a neural-network baseline; separate neural-network optimization was deferred rather than presented as a completed experiment.

Training times are single-run, machine-dependent measurements of model fitting, not total preprocessing, optimization or inference time. See [BASELINE_ANALYSIS.md](BASELINE_ANALYSIS.md) for the original baseline methodology.

## 4. Improvement 1 — Cost-sensitive XGBoost

### Motivation

The training set is imbalanced. Accuracy alone can conceal poor minority-class detection. To increase the influence of rare classes during training, each sample receives a weight based on the frequency of its class.

For class c, with training class count n_c, total number of training samples N, number of known classes K, and weight exponent alpha:

$$
w_c = \left(\frac{N}{K n_c}\right)^{\alpha},
\qquad
\widetilde{w}_i = \frac{w_{y_i}}{(1/N)\sum_{j=1}^{N} w_{y_j}}.
$$

The normalized weights are passed to XGBoost using `sample_weight`. Alpha = 0 produces the unweighted control; larger alpha increases the relative influence of rare classes. The evaluation metric itself remains the standard, unweighted macro-F1.

### Fixed-parameter alpha sweep

The team's saved PSO hyperparameters and original 13-feature subset were held fixed while alpha was varied. Training and validation were unchanged.

| Alpha | Validation macro-F1 | Accuracy |
|---:|---:|---:|
| 0.00 | 0.588408 | 0.947023 |
| 0.15 | 0.589029 | 0.947262 |
| 0.30 | 0.594287 | 0.948216 |
| 0.45 | 0.601596 | 0.948813 |
| 0.60 | 0.601064 | 0.948097 |
| **0.75** | **0.606117** | **0.948932** |
| 1.00 | 0.603397 | 0.947620 |

The best fixed-parameter alpha is 0.75, improving macro-F1 by 1.77 percentage points (approximately 3.01% relative) over the local unweighted control. Analysis recall improves from 0.1778 to 0.4667, and Backdoors recall from 0.0889 to 0.2444 on validation. These are preliminary validation observations, not test results.

## 5. Improvement 2 — Joint PSO

### Method

The original PSO tunes six XGBoost hyperparameters. Joint PSO adds alpha as a seventh decision variable, optimizing the class weights and the model's hyperparameters simultaneously.

$$
\min_{\theta,\alpha}\; 1-F1_{\mathrm{macro,val}}(\theta,\alpha).
$$

| Decision variable | Search range |
|---|---|
| n_estimators | 50–500, integer |
| max_depth | 3–12, integer |
| learning_rate | 0.01–approximately 0.3162, log scale |
| subsample | 0.5–1.0 |
| colsample_bytree | 0.5–1.0 |
| min_child_weight | 1–10 |
| alpha (Joint PSO only) | 0–1 |

Both algorithms use the same PSO settings within each comparison: inertia 0.7, cognitive and social coefficients 1.5, and PSO seed 42.

| Experiment | Particles | Iterations | Objective calls per method | Original PSO F1 | Joint PSO F1 |
|---|---:|---:|---:|---:|---:|
| Quick | 6 | 5 | 36 | 0.573543 | **0.626765** |
| Full | 10 | 15 | 160 | 0.580158 | **0.630661** |

The full comparison uses the original 13-feature subset. Joint PSO improves macro-F1 by 5.05 percentage points relative to the matching local original-PSO run. Its best alpha is 0.461. The best model requires 334 trees and 4.08 seconds of fitting, compared with 121 trees and 1.24 seconds for the original-PSO winner.

The search budget is equal in terms of objective calls (including initialization). Equal seeds do not imply identical particle trajectories when the number of decision variables changes.

## 6. Improvement 3 — Full-feature PSO ablation study

To separate the role of feature selection from that of cost-sensitive tuning, original and Joint PSO were also run on all 41 features, using 10 particles, 15 iterations and PSO seed 42.

| Feature set | Original PSO F1 | Joint PSO F1 |
|---|---:|---:|
| All 41 features | 0.522891 | 0.609737 |
| Original GA, 13 features | 0.580158 | **0.630661** |

Class weighting improves the local validation result for both feature sets. The selected 13-feature subset outperforms the full feature set under both search strategies in this experiment. This supports retaining feature selection instead of only tuning all available inputs.

![Ablation study](results/improved_xgb/plots/02_ablation_study.png)

## 7. Improvement 4 — Weighted GA

### Method

The GA's binary chromosome, selection, uniform crossover, mutation, elitism and fitness penalty are retained. Only the Random Forest wrapper classifier changes: it is fitted with normalized training-sample weights using alpha = 0.5. This moderate value was chosen for the experiment, rather than assuming the best XGBoost alpha transfers to Random Forest.

The fitness remains:

$$
\mathrm{Fitness}(m)=F1_{\mathrm{macro,val}}(m)-0.05\frac{k}{41},
$$

where k is the number of selected features. The preprocessing is fitted on training data for each feature subset.

| GA setting | Value |
|---|---:|
| Population | 20 |
| Full generations | 25 (plus initial population) |
| Elites | 2 |
| Tournament size | 3 |
| Crossover probability | 0.8 |
| Per-bit mutation probability | 0.05 |
| Random Forest trees | 50 |
| Fitness penalty lambda | 0.05 |
| Full GA seeds | 42, 43, 44 |

### Quick comparison

Both quick runs used three generations, seed 42, and 70 distinct cached chromosome evaluations.

| Metric | Original GA | Weighted GA |
|---|---:|---:|
| Validation macro-F1 (RF) | 0.5225 | **0.5557** |
| Fitness | 0.4993 | **0.5386** |
| Features | 19 | **14** |

### Full comparison

| Seed | Original F1 | Original fitness | Original features | Weighted F1 | Weighted fitness | Weighted features |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.6054 | 0.5895 | 13 | **0.6314** | **0.6107** | 17 |
| 43 | 0.5980 | 0.5797 | 15 | **0.6454** | **0.6259** | 16 |
| 44 | **0.6071** | **0.5913** | 13 | 0.6050 | 0.5879 | 14 |
| Mean | 0.6035 | 0.5868 | 13.67 | **0.6273** | **0.6082** | 15.67 |

| Additional metric | Original GA | Weighted GA |
|---|---:|---:|
| Macro-F1 sample standard deviation | **0.0048** | 0.0205 |
| Total distinct cached evaluations | 1351 | 1339 |
| Total execution time (approx.) | **4.9 min** | 5.3 min |

The weighted method improves mean RF macro-F1 by 2.38 percentage points and mean penalized fitness by about 3.64% relative. It uses slightly fewer distinct evaluations, but selects more features on average and exhibits greater run-to-run variation. The original method wins seed 44. These are important trade-offs rather than evidence that Weighted GA is universally superior.

The comparison uses the same generations, operators and seeds; distinct evaluation counts differ slightly because of caching. The original GA's best feature subset and fitness match those previously recorded by the team.

![GA convergence](results/improved_xgb/plots/03_ga_convergence.png)

### Best weighted subset (seed 43)

The best penalized fitness selects 16 original features:

```text
proto
state
sbytes
sttl
service
dpkts
swin
smeansz
dmeansz
res_bdy_len
djit
is_sm_ips_ports
ct_state_ttl
ct_flw_http_mthd
ct_ftp_cmd
ct_srv_src
```

The 0.6454 GA validation macro-F1 is a **Random Forest** result. It is not interchangeable with the XGBoost results in subsequent sections.

## 8. Improvement 5 — Weighted GA + Joint PSO

To test whether the weighted GA feature subset transfers to XGBoost, Joint PSO was rerun using the 16 features and the same search budget and seed as the preceding 13- and 41-feature experiments.

| Features | Joint PSO validation macro-F1 (seed 42) |
|---|---:|
| All 41 | 0.609737 |
| Original GA, 13 | 0.630661 |
| Weighted GA, 16 | **0.645998** |

The best seed-42 weighted-subset candidate trains in 1.63 seconds, compared with 4.08 seconds for the original-subset Joint PSO candidate. The weighted feature subset therefore improves validation macro-F1 by 1.53 percentage points over the original GA subset in this comparison, at the cost of three extra original features. It also changes the optimal training configuration, so this is a pipeline-level comparison rather than an isolated claim about individual features.

## 9. Improvement 6 — Expanded Joint PSO and stability

Three regularization variables were added to the seven-dimensional Joint PSO search:

| Additional parameter | Search range | Purpose |
|---|---|---|
| gamma | 0–5 | Minimum loss reduction for a tree split |
| reg_alpha | 0–5 | L1 regularization |
| reg_lambda | 0.1–10 | L2 regularization |

The original seven search bounds and the 160-call search budget were retained. On seed 42, the expanded method scores 0.642720, below the seven-variable method's 0.645998. The negative result was preserved; a larger search space does not automatically improve performance.

To avoid selecting the search method based on a single seed, both variants were evaluated with PSO seeds 42, 43 and 44 on the same 16-feature subset. The XGBoost model seed remained fixed at 42.

| PSO seed | Joint PSO (7 variables) | Expanded PSO (10 variables) |
|---:|---:|---:|
| 42 | **0.645998** | 0.642720 |
| 43 | 0.654565 | **0.655670** |
| 44 | 0.635174 | **0.655640** |
| Mean macro-F1 | 0.645246 | **0.651343** |
| Sample standard deviation | 0.009717 | **0.007468** |
| Best macro-F1 | 0.654565 | **0.655670** |
| Worst macro-F1 | 0.635174 | **0.642720** |
| Mean accuracy | 0.948853 | **0.949489** |
| Mean winning-model fit time (s) | **2.323122** | 2.422429 |

Each method receives 3 × 160 objective calls. The expanded method improves mean macro-F1 by 0.61 percentage points and reduces observed standard deviation by approximately 23.1%, with a small increase in fit time. Its mean and worst observed scores support selecting it. Three seeds provide preliminary stability evidence, not a statistical significance claim.

![PSO stability](results/improved_xgb/plots/04_pso_stability.png)

## 10. Frozen final model

The selected candidate is Expanded PSO, search seed 43, trained with the best weighted GA subset from section 7.

| Parameter | Value |
|---|---:|
| n_estimators | 339 |
| max_depth | 7 |
| learning_rate | 0.031 |
| subsample | 0.728 |
| colsample_bytree | 0.878 |
| min_child_weight | 4.17 |
| gamma | 3.3517 |
| reg_alpha | 2.0252 |
| reg_lambda | 3.6651 |
| Class weight exponent alpha | 0.492 |
| Model random seed | 42 |
| PSO random seed | 43 |
| Objective | multi:softprob |
| Tree method | hist |

A new local fit reproduced the exact selected validation macro-F1, 0.655669859559174, before final evaluation. The configuration and validation score are stored in `results/improved_xgb/improved_model_config.json`.

![Optimization performance](results/improved_xgb/plots/01_optimization_performance.png)

## 11. Final evaluation on held-out data

Four configurations were trained on the same local training set: the full-feature baseline, original GA with baseline hyperparameters, original team PSO hyperparameters (local refit), and the frozen improved configuration. They were evaluated with the team's shared metrics function in a separate output directory.

### 11.1 Macro-F1 across all scenarios

| Evaluation set | XGBoost baseline | XGBoost GA | Team PSO (local refit) | Improved XGBoost |
|---|---:|---:|---:|---:|
| Validation | 0.5609 | 0.5913 | 0.5884 | **0.6557** |
| Historical test | 0.4827 | 0.4900 | 0.5411 | **0.5655** |
| Covariate shift | 0.4835 | 0.4706 | 0.5065 | **0.5101** |
| Label shift 20% | 0.5440 | 0.5387 | 0.5561 | **0.5760** |
| Label shift 40% | 0.5530 | 0.5501 | 0.5742 | **0.5998** |
| Normal–attack drift 15% | 0.2833 | 0.2800 | 0.2851 | **0.2908** |
| Normal–attack drift 30% | 0.2109 | 0.2083 | 0.2112 | **0.2154** |
| Normal–attack drift 45% | 0.1585 | 0.1568 | 0.1581 | **0.1599** |
| Random-class drift 15% | 0.2817 | 0.2783 | 0.2838 | **0.2894** |
| Random-class drift 30% | 0.2110 | 0.2091 | 0.2116 | **0.2152** |
| Random-class drift 45% | 0.1604 | 0.1595 | 0.1596 | **0.1624** |
| Emerging class | 0.4125 | 0.4329 | 0.4452 | **0.4614** |
| January emerging-class control | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

The improved model outperforms the local controls on historical test and all shifted sets except the January emerging-class control, where all four closed-set classifiers score zero.

![Scenario performance](results/improved_xgb/plots/05_scenario_heatmap.png)

![Concept drift robustness](results/improved_xgb/plots/06_concept_drift_robustness.png)

Performance still declines substantially as label corruption increases. The improvements do not eliminate concept drift. Macro-F1 can also vary with class prevalence through class precision, so the different label-shift scores should not be interpreted as isolated evidence that increasing the attack share itself improves the model.

### 11.2 Historical test aggregate metrics

| Metric | Baseline | GA | Team PSO (local refit) | Improved |
|---|---:|---:|---:|---:|
| Accuracy | 0.994022 | 0.993702 | **0.994080** | 0.993800 |
| Macro-precision | 0.462364 | 0.479338 | 0.533789 | **0.542660** |
| Macro-recall | 0.528852 | 0.533797 | 0.571683 | **0.655253** |
| Macro-F1 | 0.482741 | 0.490040 | 0.541063 | **0.565506** |

The improved model gains 8.36 percentage points in macro-recall and 2.44 points in macro-F1 compared with the local team PSO refit, while accuracy decreases by approximately 0.028 percentage points. This demonstrates why accuracy alone is insufficient for the highly imbalanced historical test distribution.

### 11.3 Historical test per-class recall

| Attack class | Baseline | GA | Team PSO (local refit) | Improved |
|---|---:|---:|---:|---:|
| Analysis | 0.244444 | 0.377778 | 0.266667 | **0.622222** |
| Backdoors | 0.088889 | 0.133333 | 0.133333 | **0.400000** |
| DoS | 0.073171 | 0.097561 | 0.138211 | **0.170732** |
| Exploits | **0.854785** | 0.821782 | 0.825083 | 0.818482 |
| Fuzzers | **0.914858** | 0.911519 | 0.884808 | 0.908180 |
| Generic | 0.910588 | 0.877647 | **0.920000** | 0.912941 |
| Normal | 0.996458 | 0.996320 | **0.996657** | 0.996095 |
| Shellcode | 0.676471 | 0.588235 | 0.647059 | **0.735294** |
| Worms | 0.000000 | 0.000000 | **0.333333** | **0.333333** |

Compared with the local team PSO refit, Analysis recall increases from 12/45 to 28/45 correct examples, Backdoors from 6/45 to 18/45, DoS from 17/123 to 21/123, and Shellcode from 22/34 to 25/34. Exploits, Generic and Normal recall decrease slightly. Worms has only three historical test examples; its score is therefore especially unstable.

![Per-class recall](results/improved_xgb/plots/07_per_class_recall.png)

The improvements benefit several hard-to-detect minority classes, consistent with the motivation for cost-sensitive learning. However, DoS recall remains low, and the slight decline in Normal recall can imply additional false alarms in the large majority class.

### 11.4 Emerging-class limitation

Reconnaissance was deliberately excluded from training. The normal multiclass XGBoost classifier cannot return a previously unseen class label. The improved overall emerging-set macro-F1 (0.4614) does **not** establish successful detection of Reconnaissance. All four models score zero on the January Reconnaissance-only control. Unknown detection and adaptation with labeled emerging-class examples remain separate project tasks.

## 12. Reproducibility discrepancy: open review item

The original team reference and local refit must not be conflated.

| Configuration | Validation macro-F1 | Historical test macro-F1 |
|---|---:|---:|
| Team PSO (original recorded results) | 0.624636 | 0.539884 |
| Team PSO (same saved parameters, local refit) | 0.588408 | 0.541063 |
| Improved XGBoost (local) | **0.655670** | **0.565506** |

Using the higher original validation reference, the improved model is still approximately 3.10 percentage points higher on validation and 2.56 percentage points higher on historical test. However, these are cross-environment comparisons and must be treated cautiously. The local four-model evaluation is the controlled comparison available in this contribution; independent recreation in the team's environment is still required.

The recorded best parameters in `results/pso_xgb_best_params.json` match the corresponding best row in the team's `results/pso_xgb_evaluations.csv`. The full-feature baseline, original GA + XGBoost and original GA best subset were reproduced locally. The cause of the original optimized-model discrepancy is not known. A change from pandas 3.1.1 to 2.3.3 did not change the local unweighted result. Differences in XGBoost, other dependencies, training data ordering or machine/runtime details remain hypotheses, not verified causes.

### Verification requested from the team

1. Compare the actual Python, XGBoost, NumPy, pandas, scikit-learn, SciPy and PyArrow versions used in both runs.
2. Compare training and validation file fingerprints and ordered data-content fingerprints.
3. Refit the original team model via the original `xgb_common.train_bundle()` using the saved feature list and exact best parameters.
4. If the original trusted model artifact is available, evaluate it on the same validation data and compare its outputs.
5. Independently recreate the frozen improved model using the same environment and data, without further tuning on test data.
6. Record the findings and resolve the discrepancy before treating the improved configuration as the team's official replacement model.

The original team files and results are retained. This contribution does not silently overwrite the existing champion, the downstream XAI datasets, or the existing scenario tables.

## 13. Reproduction commands

Run from the repository root with the shared raw data, generated split files and scenario files available, and the virtual environment activated. The experiment scripts operate on the existing shared preprocessing and configuration helpers.

```cmd
python src\experiment_weighted_xgb.py
python src\experiment_joint_pso.py
python src\experiment_joint_pso_full.py
python src\experiment_all_features_pso.py
python src\experiment_weighted_ga.py quick original
python src\experiment_weighted_ga.py quick weighted
python src\experiment_weighted_ga.py full original
python src\experiment_weighted_ga.py full weighted
python src\experiment_weighted_ga_pso.py
python src\experiment_expanded_pso.py
python src\experiment_pso_stability.py
```

The stability script reuses the saved seed-42 results and stores completed additional seed runs separately. Only regenerate these runs as necessary to verify the experiment; do not use test results to select a new model.

For the frozen final model:

```cmd
python src\evaluate_improved_xgb.py
python src\evaluate_improved_xgb.py --final
python src\plot_improved_xgb.py
```

The first command verifies the validation score exactly. The `--final` mode evaluates the preselected configurations on the historical set and scenarios; run it only after the validation check succeeds. The plotting script consumes existing CSV outputs without retraining.

If the scenario files are absent, generate them using the project's existing four scenario scripts before final evaluation. Raw data and generated model files are not intended for Git tracking.

### Main output files

| File or directory | Purpose |
|---|---|
| `results/weighted_xgb_validation*.csv` | Fixed-parameter alpha sweep |
| `results/joint_pso_experiment.csv` | Quick PSO comparison |
| `results/joint_pso_full_experiment.csv` | Full original vs Joint PSO |
| `results/all_features_pso_experiment.csv` | All-feature PSO comparison |
| `results/ga_weighting/` | Separate original/weighted GA outputs, histories and subsets |
| `results/weighted_ga_pso_experiment.csv` | Weighted GA + Joint PSO |
| `results/expanded_pso_experiment.csv` | Expanded search, seed 42 |
| `results/pso_stability/` | Additional seed trials and stability summaries |
| `results/improved_xgb/improved_model_config.json` | Frozen final parameters and features |
| `results/improved_xgb/validation_results.csv` | Local validation metrics |
| `results/improved_xgb/scenario_results.csv` | Detailed final metrics per model and scenario |
| `results/improved_xgb/scenario_summary.csv` | Final scenario comparison |
| `results/improved_xgb/plots/` | Seven report-ready figures |
| `models/xgb_improved_weighted.joblib` | Local improved trained bundle (not committed) |

The improved model bundle uses its own preprocessing and label-encoder keys, as defined in `evaluate_improved_xgb.py`. Any integration with the team's existing `xgb_common.predict()` or SHAP pipeline requires an explicit compatibility adaptation and regeneration of the model-dependent XAI outputs. No such downstream replacement is claimed here.

## 14. Limitations and conclusion

- The GA wrapper uses Random Forest while the final classifier is XGBoost; better wrapper fitness does not guarantee better XGBoost performance. Its transfer was evaluated explicitly.
- The weighted GA is less stable than the original GA across the three observed seeds and uses more features on average.
- Expanded PSO performed worse at seed 42, but better on mean validation macro-F1 across three seeds. The limited number of seeds does not establish statistical significance.
- Repeated exploration of the same validation set can produce optimistic model-selection scores. The held-out evaluation is reported separately.
- Rare-class sample sizes are small; individual-class recall should be interpreted with their support.
- Scenario datasets are related and concept-drift scenarios use simulated label corruption; the reported results do not establish universal robustness in production.
- The original team PSO reproduction discrepancy is unresolved. The team should reproduce both the original and improved configurations before merging or replacing the official model.
- Neural-network optimization and replacement of the existing XAI pipeline are outside the completed scope of this contribution.

The evidence supports the proposed weighted GA and cost-sensitive Joint PSO pipeline as a promising improvement: it improves macro-F1 and minority-class recall on the local held-out data while using fewer original features than the full model. The appropriate next step is independent team reproduction and integration review, rather than tuning on the already evaluated test or scenario files.
