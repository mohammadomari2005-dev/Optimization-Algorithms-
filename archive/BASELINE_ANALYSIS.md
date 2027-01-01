# Baseline Model Evaluation and Selection

## 1. Objective

The objective of this stage is to establish baseline classification performance using all available features of the UNSW-NB15 dataset and identify a computationally efficient classifier for Genetic Algorithm (GA) feature selection.

Four classification models were evaluated:

- Logistic Regression (LR)
- Random Forest (RF)
- Extreme Gradient Boosting (XGBoost)
- Multi-Layer Perceptron (MLP)

The comparison considers both predictive performance and computational efficiency.

## 2. Experimental Setup

| Configuration | Value |
|---|---|
| Dataset | UNSW-NB15 |
| Classification Task | Multiclass Attack Classification |
| Target Variable | `attack_cat` |
| Training Samples | 38,777 |
| Validation Samples | 8,381 |
| Original Features | 41 |
| Processed Features | 53 |
| Known Classes | 9 |
| Random Seed | 42 |
| Feature Selection | None (Full Feature Set) |

The Reconnaissance class was excluded from the training and validation datasets to support future emerging-class experiments.

All models were trained using the same training dataset and evaluated using the same validation dataset to ensure consistency.

The preprocessing pipeline was fitted exclusively on the training dataset and subsequently applied to the validation dataset to prevent data leakage.

## 3. Data Preprocessing

The preprocessing pipeline includes:

- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- Grouping infrequent categorical values using a minimum frequency of 0.01.
- Exclusion of target and non-feature columns.
- Label encoding for XGBoost target compatibility.

The following columns were excluded from the input features:

`label`, `stime`, `ltime`, `attack_cat`, `period`

The categorical features are:

`proto`, `state`, `service`

## 4. Baseline Model Configurations

### 4.1 Logistic Regression

| Hyperparameter | Value |
|---|---|
| Maximum Iterations | 1000 |
| Random State | 42 |

Logistic Regression serves as a linear classification baseline.

### 4.2 Random Forest

| Hyperparameter | Value |
|---|---|
| Number of Trees | 50 |
| Random State | 42 |
| Parallel Processing | All Available CPU Cores |

Random Forest provides a nonlinear ensemble-based baseline and supports efficient model training.

### 4.3 XGBoost

| Hyperparameter | Value |
|---|---|
| Boosting Rounds | 50 |
| Maximum Depth | 6 |
| Learning Rate | 0.1 |
| Objective | multi:softprob |
| Evaluation Metric | mlogloss |
| Tree Method | hist |
| Random State | 42 |
| Parallel Processing | All Available CPU Cores |

XGBoost represents a gradient boosting approach that progressively minimizes the classification objective.

### 4.4 Multi-Layer Perceptron

| Hyperparameter | Value |
|---|---|
| Input Features | 53 |
| Hidden Layers | (64, 32) |
| Output Classes | 9 |
| Activation Function | ReLU |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Batch Size | 256 |
| Maximum Epochs | 100 |
| Random State | 42 |

The MLP provides a neural network baseline for comparison with traditional machine learning models.

## 5. Evaluation Metrics

All models were evaluated using the shared `evaluate()` function.

The evaluation metrics include:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Per-Class Precision
- Per-Class Recall
- Confusion Matrix
- Training Time (measured separately)

Macro F1-score was selected as the primary performance metric because the dataset is highly imbalanced.

Unlike accuracy, Macro F1 assigns equal importance to each class, providing a more informative assessment of minority-class classification performance.

## 6. Experimental Results

### 6.1 Overall Validation Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Training Time (s) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9391 | 0.4631 | 0.4275 | 0.4329 | 2.894 |
| Random Forest | 0.9487 | 0.5154 | 0.4888 | 0.4980 | **0.416** |
| XGBoost | **0.9501** | **0.6284** | **0.5487** | **0.5609** | 3.789 |
| MLP | 0.9442 | 0.4835 | 0.4657 | 0.4701 | 12.696 |

XGBoost achieved the highest predictive performance across all four aggregate classification metrics.

Random Forest achieved the shortest measured training time while maintaining competitive classification performance.

MLP required the longest training time and did not outperform either tree-based ensemble model under the current experimental configuration.

![Overall Performance](results/plots/overall_performance.png)

![Macro F1 Ranking](results/plots/macro_f1_ranking.png)

### 6.2 Computational Efficiency

Random Forest required approximately 0.416 seconds for training, compared with 3.789 seconds for XGBoost and 12.696 seconds for MLP.

Under the measured configurations:

- XGBoost required approximately 9.1 times the training time of Random Forest.
- MLP required approximately 30.5 times the training time of Random Forest.

These differences become particularly important when models must be trained repeatedly during feature selection.

![Training Time Comparison](results/plots/training_time_comparison.png)

## 7. Minority-Class Performance

The dataset exhibits substantial class imbalance, with Normal traffic representing the majority of validation samples.

Although all models achieved accuracy above 93%, their ability to classify minority attack categories remained limited.

### Per-Class Recall

| Attack Class | LR | RF | XGBoost | MLP |
|---|---:|---:|---:|---:|
| Analysis | 4.44% | 15.56% | **24.44%** | 17.78% |
| Backdoors | 2.22% | 0.00% | **4.44%** | 0.00% |
| DoS | 8.87% | **9.68%** | **9.68%** | 7.26% |
| Exploits | 80.72% | **86.82%** | 85.83% | 84.84% |
| Fuzzers | 90.64% | 90.97% | **91.30%** | 88.29% |
| Generic | 80.00% | 85.65% | **86.82%** | 84.94% |
| Normal | 99.68% | **99.69%** | 99.68% | **99.69%** |
| Shellcode | 18.18% | 51.52% | **66.67%** | 36.36% |
| Worms | 0.00% | 0.00% | **25.00%** | 0.00% |

XGBoost demonstrated stronger minority-class classification performance, particularly for Analysis and Shellcode attacks.

However, Backdoors, DoS, and Worms remain challenging categories.

The Worms validation class contains only four samples. Therefore, its recall should be interpreted cautiously.

These results demonstrate why accuracy alone is insufficient for evaluating intrusion detection systems on imbalanced datasets.

![Per-Class Recall Heatmap](results/plots/per_class_recall_heatmap.png)

## 8. MLP Optimization and Convergence Analysis

The MLP was trained using the Adam optimizer for a maximum of 100 epochs.

The training loss decreased from approximately 0.475 to 0.118, representing a reduction of approximately 75%.

The loss curve demonstrates:

- Rapid initial learning.
- Gradual improvement during later epochs.
- Relatively stable optimization behavior.
- No observed divergence or severe oscillations.

However, the model reached the maximum number of iterations before satisfying the convergence criterion, resulting in a `ConvergenceWarning`.

Additional training may further reduce the training loss, but improved validation performance is not guaranteed.

Since validation loss was not recorded during training, overfitting cannot be determined from the training loss curve alone.

The original MLP configuration is retained as a baseline for future optimization experiments.

![MLP Training Loss](results/plots/mlp_loss_curve.png)

## 9. Multi-Objective Analysis and Pareto Optimality

Model selection can be formulated as a multi-objective optimization problem involving two competing objectives:

1. Maximizing Macro F1-score.
2. Minimizing training time.

A model is considered dominated if another model achieves equal or better classification performance with equal or lower training time, while strictly improving at least one objective.

Based on the current experimental results:

| Model | Pareto Status |
|---|---|
| Logistic Regression | Dominated |
| Random Forest | Non-Dominated |
| XGBoost | Non-Dominated |
| MLP | Dominated |

Random Forest and XGBoost form the observed Pareto Front.

Random Forest represents the computationally efficient solution, whereas XGBoost represents the higher-performance solution.

![Pareto Front](results/plots/pareto_front.png)

## 10. Genetic Algorithm Fitness Classifier Selection

Random Forest is selected as the preliminary fitness classifier for Genetic Algorithm feature selection.

Although XGBoost achieved a higher Macro F1-score, Random Forest provides a favorable balance between classification performance and computational efficiency.

The selection is justified by:

- The shortest measured training time among the evaluated models.
- Competitive Macro F1-score.
- Ability to capture nonlinear feature interactions.
- Support for parallel training.
- Lower expected computational cost during repeated fitness evaluations.
- Non-dominated status in the observed Pareto analysis.

### Estimated Computational Cost

Assuming 500 independent model training operations:

| Model | Estimated Training Time |
|---|---:|
| Logistic Regression | 24.12 minutes |
| Random Forest | 3.47 minutes |
| XGBoost | 31.58 minutes |
| MLP | 105.80 minutes |

These estimates represent model training time only and exclude preprocessing, prediction, fitness calculation, and GA operations.

The selected fitness function is:

`Fitness = Macro F1 - λ × (Selected Features / Total Features)`

This formulation balances classification performance against feature subset size.

Random Forest will be used to guide the feature selection process, while XGBoost remains a strong candidate for subsequent classification experiments.

The effectiveness of the selected feature subset must be evaluated experimentally, as features selected using Random Forest may not necessarily be optimal for other classifiers.

## 11. Reproducibility

The baseline experiments can be reproduced from the project root using:

```bash
python src/data_loading.py
python src/sample_data.py
python src/preprocess.py
python src/baseline_models.py
```

All four model training calls must be enabled in `baseline_models.py` to reproduce the complete comparison.

The visualization scripts can be executed using:

```bash
python src/plot_mlp_loss.py
python src/plot_comparison.py
```

### Saved Models

- `models/logistic_regression.joblib`
- `models/random_forest.joblib`
- `models/xgboost.joblib`
- `models/xgboost_encoder.joblib`
- `models/mlp.joblib`
- `models/preprocessor.joblib`

### Experimental Results

- `results/results.csv`
- `results/baseline_comparison.csv`
- `results/plots/`

## 12. Experimental Limitations

The following limitations should be considered when interpreting the results:

- The reported results are based on the validation dataset rather than the final test dataset.
- Training times represent individual measurements and may vary across hardware and execution environments.
- The evaluated models have different computational characteristics and parallelization settings.
- No extensive hyperparameter optimization has been performed.
- Minority classes contain limited numbers of samples.
- The MLP did not satisfy its convergence criterion within 100 epochs.
- The current experiments do not establish the superiority of traditional machine learning over deep learning in general.
- The effectiveness of GA-based feature selection has not yet been established by these baseline experiments.

## 13. Future Work

The next stages of the project include:

- Reviewing and validating the Genetic Algorithm implementation.
- Evaluating the selected feature subsets.
- Comparing full-feature and reduced-feature classification performance.
- Evaluating fixed model configurations on the old test dataset.
- Investigating model robustness under distribution shifts.
- Exploring class imbalance mitigation techniques.
- Investigating neural network optimization strategies.
- Comparing optimization performance across multiple random seeds.

## 14. Conclusion

The baseline experiments established a reference for evaluating subsequent optimization techniques.

XGBoost achieved the highest validation Macro F1-score of 0.5609, while Random Forest achieved the shortest measured training time of approximately 0.416 seconds.

Considering the repeated model evaluations required by Genetic Algorithm feature selection, Random Forest was selected as the preliminary fitness classifier.

These results provide a foundation for investigating whether feature selection and additional optimization techniques can improve classification performance, computational efficiency, and robustness under changing data distributions.