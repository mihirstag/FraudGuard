# FraudGuard: ML Credit Card Fraud Detection

Detects fraudulent credit card transactions in a dataset where only 0.17% of transactions are fraud. The final model averages Extra Trees and XGBoost, and an alert threshold is chosen by cost instead of the default 0.5.

## Results at a glance

| | Result |
|---|---|
| Final model | Extra Trees + XGBoost blend |
| Cross-validation AUPRC (5 folds) | **0.854** |
| Test AUPRC | **0.846** (95% interval 0.767 to 0.917) |
| AUPRC when trained on earlier data and tested on later data | **0.798** |
| Frauds caught at the chosen threshold (0.13) | **67 of 79** |
| False alarms at that threshold | **21** of 45,865 legitimate transactions |
| Estimated cost compared with no model | About 67% lower* |

*Assumes each alert costs 5 to review and each missed fraud costs its full amount. The review cost is an assumption, not data.

## The problem

A model that marks every transaction as legitimate is 99.83% accurate and catches no fraud. This project therefore uses **AUPRC** (area under the precision-recall curve) as its main metric, and asks:

1. Does SMOTE actually help, or is it only the usual choice?
2. Which model is best when there are very few frauds to learn from?
3. When should an alert be raised?
4. Would the model still work on later transactions?

## What changed from the first version

The first version reported a test AUPRC of 0.8547. An audit found that 1,905 of its test transactions also appeared in training. Without them, the same model scored 0.8415.

| Before | Now |
|---|---|
| Repeated rows kept | 9,144 repeated rows removed before splitting |
| Scaled, then split | Split, then scaled using training data only |
| Raw `Time` | Hour of day |
| No "no SMOTE" comparison | SMOTE compared with no SMOTE by cross-validation |
| Final model picked using test scores | Final model picked by cross-validation |
| Default threshold of 0.5 | Threshold chosen by cost on validation data |

## Method

### 1. Data preparation
- 284,807 transactions, 275,663 after removing repeated rows (473 frauds)
- Stratified split: 183,775 training, 45,944 validation and 45,944 test transactions
- `Hour` and `Amount` scaled with statistics from the training set only

### 2. SMOTE
Cross-validated AUPRC for Random Forest:

| Fraud share after SMOTE | AUPRC |
|---|---|
| None | 0.830 |
| 1% | 0.843 |
| **5% (used)** | **0.843** |
| 10% | 0.840 |
| 20% | 0.842 |
| 30% | 0.836 |
| 40% | 0.835 |
| 50% | 0.830 |

SMOTE gave a small gain of about 0.012, which is less than the normal variation between folds. It did not meaningfully help Logistic Regression.

### 3. Model selection
5-fold cross-validation on the training set, with SMOTE applied inside each fold:

| Model | Mean AUPRC | Gain over Random Forest |
|---|---|---|
| **Extra Trees + XGBoost** | **0.854** | **+0.011** |
| Random Forest + XGBoost | 0.850 | +0.007 |
| XGBoost | 0.849 | +0.006 |
| Extra Trees | 0.849 | +0.006 |
| Random Forest | 0.843 | - |

A neural network (128-64-32, 30% dropout, early stopping) was compared on the validation set and scored below the blend (0.812 against 0.847).

## Test set results

At the default threshold of 0.5:

| Model | AUPRC | AUROC | Precision | Recall | F1 | False alarms |
|---|---|---|---|---|---|---|
| **Extra Trees + XGBoost** | **0.846** | 0.983 | 0.910 | 0.772 | 0.836 | 6 |
| Random Forest | 0.837 | 0.976 | 0.889 | 0.810 | 0.848 | 8 |
| Neural Network | 0.810 | 0.975 | 0.750 | 0.835 | 0.790 | 22 |
| Logistic Regression | 0.734 | 0.985 | 0.667 | 0.861 | 0.751 | 34 |

At the cost-based threshold of 0.13, the blend has a recall of 0.848 and a precision of 0.761.

![Precision-recall curves](results/test_pr_curves_all_models.png)

![Confusion matrices](results/test_confusion_matrices_all_models.png)

![ROC curves](results/test_roc_curves_all_models.png)

All four models have an AUROC above 0.97, but their AUPRC scores differ clearly. This is why AUROC alone is not enough for data this imbalanced.

## Limitations

- The test set has only 79 frauds, so small differences between models could be chance.
- Many of the test transactions were also used to test the first version, so this is not a completely fresh test set.
- The data covers two days, so it can't show how fraud changes over months.
- `V1` to `V28` are anonymised, so decisions can't be explained in business terms.
- This is a study project, not a production system.

## Project structure

```
FraudGuard/
├── data/                                  # Not in the repo: add creditcard.csv here
│   └── processed/                         # Created by notebooks 02 and 03
├── models/                                # Created by notebooks 04 and 05
├── notebooks/
│   ├── 01_data_exploration.ipynb          # Imbalance, repeated rows, fraud by hour
│   ├── 02_data_preprocessing.ipynb        # Cleaning, splitting, scaling
│   ├── 03_smote_implementation.ipynb      # SMOTE compared with no SMOTE
│   ├── 04_model_training.ipynb            # Single models, blends, model selection
│   ├── 05_neural_network_training.ipynb   # Neural network and 4-model comparison
│   └── 06_final_test_evaluation.ipynb     # Test results, threshold, live demo
├── results/                               # Charts and result tables
└── requirements.txt
```

## How to run

The pinned package versions were used with Python 3.9.

```bash
git clone https://github.com/mihirstag/FraudGuard.git
cd FraudGuard
pip install -r requirements.txt
```

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and put it in the `data/` folder.
2. Run the notebooks in order, from 01 to 06. Each one uses files created by the earlier ones.

Notebook 03 is the slowest, at about 35 minutes on 2 CPU cores. Small differences in scores are normal between package versions, especially for the neural network.

To try the live demo, open Step 12 in notebook 06, change `kind` and `position`, and run the cell again.

## Next steps

- Add customer history, such as usual spending, recent payments and new merchants
- Train on several months of data with a rolling window
- Replace the assumed review cost with a real one

## Tools

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, TensorFlow/Keras, Matplotlib, Seaborn, Jupyter

## Authors

- **Mihir Singh**: [@mihirstag](https://github.com/mihirstag), mihir.stag@gmail.com, PES1UG23CS361
- **M Revanth Reddy**: [@mrevanthreddy2005-sys](https://github.com/mrevanthreddy2005-sys), m.revanth2005@gmail.com, PES1UG23CS344

## Data and references

The dataset is the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle, covering European cardholders in September 2013. See the Kaggle page for its licence.

1. Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321-357.
2. Dal Pozzolo, A., et al. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. *IEEE Symposium Series on Computational Intelligence*.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.