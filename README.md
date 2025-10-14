# 💳 Credit Card Fraud Detection - Machine Learning Project

A comprehensive machine learning solution for detecting fraudulent credit card transactions using advanced techniques to handle extreme class imbalance.

## 📊 Project Overview

This project implements and evaluates multiple machine learning models to detect credit card fraud in a highly imbalanced dataset (0.17% fraud rate). The solution achieves **85.47% AUPRC** on the test set using Random Forest, demonstrating production-ready performance.

### Key Highlights

- ✅ **Dataset:** 284,807 credit card transactions
- ✅ **Models Evaluated:** Logistic Regression, Random Forest, Neural Network
- ✅ **Best Model:** Random Forest (AUPRC: 0.8547)
- ✅ **Fraud Detection Rate:** 82.93% (68 out of 82 frauds caught)
- ✅ **False Alarm Rate:** 0.0169% (only 8 false alarms)
- ✅ **Production Ready:** Yes

---

## 🎯 Problem Statement

Credit card fraud detection faces a critical challenge: **extreme class imbalance** (only 0.17% of transactions are fraudulent). Standard accuracy metrics are misleading in such scenarios. This project addresses:

1. **Class Imbalance:** How to train models when fraud cases are extremely rare?
2. **Metric Selection:** Which evaluation metric best reflects real-world performance?
3. **Generalization:** How to ensure models perform well on unseen data?
4. **Business Impact:** Minimizing false alarms while maximizing fraud detection

---

## 📁Project Structure
```
credit-card-fraud-detection-ml/
│
├── data/
│ ├── raw/ # Original dataset (not in repo, 150MB)
│ └── processed/ # Preprocessed train/val/test splits (not in repo, 151MB)
│ ├── X_train_smote.csv
│ ├── y_train_smote.csv
│ ├── X_val.csv
│ ├── y_val.csv
│ ├── X_test.csv
│ └── y_test.csv
│
├── notebooks/
│ ├── 01_data_exploration.ipynb # Day 1: Exploratory Data Analysis
│ ├── 02_data_preprocessing.ipynb # Day 2: Data cleaning and scaling
│ ├── 03_smote_implementation.ipynb # Day 3: SMOTE with π-tuning
│ ├── 04_model_training.ipynb # Day 4: LR, RF training & validation
│ ├── 05_neural_network_training.ipynb # Day 5: Neural Network training
│ └── 06_final_test_evaluation.ipynb # Day 6: Final test set evaluation ⭐
│
├── models/ # Trained models (not in repo, 50MB total)
│ ├── logistic_regression_model.pkl
│ ├── random_forest_model.pkl
│ ├── neural_network_model.keras
│ └── minmax_scaler.pkl
│
├── results/ # Visualizations and performance metrics
│ ├── model_comparison.png # Day 4: 3-model comparison
│ ├── test_roc_curves_all_models.png # Day 6: ROC curves
│ ├── test_pr_curves_all_models.png # Day 6: Precision-Recall curves
│ ├── test_confusion_matrices_all_models.png # Day 6: Confusion matrices
│ ├── validation_vs_test_comparison.csv # Day 6: Generalization analysis
│ └── final_model_recommendation.csv # Day 6: Production model selection
│
├── README.md # Project documentation (this file)
├── requirements.txt # Python dependencies
```
---

## 🚀 Quick Start

### 1. Clone the Repository
git clone https://github.com/mihirstag/credit-card-fraud-detection-ml.git
cd credit-card-fraud-detection-ml

### 2. Install Dependencies
pip install -r requirements.txt

### 3. Download Dataset

Download the dataset from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the `data/raw/` directory.

### 4. Run Notebooks

Execute notebooks sequentially:
- Start with `01_data_exploration.ipynb`
- Follow through Days 2-6 in order

---

## 🔬 Methodology

### Day 1: Data Exploration

- Analyzed 284,807 transactions (492 fraudulent)
- Identified extreme class imbalance (0.17% fraud rate)
- Examined feature distributions and correlations
- Confirmed no missing values

### Day 2: Data Preprocessing

- Applied **StandardScaler** for feature normalization
- Implemented **stratified 3-way split:**
  - Training: 66.7% (189,871 samples)
  - Validation: 16.7% (47,468 samples)
  - Test: 16.7% (47,468 samples)
- Preserved class distribution across all splits

### Day 3: SMOTE Implementation

- Applied **SMOTE (Synthetic Minority Over-sampling Technique)**
- **π-tuning:** Tested multiple fraud ratios (π = 1%, 5%, 10%, 15%, 20%, 50%)
- **Optimal choice:** π = 10% (validation AUPRC: 0.8674)
- Generated 20,732 synthetic fraud samples
- Final training set: 210,603 samples

**Key Insight:** π = 10% outperformed 50-50 balance, proving that moderate oversampling works better than full balance for this dataset.

### Day 4: Model Training (Traditional ML)

Trained and validated three models:

1. **Logistic Regression**
   - Baseline model
   - Validation AUPRC: 0.8045

2. **Random Forest**
   - Ensemble method (100 trees)
   - Validation AUPRC: 0.8674 ⭐

3. **Neural Network** (from Day 5)
   - Deep learning approach
   - Validation AUPRC: 0.8088

### Day 5: Neural Network Training

- Architecture: 3 hidden layers (128-64-32 neurons)
- Activation: ReLU (hidden), Sigmoid (output)
- Optimization: Adam optimizer
- Regularization: Dropout (0.3) + L2 regularization
- Training: 50 epochs with early stopping

### Day 6: Final Test Evaluation

**CRITICAL:** Test set used for the FIRST TIME

- Evaluated all 3 models on pristine test data
- Compared validation vs. test performance
- Selected production model based on test AUPRC
- Generated comprehensive visualizations

---

## 📈 Results

### Test Set Performance (All Models)

| Model | AUPRC | AUROC | Precision | Recall | F1-Score |
|-------|-------|-------|-----------|--------|----------|
| **Random Forest** | **0.8547** ⭐ | 0.9632 | 0.8947 | 0.8293 | 0.8608 |
| Logistic Regression | 0.7193 | 0.9635 | 0.3318 | 0.8659 | 0.4797 |
| Neural Network | 0.7032 | 0.9682 | 0.3462 | 0.8780 | 0.4966 |

### Random Forest - Detailed Metrics

**Test Set Performance:**
- **AUPRC:** 0.8547 (Primary Metric)
- **AUROC:** 0.9632
- **Accuracy:** 99.95%
- **Precision:** 89.47%
- **Recall:** 82.93%
- **F1-Score:** 0.8608

**Business Metrics:**
- Frauds Detected: **68 out of 82** (82.93%)
- Frauds Missed: 14 (17.07%)
- False Alarms: **Only 8** (0.0169% of legitimate transactions)
- Total Correct: 47,446 out of 47,468 (99.95%)

**Confusion Matrix:**
             Predicted
             Legit  Fraud
Actual Legit 47378  8
Fraud        14     68

### Why Random Forest Won

✅ Highest test AUPRC (0.8547)  
✅ Best precision-recall balance  
✅ Excellent generalization (val-test diff: -1.46%)  
✅ Minimal false alarms (8 vs. 143 for LR)  
✅ High fraud detection rate (82.93%)  
✅ Robust to class imbalance  
✅ Feature importance for interpretability  

---

## 📊 Visualizations

### ROC Curves (All Models)

![ROC Curves](results/test_roc_curves_all_models.png)

All models achieve AUROC > 0.96, demonstrating excellent discrimination ability.

### Precision-Recall Curves (PRIMARY METRIC)

![PR Curves](results/test_pr_curves_all_models.png)

Random Forest maintains high precision across all recall levels, crucial for minimizing false alarms.

### Confusion Matrices

![Confusion Matrices](results/test_confusion_matrices_all_models.png)

Random Forest achieves the best balance: catching most frauds with minimal false alarms.

---

## 🎓 Key Insights

### 1. AUPRC > AUROC for Imbalanced Data

AUROC can be misleading when classes are highly imbalanced. AUPRC (Area Under Precision-Recall Curve) better reflects performance on the minority class.

**Example:** 
- All models have AUROC > 0.96 (looks great!)
- But LR has low precision (33%), causing many false alarms
- AUPRC reveals Random Forest is truly superior (0.8547 vs. 0.7193)

### 2. SMOTE π = 10% > π = 50%

Contrary to intuition, fully balancing classes (π = 50%) resulted in worse performance than moderate oversampling (π = 10%).

**Validation AUPRC:**
- π = 10%: **0.8674** ⭐
- π = 50%: 0.7420

**Reason:** Extreme oversampling creates too many synthetic samples, leading to overfitting.

### 3. Proper 3-Way Split Prevents Overfitting

Using separate validation and test sets ensured unbiased evaluation:

**Validation vs. Test Performance:**
- Random Forest: 0.8674 → 0.8547 (-1.46%) ✅ Excellent generalization
- Logistic Regression: 0.8045 → 0.7193 (-10.59%) ⚠️ Slight overfitting

### 4. Business-Driven Metric Selection

**False Alarm Cost:**
- 8 false alarms (RF) vs. 143 (LR) = **94% reduction**
- Better customer experience (fewer blocked cards)
- Lower operational costs

**Fraud Detection:**
- 68 frauds caught (82.93% detection rate)
- 14 missed frauds (acceptable trade-off)

---

## 🏆 Production Deployment

### Recommended Model: Random Forest

**Deployment Strategy:**

1. **Model Serving:** Deploy Random Forest as REST API
2. **Threshold Tuning:** Adjust decision threshold based on business cost analysis
3. **Monitoring:** Track AUPRC, precision, recall weekly
4. **Retraining:** Retrain model quarterly with new data
5. **Drift Detection:** Monitor for concept drift in fraud patterns
6. **A/B Testing:** Gradually roll out updates using A/B framework

### Model Files

Trained models saved in `models/` directory:
- `random_forest_model.pkl` (Production)
- `logistic_regression_model.pkl` (Baseline)
- `neural_network_model.keras` (Alternative)

---

## 🛠️ Technologies Used

**Languages & Libraries:**
- Python 3.8+
- NumPy, Pandas (Data manipulation)
- Scikit-learn (ML models, preprocessing)
- Imbalanced-learn (SMOTE)
- TensorFlow/Keras (Neural Networks)
- Matplotlib, Seaborn (Visualization)

**Tools:**
- Jupyter Notebook (Development)
- Git/GitHub (Version control)
- Google Colab (Cloud computing - optional)

---

## 📊 Dataset

**Source:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

**Description:**
- 284,807 credit card transactions (September 2013, European cardholders)
- 492 frauds (0.17% of all transactions)
- 30 features (28 PCA-transformed + Time + Amount)
- No missing values
- Features V1-V28: PCA components (confidential)
- Time: Seconds elapsed between transactions
- Amount: Transaction amount
- Class: 0 (legitimate), 1 (fraud)

**Note:** Dataset is not included in this repository due to size constraints. Download from Kaggle.

---

## 📖 Notebooks Explanation

### 01_data_exploration.ipynb
- Load and inspect dataset
- Analyze class distribution
- Visualize feature distributions
- Check for missing values and outliers
- Correlation analysis

### 02_data_preprocessing.ipynb
- Apply StandardScaler for normalization
- Create stratified 3-way split (66.7-16.7-16.7)
- Save processed datasets

### 03_smote_implementation.ipynb
- Implement SMOTE for training set
- Test multiple π values (1%, 5%, 10%, 15%, 20%, 50%)
- Select optimal π based on validation AUPRC
- Generate synthetic minority samples

### 04_model_training.ipynb
- Train Logistic Regression and Random Forest
- Hyperparameter tuning
- Validation set evaluation
- Model comparison

### 05_neural_network_training.ipynb
- Build and train deep neural network
- Architecture: 128-64-32 neurons
- Apply dropout and L2 regularization
- Early stopping to prevent overfitting

### 06_final_test_evaluation.ipynb
- **First-time test set usage** (pristine evaluation)
- Evaluate all models on test data
- Generate ROC and PR curves
- Create confusion matrices
- Validation vs. test comparison
- Final model selection

---

## 🔮 Future Improvements

1. **Ensemble Methods:** Combine multiple models (stacking, voting)
2. **Feature Engineering:** Create domain-specific features
3. **Real-time Detection:** Implement online learning
4. **Explainability:** Add SHAP values for model interpretation
5. **Cost-Sensitive Learning:** Incorporate business costs into training
6. **Anomaly Detection:** Explore isolation forests, autoencoders
7. **Temporal Features:** Utilize Time variable more effectively

---

## 📝 License

This project is for educational purposes. Dataset is provided by Kaggle under CC BY-NC-SA 4.0 license.

---

## 👤 Authors

**Mihir Singh**
- GitHub: [@mihirstag](https://github.com/mihirstag)
- Email: mihir.stag@gmail.com
- SRN: PES1UG23CS361
  
**M Revanth Reddy**
- GitHub: [@mrevanthreddy2005-sys](https://github.com/mrevanthreddy2005-sys)
- Email: m.revanth2005@gmail.com
- SRN: PES1UG23CS344

---

## 🙏 Acknowledgments

- Dataset: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- SMOTE: Chawla et al. (2002)
- Inspiration: Real-world credit card fraud detection systems

---

## 📚 References

1. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321-357.
2. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. *2015 IEEE Symposium Series on Computational Intelligence*.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.

---

**⭐ If you found this project helpful, please consider giving it a star!**
