\# Credit Card Fraud Detection with Machine Learning



\## Project Overview

This project implements machine learning algorithms to detect fraudulent credit card transactions using various classification models and sampling techniques to handle class imbalance. Built as part of the UE23CS352A Machine Learning course mini-project.



\## Student Information

\*\*Name\*\*: Mihir Singh  

\*\*SRN\*\*: PES1UG23CS361 

\*\*Section\*\*: F  

\*\*GitHub\*\*: mihirstag  

\*\*Project Start\*\*: October 6, 2025  

\*\*Deadline\*\*: October 13, 2025



\## Problem Statement

Detect fraudulent credit card transactions in a highly imbalanced dataset where fraudulent transactions represent only 0.17% of all transactions. The challenge is to build accurate models that can identify fraud without being biased by the overwhelming number of legitimate transactions.



\## Dataset

\- \*\*Source\*\*: \[Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

\- \*\*Size\*\*: 284,807 transactions over 2 days

\- \*\*Features\*\*: 30 features

&nbsp; - Time: Seconds elapsed since first transaction

&nbsp; - V1-V28: PCA-transformed anonymized features

&nbsp; - Amount: Transaction amount

&nbsp; - Class: 0 = Legitimate, 1 = Fraud

\- \*\*Class Distribution\*\*: 

&nbsp; - Legitimate: 99.83% (284,315 transactions)

&nbsp; - Fraudulent: 0.17% (492 transactions)

&nbsp; - Imbalance Ratio: 578:1



\## Installation \& Setup



\### Prerequisites

\- Python 3.8 or higher

\- pip package manager

\- Git



\### Clone Repository

git clone https://github.com/mihirstag/credit-card-fraud-detection-ml-.git

cd credit-card-fraud-detection-ml-



\### Install Dependencies

pip install -r requirements.txt



\### Download Dataset

1\. Download the dataset from \[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

2\. Extract and place `creditcard.csv` in the `data/` folder


### Note on Processed Data

📁 **Processed data files** (`data/processed/*.csv`, ~151 MB) are **not tracked by Git** due to file size limits.

**To generate them:**   jupyter notebook notebooks/02_data_preprocessing.ipynb
Then run all cells (Cell → Run All)
This creates the scaled training/testing files needed for Day 3+ notebooks.



\## Project Structure

credit-card-fraud-detection-ml-/

│

├── README.md # Project documentation

├── requirements.txt # Python dependencies

├── .gitignore # Git ignore rules

│

├── data/ # Dataset files

│ ├── .gitkeep

│ └── creditcard.csv # Main dataset (not tracked by git)

│

├── notebooks/ # Jupyter notebooks

│ ├── 01\_data\_exploration.ipynb

│ ├── 02\_preprocessing.ipynb

│ ├── 03\_model\_training.ipynb

│ └── 04\_evaluation.ipynb

│

├── src/ # Python source code modules

│ ├── init.py

│ ├── data\_preprocessing.py # Data preprocessing functions

│ ├── sampling\_techniques.py # SMOTE and sampling methods

│ ├── models.py # ML model implementations

│ └── evaluation.py # Model evaluation functions

│

├── models/ # Saved trained models

│ └── best\_model.pkl

│

├── results/ # Outputs and visualizations

│ ├── confusion\_matrices/

│ ├── roc\_curves/

│ └── performance\_metrics.csv

│

└── docs/ # Documentation

├── one\_page\_writeup.pdf

└── presentation.pptx





\## Methodology



\### 1. Data Exploration

\- Analyze class distribution and imbalance

\- Examine feature statistics

\- Visualize patterns in fraudulent vs legitimate transactions



\### 2. Data Preprocessing

\- Feature scaling (StandardScaler for Time and Amount)

\- Train-test split (70-30 ratio with stratification)

\- Handle class imbalance



\### 3. Handling Class Imbalance

Implemented sampling techniques:

\- \*\*SMOTE\*\* (Synthetic Minority Over-sampling Technique)

\- \*\*ADASYN\*\* (Adaptive Synthetic Sampling)

\- Random Oversampling

\- Random Undersampling

\- Hybrid methods (SMOTE + Tomek Links)



\### 4. Machine Learning Models

\- \*\*Logistic Regression\*\*: Baseline linear classifier

\- \*\*Random Forest\*\*: Ensemble tree-based classifier

\- \*\*Neural Network\*\*: Multi-layer perceptron (MLPClassifier)



\### 5. Evaluation Metrics

Given the extreme class imbalance, accuracy is not suitable. We use:

\- \*\*AUPRC\*\* (Area Under Precision-Recall Curve) - Primary metric

\- \*\*AUROC\*\* (Area Under ROC Curve)

\- \*\*F1-Score\*\*

\- \*\*Precision and Recall\*\*

\- \*\*Confusion Matrix\*\*





\## How to Run



\### 1. Data Exploration

jupyter notebook notebooks/01\_data\_exploration.ipynb



\### 2. Data Preprocessing

jupyter notebook notebooks/02\_preprocessing.ipynb



\### 3. Model Training

jupyter notebook notebooks/03\_model\_training.ipynb



\### 4. Model Evaluation

jupyter notebook notebooks/04\_evaluation.ipynb



\## Results

\*Results will be updated as models are trained and evaluated\*



| Model | Accuracy | F1-Score | AUROC | AUPRC |

|-------|----------|----------|-------|-------|

| Logistic Regression | TBD | TBD | TBD | TBD |

| Random Forest | TBD | TBD | TBD | TBD |

| Neural Network | TBD | TBD | TBD | TBD |



\## Key Findings

\*To be documented after analysis\*



\- Impact of SMOTE on model performance

\- Best performing model for fraud detection

\- Important features for fraud prediction

\- Trade-offs between precision and recall



\## Challenges Faced

\- Extreme class imbalance (578:1 ratio)

\- Choosing appropriate evaluation metrics

\- Balancing precision vs recall for fraud detection

\- Computational cost of resampling techniques



\## Technologies Used

\- \*\*Language\*\*: Python 3.12

\- \*\*ML Libraries\*\*: scikit-learn, imbalanced-learn

\- \*\*Data Processing\*\*: pandas, numpy

\- \*\*Visualization\*\*: matplotlib, seaborn

\- \*\*Development\*\*: Jupyter Notebook, Git/GitHub



\## Dependencies

See `requirements.txt` for complete list. Key packages:

\- numpy >= 1.26.0

\- pandas >= 2.1.0

\- scikit-learn >= 1.3.0

\- imbalanced-learn >= 0.11.0

\- matplotlib >= 3.8.0

\- seaborn >= 0.13.0

\- jupyter >= 1.0.0



\## Project Progress



\- \[x] Repository setup and configuration

\- \[x] Folder structure created

\- \[x] Dataset downloaded and loaded

\- \[x] Python dependencies installed

\- \[ ] Data exploration completed

\- \[ ] Data preprocessing implemented

\- \[ ] Sampling techniques applied

\- \[ ] Models trained and tuned

\- \[ ] Model evaluation completed

\- \[ ] Results documented

\- \[ ] One-page write-up created

\- \[ ] Presentation prepared



\## References

\- \[Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

\- Course: UE23CS352A Machine Learning

\- Sampling techniques based on imbalanced-learn library documentation



\## License

This project is for academic purposes as part of UE23CS352A Machine Learning course.



\## Contact

\*\*Mihir Singh\*\*  

Email: mihir.stag@gmail.com  

GitHub: \[@mihirstag](https://github.com/mihirstag)



---



\*\*Last Updated\*\*: October 6, 2025





