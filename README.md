# Loan Approval Prediction – Machine Learning Task 3

## Project Overview
This project explores supervised and unsupervised machine learning techniques using a loan application dataset containing 800 records.

The goal is to predict loan approval and loan amount, and to identify groups of similar loan applicants.

## Dataset
- Dataset: `loan_preprocessing_practice.csv`
- Records: 800
- Features: Applicant income, co-applicant income, loan amount, credit score, employment type, education, property area, marital status and dependents.
- Classification target: `loan_approved`

## Data Preprocessing
- Handled missing numerical values using median imputation.
- Handled missing categorical values using most-frequent imputation.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used train/test splitting and a validation set.

## Classification Models
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

Evaluated using Accuracy, Precision, Recall, F1-score and ROC-AUC.

## Regression Models
1. Linear Regression
2. Ridge Regression
3. Lasso Regression

Evaluated using MAE, RMSE and R² score.

Lasso reduced 4 coefficients to zero out of 18.

## Unsupervised Learning
Used K-Means clustering with K values from 2 to 8.

- Selected features: Income, Credit Score and Co-applicant Income.
- Best silhouette score: 0.3181 at K=4.
- Generated Elbow and Silhouette plots.
- Examined cluster profiles and loan approval rates.

## Output Files
- `task3_models.py` – Main Python implementation
- `kmeans_elbow.png` – Elbow method plot
- `kmeans_silhouette.png` – Silhouette score plot

## How to Run
Install the required Python libraries, then run:

```bash
py -3.13 task3_models.py
```

## Conclusion
This project demonstrates classification, regression, model evaluation, feature importance and unsupervised clustering techniques using Python and Scikit-learn.