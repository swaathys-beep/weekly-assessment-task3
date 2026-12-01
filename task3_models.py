import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("loan_preprocessing_practice.csv")

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nLoan approval distribution:")
print(df["loan_approved"].value_counts())

print("\nLoan approval percentage:")
print(df["loan_approved"].value_counts(normalize=True) * 100)
# ==========================================
# STEP 2: FEATURES AND TRAIN-TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

# Features
X = df.drop(columns=["loan_approved", "application_date"])

# Target
y = df["loan_approved"]

# Identify numeric and categorical columns
numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining features shape:", X_train.shape)
print("Testing features shape:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)
# ==========================================
# STEP 3: PREPROCESSING PIPELINE
# ==========================================

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Numeric preprocessing
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessors
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

print("Preprocessor created successfully!")
print(preprocessor)
# ==========================================
# STEP 4: CLASSIFICATION MODELS
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from xgboost import XGBClassifier

# Split training data into train and validation sets
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("\nTrain subset:", X_fit.shape)
print("Validation subset:", X_val.shape)

# ==========================================
# Preprocess validation data for XGBoost
# ==========================================
# Fit preprocessing only on the training subset
preprocessor_xgb = preprocessor.fit(X_fit, y_fit)

X_val_transformed = preprocessor_xgb.transform(X_val)

# ==========================================
# 1. LOGISTIC REGRESSION
# ==========================================

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_pipeline.fit(X_fit, y_fit)

logistic_pred = logistic_pipeline.predict(X_val)
logistic_proba = logistic_pipeline.predict_proba(X_val)[:, 1]

# ==========================================
# 2. DECISION TREE
# ==========================================

decision_tree_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

decision_tree_pipeline.fit(X_fit, y_fit)

dt_pred = decision_tree_pipeline.predict(X_val)
dt_proba = decision_tree_pipeline.predict_proba(X_val)[:, 1]

# ==========================================
# 3. RANDOM FOREST WITH OOB SCORE
# ==========================================

random_forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        oob_score=True,
        bootstrap=True,
        n_jobs=-1
    ))
])

random_forest_pipeline.fit(X_fit, y_fit)

rf_pred = random_forest_pipeline.predict(X_val)
rf_proba = random_forest_pipeline.predict_proba(X_val)[:, 1]

# Print OOB score
rf_model = random_forest_pipeline.named_steps["model"]

print("\nRandom Forest OOB Score:", rf_model.oob_score_)

# ==========================================
# 4. XGBOOST WITH EARLY STOPPING
# ==========================================

xgb_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42
    ))
])

# Validation set is already transformed for XGBoost
xgb_pipeline.fit(
    X_fit,
    y_fit,
    model__eval_set=[(X_val_transformed, y_val)],
    model__verbose=False
)

xgb_pred = xgb_pipeline.predict(X_val)
xgb_proba = xgb_pipeline.predict_proba(X_val)[:, 1]

# ==========================================
# MODEL EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, y_true, y_pred, y_prob):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

# ==========================================
# RESULTS TABLE
# ==========================================

results = []

results.append(evaluate_model(
    "Logistic Regression", y_val, logistic_pred, logistic_proba
))

results.append(evaluate_model(
    "Decision Tree", y_val, dt_pred, dt_proba
))

results.append(evaluate_model(
    "Random Forest", y_val, rf_pred, rf_proba
))

results.append(evaluate_model(
    "XGBoost", y_val, xgb_pred, xgb_proba
))

results_df = pd.DataFrame(results)

print("\n===== CLASSIFICATION RESULTS =====")
print(results_df.round(4).to_string(index=False))
results_df.to_csv("classification_results.csv", index=False)
print("Classification results saved successfully!")
# ==========================================
# STEP 5: LOGISTIC REGRESSION PROBABILITIES
# ==========================================

# Get probabilities for first 5 validation records
probabilities = logistic_pipeline.predict_proba(X_val.iloc[:5])

# Get predictions for the same 5 records
predictions = logistic_pipeline.predict(X_val.iloc[:5])

probability_df = pd.DataFrame(
    probabilities,
    columns=["Probability_0", "Probability_1"]
)

probability_df["Predicted_Class"] = predictions

print("\n===== LOGISTIC REGRESSION: PROBABILITIES VS PREDICTIONS =====")
print(probability_df.round(4))
# ==========================================
# STEP 6: TOP 5 FEATURE IMPORTANCES
# ==========================================

# Get encoded feature names
feature_names = preprocessor.get_feature_names_out()

# -------------------------------
# Random Forest Feature Importance
# -------------------------------

rf_importance = rf_model.feature_importances_

rf_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_importance
}).sort_values(by="Importance", ascending=False)

print("\n===== RANDOM FOREST: TOP 5 FEATURES =====")
print(rf_importance_df.head(5).to_string(index=False))

# -------------------------------
# XGBoost Feature Importance
# -------------------------------

xgb_model = xgb_pipeline.named_steps["model"]

xgb_importance = xgb_model.feature_importances_

xgb_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": xgb_importance
}).sort_values(by="Importance", ascending=False)

print("\n===== XGBOOST: TOP 5 FEATURES =====")
print(xgb_importance_df.head(5).to_string(index=False))
# ==========================================
# STEP 7: REGRESSION MODELS
# ==========================================

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Remove rows where loan_amount (target) is missing
reg_df = df.dropna(subset=["loan_amount"]).copy()

# Features and target
X_reg = reg_df.drop(columns=[
    "loan_amount",
    "loan_approved",
    "application_date"
])

y_reg = reg_df["loan_amount"]

# Identify numerical and categorical columns
num_reg_features = X_reg.select_dtypes(include=np.number).columns.tolist()
cat_reg_features = X_reg.select_dtypes(exclude=np.number).columns.tolist()

# Numerical preprocessing
num_reg_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
cat_reg_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
reg_preprocessor = ColumnTransformer(transformers=[
    ("num", num_reg_pipeline, num_reg_features),
    ("cat", cat_reg_pipeline, cat_reg_features)
])

# Train-test split for regression
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg,
    test_size=0.20,
    random_state=42
)

# Define regression models
reg_models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000)
}

reg_results = []
reg_coefficients = {}

# Train and evaluate
for name, model in reg_models.items():

    reg_pipeline = Pipeline(steps=[
        ("preprocessor", reg_preprocessor),
        ("model", model)
    ])

    reg_pipeline.fit(X_reg_train, y_reg_train)

    predictions = reg_pipeline.predict(X_reg_test)

    reg_results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_reg_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_reg_test, predictions)),
        "R2 Score": r2_score(y_reg_test, predictions)
    })

    # Extract coefficients
    feature_names_reg = reg_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    coefficients = reg_pipeline.named_steps[
        "model"
    ].coef_

    reg_coefficients[name] = pd.Series(
        coefficients,
        index=feature_names_reg
    )

# Regression performance table
reg_results_df = pd.DataFrame(reg_results)

print("\n===== REGRESSION MODEL COMPARISON =====")
print(reg_results_df.round(4).to_string(index=False))
reg_results_df.to_csv("regression_results.csv", index=False)
print("Regression results saved successfully!")

# Coefficient comparison
coefficient_df = pd.DataFrame(reg_coefficients)

print("\n===== REGRESSION COEFFICIENT COMPARISON =====")
print(coefficient_df.round(4).to_string())

# Count Lasso coefficients that are zero
lasso_zero_count = np.sum(
    np.isclose(reg_coefficients["Lasso"], 0, atol=1e-8)
)

print("\nNumber of Lasso zero coefficients:", lasso_zero_count)

print(
    "Total coefficients:",
    len(reg_coefficients["Lasso"])
)
# ==========================================
# STEP 8: K-MEANS CLUSTERING
# ==========================================
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
# Select 3 numerical features for clustering
cluster_features = [
    "income",
    "credit_score",
    "coapplicant_income"
]

cluster_df = df[cluster_features].copy()

# Handle missing values and scale features
cluster_imputer = SimpleImputer(strategy="median")
cluster_scaler = StandardScaler()

cluster_data = cluster_imputer.fit_transform(cluster_df)
cluster_data = cluster_scaler.fit_transform(cluster_data)

# Test K values from 2 to 8
inertia_values = []
silhouette_values = []
k_values = range(2, 9)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(cluster_data)

    inertia_values.append(kmeans.inertia_)
    silhouette_values.append(
        silhouette_score(cluster_data, cluster_labels)
    )

# Print results
print("\n===== K-MEANS CLUSTERING RESULTS =====")

for k, inertia, silhouette in zip(
    k_values, inertia_values, silhouette_values
):
    print(
        f"K={k} | Inertia={inertia:.2f} | "
        f"Silhouette Score={silhouette:.4f}"
    )

# ------------------------------------------
# ELBOW PLOT
# ------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertia_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for K-Means")
plt.xticks(list(k_values))
plt.grid(True)
plt.tight_layout()
plt.savefig("kmeans_elbow.png", dpi=300)
plt.show()

# ------------------------------------------
# SILHOUETTE PLOT
# ------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), silhouette_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Scores for K-Means")
plt.xticks(list(k_values))
plt.grid(True)
plt.tight_layout()
plt.savefig("kmeans_silhouette.png", dpi=300)
plt.show()

# ------------------------------------------
# SELECT BEST K BASED ON SILHOUETTE
# ------------------------------------------

best_k = list(k_values)[np.argmax(silhouette_values)]

print("\nBest K based on Silhouette Score:", best_k)

# Fit final K-Means model
final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = final_kmeans.fit_predict(cluster_data)

# ------------------------------------------
# CLUSTER PROFILES
# ------------------------------------------

cluster_profiles = df.groupby("Cluster")[cluster_features].mean()

print("\n===== CLUSTER PROFILES =====")
print(cluster_profiles.round(2))

print("\n===== CLUSTER SIZES =====")
print(df["Cluster"].value_counts().sort_index())

# Compare loan approval rates by cluster (for interpretation only)
approval_by_cluster = df.groupby("Cluster")["loan_approved"].mean() * 100

print("\n===== LOAN APPROVAL RATE BY CLUSTER =====")
print(approval_by_cluster.round(2))


