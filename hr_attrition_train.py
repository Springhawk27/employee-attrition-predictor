# hr_attrition_train.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from scipy.stats import randint
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import pickle

# Task 1: Data Loading
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")  
print("Dataset shape:", df.shape)
print(df.head(5))

# Task 2: Data Preprocessing
df.drop(columns=['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], inplace=True)
df['Attrition'] = df['Attrition'].map({'Yes':1, 'No':0})

X = df.drop('Attrition', axis=1)
y = df['Attrition']

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

print("Numeric features:", list(numeric_features))
print("Categorical features:", list(categorical_features))

# Pipelines
num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_transformer, numeric_features),
    ('cat', cat_transformer, categorical_features)
])

# Task 3: Pipeline Creation
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

rf_pipeline = Pipeline([('preprocessor', preprocessor), ('model', rf_model)])
xgb_pipeline = Pipeline([('preprocessor', preprocessor), ('model', xgb_model)])

# Task 5: Model Training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf_pipeline.fit(X_train, y_train)
xgb_pipeline.fit(X_train, y_train)

# Task 6: Cross-Validation
rf_cv_scores = cross_val_score(rf_pipeline, X_train, y_train, cv=5, scoring='accuracy')
xgb_cv_scores = cross_val_score(xgb_pipeline, X_train, y_train, cv=5, scoring='accuracy')

print("RF CV Mean:", rf_cv_scores.mean(), "Std:", rf_cv_scores.std())
print("XGB CV Mean:", xgb_cv_scores.mean(), "Std:", xgb_cv_scores.std())

# Task 7: Hyperparameter Tuning
# RF tuning
rf_param_dist = {
    'model__n_estimators': randint(100, 500),
    'model__max_depth': [None, 5, 10, 20],
    'model__min_samples_split': randint(2, 10)
}

rf_random_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_param_dist,
    n_iter=10,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

rf_random_search.fit(X_train, y_train)
print("Best RF Params:", rf_random_search.best_params_)
print("Best RF Score:", rf_random_search.best_score_)

# XGB tuning
xgb_param_dist = {
    'model__n_estimators': randint(100, 500),
    'model__max_depth': randint(3, 10),
    'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
    'model__subsample': [0.6, 0.8, 1.0]
}

xgb_random_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_param_dist,
    n_iter=10,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

xgb_random_search.fit(X_train, y_train)
print("Best XGB Params:", xgb_random_search.best_params_)
print("Best XGB Score:", xgb_random_search.best_score_)

# Task 8: Best Model Selection
if rf_random_search.best_score_ > xgb_random_search.best_score_:
    best_model = rf_random_search.best_estimator_
    print("Selected Model: Random Forest")
else:
    best_model = xgb_random_search.best_estimator_
    print("Selected Model: XGBoost")

# Task 9: Model Performance Evaluation
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC-AUC: {roc:.4f}")
print("Confusion Matrix:\n", cm)

# Save the Best Model
filename = "hr_employee_attrition_model.pkl"
with open(filename, "wb") as f:
    pickle.dump(best_model, f)

print(f"Model saved as {filename}")
