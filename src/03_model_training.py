import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, classification_report

from xgboost import XGBClassifier

df = pd.read_csv("data/simulated_customer_conversion_data.csv")

X = df.drop("conversion", axis=1)
y = df["conversion"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric="logloss"
)
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", model)
])


pipeline.fit(X_train, y_train)


y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
threshold = 0.35
y_pred = (y_pred_proba > threshold).astype(int)

auc = roc_auc_score(y_test, y_pred_proba)

print("AUC-ROC:", round(auc, 4))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nUsing threshold:", threshold)

import matplotlib.pyplot as plt

feature_names = pipeline.named_steps["preprocessing"].get_feature_names_out()

model = pipeline.named_steps["model"]

importances = model.feature_importances_

feature_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\nTop 10 Important Features:")
print(feature_importance_df.head(10))

plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df["feature"][:10], feature_importance_df["importance"][:10])
plt.gca().invert_yaxis()
plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("data/feature_importance.png")
plt.show()