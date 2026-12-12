from pathlib import Path
import json
import pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data/synthetic/patient_risk.csv")
X = data.drop(columns=["record_id", "synthetic_risk_flag"])
y = data["synthetic_risk_flag"]
numeric = X.columns.tolist()
prep = ColumnTransformer([("num", Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
]), numeric)])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
report = classification_report(y_test, pred, output_dict=True, zero_division=0)
metrics = {
    "roc_auc": float(roc_auc_score(y_test, proba)),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    "classification_report": report,
    "note": "Synthetic educational dataset; metrics do not indicate clinical performance."
}
out = ROOT / "outputs"
out.mkdir(exist_ok=True)
dump(model, out / "patient_risk_model.joblib")
(out / "patient_model_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
