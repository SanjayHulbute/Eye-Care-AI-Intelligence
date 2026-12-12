from pathlib import Path
import json
import pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/synthetic/device_maintenance.csv")
X = df.drop(columns=["synthetic_device_id", "maintenance_required_30d"])
y = df["maintenance_required_30d"]
num = X.select_dtypes(include="number").columns.tolist()
cat = X.select_dtypes(exclude="number").columns.tolist()
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)
])
pipe = Pipeline([("prep", pre), ("model", RandomForestClassifier(
    n_estimators=120, max_depth=10, min_samples_leaf=4,
    class_weight="balanced", random_state=42, n_jobs=-1
))])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
pipe.fit(Xtr, ytr)
pred = pipe.predict(Xte)
prob = pipe.predict_proba(Xte)[:, 1]
metrics = {
    "roc_auc": float(roc_auc_score(yte, prob)),
    "confusion_matrix": confusion_matrix(yte, pred).tolist(),
    "classification_report": classification_report(yte, pred, output_dict=True, zero_division=0),
    "note": "Synthetic educational data; not representative of any real device."
}
out = ROOT / "outputs"
out.mkdir(exist_ok=True)
dump(pipe, out / "device_maintenance_model.joblib")
(out / "device_model_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
