
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

models = {
    "PATIENT RISK MODEL": ROOT / "outputs/patient_risk_model.joblib",
    "DEVICE MAINTENANCE MODEL": ROOT / "outputs/device_maintenance_model.joblib"
}

for name, path in models.items():
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    model = joblib.load(path)

    print("\nModel type:", type(model).__name__)
    print("Expected input features:")
    print(getattr(model, "feature_names_in_", "Not available"))

    if hasattr(model, "named_steps"):
        print("\nPipeline steps:")
        for step_name, step in model.named_steps.items():
            print(step_name, ":", type(step).__name__)

datasets = {
    "PATIENT DATA": ROOT / "data/synthetic/patient_risk.csv",
    "DEVICE DATA": ROOT / "data/synthetic/device_maintenance.csv"
}

for name, path in datasets.items():
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    df = pd.read_csv(path)

    print("Columns:", df.columns.tolist())
    print("\nSample:")
    print(df.head(2).to_string(index=False))
