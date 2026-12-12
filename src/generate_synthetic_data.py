from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

# Entirely synthetic educational data; not clinical records.
n = 2500
age = rng.integers(18, 90, n)
diabetes_years = np.clip(rng.normal(6, 5, n), 0, 35).round(1)
hba1c = np.clip(rng.normal(7.1, 1.3, n), 4.2, 13.5).round(1)
hypertension = rng.binomial(1, 0.32, n)
smoking = rng.binomial(1, 0.18, n)
bmi = np.clip(rng.normal(27, 4.5, n), 16, 45).round(1)

logit = (-5.2 + 0.035*(age-45) + 0.075*diabetes_years +
         0.42*(hba1c-6.5) + 0.55*hypertension + 0.25*smoking +
         0.025*(bmi-25))
prob = 1 / (1 + np.exp(-logit))
risk_flag = rng.binomial(1, prob)
patients = pd.DataFrame({
    "record_id": [f"SYN-P-{i:05d}" for i in range(n)],
    "age": age, "diabetes_duration_years": diabetes_years,
    "hba1c_percent": hba1c, "hypertension": hypertension,
    "smoking_status": smoking, "bmi": bmi,
    "synthetic_risk_flag": risk_flag
})
patients.to_csv(OUT / "patient_risk.csv", index=False)

# Synthetic device telemetry/service events; no real manufacturer data.
m = 3000
operating_hours = rng.uniform(100, 12000, m).round(1)
device_age = rng.uniform(0.2, 12, m).round(1)
temperature = rng.normal(41, 4.5, m).clip(25, 65).round(1)
vibration = rng.lognormal(-0.2, 0.55, m).clip(0.05, 5).round(2)
error_events = rng.poisson(1.2 + operating_hours/9000 + device_age/8, m)
service_count = rng.poisson(0.5 + device_age/4, m)
downtime = (error_events * rng.uniform(0.5, 3.5, m) +
            rng.exponential(1.0, m)).round(1)
score = (-5 + 0.00025*operating_hours + 0.18*device_age +
         0.045*(temperature-40) + 0.55*vibration +
         0.24*error_events - 0.12*service_count)
p = 1/(1+np.exp(-score))
failure = rng.binomial(1, p)
devices = pd.DataFrame({
    "synthetic_device_id": [f"SYN-D-{i:05d}" for i in range(m)],
    "device_category": rng.choice(["Ophthalmic imaging", "Surgical system", "Diagnostic instrument"], m),
    "device_age_years": device_age, "operating_hours": operating_hours,
    "temperature_c": temperature, "vibration_index": vibration,
    "error_events_90d": error_events, "maintenance_count": service_count,
    "downtime_hours_90d": downtime, "maintenance_required_30d": failure
})
devices.to_csv(OUT / "device_maintenance.csv", index=False)
print(f"Created {len(patients)} synthetic patient rows and {len(devices)} synthetic device rows in {OUT}")
