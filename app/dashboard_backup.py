from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Eye Care AI Intelligence", layout="wide")
st.title("Eye Care AI Intelligence Platform")
st.caption("Educational portfolio prototype • public and synthetic data only • not for clinical use")

pfile = ROOT / "data/synthetic/patient_risk.csv"
dfile = ROOT / "data/synthetic/device_maintenance.csv"
if not pfile.exists() or not dfile.exists():
    st.warning("First run: python src/generate_synthetic_data.py")
    st.stop()

patients = pd.read_csv(pfile)
devices = pd.read_csv(dfile)
a, b, c = st.columns(3)
a.metric("Synthetic patient records", f"{len(patients):,}")
b.metric("Synthetic device records", f"{len(devices):,}")
c.metric("Synthetic maintenance flags", f"{devices.maintenance_required_30d.sum():,}")

tab1, tab2 = st.tabs(["Patient analytics", "Device analytics"])
with tab1:
    st.subheader("Synthetic patient risk dataset")
    st.dataframe(patients.head(100), use_container_width=True)
    st.bar_chart(patients.groupby("synthetic_risk_flag").size())
with tab2:
    st.subheader("Synthetic device maintenance dataset")
    st.dataframe(devices.head(100), use_container_width=True)
    st.bar_chart(devices.groupby("device_category")["downtime_hours_90d"].mean())
