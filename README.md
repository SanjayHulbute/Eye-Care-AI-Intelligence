# Eye Care AI Intelligence Platform — Starter

A local, educational portfolio project using public ophthalmology data and clearly labelled synthetic operational data. It is not an Alcon product and is not a medical diagnostic tool.

## Hardware profile
Designed to begin on Windows with 8 GB RAM and Intel integrated graphics. Use small datasets, batch processing, CPU inference, and one module at a time.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-core.txt
```
If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Generate local synthetic datasets
```powershell
python src\generate_synthetic_data.py
```
Creates:
- `data\synthetic\patient_risk.csv`
- `data\synthetic\device_maintenance.csv`

These are artificial records, not real patient or Alcon device data.

## Train the two baseline models
```powershell
python src\train_patient_model.py
python src\train_device_model.py
```
Metrics and model files are written to `outputs\`.

## OCT2017 image data
Download from Mendeley Data: https://data.mendeley.com/datasets/rscbjbr9sj/1
Dataset: Labeled Optical Coherence Tomography (OCT) for Classification, 5.4 GB, CC BY 4.0.
For this PC, do not extract/train the full dataset initially. Download only if you have enough free space; extract a small balanced sample (e.g. 100–250 images per class) to:
`data\oct\train\CNV`, `DME`, `DRUSEN`, `NORMAL`.
Keep the dataset's attribution and license with your project.

## Optional APTOS dataset
https://www.kaggle.com/competitions/aptos2019-blindness-detection/data
Requires Kaggle login and acceptance of competition rules. The data is restricted to non-commercial uses under the competition rules. Do not redistribute it.

## Suggested build order
1. Local setup + synthetic data + baseline models.
2. EDA and Streamlit dashboard.
3. OCT image classifier with a small balanced sample and CPU training.
4. RAG assistant over public technical manuals you are permitted to use.
5. FastAPI + Docker packaging after the modules work independently.

## Safety and claims
Do not use patient-identifiable data. Do not use model output for clinical decisions. Report limitations and class-wise metrics. Avoid claiming clinical validation or affiliation with Alcon.
