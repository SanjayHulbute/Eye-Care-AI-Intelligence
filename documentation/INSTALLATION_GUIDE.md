
# Installation Guide
## Eye Care AI Intelligence

### 1. System Requirements

Recommended development environment:

- Windows 10 or Windows 11.
- Python version compatible with project dependencies.
- Visual Studio Code.
- Git.
- Internet connection for package installation.

Hardware requirements depend on the selected AI model
and image-processing workload.

### 2. Clone the Repository

Open PowerShell or VS Code terminal:

```bash
git clone https://github.com/SanjayHulbute/Eye-Care-AI-Intelligence.git
```

Navigate into the project:

```bash
cd Eye-Care-AI-Intelligence
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again.

### 5. Install Dependencies

Core dependencies:

```bash
pip install -r requirements-core.txt
```

RAG dependencies:

```bash
pip install -r requirements-rag.txt
```

Computer vision dependencies:

```bash
pip install -r requirements-vision.txt
```

### 6. Run the Application

Main dashboard:

```bash
streamlit run app/dashboard.py
```

OCT prediction interface:

```bash
streamlit run app/oct_prediction.py
```

RAG chatbot interface:

```bash
streamlit run app/rag_dashboard.py
```

These commands assume the respective files are
configured as standalone Streamlit entry points.

### 7. Model and Dataset Requirements

Before running OCT prediction, ensure that:

- Required trained model files are available.
- Dataset paths are correctly configured.
- Image preprocessing settings are consistent.
- Model dependencies are installed.

Large datasets and trained model files may need to
be downloaded or configured separately.

### 8. Configuration

If the application uses API keys or other credentials,
store them in environment variables or an appropriate
local secrets configuration.

Never upload API keys, passwords, or private credentials
to GitHub.

### 9. Troubleshooting

#### Python not recognized

Verify Python installation:

```bash
python --version
```

#### Streamlit not recognized

Install Streamlit if it is a project dependency:

```bash
pip install streamlit
```

#### Missing Python packages

Install the relevant requirements file:

```bash
pip install -r requirements-core.txt
```

#### Model file not found

Check model paths and confirm that required trained
model artifacts are available.

#### Port already in use

Run Streamlit on another port:

```bash
streamlit run app/dashboard.py --server.port 8502
```

### 10. Support

For project issues, review the source code and
repository documentation.

GitHub Repository:

https://github.com/SanjayHulbute/Eye-Care-AI-Intelligence
