# Geo AI Explainable AI (XAI) Dashboard

An interactive, high-performance web dashboard designed for geophysicists and geologists to explore, interpret, and validate machine learning predictions on well-log datasets. The dashboard uses **Gradio**, **Plotly**, and **SHAP (SHapley Additive exPlanations)** to provide both global insights and fine-grained local interpretability along the depth axis.

---

## 🚀 Key Features

* **Interactive Plotly Log Plot (3 Tracks)**:
  * *Track 1 (Well Log Curve)*: Displays the actual Gamma Ray (`gr`) log.
  * *Track 2 (Prediction Profile)*: Visualizes model predictions against actual target measurements side-by-side along the depth axis.
  * *Track 3 (SHAP Depth Track)*: Plots SHAP values of the top 3 most influential features across all depths to observe physical consistency.
  * *Synchronized Vertical Zoom*: Zooming or panning vertically on any log track automatically pans and zooms the other tracks simultaneously.
  * *Unified Hover Tooltip*: Moving your cursor over a depth highlights exact values and SHAP contributions across all tracks at once.
* **Model Performance Widget**: Displays cross-validation (CV) evaluation metrics (overall RMSE and fold-by-fold scores) dynamically in the sidebar based on the selected model.
* **Depth Explorer & Local Explanations**: A slider allows users to explore specific depths. The dashboard dynamically renders a native **SHAP Waterfall Plot** explaining the positive/negative contributions of each feature at that exact point.
* **On-Demand Caching for Large Datasets**: Efficiently parses unique well IDs and handles cache misses from the heavy 7.4GB main CSV dataset, resulting in near-instantaneous subsequent load times (<50ms).
* **SHAP Caching & Downsampling**: Caches computed SHAP values to disk. Supports a downsampling slider to accelerate SHAP computations on newly uploaded well data.

---

## 📁 Repository Structure

```
├── data/                  # Place train.csv here (git-ignored)
│   ├── unique_wells.json  # Auto-cached list of unique well IDs
│   ├── wells_cache/       # Auto-extracted individual well data
│   └── shap_cache/        # Auto-cached calculated SHAP pkl files
├── models/                # Contains trained cross-validation models
│   ├── catboost-1/        
│   ├── catboost-2/
│   ├── lightgbm-1/
│   ├── lightgbm-2/
│   └── lightgbm-3/
├── app.py                 # Main Gradio application (UI & plotting logic)
├── shap_engine.py         # Backend model/data loading and SHAP calculations
├── requirements.txt       # Python package dependencies
└── .gitignore             # Gitignore file for caching & large files
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
Ensure you have Python (3.10 is recommended) installed.

### 2. Set Up Virtual Environment
Initialize a virtual environment to manage dependencies locally:
```bash
python -m venv .venv
```

Activate the virtual environment:
* **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
* **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies
Install all required packages from the `requirements.txt` file:
```bash
pip install -r requirements.txt
```
*(Note: Installs `numpy<2` to ensure backward compatibility with `joblib` model serialization structures).*

### 4. Add Datasets and Models
* Place your main dataset `train.csv` inside the `data/` directory.
* Ensure your trained `.pkl` model files are located inside their respective subdirectories within `models/` (e.g. `models/lightgbm-1/lgbmregressor_trainer_xxxx.pkl`).

---

## 🏃 Running the Application

Start the Gradio dashboard web server:
```bash
python app.py
```

Open your web browser and navigate to the local URL:
👉 **[http://127.0.0.1:7860](http://127.0.0.1:7860)**

## Well Log Interpretation
![alt text](<Screenshot 2026-06-17 185236.png>)

## Depth Explorer (Local Feature Contributions)
![alt text](<Screenshot 2026-06-17 185256.png>)

## Global Model Behavior
![alt text](<Screenshot 2026-06-17 185256-1.png>)

---
