# Sonar Movement Detection (Transformer-Based LLM Logic) 🌊🤖

This project implements a high-accuracy movement detection system using a **Transformer architecture** (LLM-style) optimized for sonar pulse signals.

## 📂 Project Structure

```bash
machineLearning-2/
├── analysis/               # Performance reports and analysis scripts
│   ├── deep_analysis.py    # Detailed accuracy breakdown script
│   └── outputs/            # Visualizations (Confusion matrix, Accuracy charts)
├── data/
│   ├── raw/                # Original Sony Sonar CSV datasets
│   └── processed/          # Unified datasets (sonar_data_unified.parquet)
├── models/
│   ├── movement_detector.pth # Final trained Transformer weights
│   ├── scaler.joblib       # Signal normalization parameters
│   └── best_params.txt     # Optimized hyperparameters (from Optuna)
├── src/                    # Core pipeline scripts
│   ├── movement_model.py   # Transformer (PatchTST) Architecture
│   ├── consolidate_data.py # Data engineering pipeline
│   └── train_transformer.py # Optimization & Training scripts
├── detect.py               # 🚀 MAIN ENTRY: Real-time inference script
├── README.md               # You are here
└── Technical_Report.md     # Deep dive into the architecture
```

## 🚀 Quick Start: Inference

To detect movement on a single sonar signal:

1.  Open `detect.py`.
2.  Update the path to your CSV row file.
3.  Run the script:
    ```bash
    python detect.py
    ```

## 🧠 Model Logic (High Level)
- **Tokenization:** Splits 50,000 sampling points into 100 "patches" (tokens).
- **Self-Attention:** 8 Attention Heads analyze the pulse to find moving object signatures.
- **Accuracy:** **99.6%** consistent performance across 70m - 170m ranges.

## 🛠️ Data Engineering
The raw data (4.4GB) has been optimized into a **1GB Parquet file** using `float32` precision. This allows for training on standard consumer hardware without running out of RAM.

---
*Created by Antigravity AI for FUAS Machine Learning Project.*
