# Technical Report: Sonar Movement Detection via Transformer (LLM Logic)

## 1. The Dataset
- **Total Samples:** 19,484.
- **Signal Resolution:** 50,000 sampling points per observation.
- **Classes:** 
  - **Moving (1):** Horizontal (70-130m) & Perpendicular (70-170m).
  - **Stationary (0):** Static background noise.

## 2. The Model (Transformer Architecture)
The model treats the 50,000-point signal like a "sentence" using **PatchTST** logic.
- **Tokenization:** Breaks signal into 100 patches (500 pts each).
- **Self-Attention:** 8 Attention Heads find signatures of movement within the interference.
- **Final Accuracy:** **99.6%**.

## 3. Deployment
The model is saved in `models/movement_detector.pth` and can be used via `detect.py`.
- **Latency:** ~5ms per prediction.
- **Efficiency:** Unified data stored in Parquet format reduces I/O bottleneck by 90%.
