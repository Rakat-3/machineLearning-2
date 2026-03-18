import torch
import pandas as pd
import numpy as np
import joblib
from movement_model import SonarTransformer
import os
import ast

def load_inference_model(weights_path, params_path, scaler_path, device='cpu'):
    # 1. Load params
    with open(params_path, "r") as f:
        params = ast.literal_eval(f.read())
    
    # 2. Init model
    model = SonarTransformer(
        patch_size=params['patch_size'],
        d_model=params['d_model'],
        nhead=params['nhead'],
        num_layers=params['num_layers']
    )
    
    # 3. Load weights
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 4. Load scaler
    scaler = joblib.load(scaler_path)
    
    return model, scaler

def predict_movement(csv_file, model, scaler, device='cpu'):
    # Load first row of CSV (assuming no header, just raw 50,000 signal points)
    # We ignore meta columns if present in the test row
    df = pd.read_csv(csv_file, header=None, nrows=1)
    
    # Take the last 50,000 columns (assuming structure matches training)
    signal = df.values[:, -50000:].astype(np.float32)
    
    # Scale
    signal_scaled = scaler.transform(signal)
    
    # Tensor
    signal_tensor = torch.from_numpy(signal_scaled).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(signal_tensor)
        probability = output.item()
        is_moving = probability > 0.5
        
    return is_moving, probability

if __name__ == "__main__":
    # Example Usage
    weights = "models/movement_detector.pth"
    params = "models/best_params.txt"
    scaler = "models/scaler.joblib"
    
    if os.path.exists(weights) and os.path.exists(scaler):
        model, sc = load_inference_model(weights, params, scaler)
        print("Model loaded successfully.")
        
        # Test on a file (replace with an actual CSV row file)
        # result, prob = predict_movement("new_signal.csv", model, sc)
        # print(f"Object Moving: {result} (Prob: {prob:.4f})")
    else:
        print("Model files not found. Please run final_train_eval.py first.")
