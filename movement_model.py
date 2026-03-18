import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import optuna
import os

class SonarDataset(Dataset):
    def __init__(self, signals, labels):
        # signals shape: (N, 50000)
        # labels shape: (N,)
        self.signals = torch.from_numpy(signals).float()
        self.labels = torch.from_numpy(labels).float()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.signals[idx], self.labels[idx]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class SonarTransformer(nn.Module):
    def __init__(self, patch_size=1000, d_model=128, nhead=8, num_layers=3, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = 50000 // patch_size
        
        # 1. Linear Projection of Patches
        self.embedding = nn.Linear(patch_size, d_model)
        
        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=self.num_patches)
        
        # 3. Transformer Blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model*4, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. Global Pooling & MLP Head
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: (batch, 50000)
        batch_size = x.shape[0]
        
        # Patching
        # Ensure we only use the first multiple of patch_size (typically 50,000 is divisible by 1000, 500, etc)
        x = x[:, :self.num_patches * self.patch_size]
        x = x.view(batch_size, self.num_patches, self.patch_size)
        
        # Embedding
        x = self.embedding(x)
        x = self.pos_encoder(x)
        
        # Transformer
        x = self.transformer(x)
        
        # Global Pooling (Average)
        x = x.mean(dim=1)
        
        # Head
        return self.mlp_head(x).squeeze(-1)

def train_model(model, train_loader, val_loader, epochs=10, lr=1e-4, device='cpu'):
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_acc = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for signals, labels in train_loader:
            signals, labels = signals.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for signals, labels in val_loader:
                signals, labels = signals.to(device), labels.to(device)
                outputs = model(signals)
                predicted = (outputs > 0.5).float()
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
        best_val_acc = max(best_val_acc, val_acc)
        
    return best_val_acc

def objective(trial):
    # Hyperparameters to tune
    patch_size = trial.suggest_categorical('patch_size', [500, 1000, 2000])
    d_model = trial.suggest_categorical('d_model', [64, 128, 256])
    nhead = trial.suggest_categorical('nhead', [4, 8])
    num_layers = trial.suggest_int('num_layers', 2, 4)
    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    
    # Use a small subset for hyperparameter search speed
    # (Assuming data is already loaded in external scope)
    # ...
    # This is a placeholder for the actual trial loop
    return 0 

if __name__ == "__main__":
    print("Implementation for SonarTransformer loaded.")
