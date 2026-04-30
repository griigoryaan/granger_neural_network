import torch
import numpy as np
from granger_neural_network import (simulate_lorenz_96,
                                simulate_var,
                                cLSTM,
                                cMLP,
                                train_model_ista)
from sklearn.metrics import roc_auc_score

X_lorenz, GC_true = simulate_lorenz_96(
    p=20, T=1000, F=10, seed=0)

X_tensor = torch.FloatTensor(X_lorenz).unsqueeze(0)

model_lstm = cLSTM(num_series=20, hidden=8)
train_model_ista(model_lstm, X_tensor,
                 context=10,
                 lam=0.1, lr=0.001,
                 max_iter=300)

model_mlp = cMLP(num_series=20, lag=5, hidden=8)
train_model_ista(model_mlp, X_tensor,
                 context=10,
                 lam=0.1, lr=0.001,
                 max_iter=300)

GC_lstm = model_lstm.GC(threshold=False).numpy()
GC_mlp = model_mlp.GC(threshold=False).numpy()

auroc_lstm = roc_auc_score(
    GC_true.flatten(),
    GC_lstm.flatten())

auroc_mlp = roc_auc_score(
    GC_true.flatten(),
    GC_mlp.flatten())

print("=== Лоренц-96, T=1000, F=10 ===")
print(f"cLSTM AUROC: {auroc_lstm*100:.1f}%")
print(f"cMLP  AUROC: {auroc_mlp*100:.1f}%")

X_var2, GC_var2 = simulate_var(p=20, T=1000, lag=2)
X_var_tensor = torch.FloatTensor(X_var2).unsqueeze(0)

model_lstm2 = cLSTM(num_series=20, hidden=8)
train_model_ista(model_lstm2, X_var_tensor,
                 context=10,
                 lam=0.1, lr=0.001,
                 max_iter=300)

model_mlp2 = cMLP(num_series=20, lag=5, hidden=8)
train_model_ista(model_mlp2, X_var_tensor,
                 context=10,
                 lam=0.1, lr=0.001,
                 max_iter=300)

GC_lstm2 = model_lstm2.GC(threshold=False).numpy()
GC_mlp2 = model_mlp2.GC(threshold=False).numpy()

auroc_lstm2 = roc_auc_score(
    GC_var2.flatten(),
    GC_lstm2.flatten())

auroc_mlp2 = roc_auc_score(
    GC_var2.flatten(),
    GC_mlp2.flatten())

print("=== VAR(2), T=1000 ===")
print(f"cLSTM AUROC: {auroc_lstm2*100:.1f}%")
print(f"cMLP  AUROC: {auroc_mlp2*100:.1f}%")