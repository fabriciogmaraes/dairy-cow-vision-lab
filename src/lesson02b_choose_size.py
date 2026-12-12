import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

device = "cuda" if torch.cuda.is_available() else "cpu"

# Same synthetic data as lesson 02 (invented values)
pts, labels = make_circles(n_samples=600, noise=0.1, factor=0.4, random_state=42)
X = np.column_stack([38.0 + 1.5 * pts[:, 0], 5.5 + 1.5 * pts[:, 1]])
y = 1 - labels

# 60% train / 20% validation / 20% test
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

mean, std = X_tr.mean(0), X_tr.std(0)  # train statistics only

def prep(X, y):
    Xt = torch.tensor((X - mean) / std, dtype=torch.float32).to(device)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(device)
    return Xt, yt

Xtr, ytr = prep(X_tr, y_tr)
Xval, yval = prep(X_val, y_val)
Xte, yte = prep(X_te, y_te)

def build(hidden):
    return nn.Sequential(
        nn.Linear(2, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, 1),
    ).to(device)

def train(model, epochs=500, lr=0.01):
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        loss = loss_fn(model(Xtr), ytr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def accuracy(model, X, y):
    with torch.no_grad():
        return ((model(X) > 0).float() == y).float().mean().item()

# Try several sizes, compare on VALIDATION only
results = []
for hidden in [2, 4, 8, 16, 32, 64, 256]:
    torch.manual_seed(42)  # same starting point for a fair comparison
    model = build(hidden)
    train(model)
    n_params = sum(p.numel() for p in model.parameters())
    val_acc = accuracy(model, Xval, yval)
    results.append((hidden, n_params, val_acc, model))
    print(f"hidden {hidden:4d} | params {n_params:6d} | val acc {val_acc:.1%}")

# Rule decided BEFORE looking: smallest model within 1 pp of the best
best = max(r[2] for r in results)
chosen = next(r for r in results if r[2] >= best - 0.01)
print(f"\nChosen: hidden={chosen[0]} ({chosen[1]} params)")
print(f"Test accuracy (opened once): {accuracy(chosen[3], Xte, yte):.1%}")