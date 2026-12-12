import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Synthetic data: "normal" cows in the middle, "abnormal" around (invented values)
pts, labels = make_circles(n_samples=600, noise=0.1, factor=0.4, random_state=42)
X_raw = np.column_stack([38.0 + 1.5 * pts[:, 0],   # udder temp (°C)
                         5.5 + 1.5 * pts[:, 1]])   # milk conductivity (mS/cm)
y_raw = 1 - labels  # inner circle -> 0 (normal), outer ring -> 1 (abnormal)

# 2) Train/test split (70/30), keeping class proportions
X_tr, X_te, y_tr, y_te = train_test_split(
    X_raw, y_raw, test_size=0.3, stratify=y_raw, random_state=42)

X_tr = torch.tensor(X_tr, dtype=torch.float32)
X_te = torch.tensor(X_te, dtype=torch.float32)
y_tr = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
y_te = torch.tensor(y_te, dtype=torch.float32).unsqueeze(1)

# 3) Normalize using TRAIN statistics only (avoids data leakage)
mean, std = X_tr.mean(0), X_tr.std(0)
Xtr = ((X_tr - mean) / std).to(device)
Xte = ((X_te - mean) / std).to(device)
ytr, yte = y_tr.to(device), y_te.to(device)

# 4) Two models: a single neuron vs a multi-layer network (MLP)
neuron = nn.Linear(2, 1).to(device)
HIDDEN = 16  # neurons per hidden layer: change ONLY this number

mlp = nn.Sequential(
    nn.Linear(2, HIDDEN), nn.ReLU(),
    nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
    nn.Linear(HIDDEN, 1),
).to(device)

def train(model, epochs=500, lr=0.01):
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train": [], "test": []}
    for epoch in range(epochs):
        loss = loss_fn(model(Xtr), ytr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():  # test set: only measure, never learn
            test_loss = loss_fn(model(Xte), yte)
        history["train"].append(loss.item())
        history["test"].append(test_loss.item())
    return history

def accuracy(model, X, y):
    with torch.no_grad():
        return ((model(X) > 0).float() == y).float().mean().item()

hist_neuron = train(neuron)
hist_mlp = train(mlp)

for name, model in [("Single neuron", neuron), ("MLP", mlp)]:
    print(f"{name:14s} | train acc {accuracy(model, Xtr, ytr):.1%} "
          f"| test acc {accuracy(model, Xte, yte):.1%}")

# 5) Plots: both decision boundaries + loss curves
def plot_boundary(ax, model, title):
    xx, yy = torch.meshgrid(torch.linspace(35, 41, 200),
                            torch.linspace(3, 8, 200), indexing="xy")
    grid = torch.stack([xx.ravel(), yy.ravel()], 1)
    with torch.no_grad():
        prob = torch.sigmoid(model(((grid - mean) / std).to(device))).cpu().reshape(xx.shape)
    ax.contourf(xx, yy, prob, levels=20, cmap="RdYlGn_r", alpha=0.5)
    te = X_te.numpy()
    lab = y_te.squeeze().numpy()
    ax.scatter(te[lab == 0, 0], te[lab == 0, 1], c="green", s=12, label="normal (test)")
    ax.scatter(te[lab == 1, 0], te[lab == 1, 1], c="red", s=12, label="abnormal (test)")
    ax.set_xlabel("Udder temperature (°C)")
    ax.set_ylabel("Milk conductivity (mS/cm)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
plot_boundary(axes[0], neuron, "Single neuron (a straight line)")
plot_boundary(axes[1], mlp, f"MLP 2-{HIDDEN}-{HIDDEN}-1")
axes[2].plot(hist_mlp["train"], label="MLP train")
axes[2].plot(hist_mlp["test"], label="MLP test")
axes[2].plot(hist_neuron["train"], "--", label="Neuron train")
axes[2].plot(hist_neuron["test"], "--", label="Neuron test")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Loss")
axes[2].set_title("Loss curves")
axes[2].legend()
plt.tight_layout()
plt.show()