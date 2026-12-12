import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(42)  # same random numbers every run
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# 1) Synthetic data: 200 "healthy" and 200 "mastitis" cows (invented values)
n = 200
healthy = torch.stack([torch.normal(37.5, 0.5, (n,)),   # udder temp (°C)
                       torch.normal(5.0, 0.5, (n,))], 1) # milk conductivity (mS/cm)
mastitis = torch.stack([torch.normal(39.0, 0.6, (n,)),
                        torch.normal(6.5, 0.6, (n,))], 1)

X = torch.cat([healthy, mastitis])
y = torch.cat([torch.zeros(n), torch.ones(n)]).unsqueeze(1)  # 0 = healthy, 1 = mastitis

# 2) Normalize: put both features on the same scale
mean, std = X.mean(0), X.std(0)
Xn = ((X - mean) / std).to(device)
y = y.to(device)

# 3) One neuron: 2 inputs -> 1 output (weighted sum + bias)
model = nn.Linear(2, 1).to(device)
loss_fn = nn.BCEWithLogitsLoss()  # applies sigmoid + measures the error
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 4) Training loop
for epoch in range(101):
    logits = model(Xn)            # forward
    loss = loss_fn(logits, y)     # how wrong?
    optimizer.zero_grad()
    loss.backward()               # gradients
    optimizer.step()              # update weights
    if epoch % 10 == 0:
        acc = ((logits > 0).float() == y).float().mean()
        print(f"epoch {epoch:3d} | loss {loss.item():.4f} | accuracy {acc.item():.1%}")

print("Learned weights:", model.weight.data.cpu().numpy(), "bias:", model.bias.data.cpu().numpy())

# 5) Plot what the neuron learned
xx, yy = torch.meshgrid(torch.linspace(35.5, 41, 200),
                        torch.linspace(3, 9, 200), indexing="xy")
grid = torch.stack([xx.ravel(), yy.ravel()], 1)
with torch.no_grad():
    prob = torch.sigmoid(model(((grid - mean) / std).to(device))).cpu().reshape(xx.shape)

plt.contourf(xx, yy, prob, levels=20, cmap="RdYlGn_r", alpha=0.5)
plt.colorbar(label="P(mastitis)")
plt.scatter(healthy[:, 0], healthy[:, 1], c="green", s=10, label="healthy")
plt.scatter(mastitis[:, 0], mastitis[:, 1], c="red", s=10, label="mastitis")
plt.xlabel("Udder temperature (°C)")
plt.ylabel("Milk conductivity (mS/cm)")
plt.title("A single neuron learning a decision boundary (synthetic data)")
plt.legend()
plt.show()