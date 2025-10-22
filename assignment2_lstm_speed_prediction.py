# assignment2_lstm_speed_prediction.py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import random

random.seed(1); np.random.seed(1); torch.manual_seed(1)

# ---------- 1) Synthetic sequence generation ----------
def generate_speed_series(seq_len=500, label_type='normal'):
    speed = np.zeros(seq_len)
    speed[0] = np.random.uniform(5,15)
    for i in range(1, seq_len):
        if label_type == 'aggressive':
            a = np.random.normal(0.2, 1.0)
            if np.random.rand() < 0.05: a -= np.random.uniform( -6.0, -3.0)
        elif label_type == 'calm':
            a = np.random.normal(0.02, 0.2)
            if np.random.rand() < 0.01: a -= np.random.uniform(-2.0, -0.5)
        else:
            a = np.random.normal(0.08, 0.5)
            if np.random.rand() < 0.02: a -= np.random.uniform(-3.0, -1.0)
        speed[i] = max(0.0, speed[i-1] + a*0.1)
    return speed

# Build dataset: many short sequences
all_series = []
for _ in range(200): all_series.append(generate_speed_series(400, 'normal'))
for _ in range(100): all_series.append(generate_speed_series(400, 'aggressive'))
for _ in range(100): all_series.append(generate_speed_series(400, 'calm'))
all_series = np.array(all_series)  # shape (400, 400)

# Standardize globally
mean_all = all_series.mean()
std_all = all_series.std()
all_series = (all_series - mean_all) / std_all

# Build sliding windows
SEQ_LEN = 20
X = []
Y = []
for series in all_series:
    for i in range(len(series) - SEQ_LEN - 1):
        x = series[i:i+SEQ_LEN]
        y = series[i+SEQ_LEN]  # next-step speed (normalized)
        X.append(x)
        Y.append(y)
X = np.array(X)
Y = np.array(Y)

print("Samples:", X.shape)

# Dataset & DataLoader
class SeqDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)  # (N, seq_len, 1)
        self.Y = torch.tensor(Y, dtype=torch.float32).unsqueeze(-1)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

# split
perm = np.random.permutation(len(X))
train_idx = perm[:int(0.8*len(X))]
val_idx = perm[int(0.8*len(X)):int(0.9*len(X))]
test_idx = perm[int(0.9*len(X)):]

train_ds = SeqDataset(X[train_idx], Y[train_idx])
val_ds = SeqDataset(X[val_idx], Y[val_idx])
test_ds = SeqDataset(X[test_idx], Y[test_idx])

train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=256)
test_loader = DataLoader(test_ds, batch_size=256)

# ---------- 2) LSTM model ----------
class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)  # out: (batch, seq_len, hidden)
        h = out[:, -1, :]      # last time-step
        return self.fc(h)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LSTMRegressor().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# ---------- 3) Training ----------
EPOCHS = 10
train_losses = []
val_losses = []
for ep in range(1, EPOCHS+1):
    model.train()
    running = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        loss = criterion(pred, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        running += loss.item() * xb.size(0)
    train_loss = running / len(train_loader.dataset)
    train_losses.append(train_loss)

    model.eval()
    running = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            running += loss.item() * xb.size(0)
    val_loss = running / len(val_loader.dataset)
    val_losses.append(val_loss)
    print(f"Epoch {ep}/{EPOCHS}  TrainLoss={train_loss:.6f}  ValLoss={val_loss:.6f}")

# Plot losses
plt.plot(train_losses, label='train'); plt.plot(val_losses, label='val')
plt.legend(); plt.title("LSTM training loss"); plt.xlabel("Epoch"); plt.show()

# ---------- 4) Test predictions: show examples ----------
model.eval()
xb, yb = next(iter(test_loader))
xb, yb = xb.to(device), yb.to(device)
with torch.no_grad():
    preds = model(xb).cpu().numpy().flatten()
true = yb.cpu().numpy().flatten()

# Denormalize for readability
preds_dn = preds * std_all + mean_all
true_dn = true * std_all + mean_all

plt.figure(figsize=(8,4))
plt.plot(true_dn[:200], label='True next-speed')
plt.plot(preds_dn[:200], label='Predicted next-speed', alpha=0.7)
plt.legend(); plt.title("Sample predictions (denormalized speeds)"); plt.show()

# compute test MSE
mse = 0.0
count = 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        p = model(xb)
        mse += criterion(p, yb).item() * xb.size(0)
        count += xb.size(0)
print("Test MSE (normalized):", mse / count)
