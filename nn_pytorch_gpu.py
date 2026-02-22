import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import time

training_dataset = pd.read_csv("dataset/mnist_train.csv")
training_dataset = np.array(training_dataset)
m,n = training_dataset.shape

val_data = training_dataset[:1000]
train_data = training_dataset[1000:]

X_val = val_data[:, 1:].T / 255.0   # shape (784, 1000)
Y_val = val_data[:, 0].astype(int)   # shape (1000,)

X_train = train_data[:, 1:].T / 255.0
Y_train = train_data[:, 0].astype(int)

X_val = torch.tensor(X_val, dtype=torch.float32)
Y_val = torch.tensor(Y_val, dtype=torch.long)
X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.long)

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 10)
        self.fc2 = nn.Linear(10, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)   # logits
        return x


X_train = torch.t(X_train)
X_val = torch.t(X_val) 
BATCH_SIZE = 32
# Create the TensorDatasets
train_dataset = TensorDataset(X_train, Y_train)
val_dataset = TensorDataset(X_val, Y_val)

# Create the DataLoaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,pin_memory=True,num_workers=4,persistent_workers=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,pin_memory=True,num_workers=4,persistent_workers=True)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeuralNetwork().to(device)
    criterion = nn.CrossEntropyLoss()
    learning_rate = 1e-3
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print(f"Model instantiated and set to device: {device}")
    print(f"Loss Function: {criterion.__class__.__name__}")
    print(f"Optimizer: {optimizer.__class__.__name__}")

    def run_profiler(model, loader):
        model.train()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA
            ],
            record_shapes=True,
            profile_memory=True
        ) as prof:
            for step, (data, target) in enumerate(loader):
                if step >= 10:
                    break
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        print("\n=== PROFILER RESULTS ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

    train_loss_history = []
    val_loss_history = []
    val_acc_history = []
    epoch_times = []

    EPOCHS = 10 

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(EPOCHS):
        model.train()

        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.time()

        running_loss = 0.0
        for data, target in train_loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = time.time() - start
        epoch_times.append(epoch_time)

        avg_train_loss = running_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        model.eval()
        val_loss = 0.0
        correct = 0

        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                output = model(data)
                loss = criterion(output, target)

                val_loss += loss.item()
                correct += (output.argmax(1) == target).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100.0 * correct / len(val_loader.dataset)

        val_loss_history.append(avg_val_loss)
        val_acc_history.append(val_acc)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"GPU Time: {epoch_time:.3f}s | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

    if device.type == "cuda":
        run_profiler(model, train_loader)
        print(f"\nPeak GPU memory: {torch.cuda.max_memory_allocated() / 1e6:.2f} MB")

    # Plots
    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss_history, label="Train Loss")
    plt.plot(epochs, val_loss_history, label="Val Loss")
    plt.legend()
    plt.title("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_acc_history, label="Val Accuracy")
    plt.legend()
    plt.title("Accuracy")

    plt.tight_layout()
    plt.show()