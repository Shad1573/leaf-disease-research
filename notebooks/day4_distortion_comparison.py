import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Load clean test data (we always evaluate on clean test set)
X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

X_test_t = torch.tensor(X_test.transpose(0,3,1,2), dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)
test_dataset = TensorDataset(X_test_t, y_test_t)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Load distorted training datasets
distortions = ["blur", "dark", "noise"]
train_data_files = {
    "blur": "X_train_blur.npy",
    "dark": "X_train_dark.npy",
    "noise": "X_train_noise.npy"
}
y_train = np.load("y_train.npy")  # same labels for all distortions

# Tiny ResNet definition (reuse from Day 3)
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride),
                nn.BatchNorm2d(out_channels)
            )
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class TinyResNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.layer1 = ResidualBlock(3, 16)
        self.layer2 = ResidualBlock(16, 32)
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(32, num_classes)
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

results = {}

for dist in distortions:
    print(f"\nTraining on {dist} dataset")
    X_train = np.load(train_data_files[dist])
    X_train_t = torch.tensor(X_train.transpose(0,3,1,2), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    model = TinyResNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train for 10 epochs
    for epoch in range(10):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}")

    # Evaluate on clean test set
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs,1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100*correct/total
    results[dist] = acc
    print(f"Test Accuracy on clean test set after training on {dist}: {acc:.2f}%")

# Summary
print("\n=== Distortion Comparison Results ===")
for k,v in results.items():
    print(f"{k}: {v:.2f}%")