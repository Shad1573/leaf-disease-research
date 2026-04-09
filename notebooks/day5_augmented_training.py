import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Load all datasets
X_clean = np.load("X_train.npy")
X_blur = np.load("X_train_blur.npy")
X_dark = np.load("X_train_dark.npy")
X_noise = np.load("X_train_noise.npy")
y_clean = np.load("y_train.npy")  # labels same for all

# Combine datasets
X_augmented = np.concatenate([X_clean, X_blur, X_dark, X_noise], axis=0)
y_augmented = np.concatenate([y_clean, y_clean, y_clean, y_clean], axis=0)

print("Augmented dataset shape:", X_augmented.shape, y_augmented.shape)

# Shuffle dataset
indices = np.arange(len(X_augmented))
np.random.shuffle(indices)
X_augmented = X_augmented[indices]
y_augmented = y_augmented[indices]

# Convert to PyTorch tensors
X_t = torch.tensor(X_augmented.transpose(0,3,1,2), dtype=torch.float32)
y_t = torch.tensor(y_augmented, dtype=torch.long)

dataset = TensorDataset(X_t, y_t)

# Split into train/test (80/20)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Tiny ResNet (reuse from Day 3/4)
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

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TinyResNet().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
epochs = 15
for epoch in range(epochs):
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

# Evaluation on clean test set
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
print(f"Test Accuracy on augmented dataset: {acc:.2f}%")

# Save model
torch.save(model.state_dict(), "tiny_resnet_augmented.pth")
print("Augmented Tiny ResNet model saved as tiny_resnet_augmented.pth")