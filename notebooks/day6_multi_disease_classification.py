# day6_multi_disease_classification.py
# Multi-class classification: Healthy, Early Blight, Late Blight
# Day 6 – Leaf Disease Research Project

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
classes = ['healthy', 'early_blight', 'late_blight']
path = 'dataset/'  # Change this to your dataset folder

data = []
labels = []

for label in classes:
    folder = os.path.join(path, label)
    if not os.path.exists(folder):
        continue
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (128, 128))
        data.append(img)
        labels.append(classes.index(label))

data = np.array(data, dtype=np.float32)
labels = np.array(labels)

# Normalize
data /= 255.0

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# -----------------------------
# Step 2: Convert to PyTorch Dataloader
# -----------------------------
X_train_t = torch.tensor(X_train.transpose(0,3,1,2), dtype=torch.float32)  # N,C,H,W
y_train_t = torch.tensor(y_train, dtype=torch.long)

X_test_t = torch.tensor(X_test.transpose(0,3,1,2), dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_t, y_train_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# -----------------------------
# Step 3: TinyResNet Model
# -----------------------------
class TinyResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(16,32,3,padding=1)
        self.fc1 = nn.Linear(32*32*32, 128)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self,x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32*32*32)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

num_classes = len(classes)
model = TinyResNet(num_classes=num_classes)

# -----------------------------
# Step 4: Train Model
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 15

for epoch in range(num_epochs):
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

# Save model
torch.save(model.state_dict(), "tiny_resnet_day6.pth")
print("Model saved as tiny_resnet_day6.pth")

# -----------------------------
# Step 5: Evaluate Accuracy
# -----------------------------
model.eval()
correct = 0
total = 0
class_correct = [0]*num_classes
class_total = [0]*num_classes

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        for i in range(labels.size(0)):
            label = labels[i]
            class_total[label] += 1
            if predicted[i] == label:
                class_correct[label] += 1

print(f"Overall Accuracy: {100*correct/total:.2f}%")
for i, cls in enumerate(classes):
    if class_total[i] > 0:
        print(f"{cls} Accuracy: {100*class_correct[i]/class_total[i]:.2f}%")