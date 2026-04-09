import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

# -----------------------------
# Step 1: Load dataset
# -----------------------------
classes = ['healthy', 'early_blight', 'late_blight']
path = 'dataset/'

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

        img = cv2.resize(img, (128,128))
        data.append(img)
        labels.append(classes.index(label))

data = np.array(data, dtype=np.float32) / 255.0
labels = np.array(labels)

# -----------------------------
# Step 2: Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

# -----------------------------
# Step 3: Tensor conversion
# -----------------------------
X_train_t = torch.tensor(X_train.transpose(0,3,1,2), dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)

X_test_t = torch.tensor(X_test.transpose(0,3,1,2), dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_t, y_train_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

# -----------------------------
# Step 4: ResNet18
# -----------------------------
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# Step 5: Training
# -----------------------------
for epoch in range(10):
    model.train()
    running_loss = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}")

# -----------------------------
# Step 6: Evaluation
# -----------------------------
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

print(f"ResNet18 Accuracy: {100*correct/total:.2f}%")
torch.save(model.state_dict(), "baseline_resnet18.pth")
print("Model saved as baseline_resnet18.pth")