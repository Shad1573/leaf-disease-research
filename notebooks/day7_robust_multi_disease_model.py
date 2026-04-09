# robust_multi_disease_model.py
# Robust Multi-class Classification (Healthy, Early Blight, Late Blight)
# Merges distortion-aware + augmentation + multi-class training

import os
import cv2
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
import random

# -----------------------------
# Step 1: Load Dataset (3 classes)
# -----------------------------
classes = ['healthy', 'early_blight', 'late_blight']
path = 'dataset/'  # Your dataset folder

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

# -----------------------------
# Step 2: Distortion & Augmentation
# -----------------------------
def add_blur(img):
    return cv2.GaussianBlur(img, (5,5), 0)

def add_dark(img):
    return cv2.convertScaleAbs(img, alpha=0.6, beta=0)

def add_noise(img):
    noise = np.random.normal(0, 0.05, img.shape)
    noisy_img = img/255.0 + noise
    noisy_img = np.clip(noisy_img, 0, 1)
    return (noisy_img*255).astype(np.uint8)

def random_flip_rotate(img):
    if random.random() > 0.5:
        img = cv2.flip(img, 1)  # horizontal flip
    angle = random.choice([0, 90, 180, 270])
    if angle != 0:
        M = cv2.getRotationMatrix2D((64,64), angle, 1)
        img = cv2.warpAffine(img, M, (128,128))
    return img

augmented_data = []
augmented_labels = []

for i, img in enumerate(data):
    label = labels[i]
    # Original
    augmented_data.append(img)
    augmented_labels.append(label)
    # Distortions
    augmented_data.append(add_blur(img))
    augmented_labels.append(label)
    augmented_data.append(add_dark(img))
    augmented_labels.append(label)
    augmented_data.append(add_noise(img))
    augmented_labels.append(label)
    # Random flips/rotations
    for _ in range(3):
        augmented_data.append(random_flip_rotate(img))
        augmented_labels.append(label)

augmented_data = np.array(augmented_data, dtype=np.float32) / 255.0
augmented_labels = np.array(augmented_labels, dtype=np.int64)

print("Augmented dataset shape:", augmented_data.shape)
print("Augmented labels shape:", augmented_labels.shape)

# -----------------------------
# Step 3: Train/Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    augmented_data, augmented_labels, test_size=0.2, random_state=42, stratify=augmented_labels
)

# -----------------------------
# Step 4: PyTorch Dataloaders
# -----------------------------
X_train_t = torch.tensor(X_train.transpose(0,3,1,2), dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)

X_test_t = torch.tensor(X_test.transpose(0,3,1,2), dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_t, y_train_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# -----------------------------
# Step 5: TinyResNet Model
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TinyResNet(num_classes=len(classes)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# Step 6: Train Model
# -----------------------------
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

torch.save(model.state_dict(), "tiny_resnet_final.pth")
print("Model saved as tiny_resnet_final.pth")

# -----------------------------
# Step 7: Evaluate Accuracy
# -----------------------------
model.eval()
correct = 0
total = 0
class_correct = [0]*len(classes)
class_total = [0]*len(classes)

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