# final_evaluation_complete.py
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# -----------------------------
# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# Load test data
X_test = np.load("X_test.npy")   # shape: (num_samples, 128,128,3)
y_test = np.load("y_test.npy")   # shape: (num_samples,)

# Convert to tensor
X_test_t = torch.tensor(X_test.transpose(0,3,1,2), dtype=torch.float32).to(device)
y_test_t = torch.tensor(y_test, dtype=torch.long).to(device)

# -----------------------------
# TinyResNet definition (Day6)
class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,16,3,padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(16,32,3,padding=1)
        self.fc1 = nn.Linear(32*32*32,128)
        self.fc2 = nn.Linear(128,3)
        self.relu = nn.ReLU()
        
    def forward(self,x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)  # flatten
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# -----------------------------
# Load TinyResNet trained model
tiny_model = TinyResNet().to(device)
tiny_model.load_state_dict(torch.load("tiny_resnet_day6.pth", map_location=device))
tiny_model.eval()

# -----------------------------
# Load Baseline ResNet18
from torchvision.models import resnet18
baseline_model = resnet18(num_classes=3).to(device)
baseline_model.load_state_dict(torch.load("C:\\Users\\Shahidul Islam\\OneDrive\\Desktop\\Swanan_Work\\leaf-disease-research\\baseline_resnet18.pth", map_location=device))
baseline_model.eval()

# -----------------------------
# Evaluate function
def evaluate_model(model, X, y_true):
    with torch.no_grad():
        outputs = model(X)
        _, preds = torch.max(outputs,1)
        preds_np = preds.cpu().numpy()
        y_true_np = y_true.cpu().numpy()
        
    acc = accuracy_score(y_true_np, preds_np)
    cm = confusion_matrix(y_true_np, preds_np)
    report = classification_report(y_true_np, preds_np, target_names=['healthy','early_blight','late_blight'])
    return acc, cm, report, preds_np

# -----------------------------
# Evaluate both models
tiny_acc, tiny_cm, tiny_report, tiny_preds = evaluate_model(tiny_model, X_test_t, y_test_t)
baseline_acc, baseline_cm, baseline_report, baseline_preds = evaluate_model(baseline_model, X_test_t, y_test_t)

# -----------------------------
# Print results
print("=== TinyResNet Results ===")
print("Accuracy:", tiny_acc)
print(tiny_report)

print("\n=== Baseline ResNet18 Results ===")
print("Accuracy:", baseline_acc)
print(baseline_report)

# -----------------------------
# Confusion matrices side by side
fig, axes = plt.subplots(1,2,figsize=(12,5))
sns.heatmap(tiny_cm, annot=True, fmt='d', ax=axes[0],
            xticklabels=['healthy','early_blight','late_blight'],
            yticklabels=['healthy','early_blight','late_blight'], cmap="Blues")
axes[0].set_title("TinyResNet Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(baseline_cm, annot=True, fmt='d', ax=axes[1],
            xticklabels=['healthy','early_blight','late_blight'],
            yticklabels=['healthy','early_blight','late_blight'], cmap="Reds")
axes[1].set_title("Baseline ResNet18 Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
plt.show()

# -----------------------------
# Accuracy bar chart comparison
models = ['TinyResNet','Baseline ResNet18']
accuracies = [tiny_acc, baseline_acc]

plt.figure(figsize=(6,4))
plt.bar(models, accuracies, color=['skyblue','salmon'])
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.title("Model Accuracy Comparison")
plt.show()



# -----------------------------
# Optional: Save classification reports to text
with open("classification_reports.txt","w") as f:
    f.write("=== TinyResNet ===\n")
    f.write(tiny_report + "\n\n")
    f.write("=== Baseline ResNet18 ===\n")
    f.write(baseline_report + "\n")
print("Saved classification reports to classification_reports.txt")