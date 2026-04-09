import cv2
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import os
import matplotlib.pyplot as plt

# ----- Step 1: Define TinyResNet (same as training) -----
class TinyResNet(nn.Module):
    def __init__(self, num_classes=3):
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

# ----- Step 2: Load trained model -----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TinyResNet(num_classes=3).to(device)
model.load_state_dict(torch.load("tiny_resnet_final.pth", map_location=device))
model.eval()

# ----- Step 3: Prediction function -----
classes = ['healthy', 'early_blight', 'late_blight']

def predict_leaf(image_path):
    # Read image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (128, 128))
    
    # Normalize and convert to tensor
    img_norm = img_resized.astype(np.float32) / 255.0
    img_chw = np.transpose(img_norm, (2,0,1))  # HWC to CHW
    img_tensor = torch.tensor(img_chw, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred = torch.max(outputs, 1)
    
    predicted_class = classes[pred.item()]
    
    # Visualize
    plt.imshow(img_rgb)
    plt.title(f"Prediction: {predicted_class}")
    plt.axis('off')
    plt.show()
    
    return predicted_class

# ----- Step 4: Test on a single image -----
test_image = "C:\\Users\\Shahidul Islam\\OneDrive\\Desktop\\leaf-disease-research\\notebooks\\test_leaf.jpg"  # replace with your image path
result = predict_leaf(test_image)
print("Predicted Class:", result)

# ----- Step 5: Optional: Batch Testing -----
# Place all images in a folder 'test_images/'
# for img_file in os.listdir("test_images"):
#     if img_file.lower().endswith((".jpg", ".png")):
#         print(f"Testing {img_file}")
#         predict_leaf(os.path.join("test_images", img_file))