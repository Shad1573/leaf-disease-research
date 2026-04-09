import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Classes
classes = ['healthy', 'early_blight', 'late_blight']

# Dataset path
path = r"C:\Users\Shahidul Islam\OneDrive\Desktop\leaf-disease-research\dataset"

# Data containers
data = []
labels = []

# Load images
for label in classes:
    folder = os.path.join(path, label)

    for img in os.listdir(folder):
        img_path = os.path.join(folder, img)

        image = cv2.imread(img_path)

        if image is not None:
            image = cv2.resize(image, (128, 128))
            data.append(image)
            labels.append(classes.index(label))

# Convert to numpy arrays
data = np.array(data)
labels = np.array(labels)

# Print shape
print("Data shape:", data.shape)
print("Labels shape:", labels.shape)

# Visual check
plt.imshow(cv2.cvtColor(data[0], cv2.COLOR_BGR2RGB))
plt.show()

# Normalize
data = data / 255.0

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# Final output shapes
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Save arrays
np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)

print("Day 1 preprocessing complete.")