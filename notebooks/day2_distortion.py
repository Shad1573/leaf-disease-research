import numpy as np
import cv2

# Load Day 1 training data
X_train = np.load("X_train.npy")

# Containers
blur_data = []
dark_data = []
noise_data = []

for img in X_train:
    img_uint8 = (img * 255).astype(np.uint8)

    # 1. Blur
    blur = cv2.GaussianBlur(img_uint8, (5, 5), 0)

    # 2. Low brightness
    dark = cv2.convertScaleAbs(img_uint8, alpha=0.5, beta=0)

    # 3. Gaussian noise
    noise = img_uint8 + np.random.normal(0, 25, img_uint8.shape)
    noise = np.clip(noise, 0, 255).astype(np.uint8)

    blur_data.append(blur / 255.0)
    dark_data.append(dark / 255.0)
    noise_data.append(noise / 255.0)

# Convert arrays
blur_data = np.array(blur_data)
dark_data = np.array(dark_data)
noise_data = np.array(noise_data)

# Save distorted datasets
np.save("X_train_blur.npy", blur_data)
np.save("X_train_dark.npy", dark_data)
np.save("X_train_noise.npy", noise_data)

print("Distorted datasets saved.")
print("Blur:", blur_data.shape)
print("Dark:", dark_data.shape)
print("Noise:", noise_data.shape)
import matplotlib.pyplot as plt

plt.imshow(blur_data[0])
plt.show()