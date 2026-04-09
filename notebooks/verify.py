import os

print(len(os.listdir(r"C:\Users\Shahidul Islam\OneDrive\Desktop\leaf-disease-research\dataset\healthy")))
print(len(os.listdir(r"C:\Users\Shahidul Islam\OneDrive\Desktop\leaf-disease-research\dataset\early_blight")))
print(len(os.listdir(r"C:\Users\Shahidul Islam\OneDrive\Desktop\leaf-disease-research\dataset\late_blight")))
import torch
print(torch.__version__)
import matplotlib.pyplot as plt

plt.imshow(blur_data[0])
plt.show()