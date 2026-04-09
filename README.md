# 🌿 TinyResNet: Robust Tomato Leaf Disease Classification under Distortion

## 📌 Overview

This project presents a lightweight deep learning approach for **tomato leaf disease classification** using a custom CNN architecture called **TinyResNet**.

The model is designed to be:

* Efficient (low computational cost)
* Robust (handles distorted images like blur, noise, low light)
* Suitable for real-world agricultural deployment

---

## 🎯 Objective

To develop a **robust and lightweight computer vision model** that can accurately classify tomato leaf diseases even under challenging real-world conditions.

---

## 📂 Dataset

* Source: PlantVillage Dataset
* Classes used:

  * Healthy
  * Early Blight
  * Late Blight
* Dataset size:

  * 900 original images (balanced)
  * Augmented to 6300 images (blur, noise, dark conditions)

---

## ⚙️ Methodology

### 1. Data Preprocessing

* Image resizing: 128 × 128
* Normalization: pixel values scaled to [0,1]
* Train-test split: 80% / 20%

### 2. Data Augmentation (Key Contribution)

Applied distortion-aware augmentation:

* Gaussian Blur
* Low Brightness (Dark)
* Noise Injection

---

### 3. Model Architecture (TinyResNet)

* Lightweight CNN with residual-style learning
* Layers:

  * Conv → ReLU → MaxPool
  * Conv → ReLU → MaxPool
  * Fully Connected Layers
* Designed for **low-resource environments**

---

### 4. Baseline Comparison

Compared against standard:

* ResNet18

---

## 📊 Results

| Model               | Accuracy |
| ------------------- | -------- |
| TinyResNet          | 96.59%   |
| ResNet18 (Baseline) | 57.22%   |

### Key Observations

* TinyResNet significantly outperforms ResNet18 on small datasets
* More stable and less prone to overfitting
* Robust against image distortions

---

## 📈 Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

Example:

* Healthy Accuracy: 99.76%
* Early Blight Accuracy: 94.76%
* Late Blight Accuracy: 95.24%

---

## 🧪 Experiments Conducted

* Training on clean dataset
* Training on distorted datasets (blur, noise, dark)
* Robustness comparison
* Multi-disease classification
* Baseline comparison

---

## 📷 Visualization

* Confusion Matrix
* Accuracy Comparison Graph
* Model Performance Analysis

---

## 🚀 How to Run

### 1. Clone Repository

```bash
git clone https://github.com/your-username/leaf-disease-research.git
cd leaf-disease-research
```

### 2. Install Dependencies

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn opencv-python
```

### 3. Run Evaluation

```bash
python final_evaluation_complete.py
```

---

## 🧠 Key Contribution (Novelty)

* Introduces **distortion-aware augmentation** for plant disease detection
* Demonstrates **robustness under real-world conditions**
* Proposes a **lightweight alternative to deep architectures**
* Shows **better performance than ResNet18 on small datasets**

---

## 📌 Future Work

* Object detection for disease localization
* Transformer-based approaches
* Mobile deployment for farmers
* Real-time camera-based detection

---

## 👨‍💻 Author

**Shadman Salif Swanan**
CSE Student, BRAC University

---

## 📜 License

This project is for academic and research purposes.

---
