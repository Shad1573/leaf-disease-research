import os
import shutil
import random

source_base = "C:\\Users\\Shahidul Islam\\OneDrive\\Desktop\\leaf-disease-research\\PlantVillage"
target_base = "C:\\Users\\Shahidul Islam\\OneDrive\\Desktop\\leaf-disease-research\\dataset"

class_mapping = {
    "Tomato_healthy": "healthy",
    "Tomato_Early_blight": "early_blight",
    "Tomato_Late_blight": "late_blight"
}
print(os.listdir(source_base))
for source_class, target_class in class_mapping.items():
    source_folder = os.path.join(source_base, source_class)
    target_folder = os.path.join(target_base, target_class)

    os.makedirs(target_folder, exist_ok=True)

    images = os.listdir(source_folder)
    random.shuffle(images)

    for img in images[:300]:
        shutil.copy(
            os.path.join(source_folder, img),
            os.path.join(target_folder, img)
        )

print("Random 300 images copied.")