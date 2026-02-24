import os
import shutil
import random

original_dataset = r"C:\urbanex projec\Indian-Traffic Sign-Dataset\Images"
base_dir = r"C:\urbanex projec\road_signal\dataset"

train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

for class_name in os.listdir(original_dataset):
    
    class_path = os.path.join(original_dataset, class_name)
    
    if not os.path.isdir(class_path):
        continue
    
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)
    
    images = os.listdir(class_path)
    random.shuffle(images)
    
    split = int(0.8 * len(images))
    
    train_images = images[:split]
    val_images = images[split:]
    
    for img in train_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(train_dir, class_name, img)
        )
    
    for img in val_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(val_dir, class_name, img)
        )

print("Dataset split completed.")