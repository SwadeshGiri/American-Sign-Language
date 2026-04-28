import os
import shutil
import random

SOURCE_DIR = "C:/Users/Swadesh/Desktop/American sign language.folder"
DEST_DIR = "asl_dataset"

TRAIN_SPLIT = 0.8

# Create base folders
for split in ["train", "val"]:
    os.makedirs(os.path.join(DEST_DIR, split), exist_ok=True)

# Loop through each class
for class_name in os.listdir(SOURCE_DIR):

    # 🚫 Skip test folder
    if class_name == "asl_alphabet_test":
        continue

    class_path = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    images = [
        img for img in os.listdir(class_path)
        if img.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    split_idx = int(len(images) * TRAIN_SPLIT)

    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    # Create class folders
    os.makedirs(os.path.join(DEST_DIR, "train", class_name), exist_ok=True)
    os.makedirs(os.path.join(DEST_DIR, "val", class_name), exist_ok=True)

    # Copy train images
    for img in train_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(DEST_DIR, "train", class_name, img)
        )

    # Copy val images
    for img in val_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(DEST_DIR, "val", class_name, img)
        )

print("Classification dataset ready ✅")