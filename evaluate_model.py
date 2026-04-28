from ultralytics import YOLO
import os

# Load your trained model
model = YOLO("best.pt")

# Path to validation dataset
val_path = "asl_dataset/val"

# Loop through each class folder
for cls in os.listdir(val_path):
    class_path = os.path.join(val_path, cls)

    if os.path.isdir(class_path):
        print(f"\n🔍 Testing class: {cls}")

        results = model.predict(class_path, imgsz=224, verbose=False)

        correct = 0
        total = len(results)

        for r in results:
            pred_class = model.names[r.probs.top1]

            if pred_class == cls:
                correct += 1

        accuracy = (correct / total) * 100 if total > 0 else 0

        print(f"Accuracy for {cls}: {accuracy:.2f}% ({correct}/{total})")