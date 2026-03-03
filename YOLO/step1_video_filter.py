import cv2
from ultralytics import YOLO

# Load the YOLOv5 model
model = YOLO("D:\\take off new 5 fake 4\\runs\\detect\\train\\weights\\best.pt")  # load a custom model

# Predict with the model
results = model.predict(source="D:\\yolo video 3", stream=True, save=False)  # predict on a video with stream=True

# Output directory to save extracted images
output_dir = "D:\\cut\\demo_bad"

# Maximum number of objects for class 1
max_class1_count = 24

# Extract images with condition: sum of class 0 and class 1 objects equals 24 and class 1 objects do not exceed 24
for idx, result in enumerate(results):
    # Counters for class 0 and class 1 objects
    class0_count = 0
    class1_count = 0

    for box in result.boxes.data:
        class_idx = int(box[-1])
        if class_idx == 0:
            class0_count += 1
        elif class_idx == 1:
            class1_count += 1

    # Check if condition satisfies
    if class0_count + class1_count == 24 and class1_count < max_class1_count:
        # Get the frame corresponding to this result
        frame = result.orig_img
        # Save the extracted frame as an image
        filename = f"{output_dir}/output_{idx}.jpg"
        cv2.imwrite(filename, frame)