import cv2
from ultralytics import YOLO

# Load the YOLOv5 model
model = YOLO("D:\\take off new 5 fake 4\\runs\\detect\\train\\weights\\best.pt")  # load a custom model

# Predict with the model
results = model.predict(source="D:\\cut\\demo_bad", stream=True, save=False)  # predict on a video with stream=True

# Output directory to save extracted images
output_dir = "D:\\cut\\demo_bad"

# Class index to display
class_idx_to_display = 0

# Maximum number of objects for the selected class
max_class_count = 24

# Extract images with condition: class objects equal to 24
for idx, result in enumerate(results):
    # Counter for the selected class objects
    class_count = 0

    for box in result.boxes.data:
        class_idx = int(box[-1])
        if class_idx == class_idx_to_display:
            class_count += 1

            # Extract box coordinates
            x1, y1, x2, y2 = map(int, box[:4])
            # Draw bounding box
            cv2.rectangle(result.orig_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Draw text on the image with object count (larger font size)
    cv2.putText(result.orig_img, f"Class {class_idx_to_display} count: {class_count}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

    # Save the extracted frame as an image
    filename = f"{output_dir}/output_{idx}.jpg"
    cv2.imwrite(filename, result.orig_img)