import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened.")
    exit()

print("NEXORA AI - Object Detection and Tracking")
print("Press Q to stop.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to read camera.")
        break

    # Detect and track objects
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    # Draw boxes and tracking IDs
    annotated_frame = results[0].plot()

    cv2.imshow(
        "AI Object Detection and Tracking",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()