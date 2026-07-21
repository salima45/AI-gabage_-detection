from ultralytics import YOLO
import cv2
import time

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

last_detection_time = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera Error")
        break

    current_time = time.time()

    # Detect every 2 seconds
    if current_time - last_detection_time >= 2:

        results = model(frame)

        annotated_frame = results[0].plot()

        cv2.imshow("AI Garbage Detection", annotated_frame)

        # Print detected objects
        names = results[0].names

        for r in results:
            for c in r.boxes.cls:
                print("Detected:",
                      names[int(c)])

        last_detection_time = current_time

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindow()
