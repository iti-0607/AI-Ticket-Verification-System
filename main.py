from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open video
cap = cv2.VideoCapture("videos/bus.mp4")

# Create fullscreen window
cv2.namedWindow("Passenger Detection", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Passenger Detection", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Run detection
    results = model(frame, classes=[0])

    # Draw boxes
    annotated_frame = results[0].plot()

    # Show video
    cv2.imshow("Passenger Detection", annotated_frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()