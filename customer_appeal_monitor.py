import cv2
import argparse
import csv
import time
from ultralytics import YOLO

# Default model
MODEL_PATH = "yolov8n.pt"

# Classes to detect (COCO classes)
DEFAULT_CLASSES = {
    'person': 0,
    'car': 2,
    'truck': 7,
    'bus': 5,
    'motorcycle': 3,
    'bicycle': 1,
    'dog': 16,
    'cat': 15,
    'horse': 17,
    'sheep': 18,
    'cow': 19,
    'elephant': 20,
    'bear': 21,
    'zebra': 22,
    'giraffe': 23
}

# Colors for different classes
COLORS = {
    'person': (0, 255, 0),
    'car': (255, 0, 0),
    'truck': (0, 0, 255),
    'bus': (255, 255, 0),
    'motorcycle': (255, 0, 255),
    'bicycle': (0, 255, 255),
    'animal': (128, 128, 128)  # For other animals
}

def get_color(cls_name):
    return COLORS.get(cls_name, (255, 255, 255))

def log_data(log_file, timestamp, detections):
    with open(log_file, 'a', newline='') as f:
        writer = csv.writer(f)
        for cls, count in detections.items():
            writer.writerow([timestamp, cls, count])

def alert(count, threshold, cls_name):
    if count > threshold:
        print(f"ALERT: High {cls_name} count detected! Count: {count}")

def draw_dashboard(frame, detections, fps):
    y_offset = 50
    cv2.putText(frame, f"FPS: {fps:.2f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    for cls, count in detections.items():
        color = get_color(cls)
        cv2.putText(frame, f"{cls.capitalize()}: {count}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        y_offset += 30

def main():
    parser = argparse.ArgumentParser(description="Customer Appeal Monitor with YOLO")
    parser.add_argument('--mode', choices=['crowd', 'security', 'pet', 'traffic'], default='crowd', help='Monitoring mode')
    parser.add_argument('--threshold', type=int, default=5, help='Alert threshold for counts')
    parser.add_argument('--log', type=str, default='detections.csv', help='Log file path')
    parser.add_argument('--source', type=str, default='0', help='Video source (0 for webcam)')
    args = parser.parse_args()

    # Select classes based on mode
    if args.mode == 'crowd':
        classes = ['person']
    elif args.mode == 'security':
        classes = ['person', 'car', 'truck', 'bus']
    elif args.mode == 'pet':
        classes = ['dog', 'cat']
    elif args.mode == 'traffic':
        classes = ['car', 'truck', 'bus', 'motorcycle', 'bicycle']
    else:
        classes = list(DEFAULT_CLASSES.keys())

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)

    if not cap.isOpened():
        print("Error: Cannot open video source")
        return

    # Initialize log file
    with open(args.log, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Timestamp', 'Class', 'Count'])

    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        detections = {cls: 0 for cls in classes}

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                if cls_name in classes:
                    detections[cls_name] += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    color = get_color(cls_name)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, cls_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        # Draw dashboard
        draw_dashboard(frame, detections, fps)

        # Alerts
        for cls, count in detections.items():
            alert(count, args.threshold, cls)

        # Log data
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        log_data(args.log, timestamp, detections)

        cv2.imshow("Customer Appeal Monitor", frame)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()