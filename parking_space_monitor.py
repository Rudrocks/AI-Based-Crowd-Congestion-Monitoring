"""
Smart Parking Space Monitor
Real-time parking lot occupancy detection and analytics system
Perfect for: Shopping malls, airports, office buildings, and parking facilities
"""

from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime

class ParkingSpaceMonitor:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        self.parking_zones = []
        self.occupancy_history = []
        
    def add_parking_zone(self, x1, y1, x2, y2, zone_id):
        """Define parking space zones"""
        self.parking_zones.append({
            'id': zone_id,
            'coords': (x1, y1, x2, y2),
            'occupied': False
        })
    
    def check_occupancy(self, vehicle_boxes):
        """Check which parking zones are occupied"""
        for zone in self.parking_zones:
            x1, y1, x2, y2 = zone['coords']
            zone_center = ((x1 + x2) // 2, (y1 + y2) // 2)
            zone['occupied'] = False
            
            for box in vehicle_boxes:
                bx1, by1, bx2, by2 = box
                if x1 < (bx1 + bx2) // 2 < x2 and y1 < (by1 + by2) // 2 < y2:
                    zone['occupied'] = True
                    break
    
    def run(self, source=0):
        """Run parking space monitoring"""
        cap = cv2.VideoCapture(source)
        
        # Define sample parking zones (customize based on camera view)
        for i in range(6):
            x = 50 + (i % 3) * 200
            y = 100 + (i // 3) * 150
            self.add_parking_zone(x, y, x + 150, y + 100, f"P{i+1}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect vehicles (car, truck, bus, motorcycle)
            results = self.model(frame)
            vehicle_boxes = []
            
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    if cls in [2, 3, 5, 7]:  # car, motorcycle, bus, truck
                        vehicle_boxes.append(list(map(int, box.xyxy[0])))
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
            
            # Check parking zone occupancy
            self.check_occupancy(vehicle_boxes)
            
            # Draw parking zones
            available = 0
            for zone in self.parking_zones:
                x1, y1, x2, y2 = zone['coords']
                color = (0, 0, 255) if zone['occupied'] else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, zone['id'], (x1 + 10, y1 + 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                if not zone['occupied']:
                    available += 1
            
            # Display statistics
            total_spaces = len(self.parking_zones)
            occupancy_rate = ((total_spaces - available) / total_spaces * 100) if total_spaces > 0 else 0
            
            cv2.putText(frame, f"Available: {available}/{total_spaces}", (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Occupancy: {occupancy_rate:.1f}%", (20, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (20, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow("Smart Parking Monitor", frame)
            
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    monitor = ParkingSpaceMonitor()
    monitor.run()
