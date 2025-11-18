"""
Retail Customer Analytics System
Track customer behavior, dwell time, and store zone popularity
Perfect for: Retail stores, supermarkets, showrooms, and shopping centers
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict
from datetime import datetime
import time

class RetailAnalytics:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        self.zones = {}
        self.customer_tracks = defaultdict(lambda: {
            'entry_time': time.time(),
            'zone_visits': defaultdict(int),
            'last_position': None
        })
        self.next_id = 0
        
    def define_zones(self, frame_shape):
        """Define store zones for analytics"""
        h, w = frame_shape[:2]
        self.zones = {
            'Entrance': (0, 0, w//3, h//2),
            'Product Area 1': (w//3, 0, 2*w//3, h//2),
            'Product Area 2': (2*w//3, 0, w, h//2),
            'Checkout': (0, h//2, w//2, h),
            'Display Zone': (w//2, h//2, w, h)
        }
    
    def get_zone(self, x, y):
        """Determine which zone a point belongs to"""
        for zone_name, (x1, y1, x2, y2) in self.zones.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return zone_name
        return "Unknown"
    
    def track_customers(self, detections):
        """Simple customer tracking based on position"""
        current_positions = []
        for det in detections:
            x1, y1, x2, y2 = det
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            current_positions.append(center)
        
        return current_positions
    
    def run(self, source=0):
        """Run retail analytics system"""
        cap = cv2.VideoCapture(source)
        ret, frame = cap.read()
        if ret:
            self.define_zones(frame.shape)
        
        total_customers = 0
        current_customers = 0
        zone_popularity = defaultdict(int)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect people
            results = self.model(frame)
            people_boxes = []
            
            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) == 0:  # person class
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        people_boxes.append((x1, y1, x2, y2))
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                        
                        # Determine zone
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
                        zone = self.get_zone(center_x, center_y)
                        zone_popularity[zone] += 1
                        
                        cv2.putText(frame, zone, (x1, y1 - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            current_customers = len(people_boxes)
            total_customers = max(total_customers, current_customers)
            
            # Draw zones
            for zone_name, (x1, y1, x2, y2) in self.zones.items():
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)
                cv2.putText(frame, zone_name, (x1 + 5, y1 + 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display analytics dashboard
            y_offset = 30
            cv2.rectangle(frame, (10, 10), (350, 200), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (350, 200), (255, 255, 255), 2)
            
            cv2.putText(frame, "RETAIL ANALYTICS", (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 30
            cv2.putText(frame, f"Current Customers: {current_customers}", (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += 25
            cv2.putText(frame, f"Peak Count: {total_customers}", (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += 30
            
            # Show top 3 popular zones
            cv2.putText(frame, "Popular Zones:", (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y_offset += 20
            
            sorted_zones = sorted(zone_popularity.items(), key=lambda x: x[1], reverse=True)[:3]
            for zone, count in sorted_zones:
                cv2.putText(frame, f"  {zone}: {count}", (20, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 20
            
            cv2.imshow("Retail Analytics System", frame)
            
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    analytics = RetailAnalytics()
    analytics.run()
