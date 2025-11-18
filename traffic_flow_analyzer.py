"""
Smart Traffic Flow Analyzer
Real-time traffic monitoring, vehicle counting, and congestion detection
Perfect for: Smart cities, traffic management, toll booths, and urban planning
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict, deque
from datetime import datetime
import time

class TrafficFlowAnalyzer:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        self.vehicle_counts = defaultdict(int)
        self.speed_estimates = []
        self.counting_lines = []
        self.tracked_vehicles = {}
        self.next_vehicle_id = 0
        self.traffic_density_history = deque(maxlen=100)
        
    def add_counting_line(self, x1, y1, x2, y2, name, direction="horizontal"):
        """Add a counting line for vehicle detection"""
        self.counting_lines.append({
            'name': name,
            'coords': (x1, y1, x2, y2),
            'direction': direction,
            'count': 0,
            'vehicles_crossed': set()
        })
    
    def check_line_crossing(self, vehicle_id, center, prev_center, line):
        """Check if vehicle crossed the counting line"""
        x1, y1, x2, y2 = line['coords']
        
        if line['direction'] == 'horizontal':
            line_y = (y1 + y2) // 2
            if prev_center and prev_center[1] < line_y <= center[1]:
                if vehicle_id not in line['vehicles_crossed']:
                    line['vehicles_crossed'].add(vehicle_id)
                    line['count'] += 1
                    return True
        else:  # vertical
            line_x = (x1 + x2) // 2
            if prev_center and prev_center[0] < line_x <= center[0]:
                if vehicle_id not in line['vehicles_crossed']:
                    line['vehicles_crossed'].add(vehicle_id)
                    line['count'] += 1
                    return True
        return False
    
    def estimate_speed(self, distance_pixels, time_seconds, pixels_per_meter=10):
        """Estimate vehicle speed (simplified)"""
        if time_seconds > 0:
            distance_meters = distance_pixels / pixels_per_meter
            speed_mps = distance_meters / time_seconds
            speed_kmh = speed_mps * 3.6
            return speed_kmh
        return 0
    
    def classify_vehicle_type(self, box_area):
        """Classify vehicle based on bounding box size"""
        if box_area < 5000:
            return "Motorcycle"
        elif box_area < 15000:
            return "Car"
        elif box_area < 30000:
            return "Van/SUV"
        else:
            return "Truck/Bus"
    
    def calculate_congestion_level(self, vehicle_count, frame_area):
        """Calculate traffic congestion level"""
        density = vehicle_count / (frame_area / 100000)  # vehicles per unit area
        
        if density < 2:
            return "Low", (0, 255, 0)
        elif density < 5:
            return "Moderate", (0, 165, 255)
        elif density < 8:
            return "High", (0, 100, 255)
        else:
            return "Severe", (0, 0, 255)
    
    def run(self, source=0):
        """Run traffic flow analyzer"""
        cap = cv2.VideoCapture(source)
        
        ret, frame = cap.read()
        if not ret:
            print("Failed to read video source")
            return
        
        h, w = frame.shape[:2]
        
        # Add counting lines
        self.add_counting_line(0, h//2, w, h//2, "Main Counter", "horizontal")
        self.add_counting_line(w//3, 0, w//3, h, "Lane 1", "vertical")
        self.add_counting_line(2*w//3, 0, 2*w//3, h, "Lane 2", "vertical")
        
        frame_count = 0
        start_time = time.time()
        fps = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            current_time = time.time()
            
            # Calculate FPS
            if frame_count % 30 == 0:
                fps = 30 / (current_time - start_time)
                start_time = current_time
            
            # Detect vehicles
            results = self.model(frame)
            vehicle_boxes = []
            vehicle_types = defaultdict(int)
            
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    # Detect cars, motorcycles, buses, trucks
                    if cls in [2, 3, 5, 7]:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        center = ((x1 + x2) // 2, (y1 + y2) // 2)
                        box_area = (x2 - x1) * (y2 - y1)
                        
                        vehicle_type = self.classify_vehicle_type(box_area)
                        vehicle_types[vehicle_type] += 1
                        
                        vehicle_boxes.append({
                            'box': (x1, y1, x2, y2),
                            'center': center,
                            'type': vehicle_type,
                            'area': box_area
                        })
                        
                        # Draw vehicle
                        color = (255, 0, 0) if vehicle_type == "Truck/Bus" else (0, 255, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, vehicle_type, (x1, y1 - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw counting lines
            for line in self.counting_lines:
                x1, y1, x2, y2 = line['coords']
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                
                # Label
                label_x = (x1 + x2) // 2
                label_y = (y1 + y2) // 2
                cv2.putText(frame, f"{line['name']}: {line['count']}", 
                           (label_x - 50, label_y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Calculate congestion
            frame_area = frame.shape[0] * frame.shape[1]
            congestion_level, congestion_color = self.calculate_congestion_level(
                len(vehicle_boxes), frame_area
            )
            
            # Traffic Dashboard
            dashboard_height = 280
            cv2.rectangle(frame, (10, 10), (380, dashboard_height), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (380, dashboard_height), (255, 255, 255), 2)
            
            y_pos = 35
            cv2.putText(frame, "TRAFFIC FLOW ANALYZER", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            y_pos += 35
            cv2.putText(frame, f"Active Vehicles: {len(vehicle_boxes)}", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos += 30
            cv2.putText(frame, f"Total Counted: {sum(line['count'] for line in self.counting_lines)}", 
                       (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos += 30
            cv2.putText(frame, f"Congestion: {congestion_level}", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, congestion_color, 2)
            
            y_pos += 35
            cv2.putText(frame, "Vehicle Types:", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y_pos += 20
            
            for vtype, count in vehicle_types.items():
                cv2.putText(frame, f"  {vtype}: {count}", (20, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += 20
            
            y_pos += 10
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_pos += 20
            cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Congestion alert banner
            if congestion_level in ["High", "Severe"]:
                banner_y = frame.shape[0] - 60
                cv2.rectangle(frame, (0, banner_y), (frame.shape[1], frame.shape[0]), 
                             congestion_color, -1)
                cv2.putText(frame, f"⚠ {congestion_level.upper()} TRAFFIC CONGESTION ⚠", 
                           (frame.shape[1]//2 - 250, banner_y + 35), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow("Traffic Flow Analyzer", frame)
            
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        print("\n=== Traffic Analysis Summary ===")
        for line in self.counting_lines:
            print(f"{line['name']}: {line['count']} vehicles")

if __name__ == "__main__":
    analyzer = TrafficFlowAnalyzer()
    analyzer.run()
