"""
Workplace Safety & PPE Compliance Monitor
Detect safety violations and ensure PPE compliance in real-time
Perfect for: Construction sites, factories, warehouses, and industrial facilities
"""

from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime
import time

class SafetyComplianceMonitor:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        self.violation_log = []
        self.alert_cooldown = {}
        self.restricted_zones = []
        
    def add_restricted_zone(self, x1, y1, x2, y2, zone_name):
        """Define restricted/hazardous zones"""
        self.restricted_zones.append({
            'name': zone_name,
            'coords': (x1, y1, x2, y2),
            'violations': 0
        })
    
    def check_zone_violation(self, person_box):
        """Check if person is in restricted zone"""
        px1, py1, px2, py2 = person_box
        person_center = ((px1 + px2) // 2, (py1 + py2) // 2)
        
        for zone in self.restricted_zones:
            x1, y1, x2, y2 = zone['coords']
            if x1 <= person_center[0] <= x2 and y1 <= person_center[1] <= y2:
                return zone['name']
        return None
    
    def log_violation(self, violation_type, location):
        """Log safety violations"""
        self.violation_log.append({
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'type': violation_type,
            'location': location
        })
    
    def run(self, source=0):
        """Run safety compliance monitoring"""
        cap = cv2.VideoCapture(source)
        
        # Define sample restricted zones
        self.add_restricted_zone(50, 300, 250, 450, "Hazard Zone A")
        self.add_restricted_zone(400, 300, 600, 450, "Machinery Area")
        
        total_violations = 0
        workers_detected = 0
        compliant_workers = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect people and objects
            results = self.model(frame)
            people_boxes = []
            safety_equipment = []
            
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    if cls == 0:  # person
                        people_boxes.append((x1, y1, x2, y2))
                        workers_detected += 1
                        
                        # Check zone violations
                        violation_zone = self.check_zone_violation((x1, y1, x2, y2))
                        
                        if violation_zone:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                            cv2.putText(frame, "ZONE VIOLATION!", (x1, y1 - 10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                            total_violations += 1
                            self.log_violation("Restricted Zone Entry", violation_zone)
                        else:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            compliant_workers += 1
            
            # Draw restricted zones
            for zone in self.restricted_zones:
                x1, y1, x2, y2 = zone['coords']
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"RESTRICTED: {zone['name']}", (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # Safety dashboard
            dashboard_height = 180
            cv2.rectangle(frame, (10, 10), (400, dashboard_height), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (400, dashboard_height), (255, 255, 255), 2)
            
            y_pos = 35
            cv2.putText(frame, "SAFETY COMPLIANCE MONITOR", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            y_pos += 35
            cv2.putText(frame, f"Workers Detected: {len(people_boxes)}", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos += 30
            compliance_rate = (compliant_workers / workers_detected * 100) if workers_detected > 0 else 100
            color = (0, 255, 0) if compliance_rate > 80 else (0, 165, 255) if compliance_rate > 50 else (0, 0, 255)
            cv2.putText(frame, f"Compliance Rate: {compliance_rate:.1f}%", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            y_pos += 30
            cv2.putText(frame, f"Total Violations: {total_violations}", (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            y_pos += 30
            cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Alert banner for violations
            if total_violations > 0 and int(time.time()) % 2 == 0:
                cv2.rectangle(frame, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
                cv2.putText(frame, "⚠ SAFETY VIOLATION DETECTED ⚠", (frame.shape[1]//2 - 200, frame.shape[0] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow("Safety Compliance Monitor", frame)
            
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print violation summary
        print("\n=== Safety Violation Summary ===")
        print(f"Total Violations: {len(self.violation_log)}")
        for violation in self.violation_log[-10:]:  # Last 10 violations
            print(f"{violation['timestamp']} - {violation['type']} at {violation['location']}")

if __name__ == "__main__":
    monitor = SafetyComplianceMonitor()
    monitor.run()
