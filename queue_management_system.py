"""
Intelligent Queue Management System
Monitor queue lengths, wait times, and optimize customer flow
Perfect for: Banks, hospitals, government offices, and service centers
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import deque
from datetime import datetime
import time

class QueueManagementSystem:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        self.queues = {}
        self.queue_history = deque(maxlen=100)
        self.avg_wait_time = 0
        self.service_counters = []
        
    def define_queue(self, name, x1, y1, x2, y2, max_capacity=20):
        """Define a queue zone"""
        self.queues[name] = {
            'coords': (x1, y1, x2, y2),
            'current_count': 0,
            'max_capacity': max_capacity,
            'avg_count': 0,
            'peak_count': 0
        }
    
    def define_service_counter(self, x1, y1, x2, y2, counter_name):
        """Define service counter zones"""
        self.service_counters.append({
            'name': counter_name,
            'coords': (x1, y1, x2, y2),
            'active': False
        })
    
    def count_people_in_zone(self, zone_coords, people_boxes):
        """Count people in a specific zone"""
        x1, y1, x2, y2 = zone_coords
        count = 0
        
        for box in people_boxes:
            px1, py1, px2, py2 = box
            center_x = (px1 + px2) // 2
            center_y = (py1 + py2) // 2
            
            if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                count += 1
        
        return count
    
    def estimate_wait_time(self, queue_length, service_rate=2):
        """Estimate wait time based on queue length"""
        # Assuming service_rate people per minute
        return (queue_length / service_rate) if service_rate > 0 else 0
    
    def run(self, source=0):
        """Run queue management system"""
        cap = cv2.VideoCapture(source)
        
        # Define sample queues
        self.define_queue("Queue 1", 50, 100, 200, 400, max_capacity=15)
        self.define_queue("Queue 2", 250, 100, 400, 400, max_capacity=15)
        self.define_queue("Waiting Area", 450, 100, 600, 400, max_capacity=30)
        
        # Define service counters
        self.define_service_counter(50, 50, 150, 90, "Counter 1")
        self.define_service_counter(200, 50, 300, 90, "Counter 2")
        self.define_service_counter(350, 50, 450, 90, "Counter 3")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect people
            results = self.model(frame)
            people_boxes = []
            
            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) == 0:  # person
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        people_boxes.append((x1, y1, x2, y2))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Update queue counts
            total_people = 0
            max_queue_length = 0
            
            for queue_name, queue_data in self.queues.items():
                count = self.count_people_in_zone(queue_data['coords'], people_boxes)
                queue_data['current_count'] = count
                queue_data['peak_count'] = max(queue_data['peak_count'], count)
                total_people += count
                max_queue_length = max(max_queue_length, count)
                
                # Draw queue zones
                x1, y1, x2, y2 = queue_data['coords']
                
                # Color based on capacity
                capacity_ratio = count / queue_data['max_capacity']
                if capacity_ratio > 0.8:
                    color = (0, 0, 255)  # Red - overcrowded
                elif capacity_ratio > 0.5:
                    color = (0, 165, 255)  # Orange - moderate
                else:
                    color = (0, 255, 0)  # Green - good
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Queue info
                cv2.putText(frame, queue_name, (x1 + 5, y1 + 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(frame, f"Count: {count}/{queue_data['max_capacity']}", 
                           (x1 + 5, y1 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Wait time estimate
                wait_time = self.estimate_wait_time(count)
                cv2.putText(frame, f"Wait: ~{wait_time:.1f} min", 
                           (x1 + 5, y1 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw service counters
            for counter in self.service_counters:
                x1, y1, x2, y2 = counter['coords']
                people_at_counter = self.count_people_in_zone(counter['coords'], people_boxes)
                counter['active'] = people_at_counter > 0
                
                color = (0, 255, 0) if counter['active'] else (128, 128, 128)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
                
                status = "ACTIVE" if counter['active'] else "IDLE"
                cv2.putText(frame, f"{counter['name']}: {status}", (x1 + 5, y1 + 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Management Dashboard
            dashboard_width = 350
            dashboard_height = 250
            cv2.rectangle(frame, (frame.shape[1] - dashboard_width - 10, 10), 
                         (frame.shape[1] - 10, dashboard_height), (0, 0, 0), -1)
            cv2.rectangle(frame, (frame.shape[1] - dashboard_width - 10, 10), 
                         (frame.shape[1] - 10, dashboard_height), (255, 255, 255), 2)
            
            x_offset = frame.shape[1] - dashboard_width
            y_pos = 35
            
            cv2.putText(frame, "QUEUE MANAGEMENT", (x_offset, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            y_pos += 35
            cv2.putText(frame, f"Total Customers: {total_people}", (x_offset, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos += 30
            cv2.putText(frame, f"Longest Queue: {max_queue_length}", (x_offset, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos += 30
            active_counters = sum(1 for c in self.service_counters if c['active'])
            cv2.putText(frame, f"Active Counters: {active_counters}/{len(self.service_counters)}", 
                       (x_offset, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos += 30
            avg_wait = self.estimate_wait_time(total_people / len(self.queues) if self.queues else 0)
            cv2.putText(frame, f"Avg Wait Time: {avg_wait:.1f} min", (x_offset, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos += 35
            cv2.putText(frame, "Status:", (x_offset, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y_pos += 20
            
            if max_queue_length > 15:
                status_text = "HIGH TRAFFIC - Open More Counters"
                status_color = (0, 0, 255)
            elif max_queue_length > 8:
                status_text = "MODERATE TRAFFIC"
                status_color = (0, 165, 255)
            else:
                status_text = "NORMAL OPERATIONS"
                status_color = (0, 255, 0)
            
            cv2.putText(frame, status_text, (x_offset, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
            
            y_pos += 25
            cv2.putText(frame, datetime.now().strftime("%H:%M:%S"), (x_offset, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Queue Management System", frame)
            
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    system = QueueManagementSystem()
    system.run()
