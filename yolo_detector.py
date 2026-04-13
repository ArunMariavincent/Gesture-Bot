"""
yolo_detector.py
Detects objects in the camera frame using YOLOv8.
Used to detect obstacles or people near the robot workspace.
"""
try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False


class ObjectDetector:

    def __init__(self, model="yolov8n.pt", conf=0.45):
        self.ready = False
        if YOLO_OK:
            print("[YOLO] Loading model... first run will download it automatically")
            self.model = YOLO(model)
            self.conf  = conf
            self.ready = True
            print("[YOLO] Ready")

    def detect(self, frame):
        if not self.ready:
            return []
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        out = []
        for box in results.boxes:
            out.append({
                "class":      results.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox":       tuple(map(int, box.xyxy[0]))
            })
        return out


class DemoDetector:
    def detect(self, frame):
        return [
            {"class": "person",  "confidence": 0.87, "bbox": (50,  50,  150, 250)},
            {"class": "bottle",  "confidence": 0.72, "bbox": (300, 200, 380, 400)},
        ]
