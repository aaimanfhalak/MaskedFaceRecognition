from ultralytics import YOLO


class MaskDetector:

    def __init__(self):
        self.model = YOLO("models/mask_detector.pt")

    def detect(self, image):

        results = self.model(image,verbose=False)

        masks = []

        for box in results[0].boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            confidence = float(box.conf[0])

            class_id = int(box.cls[0])

            class_name = self.model.names[class_id]

            masks.append({
                "bbox": (x1, y1, x2, y2),
                "class": class_name,
                "confidence": confidence
            })

        return masks