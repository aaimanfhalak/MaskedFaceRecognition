from ultralytics import YOLO


class FaceDetector:

    def __init__(self):
        self.model = YOLO("models/yolov8n-face-lindevs.pt")

    def detect(self, image):

        results = self.model(image,verbose=False)

        detected_faces = []

        for box in results[0].boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            confidence = float(box.conf[0])

            face_crop = image[y1:y2, x1:x2]

            detected_faces.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": confidence,
                "face_crop": face_crop
            })

        return detected_faces