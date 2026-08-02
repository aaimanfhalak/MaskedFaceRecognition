from fastapi import APIRouter, UploadFile, File
import cv2
import numpy as np
import os

from detection.detector import Detector
from recognize import recognize_face
from backend.database import logs_collection
from datetime import datetime

router = APIRouter()

# Load detector only once
detector = Detector()


@router.post("/")
async def recognize_user(image: UploadFile = File(...)):

    # Read uploaded image
    contents = await image.read()

    # Convert bytes to numpy array
    nparr = np.frombuffer(contents, np.uint8)

    # Decode image
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Keep a copy for drawing
    output_image = img.copy()

    # Run detection
    detections = detector.detect(img)

    response = []

    # Process each detected face
    for person in detections:

        face_crop = person["face_crop"]

        # Face Recognition
        name, confidence = recognize_face(face_crop)
        logs_collection.insert_one({

            "name": name,

            "confidence": round(float(confidence), 4),

            "mask": person["mask_status"],

            "time": datetime.now()

        })

        x1, y1, x2, y2 = person["bbox"]

        # Draw Bounding Box
        color = (0, 255, 0)

        cv2.rectangle(
            output_image,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color,
            2
        )

        # Label
        label = f"{name} ({confidence:.2f}) | {person['mask_status']}"

        cv2.putText(
            output_image,
            label,
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        response.append({
            "name": name,
            "confidence": round(float(confidence), 4),
            "mask": person["mask_status"],
            "mask_confidence": round(float(person["mask_confidence"]), 4),
            "face_confidence": round(float(person["face_confidence"]), 4),
            "bbox": [
                int(x1),
                int(y1),
                int(x2),
                int(y2)
            ]
        })

    # Create output folder if it doesn't exist
    os.makedirs("output", exist_ok=True)

    output_path = "output/result.jpg"

    # Save processed image
    cv2.imwrite(output_path, output_image)

    return {
        "detections": len(response),
        "results": response,
        "output_image": output_path
    }