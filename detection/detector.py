from detection.face_detector import FaceDetector
from detection.mask_detector import MaskDetector


class Detector:

    def __init__(self):
        # Initialize both detectors
        self.face_detector = FaceDetector()
        self.mask_detector = MaskDetector()

    def detect(self, image):
        """
        Detect faces and mask status in an image.

        Returns:
        [
            {
                "bbox": (x1, y1, x2, y2),
                "face_confidence": 0.88,
                "mask_status": "without_mask",
                "mask_confidence": 0.96,
                "face_crop": <numpy array>
            },
            ...
        ]
        """

        # Step 1: Detect faces
        face_results = self.face_detector.detect(image)

        # Step 2: Detect masks
        mask_results = self.mask_detector.detect(image)

        final_results = []

        # Step 3: Match each face with its corresponding mask
        for face in face_results:

            fx1, fy1, fx2, fy2 = face["bbox"]

            face_crop = face["face_crop"]

            face_center_x = (fx1 + fx2) // 2
            face_center_y = (fy1 + fy2) // 2

            mask_status = "Unknown"
            mask_confidence = 0.0

            # Find which mask detection belongs to this face
            for mask in mask_results:

                mx1, my1, mx2, my2 = mask["bbox"]

                if mx1 <= face_center_x <= mx2 and my1 <= face_center_y <= my2:

                    mask_status = mask["class"]
                    mask_confidence = mask["confidence"]
                    break

            # Final output for one detected person
            final_results.append({

                "bbox": face["bbox"],

                "face_confidence": face["confidence"],

                "mask_status": mask_status,

                "mask_confidence": mask_confidence,

                "face_crop": face_crop

            })

        return final_results