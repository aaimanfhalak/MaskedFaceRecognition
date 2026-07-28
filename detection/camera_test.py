from recognize import recognize_face
import cv2
from detection.detector import Detector


def main():
    # Load detector
    detector = Detector()

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Webcam started. Press 'q' to quit.")

    while True:

        # Read frame
        ret, frame = cap.read()

        if not ret:
            print("Error: Could not read frame.")
            break

        # Detect face and mask
        results = detector.detect(frame)

        # Draw results
        for person in results:

            x1, y1, x2, y2 = person["bbox"]

            mask_status = person["mask_status"]
            mask_confidence = person["mask_confidence"]
            face_confidence = person["face_confidence"]
            face_crop = person["face_crop"]
            name, similarity = recognize_face(face_crop)

            # Select color
            if mask_status == "with_mask":
                color = (0, 255, 0)       # Green
            elif mask_status == "without_mask":
                color = (0, 0, 255)       # Red
            elif mask_status == "mask_weared_incorrect":
                color = (0, 255, 255)     # Yellow
            else:
                color = (255, 255, 255)   # White

            # Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Display label
            label = (f"{name} | "f"{mask_status} | "f"Face:{face_confidence:.2f} | "f"Mask:{mask_confidence:.2f}")

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        # Show webcam
        cv2.imshow("Masked Face Recognition", frame)

        # Quit on Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()