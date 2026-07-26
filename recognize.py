import os
import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

# Load ArcFace
print("Loading ArcFace model...")
app = FaceAnalysis()
app.prepare(ctx_id=0)

# Load saved embeddings
with open("embeddings/embeddings.pkl", "rb") as f:
    registered_embeddings = pickle.load(f)

# Cosine similarity function
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

test_folder = "images/test"
threshold = 0.45

for image_name in os.listdir(test_folder):

    image_path = os.path.join(test_folder, image_name)

    img = cv2.imread(image_path)

    if img is None:
        print(f"\nCould not read {image_name}")
        continue

    faces = app.get(img)

    if len(faces) == 0:
        print(f"\nNo face detected in {image_name}")
        continue

    test_embedding = faces[0].embedding

    best_match = "Unknown"
    best_score = -1

    for person, embeddings in registered_embeddings.items():
        for emb in embeddings:
            score = cosine_similarity(test_embedding, emb)

            if score > best_score:
                best_score = score
                best_match = person

    print(f"\nImage: {image_name}")
    print(f"Best Match: {best_match}")
    print(f"Similarity Score: {best_score:.4f}")

    if best_score >= threshold:
        print(f"Recognized as: {best_match}")
    else:
        print("Unknown Person")