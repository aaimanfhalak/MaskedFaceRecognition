import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

print("Loading ArcFace model...")
app = FaceAnalysis()
app.prepare(ctx_id=-1)

with open("embeddings/embeddings.pkl", "rb") as f:
    registered_embeddings = pickle.load(f)

threshold = 0.45


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def recognize_face(face_image):

    faces = app.get(face_image)

    if len(faces) == 0:
        return "Unknown", 0.0

    test_embedding = faces[0].embedding

    best_match = "Unknown"
    best_score = -1

    for person, embeddings in registered_embeddings.items():

        for emb in embeddings:

            score = cosine_similarity(test_embedding, emb)

            if score > best_score:
                best_score = score
                best_match = person

    if best_score >= threshold:
        return best_match, best_score

    return "Unknown", best_score