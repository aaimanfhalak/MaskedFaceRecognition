import os
import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

# Initialize ArcFace
print("Loading ArcFace model...")
app = FaceAnalysis()
app.prepare(ctx_id=0)

registered_path = "images/registered"
embeddings = {}

for person_name in os.listdir(registered_path):
    person_folder = os.path.join(registered_path, person_name)

    if not os.path.isdir(person_folder):
        continue

    embeddings[person_name] = []

    print(f"\nProcessing {person_name}...")

    for image_name in os.listdir(person_folder):
        image_path = os.path.join(person_folder, image_name)

        img = cv2.imread(image_path)

        if img is None:
            print(f"Could not read {image_name}")
            continue

        faces = app.get(img)

        if len(faces) == 0:
            print(f"No face detected in {image_name}")
            continue

        embedding = faces[0].embedding
        embeddings[person_name].append(embedding)

        print(f"Processed {image_name}")

# Create embeddings folder if it doesn't exist
os.makedirs("embeddings", exist_ok=True)

with open("embeddings/embeddings.pkl", "wb") as f:
    pickle.dump(embeddings, f)

print("\nEmbeddings saved successfully!")